"""Portfolio Risk Engine: shrinkage covariance, VaR/CVaR, leveraged ETF drag, and stress tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.covariance import LedoitWolf


@dataclass
class StressScenarioResult:
    """Simulated portfolio P&L and risk impact under a stress scenario."""

    name: str
    description: str
    estimated_portfolio_return: float
    estimated_dollar_impact: float
    leveraged_drag_impact: float = 0.0


@dataclass
class PortfolioRiskReport:
    """Comprehensive portfolio risk diagnostics and concentration alerts."""

    historical_volatility_ann: float
    ewma_volatility_ann: float
    var_95_daily: float
    var_99_daily: float
    cvar_95_daily: float
    cvar_99_daily: float
    parametric_cvar_95_daily: float
    cvar_95_horizon: float
    max_drawdown: float
    portfolio_beta: float | None
    diversification_ratio: float
    effective_n_assets: float
    leveraged_etf_weight: float
    inverse_etf_weight: float
    estimated_leveraged_drag_20d: float
    high_correlation_pairs: list[dict[str, Any]]
    correlation_matrix: dict[str, dict[str, float]]
    sector_exposure: dict[str, float]
    risk_level: str  # LOW | MODERATE | ELEVATED | HIGH
    stress_tests: list[StressScenarioResult]
    alerts: list[str] = field(default_factory=list)


class PortfolioRiskEngine:
    """Independent portfolio risk analytics, tail risk, leveraged ETF drag, and stress testing."""

    def __init__(self, ewma_decay: float = 0.94, horizon_days: int = 20) -> None:
        self.ewma_decay = ewma_decay
        self.horizon_days = horizon_days

    def analyze(
        self,
        weights: dict[str, float],
        price_panel: pd.DataFrame,
        total_equity: float = 10_000.0,
        cash_ratio: float = 0.0,
        sectors: dict[str, str] | None = None,
        leveraged_multiples: dict[str, float] | None = None,
        inverse_flags: dict[str, bool] | None = None,
        spy_series: pd.Series | None = None,
        min_cash_ratio: float = 0.10,
        max_sector_weight: float = 0.40,
        max_leveraged_etf_weight: float = 0.10,
        target_drawdown_max: float = 0.20,
    ) -> PortfolioRiskReport:
        sectors = sectors or {}
        leveraged_multiples = leveraged_multiples or {}
        inverse_flags = inverse_flags or {}
        alerts: list[str] = []

        if cash_ratio < min_cash_ratio - 1e-6:
            alerts.append(
                f"Cash shortfall: cash ratio ({cash_ratio:.1%}) is below configured minimum ({min_cash_ratio:.1%})."
            )

        active_tickers = [t for t, w in weights.items() if w > 1e-6 and t in price_panel.columns]
        if not active_tickers or price_panel.empty:
            return PortfolioRiskReport(
                historical_volatility_ann=0.0,
                ewma_volatility_ann=0.0,
                var_95_daily=0.0,
                var_99_daily=0.0,
                cvar_95_daily=0.0,
                cvar_99_daily=0.0,
                parametric_cvar_95_daily=0.0,
                cvar_95_horizon=0.0,
                max_drawdown=0.0,
                portfolio_beta=0.0,
                diversification_ratio=1.0,
                effective_n_assets=0.0,
                leveraged_etf_weight=0.0,
                inverse_etf_weight=0.0,
                estimated_leveraged_drag_20d=0.0,
                high_correlation_pairs=[],
                correlation_matrix={},
                sector_exposure={},
                risk_level="LOW",
                stress_tests=[],
                alerts=alerts or ["Portfolio holds 100% cash or lacks market history for active tickers."],
            )

        sub_prices = price_panel[active_tickers].ffill().dropna()
        rets_df = sub_prices.pct_change().dropna()
        if len(rets_df) < 10:
            alerts.append("Insufficient overlapping return history (<10 days); risk metrics may be noisy.")

        w_vec = np.array([weights[t] for t in active_tickers], dtype=float)
        port_rets = (rets_df.to_numpy() @ w_vec) if not rets_df.empty else np.zeros(10)

        # Historical & Shrinkage Covariance
        if len(rets_df) >= 20:
            lw = LedoitWolf().fit(rets_df.to_numpy())
            cov_daily = lw.covariance_
            # Guarantee PSD numerically
            cov_daily = 0.5 * (cov_daily + cov_daily.T)
            eigvals, eigvecs = np.linalg.eigh(cov_daily)
            cov_daily = eigvecs @ np.diag(np.maximum(eigvals, 1e-10)) @ eigvecs.T
        else:
            cov_daily = np.cov(rets_df.to_numpy(), rowvar=False, ddof=0) if len(rets_df) >= 2 else np.eye(len(active_tickers)) * 1e-4
            if cov_daily.ndim == 0:
                cov_daily = np.array([[float(cov_daily)]])

        port_var_daily = float(w_vec @ cov_daily @ w_vec)
        hist_vol_ann = float(np.sqrt(max(port_var_daily, 0.0) * 252.0))

        # EWMA volatility
        ewma_vol_ann = _ewma_ann_vol(port_rets, decay=self.ewma_decay)

        # VaR & CVaR (positive loss magnitudes)
        losses = -port_rets
        var_95 = float(max(0.0, np.quantile(losses, 0.95))) if len(losses) else 0.0
        var_99 = float(max(0.0, np.quantile(losses, 0.99))) if len(losses) else 0.0
        tail_95 = losses[losses >= var_95]
        cvar_95 = float(max(var_95, np.mean(tail_95))) if len(tail_95) else var_95
        tail_99 = losses[losses >= var_99]
        cvar_99 = float(max(var_99, np.mean(tail_99))) if len(tail_99) else var_99

        daily_sigma = float(np.std(port_rets, ddof=0)) if len(port_rets) else 0.0
        mu_daily = float(np.mean(port_rets)) if len(port_rets) else 0.0
        z95 = norm.ppf(0.95)
        param_cvar_95 = float(max(0.0, -mu_daily + daily_sigma * norm.pdf(z95) / 0.05))

        # Horizon CVaR from rolling h-day historical blocks when enough data, else sqrt(h) scaling
        if len(port_rets) >= self.horizon_days + 20:
            cum_curve = pd.Series(np.cumprod(1.0 + port_rets))
            h_rets = (cum_curve / cum_curve.shift(self.horizon_days) - 1.0).dropna().to_numpy()
            h_losses = -h_rets
            h_var = float(max(0.0, np.quantile(h_losses, 0.95)))
            h_tail = h_losses[h_losses >= h_var]
            cvar_horizon = float(max(h_var, np.mean(h_tail))) if len(h_tail) else h_var
        else:
            cvar_horizon = float(cvar_95 * np.sqrt(self.horizon_days))

        # Max Drawdown over trailing window
        eq_curve = np.cumprod(1.0 + port_rets)
        peak = np.maximum.accumulate(eq_curve)
        drawdowns = eq_curve / np.maximum(peak, 1e-12) - 1.0
        max_dd = float(abs(np.min(drawdowns))) if len(drawdowns) else 0.0

        # Beta vs SPY
        port_beta: float | None = None
        if spy_series is None and "SPY" in price_panel.columns:
            spy_series = price_panel["SPY"]
        if spy_series is not None and len(rets_df) >= 20:
            spy_rets = spy_series.ffill().pct_change().dropna()
            aligned = pd.concat(
                [pd.Series(port_rets, index=rets_df.index, name="port"), spy_rets.rename("spy")],
                axis=1,
            ).dropna()
            if len(aligned) >= 20:
                spy_var = float(aligned["spy"].var(ddof=0))
                if spy_var > 1e-12:
                    port_beta = float(aligned["port"].cov(aligned["spy"], ddof=0) / spy_var)

        # Correlation & Diversification
        corr_df = rets_df.corr().fillna(0.0)
        corr_dict = {
            r: {c: round(float(corr_df.loc[r, c]), 4) for c in corr_df.columns}
            for r in corr_df.index
        }
        high_corr_pairs: list[dict[str, Any]] = []
        cols = list(corr_df.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                c_val = float(corr_df.iloc[i, j])
                if abs(c_val) >= 0.80:
                    high_corr_pairs.append(
                        {"asset_a": cols[i], "asset_b": cols[j], "correlation": round(c_val, 4)}
                    )
        if high_corr_pairs:
            pair_str = ", ".join(f"{p['asset_a']}/{p['asset_b']} ({p['correlation']:.2f})" for p in high_corr_pairs[:3])
            alerts.append(f"High-correlation asset cluster detected (|rho| >= 0.80): {pair_str}.")

        asset_vols_ann = np.sqrt(np.maximum(np.diag(cov_daily), 1e-12) * 252.0)
        weighted_avg_vol = float(np.sum(w_vec * asset_vols_ann))
        div_ratio = (weighted_avg_vol / hist_vol_ann) if hist_vol_ann > 1e-9 else 1.0
        w_sum = float(np.sum(w_vec))
        eff_n = (w_sum * w_sum / float(np.sum(w_vec * w_vec))) if np.sum(w_vec * w_vec) > 1e-12 else 0.0

        # Sector exposure & concentration alert
        sector_exp: dict[str, float] = {}
        for t in active_tickers:
            sec = sectors.get(t) or "Unclassified"
            sector_exp[sec] = sector_exp.get(sec, 0.0) + weights[t]
        sector_exp = {k: round(v, 4) for k, v in sorted(sector_exp.items(), key=lambda x: -x[1])}
        for sec_name, sec_w in sector_exp.items():
            if sec_w > max_sector_weight + 1e-6:
                alerts.append(
                    f"Sector concentration alert: '{sec_name}' exposure ({sec_w:.1%}) exceeds limit ({max_sector_weight:.1%})."
                )

        # Leveraged & Inverse ETF exposure and daily-reset volatility drag
        lev_weight = 0.0
        inv_weight = 0.0
        est_drag_20d = 0.0
        horizon_years = self.horizon_days / 252.0
        for idx_t, t in enumerate(active_tickers):
            L = float(leveraged_multiples.get(t, 1.0))
            inv = bool(inverse_flags.get(t, False)) or L < 0
            w_t = float(weights[t])
            if abs(L) > 1.0 or inv:
                lev_weight += w_t
            if inv:
                inv_weight += w_t
            if abs(L - 1.0) > 1e-6:
                sigma_etf = float(asset_vols_ann[idx_t])
                sigma_und = sigma_etf / max(abs(L), 1.0)
                # Expected compounding decay over T: -0.5 * L * (L - 1) * sigma_und^2 * T
                drag_t = -0.5 * L * (L - 1.0) * (sigma_und**2) * horizon_years
                est_drag_20d += w_t * drag_t

        if lev_weight > max_leveraged_etf_weight + 1e-6:
            alerts.append(
                f"Leveraged/Inverse ETF exposure ({lev_weight:.1%}) exceeds limit ({max_leveraged_etf_weight:.1%})."
            )
        if inv_weight > 0:
            alerts.append(
                f"Inverse ETF exposure ({inv_weight:.1%}) carries negative compounding risk in mean-reverting rallies."
            )

        if max_dd > target_drawdown_max or cvar_horizon > target_drawdown_max:
            alerts.append(
                f"Drawdown budget alert: trailing MaxDD ({max_dd:.1%}) or {self.horizon_days}d CVaR ({cvar_horizon:.1%}) exceeds {target_drawdown_max:.1%} budget."
            )

        # Stress tests
        stress_tests = self._run_stress_tests(
            active_tickers=active_tickers,
            weights=weights,
            total_equity=total_equity,
            port_beta=port_beta if port_beta is not None else 1.0,
            sector_exp=sector_exp,
            sectors=sectors,
            leveraged_multiples=leveraged_multiples,
            asset_vols_ann=asset_vols_ann,
        )

        # Aggregate risk classification
        if hist_vol_ann >= 0.28 or cvar_horizon >= 0.20 or lev_weight > 0.20:
            risk_level = "HIGH"
        elif hist_vol_ann >= 0.18 or cvar_horizon >= 0.13 or len(alerts) >= 2:
            risk_level = "ELEVATED"
        elif hist_vol_ann >= 0.10:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"

        return PortfolioRiskReport(
            historical_volatility_ann=round(hist_vol_ann, 4),
            ewma_volatility_ann=round(ewma_vol_ann, 4),
            var_95_daily=round(var_95, 4),
            var_99_daily=round(var_99, 4),
            cvar_95_daily=round(cvar_95, 4),
            cvar_99_daily=round(cvar_99, 4),
            parametric_cvar_95_daily=round(param_cvar_95, 4),
            cvar_95_horizon=round(cvar_horizon, 4),
            max_drawdown=round(max_dd, 4),
            portfolio_beta=round(port_beta, 3) if port_beta is not None else None,
            diversification_ratio=round(div_ratio, 3),
            effective_n_assets=round(eff_n, 2),
            leveraged_etf_weight=round(lev_weight, 4),
            inverse_etf_weight=round(inv_weight, 4),
            estimated_leveraged_drag_20d=round(est_drag_20d, 6),
            high_correlation_pairs=high_corr_pairs,
            correlation_matrix=corr_dict,
            sector_exposure=sector_exp,
            risk_level=risk_level,
            stress_tests=stress_tests,
            alerts=alerts,
        )

    @staticmethod
    def simulate_leveraged_etf_path_decay(
        underlying_daily_returns: np.ndarray,
        leverage_multiple: float = 3.0,
    ) -> float:
        """Simulate exact daily-reset compounded return of a leveraged/inverse ETF path."""
        etf_daily = np.clip(leverage_multiple * underlying_daily_returns, -0.95, 5.0)
        return float(np.prod(1.0 + etf_daily) - 1.0)

    def _run_stress_tests(
        self,
        active_tickers: list[str],
        weights: dict[str, float],
        total_equity: float,
        port_beta: float,
        sector_exp: dict[str, float],
        sectors: dict[str, str],
        leveraged_multiples: dict[str, float],
        asset_vols_ann: np.ndarray,
    ) -> list[StressScenarioResult]:
        invested_weight = sum(weights[t] for t in active_tickers)
        top_sector = next(iter(sector_exp.keys()), "Technology")

        def _market_shock_ret(shock: float) -> tuple[float, float]:
            total_r = 0.0
            drag = 0.0
            for idx_t, t in enumerate(active_tickers):
                mult = float(leveraged_multiples.get(t, 1.0))
                w_t = weights[t]
                # Leveraged ETFs amplify market moves linearly in single-period shock plus vol drag
                effective_beta = mult if abs(mult) > 1.0 else port_beta / max(invested_weight, 1e-6)
                asset_shock = np.clip(shock * effective_beta, -0.95, 2.0)
                total_r += w_t * asset_shock
                if abs(mult) > 1.0:
                    sig_u = float(asset_vols_ann[idx_t]) / abs(mult)
                    d_impact = -0.5 * mult * (mult - 1.0) * ((2.0 * sig_u) ** 2) * (20 / 252.0)
                    drag += w_t * d_impact
            return float(total_r + drag), float(drag)

        crash_r, crash_drag = _market_shock_ret(-0.20)
        corr_r, corr_drag = _market_shock_ret(-0.10)
        rally_r, _ = _market_shock_ret(0.10)

        sec_shock_r = 0.0
        for t in active_tickers:
            if (sectors.get(t) or "Unclassified") == top_sector:
                mult = float(leveraged_multiples.get(t, 1.0))
                sec_shock_r += weights[t] * np.clip(-0.25 * mult, -0.95, 2.0)

        # Pure 2x Volatility Chop (zero net underlying move over 20d)
        rng = np.random.default_rng(7)
        chop_r = 0.0
        for idx_t, t in enumerate(active_tickers):
            mult = float(leveraged_multiples.get(t, 1.0))
            if abs(mult) > 1.0:
                sig_daily = (float(asset_vols_ann[idx_t]) / abs(mult)) / np.sqrt(252.0) * 2.0
                synth = rng.normal(0.0, sig_daily, size=20)
                synth = synth - np.mean(synth)  # zero-drift high-vol chop
                path_ret = self.simulate_leveraged_etf_path_decay(synth, mult)
                chop_r += weights[t] * path_ret

        return [
            StressScenarioResult(
                name="Market Crash (-20%)",
                description="Broad S&P 500 drawdown of -20% scaled by beta and leveraged multiples.",
                estimated_portfolio_return=round(crash_r, 4),
                estimated_dollar_impact=round(crash_r * total_equity, 2),
                leveraged_drag_impact=round(crash_drag, 4),
            ),
            StressScenarioResult(
                name="Market Correction (-10%)",
                description="Standard -10% equity pullback.",
                estimated_portfolio_return=round(corr_r, 4),
                estimated_dollar_impact=round(corr_r * total_equity, 2),
                leveraged_drag_impact=round(corr_drag, 4),
            ),
            StressScenarioResult(
                name="Market Rally (+10%)",
                description="Broad +10% risk-on market rebound.",
                estimated_portfolio_return=round(rally_r, 4),
                estimated_dollar_impact=round(rally_r * total_equity, 2),
            ),
            StressScenarioResult(
                name=f"Top Sector Shock ({top_sector} -25%)",
                description=f"Idiosyncratic -25% drawdown concentrated in {top_sector}.",
                estimated_portfolio_return=round(sec_shock_r, 4),
                estimated_dollar_impact=round(sec_shock_r * total_equity, 2),
            ),
            StressScenarioResult(
                name="2x Volatility Chop (20d Flat Underlying)",
                description="Zero-drift 2x volatility whipsaw isolating daily-reset leveraged ETF decay.",
                estimated_portfolio_return=round(chop_r, 4),
                estimated_dollar_impact=round(chop_r * total_equity, 2),
                leveraged_drag_impact=round(chop_r, 4),
            ),
        ]


def _ewma_ann_vol(returns: np.ndarray, decay: float = 0.94) -> float:
    if len(returns) < 2:
        return 0.0
    var = float(np.var(returns[: min(20, len(returns))]))
    for r in returns:
        var = decay * var + (1.0 - decay) * (r * r)
    return float(np.sqrt(max(var, 0.0) * 252.0))
