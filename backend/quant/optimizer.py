"""CVaR-Constrained Portfolio Optimizer with Benchmarks, Integer Discretization, and HOLD Gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, expected_returns, risk_models
from scipy.optimize import minimize
from skfolio.optimization import RiskBudgeting

from backend.quant.risk import PortfolioRiskEngine


@dataclass
class OptimizationConstraints:
    """User-configurable constraints for CVaR portfolio optimization."""

    min_cash_ratio: float = 0.10
    max_single_position_weight: float = 0.25
    max_sector_weight: float = 0.40
    max_leveraged_etf_weight: float = 0.10
    max_turnover: float = 0.50
    transaction_cost_bps: float = 5.0
    slippage_bps: float = 5.0
    cvar_confidence: float = 0.95
    risk_aversion_lambda: float = 2.0
    tx_cost_gamma: float = 1.0
    turnover_eta: float = 0.5
    min_improvement_bps: float = 25.0
    allow_fractional_shares: bool = False
    horizon_days: int = 20
    cash_annual_yield: float = 0.04


@dataclass
class TradeOrder:
    """Executable trade recommendation."""

    ticker: str
    action: str  # BUY | SELL | HOLD
    current_shares: float
    target_shares: float
    change_shares: float
    reference_price: float
    estimated_cost: float
    target_weight: float
    rationale: str


@dataclass
class BenchmarkPortfolioMetrics:
    """Risk/return metrics for an optimization candidate or benchmark."""

    name: str
    weights: dict[str, float]
    cash_weight: float
    expected_return_horizon: float
    volatility_ann: float
    cvar_95_horizon: float
    max_drawdown: float
    transaction_cost_dollars: float
    turnover: float


@dataclass
class OptimizationResult:
    """Complete optimization output comparing continuous, discretized executable, and benchmarks."""

    should_trade: bool
    action_summary: str  # REBALANCE | HOLD / NO TRADE | CASH_CONSTRAINED_ALTERNATIVE
    reason: str
    continuous_weights: dict[str, float]
    executable_weights: dict[str, float]
    executable_cash_ratio: float
    executable_cash_dollars: float
    total_equity: float
    trades: list[TradeOrder]
    estimated_tx_cost_dollars: float
    turnover: float
    benchmarks: list[BenchmarkPortfolioMetrics]
    post_discretization_risk: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


class CVaRPortfolioOptimizer:
    """Solves Rockafellar-Uryasev CVaR optimization + discrete whole-share execution."""

    def __init__(self, risk_engine: PortfolioRiskEngine | None = None) -> None:
        self.risk_engine = risk_engine or PortfolioRiskEngine()

    def optimize(
        self,
        expected_returns_horizon: dict[str, float],
        price_panel: pd.DataFrame,
        current_shares: dict[str, float],
        current_prices: dict[str, float],
        cash_balance: float,
        constraints: OptimizationConstraints | None = None,
        sectors: dict[str, str] | None = None,
        leveraged_multiples: dict[str, float] | None = None,
        inverse_flags: dict[str, bool] | None = None,
    ) -> OptimizationResult:
        cfg = constraints or OptimizationConstraints()
        sectors = sectors or {}
        leveraged_multiples = leveraged_multiples or {}
        inverse_flags = inverse_flags or {}
        warnings: list[str] = []

        tickers = [
            t
            for t in expected_returns_horizon
            if t in current_prices and current_prices[t] > 0 and t in price_panel.columns
        ]
        if not tickers:
            return OptimizationResult(
                should_trade=False,
                action_summary="HOLD / NO TRADE",
                reason="No tradable assets with valid price history provided.",
                continuous_weights={},
                executable_weights={},
                executable_cash_ratio=1.0,
                executable_cash_dollars=round(cash_balance, 2),
                total_equity=round(cash_balance, 2),
                trades=[],
                estimated_tx_cost_dollars=0.0,
                turnover=0.0,
                benchmarks=[],
                post_discretization_risk={},
                warnings=["No valid universe assets available for optimization."],
            )

        positions_mv = sum(current_shares.get(t, 0.0) * current_prices[t] for t in tickers)
        # Account for any held tickers outside candidate subset
        extra_mv = sum(
            qty * current_prices[t]
            for t, qty in current_shares.items()
            if t not in tickers and t in current_prices and current_prices[t] > 0
        )
        total_equity = float(cash_balance + positions_mv + extra_mv)
        if total_equity <= 0:
            raise ValueError("Total portfolio equity must be positive for optimization.")

        w0 = np.array(
            [(current_shares.get(t, 0.0) * current_prices[t]) / total_equity for t in tickers],
            dtype=float,
        )
        mu = np.array([expected_returns_horizon[t] for t in tickers], dtype=float)
        r_cash_h = cfg.cash_annual_yield * (cfg.horizon_days / 252.0)

        # Build horizon return scenarios from historical rolling h-day returns (or daily scaled)
        sub_prices = price_panel[tickers].ffill().dropna()
        if len(sub_prices) >= cfg.horizon_days + 25:
            scenarios_df = (sub_prices / sub_prices.shift(cfg.horizon_days) - 1.0).dropna()
        else:
            daily_rets = sub_prices.pct_change().dropna()
            scenarios_df = daily_rets * np.sqrt(cfg.horizon_days)
            warnings.append("Short price history: scaling daily return scenarios to horizon.")

        if scenarios_df.empty:
            scenarios = np.zeros((30, len(tickers)))
        else:
            scenarios = scenarios_df.tail(250).to_numpy(dtype=float)

        # Solve CVXPY Rockafellar-Uryasev CVaR optimization
        w_opt, solve_warn = self._solve_cvar_cvxpy(
            mu=mu,
            r_cash=r_cash_h,
            scenarios=scenarios,
            w0=w0,
            tickers=tickers,
            cfg=cfg,
            sectors=sectors,
            leveraged_multiples=leveraged_multiples,
            inverse_flags=inverse_flags,
        )
        warnings.extend(solve_warn)

        # Clamp tiny weights & re-verify cash budget
        w_opt = np.where(w_opt < 1e-4, 0.0, w_opt)
        max_investable = max(0.0, 1.0 - cfg.min_cash_ratio)
        if np.sum(w_opt) > max_investable and np.sum(w_opt) > 0:
            w_opt *= max_investable / float(np.sum(w_opt))

        cont_weights = {t: round(float(w_opt[i]), 6) for i, t in enumerate(tickers)}

        # Compute benchmarks: Equal Weight, Risk Parity (skfolio), Current Portfolio
        benchmarks = self._compute_benchmarks(
            tickers=tickers,
            w_opt=w_opt,
            w0=w0,
            mu=mu,
            r_cash=r_cash_h,
            sub_prices=sub_prices,
            scenarios=scenarios,
            total_equity=total_equity,
            cfg=cfg,
            sectors=sectors,
            leveraged_multiples=leveraged_multiples,
            inverse_flags=inverse_flags,
        )

        # Discretize weights to executable share counts
        in_scope_equity = float(cash_balance + positions_mv)
        target_shares, exec_weights, exec_cash, disc_warnings = self._discretize_shares(
            tickers=tickers,
            w_target=w_opt,
            current_shares=current_shares,
            current_prices=current_prices,
            total_equity=total_equity,
            in_scope_equity=in_scope_equity,
            cfg=cfg,
            sectors=sectors,
            leveraged_multiples=leveraged_multiples,
            inverse_flags=inverse_flags,
        )
        warnings.extend(disc_warnings)

        # Compute exact turnover & transaction cost on executable trades
        cost_rate = (cfg.transaction_cost_bps + cfg.slippage_bps) / 10_000.0
        trades: list[TradeOrder] = []
        total_traded_dollars = 0.0
        for t in tickers:
            curr_q = float(current_shares.get(t, 0.0))
            targ_q = float(target_shares.get(t, 0.0))
            delta_q = targ_q - curr_q
            px = float(current_prices[t])
            notional = abs(delta_q) * px
            tx_cost = notional * cost_rate
            total_traded_dollars += notional
            action = "BUY" if delta_q > 1e-6 else ("SELL" if delta_q < -1e-6 else "HOLD")
            trades.append(
                TradeOrder(
                    ticker=t,
                    action=action,
                    current_shares=round(curr_q, 4),
                    target_shares=round(targ_q, 4),
                    change_shares=round(delta_q, 4),
                    reference_price=round(px, 4),
                    estimated_cost=round(tx_cost, 2),
                    target_weight=round(exec_weights.get(t, 0.0), 6),
                    rationale=self._trade_rationale(t, action, delta_q, expected_returns_horizon[t]),
                )
            )

        est_tx_cost_dollars = total_traded_dollars * cost_rate
        turnover = 0.5 * (total_traded_dollars / total_equity)

        # Post-discretization risk recomputation on ACTUAL executable share weights
        exec_cash_ratio = exec_cash / total_equity
        post_risk_report = self.risk_engine.analyze(
            weights=exec_weights,
            price_panel=price_panel,
            total_equity=total_equity,
            cash_ratio=exec_cash_ratio,
            sectors=sectors,
            leveraged_multiples=leveraged_multiples,
            inverse_flags=inverse_flags,
            min_cash_ratio=cfg.min_cash_ratio,
            max_sector_weight=cfg.max_sector_weight,
            max_leveraged_etf_weight=cfg.max_leveraged_etf_weight,
        )

        # Utility comparison for HOLD / NO TRADE gate
        w_exec_arr = np.array([exec_weights.get(t, 0.0) for t in tickers], dtype=float)
        cur_util = self._portfolio_utility(w0, mu, r_cash_h, scenarios, cfg)
        exec_util = self._portfolio_utility(w_exec_arr, mu, r_cash_h, scenarios, cfg) - (
            (est_tx_cost_dollars / total_equity) * cfg.tx_cost_gamma
        )
        util_gain_bps = (exec_util - cur_util) * 10_000.0
        has_nonzero_trade = any(abs(tr.change_shares) > 1e-6 for tr in trades)

        # Force rebalance if current portfolio violates hard risk/cash constraints
        cash_violation = (cash_balance / total_equity) < (cfg.min_cash_ratio - 0.01)
        lev_violation = (
            sum(
                w0[i]
                for i, t in enumerate(tickers)
                if abs(leveraged_multiples.get(t, 1.0)) > 1.0 or inverse_flags.get(t, False)
            )
            > cfg.max_leveraged_etf_weight + 0.01
        )

        if not has_nonzero_trade or (
            util_gain_bps < cfg.min_improvement_bps and not cash_violation and not lev_violation
        ):
            should_trade = False
            action_summary = "HOLD / NO TRADE"
            reason = (
                "Current portfolio is already aligned or expected utility gain "
                f"({util_gain_bps:.1f} bps net of tx costs) is below threshold ({cfg.min_improvement_bps:.1f} bps)."
            )
            # Zero out trades cleanly for HOLD decision
            exec_weights = {t: round(float(w0[i]), 6) for i, t in enumerate(tickers)}
            exec_cash = float(cash_balance)
            exec_cash_ratio = exec_cash / total_equity
            est_tx_cost_dollars = 0.0
            turnover = 0.0
            trades = [
                TradeOrder(
                    ticker=t,
                    action="HOLD",
                    current_shares=round(float(current_shares.get(t, 0.0)), 4),
                    target_shares=round(float(current_shares.get(t, 0.0)), 4),
                    change_shares=0.0,
                    reference_price=round(float(current_prices[t]), 4),
                    estimated_cost=0.0,
                    target_weight=round(float(w0[i]), 6),
                    rationale="Maintain existing position (HOLD / NO TRADE).",
                )
                for i, t in enumerate(tickers)
                if current_shares.get(t, 0.0) > 0
            ]
            post_risk_report = self.risk_engine.analyze(
                weights=exec_weights,
                price_panel=price_panel,
                total_equity=total_equity,
                cash_ratio=exec_cash_ratio,
                sectors=sectors,
                leveraged_multiples=leveraged_multiples,
                inverse_flags=inverse_flags,
                min_cash_ratio=cfg.min_cash_ratio,
                max_sector_weight=cfg.max_sector_weight,
                max_leveraged_etf_weight=cfg.max_leveraged_etf_weight,
            )
        else:
            should_trade = True
            action_summary = (
                "CASH_CONSTRAINED_ALTERNATIVE"
                if any("insufficient" in w.lower() or "affordable" in w.lower() for w in disc_warnings)
                else "REBALANCE"
            )
            reason = (
                f"Expected risk-adjusted utility improves by {util_gain_bps:.1f} bps net of transaction costs "
                f"(estimated cost ${est_tx_cost_dollars:.2f}, turnover {turnover:.1%})."
            )

        post_risk_dict = {
            "expected_return_horizon": round(
                float(w_exec_arr @ mu + (1.0 - np.sum(w_exec_arr)) * r_cash_h) if should_trade else float(w0 @ mu + (1.0 - np.sum(w0)) * r_cash_h),
                6,
            ),
            "historical_volatility_ann": post_risk_report.historical_volatility_ann,
            "ewma_volatility_ann": post_risk_report.ewma_volatility_ann,
            "var_95_daily": post_risk_report.var_95_daily,
            "cvar_95_daily": post_risk_report.cvar_95_daily,
            "cvar_95_horizon": post_risk_report.cvar_95_horizon,
            "max_drawdown": post_risk_report.max_drawdown,
            "risk_level": post_risk_report.risk_level,
            "alerts": post_risk_report.alerts,
        }

        return OptimizationResult(
            should_trade=should_trade,
            action_summary=action_summary,
            reason=reason,
            continuous_weights=cont_weights,
            executable_weights=exec_weights,
            executable_cash_ratio=round(exec_cash_ratio, 4),
            executable_cash_dollars=round(exec_cash, 2),
            total_equity=round(total_equity, 2),
            trades=trades,
            estimated_tx_cost_dollars=round(est_tx_cost_dollars, 2),
            turnover=round(turnover, 4),
            benchmarks=benchmarks,
            post_discretization_risk=post_risk_dict,
            warnings=warnings,
        )

    def _solve_cvar_cvxpy(
        self,
        mu: np.ndarray,
        r_cash: float,
        scenarios: np.ndarray,
        w0: np.ndarray,
        tickers: list[str],
        cfg: OptimizationConstraints,
        sectors: dict[str, str],
        leveraged_multiples: dict[str, float],
        inverse_flags: dict[str, bool],
    ) -> tuple[np.ndarray, list[str]]:
        n = len(tickers)
        S = scenarios.shape[0]
        warnings: list[str] = []

        w = cp.Variable(n, nonneg=True)
        zeta = cp.Variable()
        u = cp.Variable(S, nonneg=True)
        d = cp.Variable(n, nonneg=True)  # |w - w0|

        max_investable = max(0.0, 1.0 - cfg.min_cash_ratio)
        alpha = cfg.cvar_confidence
        cvar_expr = zeta + (1.0 / ((1.0 - alpha) * max(1, S))) * cp.sum(u)

        cost_rate = (cfg.transaction_cost_bps + cfg.slippage_bps) / 10_000.0
        tx_cost_expr = cost_rate * cp.sum(d)
        turnover_expr = 0.5 * cp.sum(d)

        port_ret_expr = mu @ w + r_cash * (1.0 - cp.sum(w))
        objective = cp.Maximize(
            port_ret_expr
            - (cfg.risk_aversion_lambda * 0.15) * cvar_expr
            - cfg.tx_cost_gamma * tx_cost_expr
            - (cfg.turnover_eta * 0.01) * turnover_expr
        )

        # Ensure single-asset cap does not make w_max < 1/N if universe is tiny; enforce strict user cap
        constraints: list[Any] = [
            cp.sum(w) <= max_investable,
            w <= cfg.max_single_position_weight,
            u >= -(scenarios @ w) - zeta,
            d >= w - w0,
            d >= -(w - w0),
            0.5 * cp.sum(d) <= cfg.max_turnover + 1e-6,
        ]

        # Sector caps
        sector_indices: dict[str, list[int]] = {}
        for idx, t in enumerate(tickers):
            sec = sectors.get(t) or "Unclassified"
            sector_indices.setdefault(sec, []).append(idx)
        for idxs in sector_indices.values():
            constraints.append(cp.sum(w[idxs]) <= cfg.max_sector_weight)

        # Leveraged & Inverse ETF aggregate cap
        lev_idxs = [
            idx
            for idx, t in enumerate(tickers)
            if abs(leveraged_multiples.get(t, 1.0)) > 1.0 or inverse_flags.get(t, False)
        ]
        if lev_idxs:
            constraints.append(cp.sum(w[lev_idxs]) <= cfg.max_leveraged_etf_weight)

        # If current portfolio violates turnover feasibility against caps (e.g., 100% single stock),
        # relax turnover slightly only if needed so solver never fails infeasibly
        prob = cp.Problem(objective, constraints)
        for solver in (cp.CLARABEL, cp.HIGHS, cp.SCIPY, cp.SCS):
            try:
                prob.solve(solver=solver)
                if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
                    return np.clip(np.asarray(w.value, dtype=float), 0.0, 1.0), warnings
            except Exception:
                continue

        # Fallback: relax turnover constraint if existing holdings violated concentration caps
        warnings.append(
            "Initial portfolio exceeded concentration caps within turnover limit; relaxing turnover bound for feasible rebalance."
        )
        relaxed_constraints = [c for c in constraints[:-1]]
        prob2 = cp.Problem(objective, relaxed_constraints)
        for solver in (cp.CLARABEL, cp.HIGHS, cp.SCIPY, cp.SCS):
            try:
                prob2.solve(solver=solver)
                if prob2.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
                    return np.clip(np.asarray(w.value, dtype=float), 0.0, 1.0), warnings
            except Exception:
                continue

        warnings.append("CVaR solver fell back to current portfolio weights.")
        return w0.copy(), warnings

    def _compute_benchmarks(
        self,
        tickers: list[str],
        w_opt: np.ndarray,
        w0: np.ndarray,
        mu: np.ndarray,
        r_cash: float,
        sub_prices: pd.DataFrame,
        scenarios: np.ndarray,
        total_equity: float,
        cfg: OptimizationConstraints,
        sectors: dict[str, str],
        leveraged_multiples: dict[str, float],
        inverse_flags: dict[str, bool],
    ) -> list[BenchmarkPortfolioMetrics]:
        n = len(tickers)
        investable = max(0.0, 1.0 - cfg.min_cash_ratio)

        # 1. Equal Weight within investable equity budget
        w_eq = np.full(n, investable / max(1, n), dtype=float)
        w_eq = np.minimum(w_eq, cfg.max_single_position_weight)

        # 2. Risk Parity via skfolio.optimization.RiskBudgeting (with ERC SciPy fallback)
        w_rp = self._compute_risk_parity_weights(sub_prices[tickers], investable, cfg.max_single_position_weight)

        candidates = [
            ("CVaR Optimal (Continuous)", w_opt),
            ("Equal Weight", w_eq),
            ("Risk Parity (skfolio)", w_rp),
            ("Current Portfolio", w0),
        ]
        out: list[BenchmarkPortfolioMetrics] = []
        cost_rate = (cfg.transaction_cost_bps + cfg.slippage_bps) / 10_000.0

        for name, w_arr in candidates:
            w_dict = {t: round(float(w_arr[i]), 6) for i, t in enumerate(tickers)}
            cash_w = float(max(0.0, 1.0 - np.sum(w_arr)))
            risk = self.risk_engine.analyze(
                weights=w_dict,
                price_panel=sub_prices,
                total_equity=total_equity,
                cash_ratio=cash_w,
                sectors=sectors,
                leveraged_multiples=leveraged_multiples,
                inverse_flags=inverse_flags,
            )
            turnover = float(0.5 * np.sum(np.abs(w_arr - w0)))
            tx_dollars = float(np.sum(np.abs(w_arr - w0)) * total_equity * cost_rate)
            exp_ret = float(w_arr @ mu + cash_w * r_cash)
            out.append(
                BenchmarkPortfolioMetrics(
                    name=name,
                    weights=w_dict,
                    cash_weight=round(cash_w, 4),
                    expected_return_horizon=round(exp_ret, 6),
                    volatility_ann=risk.historical_volatility_ann,
                    cvar_95_horizon=risk.cvar_95_horizon,
                    max_drawdown=risk.max_drawdown,
                    transaction_cost_dollars=round(tx_dollars, 2),
                    turnover=round(turnover, 4),
                )
            )
        return out

    @staticmethod
    def _compute_risk_parity_weights(
        prices: pd.DataFrame, investable_budget: float, max_single: float
    ) -> np.ndarray:
        n = prices.shape[1]
        if n == 1:
            return np.array([min(investable_budget, max_single)], dtype=float)
        rets = prices.pct_change().dropna()
        if len(rets) >= 30:
            try:
                rb = RiskBudgeting(min_weights=0.0, max_weights=max_single)
                rb.fit(rets)
                w = np.asarray(rb.weights_, dtype=float)
                if np.all(np.isfinite(w)) and np.sum(w) > 0:
                    w = w / np.sum(w) * investable_budget
                    return np.minimum(w, max_single)
            except Exception:
                pass

        # Inverse-volatility / ERC SciPy fallback
        cov = rets.cov().to_numpy() if len(rets) >= 5 else np.eye(n) * 1e-4
        vol = np.sqrt(np.maximum(np.diag(cov), 1e-10))
        w_init = (1.0 / vol) / np.sum(1.0 / vol)

        def _erc_obj(w: np.ndarray) -> float:
            sigma = float(np.sqrt(max(w @ cov @ w, 1e-12)))
            rc = w * (cov @ w) / sigma
            target = sigma / n
            return float(np.sum((rc - target) ** 2))

        res = minimize(
            _erc_obj,
            w_init,
            bounds=[(0.0, 1.0)] * n,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        )
        w_res = res.x if res.success else w_init
        w_res = w_res / max(np.sum(w_res), 1e-9) * investable_budget
        return np.minimum(w_res, max_single)

    @staticmethod
    def compute_pypfopt_reference(
        prices: pd.DataFrame, max_weight: float = 0.25
    ) -> dict[str, float]:
        """Compute PyPortfolioOpt Mean-Variance reference weights using Ledoit-Wolf shrinkage."""
        if prices.shape[1] < 2 or len(prices) < 30:
            return {str(c): round(1.0 / max(1, prices.shape[1]), 4) for c in prices.columns}
        mu = expected_returns.mean_historical_return(prices)
        S = risk_models.CovarianceShrinkage(prices).ledoit_wolf()
        ef = EfficientFrontier(mu, S, weight_bounds=(0.0, max(max_weight, 1.0 / prices.shape[1])))
        try:
            ef.max_sharpe()
        except Exception:
            ef.min_volatility()
        cleaned = ef.clean_weights()
        return {str(k): float(v) for k, v in cleaned.items()}

    @staticmethod
    def _discretize_shares(
        tickers: list[str],
        w_target: np.ndarray,
        current_shares: dict[str, float],
        current_prices: dict[str, float],
        total_equity: float,
        in_scope_equity: float,
        cfg: OptimizationConstraints,
        sectors: dict[str, str],
        leveraged_multiples: dict[str, float],
        inverse_flags: dict[str, bool],
    ) -> tuple[dict[str, float], dict[str, float], float, list[str]]:
        warnings: list[str] = []
        if cfg.allow_fractional_shares:
            shares = {
                t: round((float(w_target[i]) * total_equity) / current_prices[t], 6)
                for i, t in enumerate(tickers)
            }
            invested = sum(shares[t] * current_prices[t] for t in tickers)
            exec_weights = {t: round((shares[t] * current_prices[t]) / total_equity, 6) for t in tickers}
            return shares, exec_weights, max(0.0, in_scope_equity - invested), warnings

        # Whole-share allocation respecting cash reserve & all portfolio caps
        cost_rate = (cfg.transaction_cost_bps + cfg.slippage_bps) / 10_000.0
        min_cash_dollars = cfg.min_cash_ratio * total_equity
        max_investable_dollars = max(0.0, min(total_equity, in_scope_equity) - min_cash_dollars)

        shares = {}
        unaffordable_targets: list[str] = []
        for i, t in enumerate(tickers):
            px = float(current_prices[t])
            target_dollars = float(w_target[i]) * total_equity
            qty = float(np.floor(target_dollars / px))
            if float(w_target[i]) >= 0.05 and qty == 0 and px > target_dollars:
                unaffordable_targets.append(t)
            shares[t] = qty

        def _tx_cost(sh_map: dict[str, float]) -> float:
            return sum(
                abs(sh_map[t] - float(current_shares.get(t, 0.0))) * current_prices[t] * cost_rate
                for t in tickers
            )

        def _invested(sh_map: dict[str, float]) -> float:
            return sum(sh_map[t] * current_prices[t] for t in tickers)

        # Ensure initial floor doesn't breach max_investable_dollars after tx cost
        while _invested(shares) + _tx_cost(shares) > max_investable_dollars + 1e-6:
            # Trim 1 share from asset with largest positive excess over target
            candidates = [t for t in tickers if shares[t] > 0]
            if not candidates:
                break
            worst_t = max(
                candidates,
                key=lambda t: (shares[t] * current_prices[t] / total_equity)
                - float(w_target[tickers.index(t)]),
            )
            shares[worst_t] -= 1.0

        # Greedy residual deployment: buy 1 share of most underweight affordable asset without breaching caps
        for _ in range(500):
            remaining_budget = max_investable_dollars - (_invested(shares) + _tx_cost(shares))
            best_t: str | None = None
            best_gap = 0.0
            for i, t in enumerate(tickers):
                px = float(current_prices[t])
                if px > remaining_budget:
                    continue
                new_weight = ((shares[t] + 1.0) * px) / total_equity
                if new_weight > cfg.max_single_position_weight + 1e-6:
                    continue
                # Check sector cap
                sec = sectors.get(t) or "Unclassified"
                sec_w = sum(
                    ((shares[x] + (1.0 if x == t else 0.0)) * current_prices[x]) / total_equity
                    for x in tickers
                    if (sectors.get(x) or "Unclassified") == sec
                )
                if sec_w > cfg.max_sector_weight + 1e-6:
                    continue
                # Check leveraged cap
                is_lev = abs(leveraged_multiples.get(t, 1.0)) > 1.0 or inverse_flags.get(t, False)
                if is_lev:
                    lev_w = sum(
                        ((shares[x] + (1.0 if x == t else 0.0)) * current_prices[x]) / total_equity
                        for x in tickers
                        if abs(leveraged_multiples.get(x, 1.0)) > 1.0 or inverse_flags.get(x, False)
                    )
                    if lev_w > cfg.max_leveraged_etf_weight + 1e-6:
                        continue

                gap = float(w_target[i]) - (shares[t] * px / total_equity)
                if gap > best_gap and gap > 0.005:
                    best_gap = gap
                    best_t = t

            if best_t is None:
                break
            shares[best_t] += 1.0

        # Handle small-account insufficient cash case transparently
        if unaffordable_targets:
            affordable_allocated = [t for t in tickers if shares[t] > 0]
            if affordable_allocated:
                warnings.append(
                    f"Insufficient cash/position budget for whole shares of {', '.join(unaffordable_targets)}; "
                    f"generated affordable executable plan using {', '.join(affordable_allocated)}."
                )
            else:
                warnings.append(
                    f"Account equity/budget insufficient for 1 whole share of target assets ({', '.join(unaffordable_targets)}); retaining cash."
                )

        invested = _invested(shares)
        tx_dollars = _tx_cost(shares)
        exec_cash = max(0.0, in_scope_equity - invested - tx_dollars)
        exec_weights = {t: round((shares[t] * current_prices[t]) / total_equity, 6) for t in tickers}
        return shares, exec_weights, exec_cash, warnings

    @staticmethod
    def _portfolio_utility(
        w: np.ndarray,
        mu: np.ndarray,
        r_cash: float,
        scenarios: np.ndarray,
        cfg: OptimizationConstraints,
    ) -> float:
        port_ret = float(w @ mu + max(0.0, 1.0 - np.sum(w)) * r_cash)
        scen_losses = -(scenarios @ w)
        var = float(np.quantile(scen_losses, cfg.cvar_confidence))
        tail = scen_losses[scen_losses >= var]
        cvar = float(np.mean(tail)) if len(tail) else var
        return port_ret - (cfg.risk_aversion_lambda * 0.15) * max(0.0, cvar)

    @staticmethod
    def _trade_rationale(ticker: str, action: str, delta_q: float, exp_ret: float) -> str:
        if action == "HOLD":
            return f"Hold {ticker}: position weight aligns with CVaR-optimal target."
        if action == "BUY":
            return f"Buy {delta_q:g} shares of {ticker} (expected horizon return {exp_ret:+.2%}) within risk & cash constraints."
        return f"Sell {abs(delta_q):g} shares of {ticker} to trim risk/concentration or fund higher utility exposure."
