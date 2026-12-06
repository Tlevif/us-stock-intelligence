"""Independent Walk-Forward Backtesting Engine with strict anti-look-ahead and cost modeling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from backend.quant.factors import StockFactorModel
from backend.quant.forecasting import ReturnForecastEngine
from backend.quant.optimizer import CVaRPortfolioOptimizer, OptimizationConstraints

WeightSelectorFn = Callable[[pd.DataFrame, dict[str, float]], dict[str, float]]


@dataclass
class BacktestMetrics:
    """Standardized performance & risk metrics."""

    cagr: float
    total_return: float
    volatility_ann: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    cvar_95_daily: float
    annualized_turnover: float
    win_rate: float
    profit_factor: float


@dataclass
class BacktestResult:
    """Full walk-forward backtest report including benchmarks and survivorship notes."""

    strategy_name: str
    model_version: str
    start_date: date
    end_date: date
    metrics: BacktestMetrics
    benchmarks: dict[str, BacktestMetrics]
    equity_curve: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)
    delta_vs_previous: dict[str, float] | None = None


def compute_backtest_metrics(
    daily_returns: pd.Series,
    turnovers: list[float] | None = None,
    rebalances_per_year: float = 12.6,
) -> BacktestMetrics:
    """Compute CAGR, Sharpe, Sortino, MaxDD, Calmar, CVaR, Turnover, Win Rate, Profit Factor."""
    r = daily_returns.dropna().to_numpy(dtype=float)
    if len(r) == 0:
        return BacktestMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    equity = np.cumprod(1.0 + r)
    total_ret = float(equity[-1] - 1.0)
    years = max(len(r) / 252.0, 1.0 / 252.0)
    cagr = float((max(equity[-1], 1e-9)) ** (1.0 / years) - 1.0)

    vol_ann = float(np.std(r, ddof=1) * np.sqrt(252.0)) if len(r) > 1 else 0.0
    sharpe = (float(np.mean(r)) * 252.0 / vol_ann) if vol_ann > 1e-9 else 0.0

    downside = r[r < 0]
    down_std = float(np.std(downside, ddof=1) * np.sqrt(252.0)) if len(downside) > 1 else 0.0
    sortino = (float(np.mean(r)) * 252.0 / down_std) if down_std > 1e-9 else 0.0

    peaks = np.maximum.accumulate(equity)
    dd = equity / np.maximum(peaks, 1e-12) - 1.0
    max_dd = float(abs(np.min(dd)))
    calmar = (cagr / max_dd) if max_dd > 1e-9 else 0.0

    losses = -r
    var95 = float(max(0.0, np.quantile(losses, 0.95)))
    tail = losses[losses >= var95]
    cvar95 = float(max(var95, np.mean(tail))) if len(tail) else var95

    win_rate = float(np.mean(r > 0))
    gains_sum = float(np.sum(r[r > 0]))
    loss_sum = float(abs(np.sum(r[r < 0])))
    profit_factor = (gains_sum / loss_sum) if loss_sum > 1e-12 else (99.0 if gains_sum > 0 else 0.0)

    avg_reb_to = float(np.mean(turnovers)) if turnovers else 0.0
    ann_to = avg_reb_to * rebalances_per_year

    return BacktestMetrics(
        cagr=round(cagr, 4),
        total_return=round(total_ret, 4),
        volatility_ann=round(vol_ann, 4),
        sharpe=round(sharpe, 3),
        sortino=round(sortino, 3),
        max_drawdown=round(max_dd, 4),
        calmar=round(calmar, 3),
        cvar_95_daily=round(cvar95, 4),
        annualized_turnover=round(ann_to, 4),
        win_rate=round(win_rate, 4),
        profit_factor=round(min(profit_factor, 99.0), 3),
    )


class StrategyBacktester:
    """Strictly causal walk-forward strategy backtester with cost, slippage, and survivorship flags."""

    def __init__(self) -> None:
        self.factor_model = StockFactorModel()
        self.forecast_engine = ReturnForecastEngine()
        self.optimizer = CVaRPortfolioOptimizer()

    def run_walk_forward(
        self,
        price_panel: pd.DataFrame,
        strategy_name: str = "CVaR Factor Strategy",
        model_version: str = "quant_v1.0",
        rebalance_every_days: int = 20,
        warmup_days: int = 90,
        transaction_cost_bps: float = 5.0,
        slippage_bps: float = 5.0,
        min_cash_ratio: float = 0.10,
        max_single_weight: float = 0.25,
        current_portfolio_weights: dict[str, float] | None = None,
        active_universe_by_date: dict[date, set[str]] | None = None,
        weight_selector: WeightSelectorFn | None = None,
        previous_metrics: dict[str, float] | None = None,
    ) -> BacktestResult:
        clean = price_panel.sort_index().ffill().dropna(how="all")
        if len(clean) <= warmup_days + 5:
            raise ValueError(
                f"Need at least {warmup_days + 6} trading days for walk-forward backtest (got {len(clean)})."
            )

        warnings: list[str] = []
        if active_universe_by_date is None:
            warnings.append(
                "Static ticker universe supplied (no point-in-time delisted securities); interpret historical CAGR conservatively for survivorship bias."
            )

        tickers = [str(c) for c in clean.columns]
        cost_rate = (transaction_cost_bps + slippage_bps) / 10_000.0
        selector = weight_selector or self._default_cvar_selector(min_cash_ratio, max_single_weight)

        # Simulation state
        strategy_rets: list[float] = []
        eq_weight_rets: list[float] = []
        current_port_rets: list[float] = []
        spy_rets: list[float] = []
        qqq_rets: list[float] = []
        sim_dates: list[pd.Timestamp] = []
        turnovers: list[float] = []

        w_strat: dict[str, float] = {}
        w_cur = current_portfolio_weights or {t: (1.0 - min_cash_ratio) / len(tickers) for t in tickers}
        w_eq = {t: (1.0 - min_cash_ratio) / len(tickers) for t in tickers}

        # Normalize current & equal weight sums <= 1
        cur_sum = sum(w_cur.values())
        if cur_sum > 1.0:
            w_cur = {k: v / cur_sum for k, v in w_cur.items()}

        for t_idx in range(warmup_days, len(clean) - 1):
            curr_dt = pd.Timestamp(clean.index[t_idx])
            next_dt = pd.Timestamp(clean.index[t_idx + 1])

            rebal_cost = 0.0
            if (t_idx - warmup_days) % rebalance_every_days == 0:
                # ANTI-LOOK-AHEAD INVARIANT: selector receives strictly prices up to and including t_idx!
                causal_slice = clean.iloc[: t_idx + 1].copy()
                if active_universe_by_date is not None:
                    allowed = active_universe_by_date.get(curr_dt.date(), set(causal_slice.columns))
                    keep_cols = [c for c in causal_slice.columns if c in allowed]
                    causal_slice = causal_slice[keep_cols]

                new_w = selector(causal_slice, w_strat)
                # Verify valid non-negative sum <= 1
                new_w = {k: max(0.0, float(v)) for k, v in new_w.items() if k in clean.columns}
                tot_w = sum(new_w.values())
                if tot_w > 1.0:
                    new_w = {k: v / tot_w for k, v in new_w.items()}

                all_keys = set(w_strat) | set(new_w)
                traded = sum(abs(new_w.get(k, 0.0) - w_strat.get(k, 0.0)) for k in all_keys)
                turnovers.append(0.5 * traded)
                rebal_cost = traded * cost_rate
                w_strat = new_w

            # Realized next-day return on (t_idx -> t_idx + 1)
            day_asset_rets = clean.iloc[t_idx + 1] / clean.iloc[t_idx] - 1.0
            day_asset_rets = day_asset_rets.replace([np.inf, -np.inf], np.nan).fillna(0.0)

            r_strat = sum(w_strat.get(k, 0.0) * float(day_asset_rets.get(k, 0.0)) for k in w_strat) - rebal_cost
            r_eq = sum(w_eq.get(k, 0.0) * float(day_asset_rets.get(k, 0.0)) for k in w_eq)
            r_cur = sum(w_cur.get(k, 0.0) * float(day_asset_rets.get(k, 0.0)) for k in w_cur)
            r_spy = float(day_asset_rets.get("SPY", r_eq))
            r_qqq = float(day_asset_rets.get("QQQ", r_eq))

            sim_dates.append(next_dt)
            strategy_rets.append(float(r_strat))
            eq_weight_rets.append(float(r_eq))
            current_port_rets.append(float(r_cur))
            spy_rets.append(float(r_spy))
            qqq_rets.append(float(r_qqq))

        idx = pd.DatetimeIndex(sim_dates)
        s_strat = pd.Series(strategy_rets, index=idx)
        s_eq = pd.Series(eq_weight_rets, index=idx)
        s_cur = pd.Series(current_port_rets, index=idx)
        s_spy = pd.Series(spy_rets, index=idx)
        s_qqq = pd.Series(qqq_rets, index=idx)

        rebs_per_year = 252.0 / max(1, rebalance_every_days)
        strat_metrics = compute_backtest_metrics(s_strat, turnovers=turnovers, rebalances_per_year=rebs_per_year)
        benchmarks = {
            "SPY Buy & Hold": compute_backtest_metrics(s_spy),
            "QQQ Buy & Hold": compute_backtest_metrics(s_qqq),
            "Equal Weight": compute_backtest_metrics(s_eq),
            "Current Portfolio": compute_backtest_metrics(s_cur),
        }

        eq_strat = (1.0 + s_strat).cumprod()
        eq_spy = (1.0 + s_spy).cumprod()
        eq_eq = (1.0 + s_eq).cumprod()
        equity_curve = [
            {
                "date": dt.date().isoformat(),
                "strategy": round(float(eq_strat.loc[dt]), 4),
                "spy": round(float(eq_spy.loc[dt]), 4),
                "equal_weight": round(float(eq_eq.loc[dt]), 4),
            }
            for dt in idx
        ]

        delta_prev: dict[str, float] | None = None
        if previous_metrics:
            delta_prev = {
                k: round(float(getattr(strat_metrics, k)) - float(previous_metrics[k]), 4)
                for k in ("cagr", "sharpe", "max_drawdown", "cvar_95_daily")
                if k in previous_metrics
            }

        return BacktestResult(
            strategy_name=strategy_name,
            model_version=model_version,
            start_date=sim_dates[0].date(),
            end_date=sim_dates[-1].date(),
            metrics=strat_metrics,
            benchmarks=benchmarks,
            equity_curve=equity_curve,
            warnings=warnings,
            delta_vs_previous=delta_prev,
        )

    def _default_cvar_selector(self, min_cash_ratio: float, max_single_weight: float) -> WeightSelectorFn:
        def _select(causal_prices: pd.DataFrame, prev_weights: dict[str, float]) -> dict[str, float]:
            cols = [c for c in causal_prices.columns if causal_prices[c].dropna().shape[0] >= 30]
            if not cols:
                return {}
            # Rank via factor score and forecast expected return
            scores = self.factor_model.score_universe(causal_prices[cols])
            top_tickers = [s.ticker for s in scores[: min(8, len(scores))]]
            exp_rets: dict[str, float] = {}
            prices_last: dict[str, float] = {}
            for t in top_tickers:
                fc = self.forecast_engine.forecast_horizons(t, causal_prices[t], horizons=(20,))[0]
                exp_rets[t] = fc.expected_return
                prices_last[t] = float(causal_prices[t].dropna().iloc[-1])

            virtual_equity = 100_000.0
            cur_shares = {
                t: (prev_weights.get(t, 0.0) * virtual_equity) / prices_last[t]
                for t in top_tickers
                if prices_last[t] > 0
            }
            cash_bal = virtual_equity * max(0.0, 1.0 - sum(prev_weights.get(t, 0.0) for t in top_tickers))
            cfg = OptimizationConstraints(
                min_cash_ratio=min_cash_ratio,
                max_single_position_weight=max_single_weight,
                max_sector_weight=1.0,
                max_leveraged_etf_weight=max_single_weight,
                max_turnover=1.0,
                allow_fractional_shares=True,
                min_improvement_bps=0.0,
            )
            res = self.optimizer.optimize(
                expected_returns_horizon=exp_rets,
                price_panel=causal_prices[top_tickers],
                current_shares=cur_shares,
                current_prices=prices_last,
                cash_balance=cash_bal,
                constraints=cfg,
            )
            return res.continuous_weights

        return _select
