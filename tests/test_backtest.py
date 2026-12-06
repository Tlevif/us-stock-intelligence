"""Unit tests for Walk-Forward Backtester (including anti-look-ahead test) and Model Registry."""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from backend.quant.backtest import StrategyBacktester
from backend.quant.model_registry import ModelRegistryService
from tests.conftest import make_synthetic_prices


def test_walk_forward_backtest_metrics_and_benchmarks() -> None:
    prices = make_synthetic_prices(
        tickers=["SPY", "QQQ", "NVDA", "AAPL", "MSFT"],
        n_days=260,
        seed=42,
    )
    bt = StrategyBacktester()
    res = bt.run_walk_forward(
        prices,
        strategy_name="Test CVaR Strategy",
        rebalance_every_days=20,
        warmup_days=80,
        transaction_cost_bps=5.0,
        slippage_bps=5.0,
        previous_metrics={"cagr": 0.05, "sharpe": 0.8},
    )

    assert len(res.equity_curve) == len(prices) - 80 - 1
    assert set(res.benchmarks.keys()) == {
        "SPY Buy & Hold",
        "QQQ Buy & Hold",
        "Equal Weight",
        "Current Portfolio",
    }
    assert res.metrics.max_drawdown >= 0.0
    assert res.metrics.cvar_95_daily >= 0.0
    assert res.delta_vs_previous is not None
    assert any("survivorship" in w.lower() for w in res.warnings)


def test_backtester_strict_anti_lookahead_invariance() -> None:
    """Mutating prices strictly AFTER date t must change weights selected at date <= t by 0.0."""
    prices_orig = make_synthetic_prices(
        tickers=["SPY", "QQQ", "NVDA", "AAPL"],
        n_days=220,
        seed=99,
    )
    split_pos = 140
    prices_mutated = prices_orig.copy()
    # Inject massive future crash after split_pos
    prices_mutated.iloc[split_pos + 1 :] = prices_mutated.iloc[split_pos + 1 :] * 0.25

    recorded_orig: dict[pd.Timestamp, dict[str, float]] = {}
    recorded_mut: dict[pd.Timestamp, dict[str, float]] = {}

    def make_recorder(store: dict[pd.Timestamp, dict[str, float]]):
        def _sel(causal_slice: pd.DataFrame, _prev: dict[str, float]) -> dict[str, float]:
            last_dt = pd.Timestamp(causal_slice.index[-1])
            mom = causal_slice.iloc[-1] / causal_slice.iloc[-20] - 1.0
            pos = mom.clip(lower=0.0)
            tot = float(pos.sum())
            w = (
                {str(k): round(float(v / tot) * 0.9, 8) for k, v in pos.items()}
                if tot > 0
                else {str(k): 0.2 for k in causal_slice.columns}
            )
            store[last_dt] = w
            return w

        return _sel

    bt = StrategyBacktester()
    bt.run_walk_forward(prices_orig, rebalance_every_days=20, warmup_days=80, weight_selector=make_recorder(recorded_orig))
    bt.run_walk_forward(prices_mutated, rebalance_every_days=20, warmup_days=80, weight_selector=make_recorder(recorded_mut))

    cutoff_dt = pd.Timestamp(prices_orig.index[split_pos])
    pre_cutoff_dates = [dt for dt in recorded_orig if dt <= cutoff_dt]
    assert len(pre_cutoff_dates) >= 3
    for dt in pre_cutoff_dates:
        assert recorded_orig[dt] == pytest.approx(recorded_mut[dt], abs=1e-12)


def test_model_registry_benchmark_gating(db_session: Session) -> None:
    reg = ModelRegistryService()
    m1 = reg.register_model(
        db_session,
        model_name="return_forecast",
        version="v1.0",
        model_type="ridge_ewma",
        input_schema={"features": ["mom_5", "mom_20"]},
        parameters={"alpha": 15.0},
        oos_metrics={"sharpe": 1.05, "mae": 0.025},
        activate=True,
    )
    assert m1.is_active is True

    # Candidate worse than active -> must NOT promote
    reg.register_model(
        db_session,
        model_name="return_forecast",
        version="v1.1_worse",
        model_type="lightgbm_candidate",
        input_schema={"features": ["mom_5", "mom_20"]},
        parameters={"max_depth": 3},
        oos_metrics={"sharpe": 0.92, "mae": 0.030},
        activate=False,
    )
    promoted, msg = reg.promote_if_beats_benchmark(
        db_session, "return_forecast", "v1.1_worse", primary_metric="sharpe"
    )
    assert promoted is False
    assert "Rejected" in msg

    # Candidate strictly better -> promotes cleanly and deactivates v1.0
    reg.register_model(
        db_session,
        model_name="return_forecast",
        version="v1.2_better",
        model_type="ridge_garch",
        input_schema={"features": ["mom_5", "mom_20", "vol_20"]},
        parameters={"alpha": 10.0},
        oos_metrics={"sharpe": 1.24, "mae": 0.021},
        activate=False,
    )
    promoted2, _ = reg.promote_if_beats_benchmark(
        db_session, "return_forecast", "v1.2_better", primary_metric="sharpe"
    )
    assert promoted2 is True
    models = {m.version: m.is_active for m in reg.list_models(db_session, "return_forecast")}
    assert models == {"v1.0": False, "v1.1_worse": False, "v1.2_better": True}
