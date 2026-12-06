"""Unit tests for Rule-Based Market Regime Engine and Gaussian HMM comparator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.quant.regime import GaussianHMMRegimeComparator, RuleBasedRegimeEngine


def _make_regime_panel(trend_drift: float, daily_vol: float, vix_val: float, n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(101)
    dates = pd.bdate_range("2025-01-02", periods=n)
    cols = {}
    for sym in ("SPY", "QQQ", "IWM", "XLK", "XLY", "XLI", "XLF", "XLP", "XLU", "XLV"):
        beta = 1.15 if sym in {"QQQ", "IWM", "XLK", "XLY"} else (0.7 if sym in {"XLP", "XLU", "XLV"} else 1.0)
        rets = trend_drift * beta + rng.normal(0.0, daily_vol, size=n)
        cols[sym] = 100.0 * np.cumprod(1.0 + rets)
    cols["^VIX"] = np.full(n, vix_val)
    return pd.DataFrame(cols, index=dates)


def test_rule_based_regime_detects_bull_and_bear_high_vol() -> None:
    engine = RuleBasedRegimeEngine()

    bull_panel = _make_regime_panel(trend_drift=0.0014, daily_vol=0.007, vix_val=14.5)
    bull_res = engine.evaluate(
        bull_panel,
        macro_latest={
            "T10Y2Y": {"value": 0.45},
            "BAMLH0A0HYM2": {"value": 3.1},
            "FEDFUNDS": {"value": 3.75},
            "CPI_YOY": {"value": 0.024},
        },
    )
    assert bull_res.trend_regime == "Bull Market"
    assert bull_res.volatility_regime == "Normal Volatility"
    assert bull_res.risk_sentiment == "Risk-on"

    bear_panel = _make_regime_panel(trend_drift=-0.0018, daily_vol=0.020, vix_val=33.0)
    bear_res = engine.evaluate(
        bear_panel,
        macro_latest={
            "T10Y2Y": {"value": -0.50},
            "BAMLH0A0HYM2": {"value": 6.4},
            "FEDFUNDS": {"value": 5.25},
            "CPI_YOY": {"value": 0.045},
        },
    )
    assert bear_res.trend_regime == "Bear Market"
    assert bear_res.volatility_regime == "High Volatility"
    assert bear_res.risk_sentiment == "Risk-off"


def test_gaussian_hmm_oos_comparison() -> None:
    rng = np.random.default_rng(55)
    n = 300
    dates = pd.bdate_range("2025-01-02", periods=n)
    # Create alternating bull and volatile bear segments
    rets = np.concatenate(
        [
            rng.normal(0.001, 0.008, 100),
            rng.normal(-0.002, 0.022, 80),
            rng.normal(0.0012, 0.009, 120),
        ]
    )
    spy = 450.0 * np.cumprod(1.0 + rets)
    panel = pd.DataFrame(
        {
            "SPY": spy,
            "QQQ": spy * 0.9,
            "IWM": spy * 0.4,
            "XLK": spy * 0.4,
            "XLP": spy * 0.2,
        },
        index=dates,
    )
    hmm = GaussianHMMRegimeComparator()
    cmp_res = hmm.compare_oos_with_rules(panel, train_ratio=0.6)
    assert cmp_res.n_oos_days > 50
    assert np.isfinite(cmp_res.hmm_oos_log_likelihood)
    assert isinstance(cmp_res.hmm_beats_rules, bool)
    assert len(cmp_res.recommendation) > 10
