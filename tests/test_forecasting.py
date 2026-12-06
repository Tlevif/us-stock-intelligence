"""Unit tests for multi-horizon return forecasting (5d/20d/60d), EWMA/GARCH, and OOS metrics."""

from __future__ import annotations

import pandas as pd

from backend.quant.forecasting import (
    ReturnForecastEngine,
    RollingForecastValidator,
    compute_ewma_volatility,
    compute_garch_volatility,
)
from tests.conftest import make_synthetic_prices


def test_multi_horizon_forecasts_5d_20d_60d() -> None:
    prices = make_synthetic_prices(tickers=["NVDA"], n_days=300, seed=7)["NVDA"]
    rets = prices.pct_change().dropna()

    ewma_20 = compute_ewma_volatility(rets, horizon_days=20)
    garch_20, converged = compute_garch_volatility(rets, horizon_days=20)
    assert ewma_20 > 0
    assert garch_20 > 0
    assert isinstance(converged, bool)

    engine = ReturnForecastEngine()
    forecasts = engine.forecast_horizons("NVDA", prices, horizons=(5, 20, 60))
    assert [f.horizon_days for f in forecasts] == [5, 20, 60]

    for fc in forecasts:
        assert fc.prediction_interval_low <= fc.prediction_interval_high
        assert fc.bearish_scenario <= fc.base_scenario <= fc.bullish_scenario
        assert 0.0 < fc.forecast_confidence <= 1.0
        assert 0.0 < fc.prob_positive < 1.0
        assert fc.model_version == engine.model_version
        assert fc.volatility_ewma > 0
        assert fc.volatility_garch > 0


def test_rolling_oos_forecast_validator_metrics() -> None:
    prices = make_synthetic_prices(tickers=["SPY"], n_days=260, seed=31)["SPY"]
    validator = RollingForecastValidator()
    metrics = validator.evaluate("SPY", prices, horizon_days=20, min_train_days=100, step_days=10)

    assert metrics.n_observations >= 10
    assert metrics.mae >= 0.0
    assert metrics.rmse >= metrics.mae
    assert 0.0 <= metrics.directional_accuracy <= 1.0
    assert 0.0 <= metrics.interval_coverage <= 1.0
    assert 0.0 <= metrics.brier_score <= 1.0


def test_short_series_garch_graceful_fallback() -> None:
    short = pd.Series([100.0 + i * 0.2 for i in range(40)], index=pd.bdate_range("2026-01-01", periods=40))
    engine = ReturnForecastEngine()
    forecasts = engine.forecast_horizons("SHORT", short, horizons=(5, 20, 60))
    assert len(forecasts) == 3
    assert forecasts[0].components["garch_converged"] is False
