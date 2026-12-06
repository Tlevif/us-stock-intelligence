"""Unit tests for PortfolioRiskEngine: VaR/CVaR, concentration alerts, leveraged ETF drag."""

from __future__ import annotations

import numpy as np

from backend.quant.risk import PortfolioRiskEngine
from tests.conftest import make_synthetic_prices


def test_portfolio_risk_invariants_and_concentration_alerts() -> None:
    prices = make_synthetic_prices(
        tickers=["SPY", "QQQ", "NVDA", "TQQQ"],
        n_days=260,
        seed=23,
    )
    engine = PortfolioRiskEngine(horizon_days=20)
    report = engine.analyze(
        weights={"NVDA": 0.45, "TQQQ": 0.30, "QQQ": 0.20},
        price_panel=prices,
        total_equity=25_000.0,
        cash_ratio=0.05,
        sectors={"NVDA": "Technology", "TQQQ": "Technology", "QQQ": "Technology"},
        leveraged_multiples={"TQQQ": 3.0},
        inverse_flags={},
        min_cash_ratio=0.10,
        max_sector_weight=0.40,
        max_leveraged_etf_weight=0.10,
    )

    # Mathematical tail invariants
    assert report.cvar_95_daily >= report.var_95_daily
    assert report.cvar_99_daily >= report.cvar_95_daily
    assert report.var_99_daily >= report.var_95_daily
    assert report.historical_volatility_ann > 0
    assert report.ewma_volatility_ann > 0
    assert report.estimated_leveraged_drag_20d < 0

    # Required risk alerts must trigger
    alerts_joined = " ".join(report.alerts).lower()
    assert "cash shortfall" in alerts_joined
    assert "sector concentration" in alerts_joined
    assert "leveraged/inverse etf" in alerts_joined
    assert len(report.stress_tests) == 5


def test_leveraged_etf_daily_reset_volatility_decay_on_flat_path() -> None:
    # Underlying oscillates +5% / -4.7619% repeatedly -> 0% net return for underlying
    pattern = np.array([0.05, -1.0 / 21.0] * 10, dtype=float)
    und_total = float(np.prod(1.0 + pattern) - 1.0)
    assert abs(und_total) < 1e-6

    lev_3x_total = PortfolioRiskEngine.simulate_leveraged_etf_path_decay(pattern, leverage_multiple=3.0)
    inv_3x_total = PortfolioRiskEngine.simulate_leveraged_etf_path_decay(pattern, leverage_multiple=-3.0)
    # Daily reset volatility decay guarantees severe negative return for both 3x and -3x on zig-zag flat path!
    assert lev_3x_total < -0.05
    assert inv_3x_total < -0.10
