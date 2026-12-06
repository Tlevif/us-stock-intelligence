"""Unit tests for CVaRPortfolioOptimizer, benchmarks, whole-share discretization, and HOLD gate."""

from __future__ import annotations

import pytest

from backend.quant.optimizer import CVaRPortfolioOptimizer, OptimizationConstraints
from tests.conftest import make_synthetic_prices


def test_cvar_optimizer_respects_all_constraints_and_benchmarks() -> None:
    prices = make_synthetic_prices(
        tickers=["SPY", "NVDA", "AAPL", "MSFT", "TQQQ"],
        n_days=260,
        seed=5,
    )
    current_prices = {t: float(prices[t].iloc[-1]) for t in prices.columns}
    current_shares = {"SPY": 10.0, "NVDA": 5.0, "AAPL": 0.0, "MSFT": 0.0, "TQQQ": 0.0}
    cash_balance = 15_000.0
    total_equity = cash_balance + sum(current_shares[t] * current_prices[t] for t in current_shares)

    exp_rets = {"SPY": 0.015, "NVDA": 0.045, "AAPL": 0.022, "MSFT": 0.024, "TQQQ": 0.055}
    sectors = {
        "SPY": "Broad Index",
        "NVDA": "Technology",
        "AAPL": "Technology",
        "MSFT": "Technology",
        "TQQQ": "Technology",
    }
    lev_mults = {"TQQQ": 3.0}

    cfg = OptimizationConstraints(
        min_cash_ratio=0.15,
        max_single_position_weight=0.25,
        max_sector_weight=0.45,
        max_leveraged_etf_weight=0.10,
        max_turnover=0.80,
        allow_fractional_shares=False,
        min_improvement_bps=0.0,
    )

    opt = CVaRPortfolioOptimizer()
    res = opt.optimize(
        expected_returns_horizon=exp_rets,
        price_panel=prices,
        current_shares=current_shares,
        current_prices=current_prices,
        cash_balance=cash_balance,
        constraints=cfg,
        sectors=sectors,
        leveraged_multiples=lev_mults,
    )

    assert res.total_equity == pytest.approx(total_equity, abs=1.0)
    assert res.should_trade is True
    assert res.action_summary == "REBALANCE"
    # Whole shares strictly integer
    for tr in res.trades:
        assert abs(tr.target_shares - round(tr.target_shares)) < 1e-6

    # Verify constraints on continuous weights & executable portfolio
    assert res.executable_cash_ratio >= cfg.min_cash_ratio - 0.01
    assert res.executable_cash_dollars >= 0.0
    assert res.continuous_weights["TQQQ"] <= cfg.max_leveraged_etf_weight + 1e-4
    assert all(w <= cfg.max_single_position_weight + 1e-4 for w in res.continuous_weights.values())
    tech_w = sum(res.continuous_weights[t] for t in ("NVDA", "AAPL", "MSFT", "TQQQ"))
    assert tech_w <= cfg.max_sector_weight + 1e-4

    # Check all 3 benchmarks + CVaR optimal present
    bench_names = {b.name for b in res.benchmarks}
    assert {"Equal Weight", "Risk Parity (skfolio)", "Current Portfolio"}.issubset(bench_names)
    assert "cvar_95_horizon" in res.post_discretization_risk

    # Verify PyPortfolioOpt reference helper works cleanly
    ref_w = opt.compute_pypfopt_reference(prices, max_weight=0.35)
    assert abs(sum(ref_w.values()) - 1.0) < 0.05


def test_small_account_insufficient_cash_produces_affordable_alternative() -> None:
    prices = make_synthetic_prices(tickers=["EXPENSIVE", "CHEAP"], n_days=180, seed=13)
    # Force EXPENSIVE price > total account equity ($400) while CHEAP is $25
    prices["EXPENSIVE"] = prices["EXPENSIVE"] * (600.0 / float(prices["EXPENSIVE"].iloc[-1]))
    prices["CHEAP"] = prices["CHEAP"] * (25.0 / float(prices["CHEAP"].iloc[-1]))

    current_prices = {"EXPENSIVE": 600.0, "CHEAP": 25.0}
    opt = CVaRPortfolioOptimizer()
    res = opt.optimize(
        expected_returns_horizon={"EXPENSIVE": 0.16, "CHEAP": 0.14},
        price_panel=prices,
        current_shares={"EXPENSIVE": 0.0, "CHEAP": 0.0},
        current_prices=current_prices,
        cash_balance=400.0,
        constraints=OptimizationConstraints(
            min_cash_ratio=0.10,
            max_single_position_weight=0.50,
            max_sector_weight=0.90,
            max_turnover=1.0,
            risk_aversion_lambda=1.0,
            allow_fractional_shares=False,
            min_improvement_bps=0.0,
        ),
    )

    assert res.should_trade is True
    assert res.action_summary == "CASH_CONSTRAINED_ALTERNATIVE"
    exp_trade = next(tr for tr in res.trades if tr.ticker == "EXPENSIVE")
    cheap_trade = next(tr for tr in res.trades if tr.ticker == "CHEAP")
    assert exp_trade.target_shares == 0.0
    assert cheap_trade.target_shares >= 1.0
    assert res.executable_cash_dollars >= 400.0 * 0.10 - 1e-6


def test_hold_no_trade_when_improvement_below_threshold() -> None:
    prices = make_synthetic_prices(tickers=["SPY", "QQQ"], n_days=200, seed=9)
    current_prices = {t: float(prices[t].iloc[-1]) for t in prices.columns}
    # Start already near balanced optimal with high improvement threshold
    current_shares = {
        "SPY": round(4000.0 / current_prices["SPY"]),
        "QQQ": round(4000.0 / current_prices["QQQ"]),
    }
    opt = CVaRPortfolioOptimizer()
    res = opt.optimize(
        expected_returns_horizon={"SPY": 0.14, "QQQ": 0.14},
        price_panel=prices,
        current_shares=current_shares,
        current_prices=current_prices,
        cash_balance=2000.0,
        constraints=OptimizationConstraints(
            min_cash_ratio=0.10,
            max_single_position_weight=0.50,
            max_sector_weight=0.90,
            risk_aversion_lambda=0.5,
            min_improvement_bps=500.0,
        ),
    )
    assert res.should_trade is False
    assert res.action_summary == "HOLD / NO TRADE"
    assert res.estimated_tx_cost_dollars == pytest.approx(0.0)
    assert all(tr.change_shares == 0.0 for tr in res.trades)
