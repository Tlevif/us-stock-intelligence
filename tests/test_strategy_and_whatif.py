"""Unit tests for 8-section StrategyReportService and non-mutating WhatIfSimulator."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from backend.decision.strategy_report import StrategyReportService
from backend.decision.whatif import WhatIfSimulator
from backend.portfolio.service import PortfolioService
from backend.portfolio.validation import PositionInput
from tests.conftest import make_synthetic_prices


def test_strategy_report_8_sections_and_unconfirmed_isolation(db_session: Session) -> None:
    port_svc = PortfolioService()
    acc = port_svc.create_account(db_session, name="Strategy Test Account")

    prices = make_synthetic_prices(
        tickers=["SPY", "QQQ", "IWM", "XLK", "XLF", "XLV", "XLE", "XLP", "NVDA", "AAPL", "MSFT", "TQQQ"],
        n_days=220,
        seed=17,
    )
    last_px = {t: float(prices[t].iloc[-1]) for t in prices.columns}

    # Confirmed snapshot
    port_svc.create_manual_snapshot(
        db_session,
        account_id=acc.id,
        cash_balance=10_000.0,
        positions=[
            PositionInput(ticker="NVDA", quantity=20, average_cost=100.0, current_price=last_px["NVDA"], sector="Technology"),
            PositionInput(ticker="TQQQ", quantity=40, average_cost=50.0, current_price=last_px["TQQQ"], asset_type="LEVERAGED_ETF"),
        ],
    )
    # Also create an UNCONFIRMED pending screenshot/csv snapshot -> must NOT be used by strategy!
    pending = port_svc.create_pending_snapshot_from_csv(
        db_session,
        account_id=acc.id,
        csv_bytes=b"Symbol,Shares,Price\nAAPL,999,200\nSPAXX,1,1,99999\n",
    )
    assert pending.status == "pending_review"

    strat_svc = StrategyReportService(portfolio_service=port_svc)
    report = strat_svc.generate_strategy_report(
        db_session,
        account_id=acc.id,
        candidate_tickers=list(prices.columns),
        price_panel_override=prices,
        macro_override={"T10Y2Y": {"value": 0.35}, "BAMLH0A0HYM2": {"value": 3.4}},
        persist=True,
    )

    for section in (
        "market_overview",
        "account_overview",
        "holdings_evaluation",
        "new_opportunities",
        "optimal_portfolio",
        "trade_plan",
        "risk_scenarios",
        "final_conclusion",
    ):
        assert section in report

    # Confirm pending snapshot did NOT leak (NVDA & TQQQ present, AAPL 999 absent from account_overview)
    held_in_eval = {h["ticker"] for h in report["holdings_evaluation"]}
    assert held_in_eval == {"NVDA", "TQQQ"}
    assert report["account_overview"]["cash_balance"] == pytest.approx(10_000.0)
    assert "data_timestamp" in report and "model_version" in report and "analysis_timestamp" in report
    assert len(report["optimal_portfolio"]["benchmarks"]) == 4


def test_whatif_simulator_non_mutating_and_leveraged_shock(db_session: Session) -> None:
    port_svc = PortfolioService()
    acc = port_svc.create_account(db_session, name="What-If Account")
    prices = make_synthetic_prices(tickers=["SPY", "NVDA", "TQQQ", "AAPL"], n_days=180, seed=21)
    last_px = {t: float(prices[t].iloc[-1]) for t in prices.columns}

    port_svc.create_manual_snapshot(
        db_session,
        account_id=acc.id,
        cash_balance=5000.0,
        positions=[
            PositionInput(ticker="NVDA", quantity=10, current_price=last_px["NVDA"], sector="Technology"),
        ],
    )

    sim = WhatIfSimulator(portfolio_service=port_svc)
    res = sim.simulate(
        db_session,
        account_id=acc.id,
        share_deltas={"TQQQ": 20.0},
        cash_delta=1000.0,
        market_shock_pct=-0.10,
        leveraged_vol_multiplier=2.0,
        price_panel_override=prices,
    )

    assert res["before"]["cash_balance"] == pytest.approx(5000.0)
    assert res["after"]["shares"]["TQQQ"] == pytest.approx(20.0)
    assert res["scenario_impact"]["estimated_shock_pnl"] < 0.0

    # Verify DB snapshot remains completely unchanged!
    snap = port_svc.get_latest_confirmed_snapshot(db_session, acc.id)
    assert snap is not None
    assert snap.cash_balance == pytest.approx(5000.0)
    assert [p.ticker for p in snap.positions] == ["NVDA"]
