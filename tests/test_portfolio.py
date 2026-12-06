"""Tests for PortfolioService: multi-account, cash/position separation, snapshots, valuation."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from backend.portfolio.service import PortfolioService
from backend.portfolio.validation import PositionInput


def test_multi_account_manual_snapshot_and_cash_separation(db_session: Session) -> None:
    svc = PortfolioService()
    acc1 = svc.create_account(db_session, name="Main Taxable", brokerage="Fidelity")
    acc2 = svc.create_account(db_session, name="Roth IRA", brokerage="Schwab")

    assert acc1.is_default is True
    assert acc2.is_default is False

    snap1 = svc.create_manual_snapshot(
        db_session,
        account_id=acc1.id,
        cash_balance=5000.0,
        positions=[
            PositionInput(ticker="NVDA", quantity=10, average_cost=100.0, current_price=130.0, sector="Technology"),
            PositionInput(ticker="TQQQ", quantity=20, average_cost=50.0, current_price=60.0),
        ],
    )
    assert snap1.status == "confirmed"

    # Update cash independently without altering positions
    snap2 = svc.update_cash_balance(db_session, acc1.id, 6500.0)
    assert snap2.status == "confirmed"
    assert snap2.cash_balance == 6500.0
    assert len(snap2.positions) == 2

    # Previous confirmed snapshot must be superseded cleanly, history preserved
    history = svc.list_snapshots(db_session, acc1.id)
    assert len(history) == 2
    assert {s.id: s.status for s in history} == {snap1.id: "superseded", snap2.id: "confirmed"}

    valuation = svc.compute_portfolio_valuation(
        db_session,
        acc1.id,
        price_overrides={"NVDA": 140.0, "TQQQ": 70.0},
    )
    # NVDA = 10*140=1400, TQQQ = 20*70=1400, Cash=6500 -> Total=9300
    assert valuation["total_equity"] == pytest.approx(9300.0)
    assert valuation["positions_market_value"] == pytest.approx(2800.0)
    assert valuation["cash_balance"] == pytest.approx(6500.0)
    # Cost basis = 10*100 + 20*50 = 2000; unrealized PnL = 2800 - 2000 = 800
    assert valuation["total_unrealized_pnl"] == pytest.approx(800.0)
    assert "LEVERAGED_ETF" in valuation["asset_type_breakdown"]

    # Second account stays isolated
    val2 = svc.compute_portfolio_valuation(db_session, acc2.id)
    assert val2["has_confirmed_snapshot"] is False


def test_csv_import_enters_pending_review_and_does_not_overwrite_confirmed(db_session: Session) -> None:
    svc = PortfolioService()
    acc = svc.create_account(db_session, name="Main")
    confirmed = svc.create_manual_snapshot(
        db_session,
        account_id=acc.id,
        cash_balance=1000.0,
        positions=[PositionInput(ticker="SPY", quantity=2, current_price=500.0)],
    )

    csv_bytes = b"Symbol,Shares,Avg Cost,Price,Market Value\nAAPL,5,190,220,1100\nSPAXX,1,1,1,2500\n"
    pending = svc.create_pending_snapshot_from_csv(db_session, acc.id, csv_bytes)
    assert pending.status == "pending_review"
    assert pending.cash_balance == pytest.approx(2500.0)

    # Latest confirmed snapshot must NOT change while pending exists!
    active = svc.get_latest_confirmed_snapshot(db_session, acc.id)
    assert active is not None
    assert active.id == confirmed.id
    assert active.positions[0].ticker == "SPY"

    # Duplicate CSV import triggers warning
    dup = svc.create_pending_snapshot_from_csv(db_session, acc.id, csv_bytes)
    assert any("Duplicate" in w for w in dup.validation_warnings)

    # Confirm edited pending snapshot
    promoted = svc.update_and_confirm_snapshot(
        db_session,
        snapshot_id=pending.id,
        cash_balance=3000.0,
        positions=[PositionInput(ticker="AAPL", quantity=6, average_cost=190.0, current_price=220.0)],
    )
    assert promoted.status == "confirmed"
    assert svc.get_latest_confirmed_snapshot(db_session, acc.id).id == pending.id

    diff = svc.get_snapshot_diff(db_session, confirmed.id, promoted.id)
    assert diff["cash_delta"] == pytest.approx(2000.0)
    assert len(diff["position_changes"]) == 2
