"""Unit tests for EventEngine P0/P1/P2 detection, deduplication, 9-step audit trail, and retries."""

from __future__ import annotations

from datetime import date, timedelta

from sqlalchemy.orm import Session

from backend.data.models import PriceBarData
from backend.events.engine import EventEngine
from backend.portfolio.service import PortfolioService
from backend.portfolio.validation import PositionInput
from tests.conftest import make_synthetic_prices


def test_event_detection_deduplication_and_9_step_pipeline(db_session: Session) -> None:
    port_svc = PortfolioService()
    acc = port_svc.create_account(db_session, name="Event Account")
    port_svc.create_manual_snapshot(
        db_session,
        account_id=acc.id,
        cash_balance=5000.0,
        positions=[PositionInput(ticker="NVDA", quantity=10, current_price=130.0, sector="Technology")],
    )

    # Create synthetic bars for NVDA with an +11% spike on the final bar -> P0 event
    bars: list[PriceBarData] = []
    start = date(2026, 9, 1)
    px = 120.0
    for i in range(30):
        d = start + timedelta(days=i)
        if i == 29:
            px = px * 1.11
            vol = 10_000_000.0
        else:
            px = px * 1.001
            vol = 1_000_000.0
        bars.append(
            PriceBarData(
                ticker="NVDA",
                bar_date=d,
                open=px,
                high=px,
                low=px,
                close=px,
                adj_close=px,
                volume=vol,
                source="test",
                is_delayed=True,
            )
        )

    engine = EventEngine(portfolio_service=port_svc)
    events1 = engine.scan_for_events(
        db_session,
        account_id=acc.id,
        bars_override={"NVDA": bars},
        macro_override={"VIXCLS": [16.0, 27.5], "DGS10": [4.0, 4.05, 4.10, 4.12, 4.15, 4.30]},
    )
    assert len(events1) >= 3
    p0_events = [e for e in events1 if e.severity == "P0"]
    p1_events = [e for e in events1 if e.severity == "P1"]
    assert len(p0_events) >= 1  # NVDA price/volume anomaly hits confirmed holding
    assert len(p1_events) >= 1  # VIX_SPIKE / YIELD_SHOCK

    # Repeat same scan -> must deduplicate and increment occurrence_count!
    events2 = engine.scan_for_events(
        db_session,
        account_id=acc.id,
        bars_override={"NVDA": bars},
        macro_override={"VIXCLS": [16.0, 27.5], "DGS10": [4.0, 4.05, 4.10, 4.12, 4.15, 4.30]},
    )
    assert any(e.occurrence_count == 2 for e in events2)

    # Execute 9-step pipeline on the P0 event
    panel = make_synthetic_prices(
        tickers=["SPY", "QQQ", "IWM", "XLK", "XLF", "XLV", "XLE", "XLP", "NVDA", "AAPL"],
        n_days=200,
        seed=8,
    )
    res = engine.process_event(
        db_session,
        event_id=p0_events[0].id,
        account_id=acc.id,
        price_panel_override=panel,
    )
    assert res["status"] == "PROCESSED"

    logs = engine.get_execution_logs(db_session, p0_events[0].id)
    assert len(logs) == 9
    assert [lg.step_number for lg in logs] == list(range(1, 10))
    assert all(lg.status == "SUCCESS" for lg in logs)
