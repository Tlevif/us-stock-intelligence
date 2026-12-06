"""Tests for brokerage screenshot upload -> Vision OCR -> pending_review -> confirm workflow."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image
from sqlalchemy.orm import Session

from backend.portfolio.screenshot_parser import OpenAIVisionClient, parse_brokerage_screenshot
from backend.portfolio.service import PortfolioService
from backend.portfolio.validation import PositionInput


def _make_png_bytes(width: int = 800, height: int = 600) -> bytes:
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeVisionClient:
    def extract_holdings_json(self, image_bytes: bytes, mime_type: str) -> dict[str, Any]:
        assert mime_type == "image/png"
        assert len(image_bytes) > 0
        return {
            "positions": [
                {
                    "ticker": "NVDA",
                    "quantity": 12,
                    "average_cost": 115.0,
                    "current_price": 140.0,
                    "market_value": 1680.0,
                    "unrealized_pnl": 300.0,
                },
                {
                    "ticker": "QQQ",
                    "quantity": 4,
                    "average_cost": 480.0,
                    "current_price": 510.0,
                    "market_value": 2040.0,
                    "unrealized_pnl": 120.0,
                },
            ],
            "cash_balance": 1500.0,
            "reported_total_equity": 5220.0,
            "currency": "USD",
            "confidence": 0.94,
            "notes": "Clear brokerage table.",
        }


def test_screenshot_unconfigured_openai_key_creates_editable_draft() -> None:
    client = OpenAIVisionClient(api_key="")
    res = parse_brokerage_screenshot(_make_png_bytes(), vision_client=client)
    assert res.vision_used is False
    assert res.positions == []
    assert any("OPENAI_API_KEY" in w for w in res.warnings)


def test_screenshot_upload_review_edit_and_confirm_workflow(db_session: Session) -> None:
    svc = PortfolioService()
    acc = svc.create_account(db_session, name="Brokerage Screenshot Account")
    img_bytes = _make_png_bytes()

    pending = svc.create_pending_snapshot_from_screenshot(
        db_session,
        account_id=acc.id,
        image_bytes=img_bytes,
        vision_client=_FakeVisionClient(),
    )
    assert pending.status == "pending_review"
    assert pending.source_type == "screenshot"
    assert pending.parsed_confidence == 0.94
    assert len(pending.positions) == 2
    assert pending.cash_balance == 1500.0

    # Must NOT appear as confirmed portfolio yet
    assert svc.get_latest_confirmed_snapshot(db_session, acc.id) is None

    # User edits NVDA shares from 12 -> 15 and confirms
    confirmed = svc.update_and_confirm_snapshot(
        db_session,
        snapshot_id=pending.id,
        cash_balance=1600.0,
        positions=[
            PositionInput(ticker="NVDA", quantity=15, average_cost=115.0, current_price=140.0),
            PositionInput(ticker="QQQ", quantity=4, average_cost=480.0, current_price=510.0),
        ],
    )
    assert confirmed.status == "confirmed"
    latest = svc.get_latest_confirmed_snapshot(db_session, acc.id)
    assert latest is not None
    assert latest.id == confirmed.id
    nvda = next(p for p in latest.positions if p.ticker == "NVDA")
    assert nvda.quantity == 15.0
