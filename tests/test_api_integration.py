"""End-to-end FastAPI integration tests using TestClient and isolated SQLite DB."""

from __future__ import annotations

import io
from collections.abc import Generator
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.orm import Session

from backend.api import deps
from backend.data.models import FinancialMetrics, NewsItemData, PriceBarData, QuoteData
from backend.data.service import MarketDataService
from backend.main import create_app
from config.settings import DEFAULT_INVESTMENT_PARAMS
from database.base import Base, create_db_engine, create_session_factory
from database.models import UserSetting
from tests.conftest import make_synthetic_prices


class _MockMarketDataService(MarketDataService):
    """Deterministic in-memory market data stub for fast hermetic FastAPI integration tests."""

    def __init__(self) -> None:
        super().__init__()
        self._panel = make_synthetic_prices(
            tickers=["SPY", "QQQ", "IWM", "XLK", "XLF", "XLV", "XLE", "XLP", "NVDA", "AAPL", "MSFT", "TQQQ", "SOXS"],
            n_days=220,
            seed=77,
        )

    def get_historical_bars(self, ticker: str, start_date=None, end_date=None, interval: str = "1d", db=None, force_refresh: bool = False):
        from backend.data.quality import assess_price_series_quality

        sym = ticker.strip().upper()
        col = sym if sym in self._panel.columns else "SPY"
        s = self._panel[col]
        bars = [
            PriceBarData(
                ticker=sym,
                bar_date=idx.date(),
                open=float(val),
                high=float(val) * 1.01,
                low=float(val) * 0.99,
                close=float(val),
                adj_close=float(val),
                volume=5_000_000.0,
                source="test_stub",
                is_delayed=True,
            )
            for idx, val in s.items()
        ]
        return bars, assess_price_series_quality(sym, bars, reference_date=bars[-1].bar_date)

    def get_quote(self, ticker: str, use_cache: bool = True):
        from backend.data.quality import assess_quote_quality

        sym = ticker.strip().upper()
        col = sym if sym in self._panel.columns else "SPY"
        px = float(self._panel[col].iloc[-1])
        q = QuoteData(
            ticker=sym,
            price=px,
            previous_close=float(self._panel[col].iloc[-2]),
            source="test_stub",
            is_delayed=True,
            data_timestamp=datetime.now(UTC),
        )
        return q, assess_quote_quality(q)

    def get_financial_metrics(self, ticker: str, use_cache: bool = True) -> FinancialMetrics:
        return FinancialMetrics(
            ticker=ticker.upper(),
            revenue=50_000_000_000.0,
            operating_margin=0.35,
            roic=0.25,
            pe_ratio=30.0,
            sector="Technology",
            source="test_stub",
        )

    def get_company_news(self, ticker: str, limit: int = 15) -> list[NewsItemData]:
        return [
            NewsItemData(
                title=f"{ticker.upper()} quarterly product update",
                publisher="TestWire",
                published_at=datetime.now(UTC),
                summary="Steady demand outlook.",
                related_tickers=[ticker.upper()],
                source="test_stub",
            )
        ]

    def get_macro_series(self, series_id: str, start_date=None, end_date=None, db=None, force_refresh: bool = False):
        from backend.data.models import MacroPoint, MacroSeriesData
        from backend.data.quality import assess_macro_quality

        today = datetime.now(UTC).date()
        pts = [MacroPoint(series_id=series_id, observation_date=today, value=4.2 if series_id == "DGS10" else 16.5)]
        series = MacroSeriesData(series_id=series_id, name=series_id, points=pts, source="test_stub")
        return series, assess_macro_quality(series, reference_date=today)


@pytest.fixture()
def api_client() -> Generator[TestClient, None, None]:
    engine = create_db_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    with factory() as session:
        session.add(UserSetting(scope="global", params=dict(DEFAULT_INVESTMENT_PARAMS)))
        session.commit()

    def _override_db() -> Generator[Session, None, None]:
        with factory() as session:
            yield session

    mock_md = _MockMarketDataService()
    app = create_app()
    from database.base import get_db

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[deps.get_market_data_service] = lambda: mock_md

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
    engine.dispose()


def test_full_fastapi_end_to_end_workflow(api_client: TestClient) -> None:
    # 1. Health & Settings (verify no raw secrets exposed)
    r_health = api_client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["database_connected"] is True

    r_set = api_client.get("/api/v1/settings")
    assert r_set.status_code == 200
    assert r_set.json()["params"]["risk_profile"] == "balanced"
    assert "openai" in r_set.json()["providers"]
    assert set(r_set.json()["providers"]["openai"].keys()) == {"configured", "requires_key", "role"}

    r_upd = api_client.put("/api/v1/settings", json={"params": {"min_cash_ratio": 0.15}})
    assert r_upd.status_code == 200
    assert r_upd.json()["params"]["min_cash_ratio"] == 0.15

    # 2. Account + Manual Snapshot + Cash Update + Valuation
    r_acc = api_client.post("/api/v1/portfolio/accounts", json={"name": "Integration Account", "brokerage": "Fidelity"})
    assert r_acc.status_code == 201
    acc_id = r_acc.json()["id"]

    r_man = api_client.post(
        f"/api/v1/portfolio/accounts/{acc_id}/snapshots/manual",
        json={
            "cash_balance": 8000.0,
            "positions": [{"ticker": "NVDA", "quantity": 10, "average_cost": 100.0, "sector": "Technology"}],
        },
    )
    assert r_man.status_code == 200
    assert r_man.json()["status"] == "confirmed"

    # 3. Screenshot Upload -> Pending Review -> Confirm
    img = Image.new("RGB", (400, 300), color=(20, 30, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    r_ss = api_client.post(
        f"/api/v1/portfolio/accounts/{acc_id}/snapshots/screenshot",
        files={"file": ("broker.png", buf.getvalue(), "image/png")},
    )
    assert r_ss.status_code == 200
    ss_id = r_ss.json()["id"]
    assert r_ss.json()["status"] == "pending_review"

    r_conf = api_client.put(
        f"/api/v1/portfolio/snapshots/{ss_id}/confirm",
        json={
            "cash_balance": 10000.0,
            "positions": [
                {"ticker": "NVDA", "quantity": 15, "average_cost": 110.0, "sector": "Technology"},
                {"ticker": "QQQ", "quantity": 5, "average_cost": 450.0},
            ],
        },
    )
    assert r_conf.status_code == 200
    assert r_conf.json()["status"] == "confirmed"

    r_val = api_client.get(f"/api/v1/portfolio/accounts/{acc_id}/valuation")
    assert r_val.status_code == 200
    assert r_val.json()["cash_balance"] == 10000.0
    assert len(r_val.json()["positions"]) == 2

    # 4. Market Regime, Scanner, Research, Strategy, What-If, Events, Backtest
    assert api_client.get("/api/v1/market/regime").status_code == 200

    r_scan = api_client.post(
        "/api/v1/scanner/scan",
        json={"candidate_pool_size": 10, "tickers": ["SPY", "QQQ", "NVDA", "AAPL", "TQQQ"]},
    )
    assert r_scan.status_code == 200
    assert len(r_scan.json()["candidates"]) == 5

    r_res = api_client.post("/api/v1/research/ticker/NVDA")
    assert r_res.status_code == 200
    assert len(r_res.json()["forecasts"]) == 3

    r_strat = api_client.post(
        f"/api/v1/strategy/generate/{acc_id}",
        json={"candidate_tickers": ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "TQQQ"]},
    )
    assert r_strat.status_code == 200
    assert "trade_plan" in r_strat.json()

    r_wi = api_client.post(
        f"/api/v1/whatif/simulate/{acc_id}",
        json={"share_deltas": {"AAPL": 5}, "market_shock_pct": -0.10},
    )
    assert r_wi.status_code == 200
    assert r_wi.json()["scenario_impact"]["estimated_shock_pnl"] < 0

    r_ev = api_client.post("/api/v1/events/scan", json={"account_id": acc_id})
    assert r_ev.status_code == 200

    r_bt = api_client.post(
        "/api/v1/backtest/run",
        json={"tickers": ["SPY", "QQQ", "NVDA", "AAPL"], "warmup_days": 60, "lookback_days": 220},
    )
    assert r_bt.status_code == 200
    assert "SPY Buy & Hold" in r_bt.json()["benchmarks"]
