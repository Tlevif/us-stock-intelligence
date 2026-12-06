"""Finnhub commercial News and Earnings Calendar provider adapter."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import httpx

from backend.data.interfaces import (
    EventCalendarProvider,
    NewsDataProvider,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
)
from backend.data.models import CalendarEventData, NewsItemData, ProviderMetadata
from config.settings import get_settings


class FinnhubProvider(NewsDataProvider, EventCalendarProvider):
    """Commercial company news & earnings calendar adapter (requires FINNHUB_API_KEY)."""

    BASE_URL = "https://finnhub.io/api/v1"

    def __init__(self, api_key: str | None = None, http_client: httpx.Client | None = None) -> None:
        self._api_key = (api_key if api_key is not None else get_settings().finnhub_api_key) or ""
        self._client = http_client

    def _require_key(self) -> str:
        if not self._api_key.strip():
            raise ProviderNotConfiguredError("FINNHUB_API_KEY is not configured.")
        return self._api_key.strip()

    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="finnhub",
            interfaces=["NewsDataProvider", "EventCalendarProvider"],
            coverage="US & global equities news, earnings calendar, corporate events",
            latency="Near real-time",
            rate_limits="Free: 60 calls/min",
            pricing="Freemium / Commercial",
            history_length="1+ year news / multi-year calendar",
            licensing_terms="Finnhub commercial API license",
            configured=bool(self._api_key.strip()),
            requires_api_key=True,
        )

    def _get(self, path: str, params: dict[str, str]) -> object:
        key = self._require_key()
        query = dict(params)
        query["token"] = key
        url = f"{self.BASE_URL}{path}"
        if self._client is not None:
            resp = self._client.get(url, params=query, timeout=15.0)
        else:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, params=query)
        if resp.status_code == 429:
            raise ProviderRateLimitError("Finnhub rate limit reached.")
        if resp.status_code >= 400:
            raise ProviderError(f"Finnhub HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def get_company_news(self, ticker: str, limit: int = 20) -> list[NewsItemData]:
        symbol = ticker.strip().upper()
        today = date.today()
        from_day = today - timedelta(days=30)
        payload = self._get(
            "/company-news",
            {"symbol": symbol, "from": from_day.isoformat(), "to": today.isoformat()},
        )
        items: list[NewsItemData] = []
        if not isinstance(payload, list):
            return items
        for row in payload[:limit]:
            ts = datetime.fromtimestamp(int(row.get("datetime", 0) or 0), tz=UTC)
            items.append(
                NewsItemData(
                    title=str(row.get("headline", "")),
                    publisher=str(row.get("source", "Finnhub")),
                    url=row.get("url"),
                    published_at=ts,
                    summary=row.get("summary"),
                    related_tickers=[symbol],
                    source="finnhub",
                )
            )
        return items

    def get_events(self, ticker: str | None = None, limit: int = 20) -> list[CalendarEventData]:
        today = date.today()
        to_day = today + timedelta(days=45)
        params = {"from": today.isoformat(), "to": to_day.isoformat()}
        if ticker:
            params["symbol"] = ticker.strip().upper()
        payload = self._get("/calendar/earnings", params)
        rows = payload.get("earningsCalendar", []) if isinstance(payload, dict) else []
        events: list[CalendarEventData] = []
        for row in rows[:limit]:
            sym = str(row.get("symbol", "")).upper()
            edate = str(row.get("date", today.isoformat()))
            events.append(
                CalendarEventData(
                    ticker=sym or None,
                    event_type="EARNINGS",
                    title=f"{sym} Earnings Release",
                    event_date=datetime.fromisoformat(edate).replace(tzinfo=UTC),
                    source="finnhub",
                    details={"epsEstimate": row.get("epsEstimate"), "hour": row.get("hour")},
                )
            )
        return events
