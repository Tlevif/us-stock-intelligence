"""Polygon.io / Massive commercial US Equities Market Data Provider adapter."""

from __future__ import annotations

from datetime import UTC, date, datetime

import httpx

from backend.data.interfaces import (
    MarketDataProvider,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
)
from backend.data.models import PriceBarData, ProviderMetadata, QuoteData
from config.settings import get_settings


class PolygonProvider(MarketDataProvider):
    """Commercial US market data adapter (requires POLYGON_API_KEY)."""

    BASE_URL = "https://api.polygon.io"

    def __init__(self, api_key: str | None = None, http_client: httpx.Client | None = None) -> None:
        self._api_key = (api_key if api_key is not None else get_settings().polygon_api_key) or ""
        self._client = http_client

    def _require_key(self) -> str:
        if not self._api_key.strip():
            raise ProviderNotConfiguredError("POLYGON_API_KEY is not configured.")
        return self._api_key.strip()

    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="polygon",
            interfaces=["MarketDataProvider"],
            coverage="Full US Equities & ETFs (Consolidated Tape)",
            latency="Real-time or 15-min delayed depending on subscription tier",
            rate_limits="Free: 5 req/min; Paid: unlimited",
            pricing="Freemium / Commercial",
            history_length="2-20+ years depending on tier",
            licensing_terms="Commercial Polygon.io / Massive API license required",
            configured=bool(self._api_key.strip()),
            requires_api_key=True,
        )

    def _get(self, path: str, params: dict[str, str] | None = None) -> dict:
        key = self._require_key()
        query = dict(params or {})
        query["apiKey"] = key
        url = f"{self.BASE_URL}{path}"
        if self._client is not None:
            resp = self._client.get(url, params=query, timeout=15.0)
        else:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, params=query)
        if resp.status_code == 429:
            raise ProviderRateLimitError("Polygon rate limit reached.")
        if resp.status_code >= 400:
            raise ProviderError(f"Polygon HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def get_historical_bars(
        self,
        ticker: str,
        start_date: date,
        end_date: date,
        interval: str = "1d",
    ) -> list[PriceBarData]:
        symbol = ticker.strip().upper()
        timespan = "day" if interval == "1d" else "hour"
        payload = self._get(
            f"/v2/aggs/ticker/{symbol}/range/1/{timespan}/{start_date.isoformat()}/{end_date.isoformat()}",
            params={"adjusted": "true", "sort": "asc", "limit": "50000"},
        )
        results = payload.get("results", []) or []
        bars: list[PriceBarData] = []
        now_utc = datetime.now(UTC)
        for item in results:
            ts_ms = int(item["t"])
            bar_dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).date()
            close_val = float(item["c"])
            bars.append(
                PriceBarData(
                    ticker=symbol,
                    bar_date=bar_dt,
                    interval=interval,
                    open=float(item["o"]),
                    high=float(item["h"]),
                    low=float(item["l"]),
                    close=close_val,
                    adj_close=close_val,
                    volume=float(item.get("v", 0.0) or 0.0),
                    source="polygon",
                    is_delayed=bool(payload.get("delayed", True)),
                    fetched_at=now_utc,
                )
            )
        return bars

    def get_quote(self, ticker: str) -> QuoteData:
        symbol = ticker.strip().upper()
        payload = self._get(f"/v2/aggs/ticker/{symbol}/prev", params={"adjusted": "true"})
        results = payload.get("results", []) or []
        if not results:
            raise ProviderError(f"Polygon returned no quote data for {symbol}")
        row = results[0]
        ts = datetime.fromtimestamp(int(row["t"]) / 1000.0, tz=UTC)
        close_val = float(row["c"])
        open_val = float(row.get("o", close_val))
        return QuoteData(
            ticker=symbol,
            price=close_val,
            previous_close=open_val,
            change_pct=((close_val - open_val) / open_val) if open_val else None,
            volume=float(row.get("v", 0.0) or 0.0),
            source="polygon",
            is_delayed=True,
            data_timestamp=ts,
        )
