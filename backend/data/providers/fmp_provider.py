"""Financial Modeling Prep (FMP) commercial financial statement adapter."""

from __future__ import annotations

from datetime import date

import httpx

from backend.data.interfaces import (
    FinancialDataProvider,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
)
from backend.data.models import FinancialMetrics, ProviderMetadata
from config.settings import get_settings


class FMPProvider(FinancialDataProvider):
    """Commercial fundamental & ratio adapter (requires FMP_API_KEY)."""

    BASE_URL = "https://financialmodelingprep.com/api/v3"

    def __init__(self, api_key: str | None = None, http_client: httpx.Client | None = None) -> None:
        self._api_key = (api_key if api_key is not None else get_settings().fmp_api_key) or ""
        self._client = http_client

    def _require_key(self) -> str:
        if not self._api_key.strip():
            raise ProviderNotConfiguredError("FMP_API_KEY is not configured.")
        return self._api_key.strip()

    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="fmp",
            interfaces=["FinancialDataProvider"],
            coverage="US & Global Equities financial statements, ratios, and key metrics",
            latency="EOD / Quarterly filing updates",
            rate_limits="Free: 250 req/day; Paid: higher tiers",
            pricing="Freemium / Commercial",
            history_length="5-30+ years",
            licensing_terms="Financial Modeling Prep commercial API license",
            configured=bool(self._api_key.strip()),
            requires_api_key=True,
        )

    def _get_list(self, path: str) -> list[dict]:
        key = self._require_key()
        url = f"{self.BASE_URL}{path}"
        if self._client is not None:
            resp = self._client.get(url, params={"apikey": key}, timeout=15.0)
        else:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, params={"apikey": key})
        if resp.status_code == 429:
            raise ProviderRateLimitError("FMP rate limit reached.")
        if resp.status_code >= 400:
            raise ProviderError(f"FMP HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        return data if isinstance(data, list) else []

    def get_financial_metrics(self, ticker: str) -> FinancialMetrics:
        symbol = ticker.strip().upper()
        ratios = self._get_list(f"/ratios-ttm/{symbol}")
        metrics = self._get_list(f"/key-metrics-ttm/{symbol}")
        growth = self._get_list(f"/financial-growth/{symbol}")
        profile = self._get_list(f"/profile/{symbol}")

        r0 = ratios[0] if ratios else {}
        m0 = metrics[0] if metrics else {}
        g0 = growth[0] if growth else {}
        p0 = profile[0] if profile else {}

        return FinancialMetrics(
            ticker=symbol,
            as_of_date=date.fromisoformat(g0["date"]) if g0.get("date") else None,
            roic=_to_float(m0.get("roicTTM")),
            operating_margin=_to_float(r0.get("operatingProfitMarginTTM")),
            fcf_yield=_to_float(m0.get("freeCashFlowYieldTTM")),
            debt_to_equity=_to_float(r0.get("debtEquityRatioTTM")),
            revenue_growth_yoy=_to_float(g0.get("revenueGrowth")),
            eps_growth_yoy=_to_float(g0.get("epsgrowth")),
            pe_ratio=_to_float(r0.get("peRatioTTM")),
            ps_ratio=_to_float(r0.get("priceToSalesRatioTTM")),
            market_cap=_to_float(p0.get("mktCap")),
            sector=p0.get("sector"),
            industry=p0.get("industry"),
            source="fmp",
        )


def _to_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None
