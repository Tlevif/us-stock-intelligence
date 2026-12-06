"""Canonical market, financial, news, macro, and calendar data contracts."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AssetType(StrEnum):
    COMMON_STOCK = "COMMON_STOCK"
    ETF = "ETF"
    SECTOR_ETF = "SECTOR_ETF"
    INDEX_ETF = "INDEX_ETF"
    LEVERAGED_ETF = "LEVERAGED_ETF"
    INVERSE_ETF = "INVERSE_ETF"


class ProviderMetadata(BaseModel):
    """Describes coverage, rate limits, pricing, history depth, and license terms."""

    name: str
    interfaces: list[str]
    coverage: str
    latency: str
    rate_limits: str
    pricing: str
    history_length: str
    licensing_terms: str
    configured: bool = True
    requires_api_key: bool = False


class PriceBarData(BaseModel):
    """Canonical OHLCV + corporate action bar."""

    ticker: str
    bar_date: date
    interval: str = "1d"
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: float = 0.0
    dividends: float = 0.0
    stock_splits: float = 0.0
    source: str
    is_delayed: bool = True
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class QuoteData(BaseModel):
    """Canonical latest quote snapshot with explicit delayed flag."""

    ticker: str
    price: float
    previous_close: float | None = None
    change_pct: float | None = None
    volume: float | None = None
    market_cap: float | None = None
    currency: str = "USD"
    source: str
    is_delayed: bool = True
    data_timestamp: datetime
    warnings: list[str] = Field(default_factory=list)


class FinancialMetrics(BaseModel):
    """Normalized company fundamentals & valuation ratios."""

    ticker: str
    as_of_date: date | None = None
    fiscal_period: str | None = None
    revenue: float | None = None
    operating_income: float | None = None
    net_income: float | None = None
    operating_cash_flow: float | None = None
    capex: float | None = None
    free_cash_flow: float | None = None
    total_debt: float | None = None
    total_equity: float | None = None
    diluted_eps: float | None = None
    roic: float | None = None
    operating_margin: float | None = None
    fcf_margin: float | None = None
    debt_to_equity: float | None = None
    revenue_growth_yoy: float | None = None
    eps_growth_yoy: float | None = None
    pe_ratio: float | None = None
    ps_ratio: float | None = None
    fcf_yield: float | None = None
    market_cap: float | None = None
    sector: str | None = None
    industry: str | None = None
    source: str
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    warnings: list[str] = Field(default_factory=list)


class NewsItemData(BaseModel):
    """Normalized news article or filing announcement."""

    title: str
    publisher: str
    url: str | None = None
    published_at: datetime
    summary: str | None = None
    related_tickers: list[str] = Field(default_factory=list)
    source: str


class MacroPoint(BaseModel):
    """Single observation of a macro series."""

    series_id: str
    observation_date: date
    value: float
    source: str = "fred"


class MacroSeriesData(BaseModel):
    """Time series for a macroeconomic indicator."""

    series_id: str
    name: str
    units: str | None = None
    frequency: str | None = None
    points: list[MacroPoint] = Field(default_factory=list)
    source: str = "fred"
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    is_stale: bool = False
    warnings: list[str] = Field(default_factory=list)


class CalendarEventData(BaseModel):
    """Upcoming/recent corporate filing, earnings, dividend, or macro event."""

    ticker: str | None = None
    event_type: str  # EARNINGS, SEC_FILING, MACRO, DIVIDEND
    title: str
    event_date: datetime
    source: str
    details: dict[str, Any] = Field(default_factory=dict)


class SecurityInfo(BaseModel):
    """Master security record."""

    ticker: str
    company_name: str
    exchange: str
    asset_type: str = AssetType.COMMON_STOCK.value
    sector: str | None = None
    industry: str | None = None
    currency: str = "USD"
    listing_status: str = "ACTIVE"
    leveraged_multiple: float = 1.0
    inverse_flag: bool = False
    cik: str | None = None
    market_cap: float | None = None
    avg_dollar_volume: float | None = None
    extra_metadata: dict[str, Any] | None = None


class DataQualityReport(BaseModel):
    """Data health & quality audit for a dataset."""

    subject: str
    source: str
    is_delayed: bool = True
    is_stale: bool = False
    missing_ratio: float = 0.0
    outlier_dates: list[str] = Field(default_factory=list)
    gap_days: int = 0
    latest_data_date: date | None = None
    quality_score: float = 1.0
    warnings: list[str] = Field(default_factory=list)
