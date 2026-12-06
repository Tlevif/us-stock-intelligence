"""Abstract Provider Adapter interfaces and typed provider errors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from backend.data.models import (
    CalendarEventData,
    FinancialMetrics,
    MacroSeriesData,
    NewsItemData,
    PriceBarData,
    ProviderMetadata,
    QuoteData,
)


class ProviderError(RuntimeError):
    """Base exception for data provider failures."""


class ProviderNotConfiguredError(ProviderError):
    """Raised when an optional commercial provider lacks required credentials."""


class ProviderRateLimitError(ProviderError):
    """Raised when an upstream API rate limit blocks a request."""


class MarketDataProvider(ABC):
    """Abstract interface for OHLCV bars and quote snapshots."""

    @abstractmethod
    def metadata(self) -> ProviderMetadata:
        """Return static provider capabilities and licensing metadata."""

    @abstractmethod
    def get_historical_bars(
        self,
        ticker: str,
        start_date: date,
        end_date: date,
        interval: str = "1d",
    ) -> list[PriceBarData]:
        """Fetch historical OHLCV bars for a single ticker."""

    @abstractmethod
    def get_quote(self, ticker: str) -> QuoteData:
        """Fetch latest quote with explicit is_delayed flag and timestamp."""


class FinancialDataProvider(ABC):
    """Abstract interface for company fundamentals and ratios."""

    @abstractmethod
    def metadata(self) -> ProviderMetadata:
        """Return static provider capabilities and licensing metadata."""

    @abstractmethod
    def get_financial_metrics(self, ticker: str) -> FinancialMetrics:
        """Fetch normalized company financial statements and valuation metrics."""


class NewsDataProvider(ABC):
    """Abstract interface for company and market news feeds."""

    @abstractmethod
    def metadata(self) -> ProviderMetadata:
        """Return static provider capabilities and licensing metadata."""

    @abstractmethod
    def get_company_news(self, ticker: str, limit: int = 20) -> list[NewsItemData]:
        """Fetch recent news items mentioning ticker."""


class MacroDataProvider(ABC):
    """Abstract interface for macroeconomic indicators."""

    @abstractmethod
    def metadata(self) -> ProviderMetadata:
        """Return static provider capabilities and licensing metadata."""

    @abstractmethod
    def get_macro_series(
        self,
        series_id: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> MacroSeriesData:
        """Fetch historical macroeconomic observations for a series ID."""


class EventCalendarProvider(ABC):
    """Abstract interface for earnings dates, SEC filings, and macro calendars."""

    @abstractmethod
    def metadata(self) -> ProviderMetadata:
        """Return static provider capabilities and licensing metadata."""

    @abstractmethod
    def get_events(self, ticker: str | None = None, limit: int = 20) -> list[CalendarEventData]:
        """Fetch recent or upcoming calendar events."""
