"""Data provider registry and unified MarketDataService with DB/cache persistence."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.data.cache import CacheBackend
from backend.data.interfaces import ProviderError, ProviderNotConfiguredError
from backend.data.models import (
    CalendarEventData,
    DataQualityReport,
    FinancialMetrics,
    MacroPoint,
    MacroSeriesData,
    NewsItemData,
    PriceBarData,
    ProviderMetadata,
    QuoteData,
)
from backend.data.providers.finnhub_provider import FinnhubProvider
from backend.data.providers.fmp_provider import FMPProvider
from backend.data.providers.fred_provider import FRED_SERIES_CATALOG, FredMacroProvider
from backend.data.providers.nasdaq_universe import NasdaqUniverseProvider
from backend.data.providers.polygon_provider import PolygonProvider
from backend.data.providers.sec_edgar_provider import SecEdgarProvider
from backend.data.providers.yfinance_provider import YFinanceProvider
from backend.data.quality import (
    assess_macro_quality,
    assess_price_series_quality,
    assess_quote_quality,
)
from config.logging import get_logger
from config.settings import AppSettings, get_settings
from database.models import MacroObservation, PriceBar

logger = get_logger(__name__)


class MarketDataService:
    """Unified facade combining cache, PostgreSQL storage, provider fallback, and quality audit."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        cache: CacheBackend | None = None,
        yf_provider: YFinanceProvider | None = None,
        sec_provider: SecEdgarProvider | None = None,
        fred_provider: FredMacroProvider | None = None,
        polygon_provider: PolygonProvider | None = None,
        fmp_provider: FMPProvider | None = None,
        finnhub_provider: FinnhubProvider | None = None,
        universe_provider: NasdaqUniverseProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.cache = cache or CacheBackend(self.settings.redis_url)
        self.yf = yf_provider or YFinanceProvider()
        self.sec = sec_provider or SecEdgarProvider(user_agent=self.settings.sec_edgar_user_agent)
        self.fred = fred_provider or FredMacroProvider()
        self.polygon = polygon_provider or PolygonProvider(api_key=self.settings.polygon_api_key)
        self.fmp = fmp_provider or FMPProvider(api_key=self.settings.fmp_api_key)
        self.finnhub = finnhub_provider or FinnhubProvider(api_key=self.settings.finnhub_api_key)
        self.universe = universe_provider or NasdaqUniverseProvider()

    def list_provider_metadata(self) -> list[ProviderMetadata]:
        """Return metadata and configuration state for every registered data provider."""
        return [
            self.yf.metadata(),
            self.sec.metadata(),
            self.fred.metadata(),
            self.universe.metadata(),
            self.polygon.metadata(),
            self.fmp.metadata(),
            self.finnhub.metadata(),
        ]

    def get_historical_bars(
        self,
        ticker: str,
        start_date: date | None = None,
        end_date: date | None = None,
        interval: str = "1d",
        db: Session | None = None,
        force_refresh: bool = False,
    ) -> tuple[list[PriceBarData], DataQualityReport]:
        """Retrieve historical bars (cache/DB -> Polygon if configured -> yfinance), audited."""
        symbol = ticker.strip().upper()
        end_d = end_date or datetime.now(UTC).date()
        start_d = start_date or (end_d - timedelta(days=365))

        # 1. Check DB if not forced and fresh enough
        if db is not None and not force_refresh:
            db_bars = self._load_bars_from_db(db, symbol, start_d, end_d, interval)
            if db_bars:
                q_report = assess_price_series_quality(symbol, db_bars, reference_date=end_d)
                if not q_report.is_stale and len(db_bars) >= 5:
                    return db_bars, q_report

        # 2. Fetch from market providers (Polygon if configured -> yfinance fallback)
        bars: list[PriceBarData] = []
        if self.polygon.metadata().configured:
            try:
                bars = self.polygon.get_historical_bars(symbol, start_d, end_d, interval=interval)
            except (ProviderNotConfiguredError, ProviderError) as exc:
                logger.warning("Polygon historical fallback to yfinance for %s: %s", symbol, exc)

        if not bars:
            try:
                bars = self.yf.get_historical_bars(symbol, start_d, end_d, interval=interval)
            except ProviderError as exc:
                logger.warning("yfinance historical bars failed for %s: %s", symbol, exc)
                if db is not None:
                    db_bars = self._load_bars_from_db(db, symbol, start_d, end_d, interval)
                    if db_bars:
                        rep = assess_price_series_quality(symbol, db_bars, reference_date=end_d)
                        rep.warnings.append(f"Serving cached DB bars after upstream error: {exc}")
                        return db_bars, rep
                raise

        if db is not None and bars:
            self._persist_bars_to_db(db, bars)

        report = assess_price_series_quality(symbol, bars, reference_date=end_d)
        return bars, report

    def get_price_dataframe(
        self,
        tickers: list[str],
        lookback_days: int = 400,
        db: Session | None = None,
    ) -> tuple[pd.DataFrame, dict[str, DataQualityReport]]:
        """Build aligned adjusted-close DataFrame (index=date, columns=tickers)."""
        end_d = datetime.now(UTC).date()
        start_d = end_d - timedelta(days=lookback_days)
        series_map: dict[str, pd.Series] = {}
        qualities: dict[str, DataQualityReport] = {}

        for t in dict.fromkeys(x.strip().upper() for x in tickers if x.strip()):
            try:
                bars, q = self.get_historical_bars(t, start_d, end_d, db=db)
                qualities[t] = q
                if bars:
                    s = pd.Series(
                        {pd.Timestamp(b.bar_date): float(b.adj_close) for b in bars},
                        name=t,
                    ).sort_index()
                    series_map[t] = s
            except Exception as exc:
                logger.warning("Skipping %s in price matrix: %s", t, exc)
                qualities[t] = DataQualityReport(
                    subject=t,
                    source="unavailable",
                    is_stale=True,
                    missing_ratio=1.0,
                    quality_score=0.0,
                    warnings=[f"Fetch failed: {exc}"],
                )

        if not series_map:
            return pd.DataFrame(), qualities
        df = pd.DataFrame(series_map).sort_index()
        return df, qualities

    def get_quote(self, ticker: str, use_cache: bool = True) -> tuple[QuoteData, DataQualityReport]:
        """Fetch latest quote with caching and delayed/freshness verification."""
        symbol = ticker.strip().upper()
        cache_key = f"quote:{symbol}"
        if use_cache:
            cached = self.cache.get_json(cache_key)
            if cached is not None:
                quote = QuoteData.model_validate(cached)
                return quote, assess_quote_quality(quote)

        quote: QuoteData | None = None
        if self.polygon.metadata().configured:
            try:
                quote = self.polygon.get_quote(symbol)
            except ProviderError as exc:
                logger.warning("Polygon quote fallback for %s: %s", symbol, exc)

        if quote is None:
            quote = self.yf.get_quote(symbol)

        self.cache.set_json(cache_key, quote.model_dump(mode="json"), ttl_seconds=180)
        return quote, assess_quote_quality(quote)

    def get_financial_metrics(self, ticker: str, use_cache: bool = True) -> FinancialMetrics:
        """Fetch merged fundamentals preferring FMP/SEC EDGAR + yfinance valuation ratios."""
        symbol = ticker.strip().upper()
        cache_key = f"fin:{symbol}"
        if use_cache:
            cached = self.cache.get_json(cache_key)
            if cached is not None:
                return FinancialMetrics.model_validate(cached)

        merged: FinancialMetrics | None = None
        if self.fmp.metadata().configured:
            try:
                merged = self.fmp.get_financial_metrics(symbol)
            except ProviderError:
                merged = None

        sec_metrics: FinancialMetrics | None = None
        try:
            sec_metrics = self.sec.get_financial_metrics(symbol)
        except ProviderError:
            sec_metrics = None

        yf_metrics: FinancialMetrics | None = None
        try:
            yf_metrics = self.yf.get_financial_metrics(symbol)
        except ProviderError:
            yf_metrics = None

        if merged is None:
            merged = sec_metrics or yf_metrics
        if merged is None:
            return FinancialMetrics(
                ticker=symbol,
                source="unavailable",
                warnings=[f"No fundamental data available for {symbol}."],
            )

        # Enrich missing valuation/sector fields from yfinance or SEC
        for donor in (sec_metrics, yf_metrics):
            if donor is None or donor is merged:
                continue
            for field in (
                "revenue",
                "operating_income",
                "net_income",
                "free_cash_flow",
                "roic",
                "operating_margin",
                "fcf_margin",
                "debt_to_equity",
                "revenue_growth_yoy",
                "eps_growth_yoy",
                "pe_ratio",
                "ps_ratio",
                "fcf_yield",
                "market_cap",
                "sector",
                "industry",
            ):
                if getattr(merged, field) is None and getattr(donor, field) is not None:
                    setattr(merged, field, getattr(donor, field))

        self.cache.set_json(cache_key, merged.model_dump(mode="json"), ttl_seconds=3600)
        return merged

    def get_company_news(self, ticker: str, limit: int = 15) -> list[NewsItemData]:
        symbol = ticker.strip().upper()
        if self.finnhub.metadata().configured:
            try:
                items = self.finnhub.get_company_news(symbol, limit=limit)
                if items:
                    return items
            except ProviderError:
                pass
        return self.yf.get_company_news(symbol, limit=limit)

    def get_events(self, ticker: str, limit: int = 15) -> list[CalendarEventData]:
        symbol = ticker.strip().upper()
        events: list[CalendarEventData] = []
        if self.finnhub.metadata().configured:
            try:
                events.extend(self.finnhub.get_events(symbol, limit=limit))
            except ProviderError:
                pass
        try:
            events.extend(self.sec.get_events(symbol, limit=min(10, limit)))
        except ProviderError:
            pass
        try:
            events.extend(self.yf.get_events(symbol, limit=min(5, limit)))
        except ProviderError:
            pass
        return events[:limit]

    def get_macro_series(
        self,
        series_id: str,
        start_date: date | None = None,
        end_date: date | None = None,
        db: Session | None = None,
        force_refresh: bool = False,
    ) -> tuple[MacroSeriesData, DataQualityReport]:
        """Fetch macro series (DB cache -> FRED CSV) with freshness audit."""
        sid = series_id.strip().upper()
        cache_key = f"macro:{sid}"
        if not force_refresh:
            cached = self.cache.get_json(cache_key)
            if cached is not None:
                series = MacroSeriesData.model_validate(cached)
                return series, assess_macro_quality(series)

        try:
            series = self.fred.get_macro_series(sid, start_date=start_date, end_date=end_date)
            if db is not None and series.points:
                self._persist_macro_to_db(db, series)
            self.cache.set_json(cache_key, series.model_dump(mode="json"), ttl_seconds=3600)
            return series, assess_macro_quality(series)
        except ProviderError as exc:
            if db is not None:
                rows = (
                    db.execute(
                        select(MacroObservation)
                        .where(MacroObservation.series_id == sid)
                        .order_by(MacroObservation.observation_date.asc())
                    )
                    .scalars()
                    .all()
                )
                if rows:
                    meta = FRED_SERIES_CATALOG.get(sid, {"name": sid, "units": None, "frequency": None})
                    fallback_series = MacroSeriesData(
                        series_id=sid,
                        name=meta["name"],
                        units=meta.get("units"),
                        frequency=meta.get("frequency"),
                        points=[
                            MacroPoint(
                                series_id=sid,
                                observation_date=r.observation_date,
                                value=r.value,
                                source=r.source,
                            )
                            for r in rows
                        ],
                        warnings=[f"Using persisted DB observations after FRED error: {exc}"],
                    )
                    return fallback_series, assess_macro_quality(fallback_series)
            raise

    @staticmethod
    def _load_bars_from_db(
        db: Session,
        ticker: str,
        start_d: date,
        end_d: date,
        interval: str,
    ) -> list[PriceBarData]:
        rows = (
            db.execute(
                select(PriceBar)
                .where(
                    PriceBar.ticker == ticker,
                    PriceBar.interval == interval,
                    PriceBar.bar_date >= start_d,
                    PriceBar.bar_date <= end_d,
                )
                .order_by(PriceBar.bar_date.asc())
            )
            .scalars()
            .all()
        )
        return [
            PriceBarData(
                ticker=r.ticker,
                bar_date=r.bar_date,
                interval=r.interval,
                open=r.open,
                high=r.high,
                low=r.low,
                close=r.close,
                adj_close=r.adj_close,
                volume=r.volume,
                dividends=r.dividends,
                stock_splits=r.stock_splits,
                source=r.source,
                is_delayed=r.is_delayed,
                fetched_at=r.fetched_at,
            )
            for r in rows
        ]

    @staticmethod
    def _persist_bars_to_db(db: Session, bars: list[PriceBarData]) -> None:
        if not bars:
            return
        ticker = bars[0].ticker
        interval = bars[0].interval
        source = bars[0].source
        min_d = min(b.bar_date for b in bars)
        max_d = max(b.bar_date for b in bars)

        existing_rows = (
            db.execute(
                select(PriceBar).where(
                    PriceBar.ticker == ticker,
                    PriceBar.interval == interval,
                    PriceBar.source == source,
                    PriceBar.bar_date >= min_d,
                    PriceBar.bar_date <= max_d,
                )
            )
            .scalars()
            .all()
        )
        existing_map = {r.bar_date: r for r in existing_rows}

        for bar in bars:
            row = existing_map.get(bar.bar_date)
            if row is None:
                db.add(
                    PriceBar(
                        ticker=bar.ticker,
                        bar_date=bar.bar_date,
                        interval=bar.interval,
                        open=bar.open,
                        high=bar.high,
                        low=bar.low,
                        close=bar.close,
                        adj_close=bar.adj_close,
                        volume=bar.volume,
                        dividends=bar.dividends,
                        stock_splits=bar.stock_splits,
                        source=bar.source,
                        is_delayed=bar.is_delayed,
                        fetched_at=bar.fetched_at,
                    )
                )
            else:
                row.open = bar.open
                row.high = bar.high
                row.low = bar.low
                row.close = bar.close
                row.adj_close = bar.adj_close
                row.volume = bar.volume
                row.dividends = bar.dividends
                row.stock_splits = bar.stock_splits
                row.is_delayed = bar.is_delayed
                row.fetched_at = bar.fetched_at
        db.commit()

    @staticmethod
    def _persist_macro_to_db(db: Session, series: MacroSeriesData) -> None:
        recent_points = series.points[-1000:]
        if not recent_points:
            return
        min_d = min(p.observation_date for p in recent_points)
        existing = (
            db.execute(
                select(MacroObservation).where(
                    MacroObservation.series_id == series.series_id,
                    MacroObservation.source == series.source,
                    MacroObservation.observation_date >= min_d,
                )
            )
            .scalars()
            .all()
        )
        existing_map = {r.observation_date: r for r in existing}
        for pt in recent_points:
            row = existing_map.get(pt.observation_date)
            if row is None:
                db.add(
                    MacroObservation(
                        series_id=series.series_id,
                        observation_date=pt.observation_date,
                        value=pt.value,
                        units=series.units,
                        source=series.source,
                    )
                )
            else:
                row.value = pt.value
        db.commit()
