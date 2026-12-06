"""Yahoo Finance provider adapter for delayed US market data, info, and news."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import yfinance as yf

from backend.data.cache import TokenBucketRateLimiter, retry_with_backoff
from backend.data.interfaces import (
    EventCalendarProvider,
    FinancialDataProvider,
    MarketDataProvider,
    NewsDataProvider,
    ProviderError,
)
from backend.data.models import (
    CalendarEventData,
    FinancialMetrics,
    NewsItemData,
    PriceBarData,
    ProviderMetadata,
    QuoteData,
)
from config.logging import get_logger

logger = get_logger(__name__)


class YFinanceProvider(
    MarketDataProvider,
    FinancialDataProvider,
    NewsDataProvider,
    EventCalendarProvider,
):
    """Provider adapter wrapping yfinance (explicitly delayed research feed)."""

    def __init__(self, rate_per_second: float = 2.0) -> None:
        self._limiter = TokenBucketRateLimiter(rate_per_second=rate_per_second, capacity=4.0)

    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="yfinance",
            interfaces=[
                "MarketDataProvider",
                "FinancialDataProvider",
                "NewsDataProvider",
                "EventCalendarProvider",
            ],
            coverage="US Equities, ETFs, Index ETFs, Leveraged/Inverse ETFs, VIX",
            latency="Delayed (~15 min) / EOD",
            rate_limits="Unofficial endpoint; local token-bucket throttled (~2 req/s)",
            pricing="Free",
            history_length="20+ years daily bars",
            licensing_terms="Personal research & prototyping only; not licensed for commercial redistribution",
            configured=True,
            requires_api_key=False,
        )

    @staticmethod
    def _normalize_ticker(ticker: str) -> str:
        t = ticker.strip().upper()
        if t in {"^VIX", "VIX"}:
            return "^VIX"
        return t

    @staticmethod
    def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
        if isinstance(df.columns, pd.MultiIndex):
            df = df.copy()
            df.columns = [str(col[0]) for col in df.columns]
        return df

    def get_historical_bars(
        self,
        ticker: str,
        start_date: date,
        end_date: date,
        interval: str = "1d",
    ) -> list[PriceBarData]:
        symbol = self._normalize_ticker(ticker)
        canonical_ticker = ticker.strip().upper()
        # yfinance end date is exclusive
        end_plus = end_date + timedelta(days=1)

        def _fetch() -> pd.DataFrame:
            self._limiter.acquire()
            tk = yf.Ticker(symbol)
            df = tk.history(
                start=start_date.isoformat(),
                end=end_plus.isoformat(),
                interval=interval,
                auto_adjust=False,
                actions=True,
            )
            if df is None or df.empty:
                df = yf.download(
                    symbol,
                    start=start_date.isoformat(),
                    end=end_plus.isoformat(),
                    interval=interval,
                    auto_adjust=False,
                    actions=True,
                    progress=False,
                    threads=False,
                )
            return df

        try:
            raw = retry_with_backoff(_fetch, max_attempts=3, base_delay_seconds=0.8)
        except Exception as exc:
            raise ProviderError(f"yfinance historical bars failed for {symbol}: {exc}") from exc

        if raw is None or raw.empty:
            return []

        df = self._flatten_columns(raw)
        bars: list[PriceBarData] = []
        now_utc = datetime.now(UTC)

        for idx, row in df.iterrows():
            bar_dt = pd.Timestamp(idx).date()
            close_val = float(row.get("Close", 0.0) or 0.0)
            if close_val <= 0 or pd.isna(close_val):
                continue
            adj_val = float(row.get("Adj Close", close_val) or close_val)
            if pd.isna(adj_val) or adj_val <= 0:
                adj_val = close_val

            open_val = float(row.get("Open", close_val) or close_val)
            high_val = float(row.get("High", close_val) or close_val)
            low_val = float(row.get("Low", close_val) or close_val)
            vol_val = float(row.get("Volume", 0.0) or 0.0)
            div_val = float(row.get("Dividends", 0.0) or 0.0)
            split_val = float(row.get("Stock Splits", 0.0) or 0.0)

            if pd.isna(open_val) or open_val <= 0:
                open_val = close_val
            if pd.isna(high_val) or high_val <= 0:
                high_val = max(open_val, close_val)
            if pd.isna(low_val) or low_val <= 0:
                low_val = min(open_val, close_val)
            if pd.isna(vol_val):
                vol_val = 0.0
            if pd.isna(div_val):
                div_val = 0.0
            if pd.isna(split_val):
                split_val = 0.0

            bars.append(
                PriceBarData(
                    ticker=canonical_ticker,
                    bar_date=bar_dt,
                    interval=interval,
                    open=open_val,
                    high=max(high_val, low_val),
                    low=min(high_val, low_val),
                    close=close_val,
                    adj_close=adj_val,
                    volume=max(0.0, vol_val),
                    dividends=max(0.0, div_val),
                    stock_splits=max(0.0, split_val),
                    source="yfinance",
                    is_delayed=True,
                    fetched_at=now_utc,
                )
            )
        return bars

    def get_quote(self, ticker: str) -> QuoteData:
        symbol = self._normalize_ticker(ticker)
        canonical_ticker = ticker.strip().upper()

        def _fetch_quote() -> dict[str, Any]:
            self._limiter.acquire()
            tk = yf.Ticker(symbol)
            fast: dict[str, Any] = {}
            try:
                fi = tk.fast_info
                fast = {
                    "last_price": fi.get("lastPrice"),
                    "previous_close": fi.get("previousClose"),
                    "last_volume": fi.get("lastVolume"),
                    "market_cap": fi.get("marketCap"),
                    "currency": fi.get("currency") or "USD",
                }
            except Exception:
                fast = {}

            hist = tk.history(period="5d", interval="1d", auto_adjust=False)
            return {"fast": fast, "hist": hist}

        try:
            payload = retry_with_backoff(_fetch_quote, max_attempts=3, base_delay_seconds=0.8)
        except Exception as exc:
            raise ProviderError(f"yfinance quote failed for {symbol}: {exc}") from exc

        fast = payload["fast"]
        hist: pd.DataFrame = self._flatten_columns(payload["hist"])
        price = fast.get("last_price")
        prev_close = fast.get("previous_close")
        volume = fast.get("last_volume")
        data_ts = datetime.now(UTC)

        if hist is not None and not hist.empty:
            last_idx = pd.Timestamp(hist.index[-1])
            if last_idx.tzinfo is None:
                data_ts = last_idx.to_pydatetime().replace(tzinfo=UTC)
            else:
                data_ts = last_idx.tz_convert("UTC").to_pydatetime()
            if price is None or pd.isna(price):
                price = float(hist["Close"].iloc[-1])
            if (prev_close is None or pd.isna(prev_close)) and len(hist) >= 2:
                prev_close = float(hist["Close"].iloc[-2])
            if volume is None or pd.isna(volume):
                volume = float(hist["Volume"].iloc[-1])

        if price is None or float(price) <= 0:
            raise ProviderError(f"No valid quote price returned by yfinance for {canonical_ticker}")

        price_f = float(price)
        prev_f = float(prev_close) if prev_close is not None and not pd.isna(prev_close) else None
        change_pct = ((price_f - prev_f) / prev_f) if (prev_f and prev_f > 0) else None

        return QuoteData(
            ticker=canonical_ticker,
            price=round(price_f, 4),
            previous_close=round(prev_f, 4) if prev_f is not None else None,
            change_pct=round(change_pct, 6) if change_pct is not None else None,
            volume=float(volume) if volume is not None and not pd.isna(volume) else None,
            market_cap=(
                float(fast["market_cap"])
                if fast.get("market_cap") is not None and not pd.isna(fast["market_cap"])
                else None
            ),
            currency=str(fast.get("currency") or "USD"),
            source="yfinance",
            is_delayed=True,
            data_timestamp=data_ts,
            warnings=["Delayed feed via yfinance (~15m / EOD)."],
        )

    def get_financial_metrics(self, ticker: str) -> FinancialMetrics:
        symbol = self._normalize_ticker(ticker)
        canonical_ticker = ticker.strip().upper()

        def _fetch_info() -> dict[str, Any]:
            self._limiter.acquire()
            tk = yf.Ticker(symbol)
            return dict(tk.info or {})

        try:
            info = retry_with_backoff(_fetch_info, max_attempts=2, base_delay_seconds=0.8)
        except Exception as exc:
            raise ProviderError(f"yfinance info failed for {symbol}: {exc}") from exc

        market_cap = _safe_float(info.get("marketCap"))
        fcf = _safe_float(info.get("freeCashflow"))
        fcf_yield = (fcf / market_cap) if (fcf is not None and market_cap and market_cap > 0) else None
        revenue = _safe_float(info.get("totalRevenue"))
        fcf_margin = (fcf / revenue) if (fcf is not None and revenue and revenue > 0) else None
        debt_to_equity = _safe_float(info.get("debtToEquity"))
        if debt_to_equity is not None and debt_to_equity > 10:
            # Yahoo reports debtToEquity as percentage (e.g., 145.0 == 1.45)
            debt_to_equity = debt_to_equity / 100.0

        return FinancialMetrics(
            ticker=canonical_ticker,
            as_of_date=datetime.now(UTC).date(),
            revenue=revenue,
            operating_margin=_safe_float(info.get("operatingMargins")),
            free_cash_flow=fcf,
            fcf_margin=fcf_margin,
            roic=_safe_float(info.get("returnOnEquity")),
            debt_to_equity=debt_to_equity,
            revenue_growth_yoy=_safe_float(info.get("revenueGrowth")),
            eps_growth_yoy=_safe_float(info.get("earningsGrowth")),
            pe_ratio=_safe_float(info.get("trailingPE")) or _safe_float(info.get("forwardPE")),
            ps_ratio=_safe_float(info.get("priceToSalesTrailing12Months")),
            fcf_yield=fcf_yield,
            market_cap=market_cap,
            sector=info.get("sector"),
            industry=info.get("industry"),
            source="yfinance",
        )

    def get_company_news(self, ticker: str, limit: int = 20) -> list[NewsItemData]:
        symbol = self._normalize_ticker(ticker)
        canonical_ticker = ticker.strip().upper()

        def _fetch_news() -> list[dict[str, Any]]:
            self._limiter.acquire()
            tk = yf.Ticker(symbol)
            return list(tk.news or [])

        try:
            raw_news = retry_with_backoff(_fetch_news, max_attempts=2, base_delay_seconds=0.6)
        except Exception as exc:
            logger.warning("yfinance news unavailable for %s: %s", symbol, exc)
            return []

        items: list[NewsItemData] = []
        for entry in raw_news[:limit]:
            content = entry.get("content") if isinstance(entry.get("content"), dict) else entry
            title = str(content.get("title") or "").strip()
            if not title:
                continue
            pub_raw = content.get("pubDate") or content.get("providerPublishTime")
            published_at = _parse_timestamp(pub_raw)
            provider_obj = content.get("provider")
            if isinstance(provider_obj, dict):
                publisher = str(provider_obj.get("displayName") or "Yahoo Finance")
            else:
                publisher = str(content.get("publisher") or "Yahoo Finance")

            url_obj = content.get("canonicalUrl") or content.get("clickThroughUrl")
            if isinstance(url_obj, dict):
                url = url_obj.get("url")
            else:
                url = content.get("link")

            summary = content.get("summary") or content.get("description")
            items.append(
                NewsItemData(
                    title=title,
                    publisher=publisher,
                    url=str(url) if url else None,
                    published_at=published_at,
                    summary=str(summary) if summary else None,
                    related_tickers=[canonical_ticker],
                    source="yfinance",
                )
            )
        return items

    def get_events(self, ticker: str | None = None, limit: int = 20) -> list[CalendarEventData]:
        if not ticker:
            return []
        symbol = self._normalize_ticker(ticker)
        canonical_ticker = ticker.strip().upper()
        events: list[CalendarEventData] = []
        try:
            self._limiter.acquire()
            tk = yf.Ticker(symbol)
            cal = tk.calendar
            if isinstance(cal, dict):
                edates = cal.get("Earnings Date")
                if isinstance(edates, list) and edates:
                    first = pd.Timestamp(edates[0]).to_pydatetime()
                    if first.tzinfo is None:
                        first = first.replace(tzinfo=UTC)
                    events.append(
                        CalendarEventData(
                            ticker=canonical_ticker,
                            event_type="EARNINGS",
                            title=f"{canonical_ticker} Upcoming Earnings",
                            event_date=first,
                            source="yfinance",
                            details={"raw_calendar": {k: str(v) for k, v in cal.items()}},
                        )
                    )
        except Exception as exc:
            logger.debug("yfinance calendar lookup failed for %s: %s", symbol, exc)
        return events[:limit]


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if pd.isna(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _parse_timestamp(raw: Any) -> datetime:
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(float(raw), tz=UTC)
    if isinstance(raw, str):
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            pass
    return datetime.now(UTC)
