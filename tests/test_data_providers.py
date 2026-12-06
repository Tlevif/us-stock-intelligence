"""Tests for data providers, quality checks, caching, rate limiting, and fallback adapters."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from backend.data.cache import CacheBackend, TokenBucketRateLimiter, retry_with_backoff
from backend.data.interfaces import ProviderNotConfiguredError
from backend.data.models import AssetType, PriceBarData, QuoteData
from backend.data.providers.finnhub_provider import FinnhubProvider
from backend.data.providers.fmp_provider import FMPProvider
from backend.data.providers.fred_provider import FredMacroProvider
from backend.data.providers.nasdaq_universe import NasdaqUniverseProvider
from backend.data.providers.polygon_provider import PolygonProvider
from backend.data.providers.sec_edgar_provider import SecEdgarProvider
from backend.data.quality import assess_price_series_quality, assess_quote_quality


def test_price_quality_detects_staleness_gaps_and_outliers() -> None:
    start = date(2026, 1, 5)
    bars: list[PriceBarData] = []
    # Create 20 business days with a non-split 60% jump and missing days
    price = 100.0
    for i in range(25):
        d = start + timedelta(days=i)
        if d.weekday() >= 5 or i in (7, 8, 9, 10):
            continue
        if i == 15:
            price = price * 1.65  # suspicious non-split spike
        else:
            price = price * 1.003
        bars.append(
            PriceBarData(
                ticker="TEST",
                bar_date=d,
                open=price,
                high=price * 1.01,
                low=price * 0.99,
                close=price,
                adj_close=price,
                volume=1_000_000,
                source="yfinance",
                is_delayed=True,
            )
        )

    report = assess_price_series_quality("TEST", bars, reference_date=date(2026, 2, 20))
    assert report.is_delayed is True
    assert report.is_stale is True
    assert len(report.outlier_dates) == 1
    assert report.gap_days >= 1
    assert report.quality_score < 0.7


def test_quote_quality_preserves_delayed_flag() -> None:
    q = QuoteData(
        ticker="AAPL",
        price=225.0,
        source="yfinance",
        is_delayed=True,
        data_timestamp=datetime.now(UTC) - timedelta(minutes=20),
    )
    rep = assess_quote_quality(q)
    assert rep.is_delayed is True
    assert rep.is_stale is False
    assert any("delayed" in w.lower() for w in rep.warnings)


def test_cache_rate_limiter_and_retry() -> None:
    cache = CacheBackend(redis_url=None)
    cache.set_json("k1", {"a": 123}, ttl_seconds=60)
    assert cache.get_json("k1") == {"a": 123}
    assert cache.using_redis is False

    limiter = TokenBucketRateLimiter(rate_per_second=100.0, capacity=2.0)
    limiter.acquire()
    limiter.acquire()

    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise ValueError("transient")
        return "ok"

    assert retry_with_backoff(flaky, max_attempts=3, base_delay_seconds=0.01) == "ok"


def test_nasdaq_universe_parser_and_leveraged_etf_classification() -> None:
    nasdaq_sample = """Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N
NVDA|NVIDIA Corporation - Common Stock|Q|N|N|100|N|N
TQQQ|ProShares UltraPro QQQ|G|N|N|100|Y|N
FAKEW|Fake Company Warrants|G|N|N|100|N|N
TESTX|Test Issue Stock|Q|Y|N|100|N|N
File Creation Time: 1206202608:00|||||||"""

    other_sample = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N|SPY
SOXS|Direxion Daily Semiconductor Bear 3X Shares|P|SOXS|Y|100|N|SOXS
BRK.B|Berkshire Hathaway Inc. Class B|N|BRK.B|N|100|N|BRK.B
File Creation Time: 1206202608:00|||||||"""

    nasdaq = NasdaqUniverseProvider.parse_nasdaq_listed(nasdaq_sample)
    other = NasdaqUniverseProvider.parse_other_listed(other_sample)
    by_ticker = {s.ticker: s for s in [*nasdaq, *other]}

    assert "FAKEW" not in by_ticker
    assert "TESTX" not in by_ticker
    assert by_ticker["AAPL"].asset_type == AssetType.COMMON_STOCK.value
    assert by_ticker["TQQQ"].asset_type == AssetType.LEVERAGED_ETF.value
    assert by_ticker["TQQQ"].leveraged_multiple == 3.0
    assert by_ticker["SOXS"].asset_type == AssetType.INVERSE_ETF.value
    assert by_ticker["SOXS"].inverse_flag is True
    assert by_ticker["SOXS"].leveraged_multiple == -3.0
    assert by_ticker["SPY"].asset_type == AssetType.INDEX_ETF.value
    assert by_ticker["BRK.B"].exchange == "NYSE"


def test_sec_edgar_parsers() -> None:
    sample_facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2024-09-28", "filed": "2024-11-01", "val": 100.0},
                            {"form": "10-K", "fp": "FY", "end": "2025-09-27", "filed": "2025-11-01", "val": 120.0},
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2025-09-27", "filed": "2025-11-01", "val": 36.0}
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2025-09-27", "filed": "2025-11-01", "val": 40.0}]}
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2025-09-27", "filed": "2025-11-01", "val": 10.0}]}
                },
                "StockholdersEquity": {
                    "units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2025-09-27", "filed": "2025-11-01", "val": 80.0}]}
                },
                "LongTermDebt": {
                    "units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2025-09-27", "filed": "2025-11-01", "val": 20.0}]}
                },
            }
        }
    }
    metrics = SecEdgarProvider.parse_company_facts("AAPL", sample_facts)
    assert metrics.revenue == 120.0
    assert metrics.revenue_growth_yoy == pytest.approx(0.20)
    assert metrics.operating_margin == pytest.approx(0.30)
    assert metrics.free_cash_flow == pytest.approx(30.0)
    assert metrics.debt_to_equity == pytest.approx(0.25)

    subs = {
        "filings": {
            "recent": {
                "form": ["10-K", "4", "8-K"],
                "filingDate": ["2025-11-01", "2025-11-05", "2025-11-10"],
                "accessionNumber": ["001", "002", "003"],
                "primaryDocDescription": ["Annual", "Insider", "Current"],
            }
        }
    }
    events = SecEdgarProvider.parse_submissions_events("AAPL", subs)
    assert len(events) == 2
    assert events[0].event_type == "SEC_FILING"


def test_fred_csv_parser() -> None:
    csv_text = "observation_date,DGS10\n2026-12-01,4.25\n2026-12-02,.\n2026-12-03,4.31\n"
    series = FredMacroProvider.parse_fred_csv("DGS10", csv_text)
    assert len(series.points) == 2
    assert series.points[-1].value == pytest.approx(4.31)


def test_commercial_providers_unconfigured_and_mocked() -> None:
    poly_empty = PolygonProvider(api_key="")
    with pytest.raises(ProviderNotConfiguredError):
        poly_empty.get_quote("SPY")

    fmp_empty = FMPProvider(api_key="")
    with pytest.raises(ProviderNotConfiguredError):
        fmp_empty.get_financial_metrics("AAPL")

    fh_empty = FinnhubProvider(api_key="")
    with pytest.raises(ProviderNotConfiguredError):
        fh_empty.get_company_news("NVDA")

    def poly_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"results": [{"t": 1764892800000, "o": 500, "h": 505, "l": 499, "c": 504, "v": 1000000}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(poly_handler))
    poly_ok = PolygonProvider(api_key="test-key", http_client=client)
    q = poly_ok.get_quote("SPY")
    assert q.price == 504.0
    assert q.source == "polygon"
