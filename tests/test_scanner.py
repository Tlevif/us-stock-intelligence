"""Unit tests for MarketScannerService universe sync, stock/ETF separation, and theme tagging."""

from __future__ import annotations

from sqlalchemy.orm import Session

from backend.data.models import AssetType, SecurityInfo
from backend.scanner.service import MarketScannerService
from tests.conftest import make_synthetic_prices


class _FakeUniverseProvider:
    def fetch_universe(self, include_special_issues: bool = False) -> list[SecurityInfo]:
        _ = include_special_issues
        return [
            SecurityInfo(ticker="NVDA", company_name="NVIDIA Corporation", exchange="NASDAQ", asset_type=AssetType.COMMON_STOCK.value, sector="Technology"),
            SecurityInfo(ticker="AAPL", company_name="Apple Inc.", exchange="NASDAQ", asset_type=AssetType.COMMON_STOCK.value, sector="Technology"),
            SecurityInfo(ticker="JPM", company_name="JPMorgan Chase", exchange="NYSE", asset_type=AssetType.COMMON_STOCK.value, sector="Financials"),
            SecurityInfo(ticker="SPY", company_name="SPDR S&P 500 ETF", exchange="NYSE Arca", asset_type=AssetType.INDEX_ETF.value, sector="Broad Index"),
            SecurityInfo(ticker="TQQQ", company_name="ProShares UltraPro QQQ", exchange="NASDAQ", asset_type=AssetType.LEVERAGED_ETF.value, sector="Broad Tech", leveraged_multiple=3.0),
            SecurityInfo(ticker="SOXS", company_name="Direxion Daily Semiconductor Bear 3X", exchange="NYSE Arca", asset_type=AssetType.INVERSE_ETF.value, sector="Semiconductors", leveraged_multiple=-3.0, inverse_flag=True),
        ]


def test_scanner_sync_and_filtered_pool(db_session: Session) -> None:
    scanner = MarketScannerService()
    scanner.market_data.universe = _FakeUniverseProvider()  # type: ignore[assignment]

    sync_res = scanner.sync_universe(db_session)
    assert sync_res["inserted"] == 6

    prices = make_synthetic_prices(
        tickers=["SPY", "NVDA", "AAPL", "JPM", "TQQQ", "SOXS"],
        n_days=200,
        seed=15,
    )

    # Full scan including leveraged ETFs
    res_all = scanner.scan_market(
        db_session,
        candidate_pool_size=10,
        tickers=list(prices.columns),
        include_leveraged=True,
        price_panel_override=prices,
    )
    assert res_all["total_universe_evaluated"] == 6
    by_t = {c["ticker"]: c for c in res_all["candidates"]}
    assert "TQQQ" in by_t and by_t["TQQQ"]["leveraged_multiple"] == 3.0
    assert "SOXS" in by_t and by_t["SOXS"]["inverse_flag"] is True
    assert "AI" in by_t["NVDA"]["matched_themes"]
    assert len(by_t["TQQQ"]["risk_warnings"]) >= 1

    # Exclude leveraged/inverse ETFs
    res_unlev = scanner.scan_market(
        db_session,
        candidate_pool_size=10,
        tickers=list(prices.columns),
        include_leveraged=False,
        price_panel_override=prices,
    )
    unlev_tickers = {c["ticker"] for c in res_unlev["candidates"]}
    assert "TQQQ" not in unlev_tickers
    assert "SOXS" not in unlev_tickers
    assert "JPM" in unlev_tickers  # Full market not restricted to tech themes
