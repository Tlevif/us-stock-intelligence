"""Unit tests for cross-sectional stock factor model, ETF scoring, and OOS IC validation."""

from __future__ import annotations

from backend.data.models import AssetType, FinancialMetrics, SecurityInfo
from backend.quant.factors import ETFScoringModel, StockFactorModel, validate_factor_weights_oos
from tests.conftest import make_synthetic_prices


def test_stock_factor_model_sector_zscores_winsorization_and_missing_data() -> None:
    prices = make_synthetic_prices(
        tickers=["SPY", "NVDA", "AMD", "INTC", "AVGO", "AAPL", "MSFT", "JPM"],
        n_days=280,
        seed=11,
    )
    secs = {
        t: SecurityInfo(
            ticker=t,
            company_name=t,
            exchange="NASDAQ",
            asset_type=AssetType.COMMON_STOCK.value,
            sector="Technology" if t in {"NVDA", "AMD", "INTC", "AVGO", "AAPL", "MSFT"} else "Financials",
        )
        for t in prices.columns
        if t != "SPY"
    }
    fundamentals = {
        "NVDA": FinancialMetrics(
            ticker="NVDA",
            roic=0.45,
            operating_margin=0.55,
            fcf_margin=0.42,
            debt_to_equity=0.35,
            revenue_growth_yoy=0.80,
            eps_growth_yoy=0.95,
            pe_ratio=45.0,
            ps_ratio=20.0,
            fcf_yield=0.02,
            sector="Technology",
            source="test",
        ),
        "AMD": FinancialMetrics(
            ticker="AMD",
            roic=0.12,
            operating_margin=0.18,
            fcf_margin=0.14,
            debt_to_equity=0.15,
            revenue_growth_yoy=0.25,
            eps_growth_yoy=0.30,
            pe_ratio=35.0,
            ps_ratio=8.0,
            fcf_yield=0.025,
            sector="Technology",
            source="test",
        ),
        "INTC": FinancialMetrics(
            ticker="INTC",
            roic=-0.05,
            operating_margin=-0.02,
            fcf_margin=-0.04,
            debt_to_equity=0.85,
            revenue_growth_yoy=-0.10,
            eps_growth_yoy=-0.20,
            pe_ratio=None,
            ps_ratio=2.0,
            fcf_yield=-0.01,
            sector="Technology",
            source="test",
        ),
        # Extreme outlier ROIC to test winsorization
        "AVGO": FinancialMetrics(
            ticker="AVGO",
            roic=15.0,
            operating_margin=0.35,
            fcf_margin=0.40,
            debt_to_equity=1.1,
            revenue_growth_yoy=0.35,
            eps_growth_yoy=0.40,
            pe_ratio=30.0,
            ps_ratio=12.0,
            fcf_yield=0.03,
            sector="Technology",
            source="test",
        ),
        # Missing fundamentals for AAPL/MSFT/JPM to verify neutral imputation + coverage tracking
    }

    model = StockFactorModel()
    scores = model.score_universe(
        prices.drop(columns=["SPY"]),
        fundamentals=fundamentals,
        securities=secs,
        spy_series=prices["SPY"],
    )
    assert len(scores) == 7
    by_t = {r.ticker: r for r in scores}
    assert all(0.0 <= r.composite_score <= 100.0 for r in scores)
    assert by_t["NVDA"].factor_coverage > by_t["AAPL"].factor_coverage
    # Winsorization + clipping ensures no z-factor explodes beyond [-3, 3]
    assert all(-3.0 <= z <= 3.0 for z in by_t["AVGO"].z_factors.values())
    assert set(by_t["NVDA"].category_scores.keys()) == {
        "momentum",
        "trend",
        "quality",
        "growth",
        "valuation",
        "risk",
    }


def test_etf_scoring_model_and_oos_ic_validation() -> None:
    prices = make_synthetic_prices(
        tickers=["SPY", "QQQ", "XLK", "TQQQ", "SOXS"],
        n_days=280,
        seed=19,
    )
    secs = {
        "SPY": SecurityInfo(ticker="SPY", company_name="SPDR S&P 500", exchange="NYSE Arca", asset_type=AssetType.INDEX_ETF.value, avg_dollar_volume=4e10),
        "QQQ": SecurityInfo(ticker="QQQ", company_name="Invesco QQQ", exchange="NASDAQ", asset_type=AssetType.INDEX_ETF.value, avg_dollar_volume=2e10),
        "XLK": SecurityInfo(ticker="XLK", company_name="Tech Select", exchange="NYSE Arca", asset_type=AssetType.SECTOR_ETF.value, sector="Technology", avg_dollar_volume=2e9),
        "TQQQ": SecurityInfo(ticker="TQQQ", company_name="UltraPro QQQ", exchange="NASDAQ", asset_type=AssetType.LEVERAGED_ETF.value, leveraged_multiple=3.0, avg_dollar_volume=5e9),
        "SOXS": SecurityInfo(ticker="SOXS", company_name="Semiconductor Bear 3X", exchange="NYSE Arca", asset_type=AssetType.INVERSE_ETF.value, leveraged_multiple=-3.0, inverse_flag=True, avg_dollar_volume=1e9),
    }

    etf_model = ETFScoringModel()
    etf_scores = etf_model.score_universe(prices, securities=secs)
    by_t = {r.ticker: r for r in etf_scores}
    assert by_t["TQQQ"].leveraged_multiple == 3.0
    assert by_t["SOXS"].inverse_flag is True
    assert len(by_t["TQQQ"].risk_warnings) >= 1
    assert len(by_t["SOXS"].risk_warnings) >= 1
    assert by_t["SPY"].risk_warnings == []

    oos_ic = validate_factor_weights_oos(prices, horizon_days=20, rebalance_step=20, min_history=100)
    assert oos_ic.n_rebalance_dates >= 4
    assert -1.0 <= oos_ic.mean_ic <= 1.0
    assert abs(sum(oos_ic.suggested_weights.values()) - 1.0) < 0.01
