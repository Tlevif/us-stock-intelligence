"""Real live market, macro, SEC EDGAR, and Nasdaq Trader smoke tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backend.data.service import MarketDataService
from backend.quant.factors import ETFScoringModel, StockFactorModel
from backend.quant.forecasting import ReturnForecastEngine
from backend.quant.regime import RuleBasedRegimeEngine


@pytest.mark.real_data
def test_real_market_macro_sec_and_quant_pipeline() -> None:
    md = MarketDataService()

    # 1. Real Nasdaq Trader directory
    universe = md.universe.fetch_universe()
    by_ticker = {s.ticker: s for s in universe}
    assert len(universe) > 3000
    assert by_ticker["TQQQ"].leveraged_multiple == 3.0
    assert by_ticker["SOXS"].inverse_flag is True

    # 2. Real yfinance delayed historical bars + quote
    end_d = datetime.now(UTC).date()
    start_d = end_d - timedelta(days=380)
    bars_spy, q_spy = md.get_historical_bars("SPY", start_d, end_d)
    assert len(bars_spy) >= 200
    assert q_spy.is_delayed is True
    assert q_spy.quality_score > 0.7

    quote_nvda, _ = md.get_quote("NVDA", use_cache=False)
    assert quote_nvda.price > 0
    assert quote_nvda.is_delayed is True

    # 3. Real FRED macro indicators
    dgs10, _ = md.get_macro_series("DGS10")
    vix, _ = md.get_macro_series("VIXCLS")
    assert len(dgs10.points) > 100
    assert len(vix.points) > 100

    # 4. Real SEC EDGAR XBRL fundamentals
    sec_aapl = md.sec.get_financial_metrics("AAPL")
    assert sec_aapl.revenue is not None and sec_aapl.revenue > 1e10

    # 5. Live Quant pipeline
    panel, _ = md.get_price_dataframe(["SPY", "QQQ", "IWM", "NVDA", "AAPL", "TQQQ", "SOXS"], lookback_days=380)
    assert panel.shape[0] >= 200

    stock_scores = StockFactorModel().score_universe(panel[["NVDA", "AAPL"]], fundamentals={"AAPL": sec_aapl}, spy_series=panel["SPY"])
    etf_scores = ETFScoringModel().score_universe(panel[["SPY", "QQQ", "TQQQ", "SOXS"]], securities=by_ticker, spy_series=panel["SPY"])
    assert len(stock_scores) == 2
    assert len(etf_scores) == 4

    fcs = ReturnForecastEngine().forecast_horizons("NVDA", panel["NVDA"].dropna())
    assert [f.horizon_days for f in fcs] == [5, 20, 60]

    regime = RuleBasedRegimeEngine().evaluate(
        panel,
        macro_latest={"DGS10": {"value": dgs10.points[-1].value}},
    )
    assert regime.trend_regime in {"Bull Market", "Bear Market", "Sideways Market"}
