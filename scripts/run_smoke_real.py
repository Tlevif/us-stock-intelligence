"""End-to-end real-data verification script (yfinance, FRED, SEC EDGAR, Nasdaq Trader + Quant Suite)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.models import AssetType  # noqa: E402
from backend.data.service import MarketDataService  # noqa: E402
from backend.quant.backtest import StrategyBacktester  # noqa: E402
from backend.quant.factors import ETFScoringModel, StockFactorModel  # noqa: E402
from backend.quant.forecasting import ReturnForecastEngine, RollingForecastValidator  # noqa: E402
from backend.quant.optimizer import CVaRPortfolioOptimizer, OptimizationConstraints  # noqa: E402
from backend.quant.regime import RuleBasedRegimeEngine  # noqa: E402
from backend.quant.risk import PortfolioRiskEngine  # noqa: E402


def main() -> None:
    md = MarketDataService()
    tickers = ["SPY", "QQQ", "IWM", "XLK", "XLF", "XLV", "XLE", "XLP", "NVDA", "AAPL", "MSFT", "TQQQ", "SOXS"]

    print("1. Fetching real Nasdaq Trader US equity & ETF directory...")
    universe = md.universe.fetch_universe()
    sec_map = {s.ticker: s for s in universe}
    print(f"   Loaded {len(universe)} US listings. TQQQ type={sec_map['TQQQ'].asset_type}, SOXS multiple={sec_map['SOXS'].leveraged_multiple}")

    print("2. Fetching real delayed OHLCV bars via yfinance...")
    panel, qualities = md.get_price_dataframe(tickers, lookback_days=380, db=None)
    assert not panel.empty and len(panel) >= 150, f"Insufficient bars: {panel.shape}"
    print(f"   Loaded price panel shape={panel.shape}, latest_date={panel.index[-1].date().isoformat()}")
    for t in ("SPY", "NVDA", "TQQQ"):
        assert qualities[t].is_delayed is True
        print(f"   Quality[{t}]: score={qualities[t].quality_score}, delayed={qualities[t].is_delayed}, latest={qualities[t].latest_data_date}")

    print("3. Fetching real FRED macro indicators...")
    macro_latest = {}
    for sid in ("DGS10", "DGS2", "T10Y2Y", "FEDFUNDS", "BAMLH0A0HYM2", "VIXCLS"):
        series, _ = md.get_macro_series(sid, db=None)
        assert len(series.points) > 10, f"Empty FRED series {sid}"
        pt = series.points[-1]
        macro_latest[sid] = {"value": pt.value, "date": pt.observation_date.isoformat()}
        print(f"   FRED[{sid}]: {pt.value} on {pt.observation_date.isoformat()}")

    print("4. Fetching real SEC EDGAR XBRL fundamentals (AAPL)...")
    fin_aapl = md.sec.get_financial_metrics("AAPL")
    assert fin_aapl.revenue and fin_aapl.revenue > 0
    print(f"   SEC[AAPL]: rev=${fin_aapl.revenue:,.0f}, op_margin={fin_aapl.operating_margin:.2%}, period={fin_aapl.as_of_date}")

    print("5. Running Cross-Sectional Stock & ETF Factor Models...")
    stocks = [t for t in ("NVDA", "AAPL", "MSFT") if t in panel.columns]
    etfs = [t for t in ("SPY", "QQQ", "IWM", "TQQQ", "SOXS") if t in panel.columns]
    stock_scores = StockFactorModel().score_universe(panel[stocks], fundamentals={"AAPL": fin_aapl}, spy_series=panel["SPY"])
    etf_scores = ETFScoringModel().score_universe(panel[etfs], securities=sec_map, spy_series=panel["SPY"])
    print("   Stock Scores:", [(r.ticker, r.composite_score) for r in stock_scores])
    print("   ETF Scores:", [(r.ticker, r.composite_score, r.leveraged_multiple) for r in etf_scores])

    print("6. Running 5d/20d/60d Forecasts + Walk-Forward OOS Check (NVDA)...")
    fcs = ReturnForecastEngine().forecast_horizons("NVDA", panel["NVDA"].dropna())
    for fc in fcs:
        assert math.isfinite(fc.expected_return) and math.isfinite(fc.volatility_ewma)
        print(f"   NVDA {fc.horizon_days}d: E[R]={fc.expected_return:+.2%}, CI=[{fc.prediction_interval_low:+.2%}, {fc.prediction_interval_high:+.2%}], EWMA={fc.volatility_ewma:.2%}, GARCH={fc.volatility_garch:.2%}")
    oos = RollingForecastValidator().evaluate("NVDA", panel["NVDA"].dropna(), horizon_days=20, min_train_days=100, step_days=10)
    print(f"   NVDA 20d OOS (n={oos.n_observations}): MAE={oos.mae:.2%}, RMSE={oos.rmse:.2%}, DirAcc={oos.directional_accuracy:.1%}, Brier={oos.brier_score:.4f}")

    print("7. Running Market Regime Engine...")
    regime = RuleBasedRegimeEngine().evaluate(panel, macro_latest=macro_latest)
    print(f"   Regime: {regime.trend_regime} | {regime.volatility_regime} | {regime.risk_sentiment} (score={regime.composite_score})")

    print("8. Running Portfolio Risk & CVaR Optimization (ephemeral in-memory example)...")
    opt_tickers = ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "TQQQ"]
    last_px = {t: float(panel[t].dropna().iloc[-1]) for t in opt_tickers}
    exp_rets = {t: ReturnForecastEngine().forecast_horizons(t, panel[t].dropna(), horizons=(20,))[0].expected_return for t in opt_tickers}
    risk_rep = PortfolioRiskEngine().analyze(
        weights={"NVDA": 0.4, "AAPL": 0.3, "TQQQ": 0.2},
        price_panel=panel,
        total_equity=20_000.0,
        cash_ratio=0.10,
        sectors={"NVDA": "Technology", "AAPL": "Technology", "TQQQ": "Broad Tech"},
        leveraged_multiples={"TQQQ": 3.0},
    )
    print(f"   Sample Risk: level={risk_rep.risk_level}, vol={risk_rep.historical_volatility_ann:.2%}, 20d_CVaR={risk_rep.cvar_95_horizon:.2%}, lev_drag={risk_rep.estimated_leveraged_drag_20d:.4%}")

    opt_res = CVaRPortfolioOptimizer().optimize(
        expected_returns_horizon=exp_rets,
        price_panel=panel[opt_tickers],
        current_shares={"NVDA": 20, "AAPL": 15, "TQQQ": 20},
        current_prices=last_px,
        cash_balance=5000.0,
        constraints=OptimizationConstraints(allow_fractional_shares=False),
        sectors={t: (sec_map[t].sector or "Technology") if t in sec_map else "Technology" for t in opt_tickers},
        leveraged_multiples={t: sec_map[t].leveraged_multiple if t in sec_map else 1.0 for t in opt_tickers},
        inverse_flags={t: (sec_map[t].asset_type == AssetType.INVERSE_ETF.value) if t in sec_map else False for t in opt_tickers},
    )
    print(f"   Optimizer Decision: {opt_res.action_summary} | exec_cash={opt_res.executable_cash_ratio:.1%} | tx_cost=${opt_res.estimated_tx_cost_dollars:.2f}")

    print("9. Running Walk-Forward Backtest on real prices...")
    bt = StrategyBacktester().run_walk_forward(panel[["SPY", "QQQ", "NVDA", "AAPL", "MSFT"]], warmup_days=80, rebalance_every_days=20)
    print(f"   Backtest ({bt.start_date} -> {bt.end_date}): CAGR={bt.metrics.cagr:+.2%}, Sharpe={bt.metrics.sharpe:.2f}, MaxDD={bt.metrics.max_drawdown:.2%}")
    print("REAL-DATA SMOKE VERIFICATION PASSED!")


if __name__ == "__main__":
    main()
