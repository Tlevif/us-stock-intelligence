"""Market, Scanner, Quant, Strategy, Research, Events, and Backtest FastAPI endpoints."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import (
    get_event_engine,
    get_market_data_service,
    get_portfolio_service,
    get_research_service,
    get_scanner_service,
    get_strategy_service,
)
from backend.data.service import MarketDataService
from backend.decision.strategy_report import StrategyReportService
from backend.events.engine import EventEngine
from backend.portfolio.service import PortfolioService
from backend.quant.backtest import StrategyBacktester
from backend.quant.factors import StockFactorModel
from backend.quant.forecasting import ReturnForecastEngine, RollingForecastValidator
from backend.quant.model_registry import ModelRegistryService
from backend.quant.regime import RuleBasedRegimeEngine
from backend.quant.risk import PortfolioRiskEngine
from backend.research.service import ResearchService
from backend.scanner.service import MarketScannerService
from backend.schemas.api_models import (
    BacktestRunRequest,
    EventScanRequest,
    ScannerRequest,
    StrategyGenerateRequest,
)
from config.settings import DEFAULT_INVESTMENT_PARAMS
from database.base import get_db
from database.models import BacktestRun, ResearchReport, StrategyReport, UserSetting

market_router = APIRouter(prefix="/market", tags=["Market & Macro"])
scanner_router = APIRouter(prefix="/scanner", tags=["Market Scanner"])
quant_router = APIRouter(prefix="/quant", tags=["Quantitative Models"])
strategy_router = APIRouter(prefix="/strategy", tags=["Strategy"])
research_router = APIRouter(prefix="/research", tags=["Research"])
events_router = APIRouter(prefix="/events", tags=["Event Center"])
backtest_router = APIRouter(prefix="/backtest", tags=["Backtesting"])


# ------------------------------------------------------------------
# Market & Macro
# ------------------------------------------------------------------
@market_router.get("/providers")
def list_providers(market_data: MarketDataService = Depends(get_market_data_service)) -> list[dict[str, Any]]:
    return [m.model_dump() for m in market_data.list_provider_metadata()]


@market_router.get("/quote/{ticker}")
def get_quote(
    ticker: str,
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    try:
        q, q_rep = market_data.get_quote(ticker)
        return {"quote": q.model_dump(mode="json"), "quality": q_rep.model_dump(mode="json")}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@market_router.get("/bars/{ticker}")
def get_bars(
    ticker: str,
    days: int = Query(default=180, ge=5, le=2000),
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    end_d = datetime.now(UTC).date()
    start_d = end_d - timedelta(days=days)
    try:
        bars, q_rep = market_data.get_historical_bars(ticker, start_d, end_d, db=db)
        return {
            "ticker": ticker.upper(),
            "count": len(bars),
            "quality": q_rep.model_dump(mode="json"),
            "bars": [b.model_dump(mode="json") for b in bars],
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@market_router.get("/macro/{series_id}")
def get_macro(
    series_id: str,
    limit: int = Query(default=120, ge=1, le=2000),
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    try:
        series, q_rep = market_data.get_macro_series(series_id, db=db)
        payload = series.model_dump(mode="json")
        payload["points"] = payload["points"][-limit:]
        return {"series": payload, "quality": q_rep.model_dump(mode="json")}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@market_router.get("/regime")
def get_market_regime(
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    tickers = ["SPY", "QQQ", "IWM", "XLK", "XLF", "XLV", "XLE", "XLY", "XLP", "XLI", "XLU"]
    panel, _ = market_data.get_price_dataframe(tickers, lookback_days=320, db=db)
    macro_latest: dict[str, dict[str, Any]] = {}
    for sid in ("DGS10", "DGS2", "T10Y2Y", "FEDFUNDS", "BAMLH0A0HYM2", "VIXCLS"):
        try:
            s, _ = market_data.get_macro_series(sid, db=db)
            if s.points:
                macro_latest[sid] = {
                    "value": s.points[-1].value,
                    "date": s.points[-1].observation_date.isoformat(),
                }
        except Exception:
            continue

    regime = RuleBasedRegimeEngine().evaluate(panel, macro_latest=macro_latest)
    return asdict(regime)


# ------------------------------------------------------------------
# Market Scanner
# ------------------------------------------------------------------
@scanner_router.post("/sync-universe")
def sync_universe(
    max_rows: int | None = Query(default=None, ge=10),
    db: Session = Depends(get_db),
    scanner: MarketScannerService = Depends(get_scanner_service),
) -> dict[str, Any]:
    try:
        return scanner.sync_universe(db, max_rows=max_rows)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@scanner_router.get("/securities")
def list_securities(
    asset_type: str | None = None,
    sector: str | None = None,
    limit: int = Query(default=200, ge=1, le=2000),
    db: Session = Depends(get_db),
    scanner: MarketScannerService = Depends(get_scanner_service),
) -> list[dict[str, Any]]:
    rows = scanner.list_securities(
        db,
        asset_types=[asset_type] if asset_type else None,
        sector=sector,
        limit=limit,
    )
    return [
        {
            "ticker": r.ticker,
            "company_name": r.company_name,
            "exchange": r.exchange,
            "asset_type": r.asset_type,
            "sector": r.sector,
            "leveraged_multiple": r.leveraged_multiple,
            "inverse_flag": r.inverse_flag,
        }
        for r in rows
    ]


@scanner_router.post("/scan")
def run_market_scan(
    req: ScannerRequest,
    db: Session = Depends(get_db),
    scanner: MarketScannerService = Depends(get_scanner_service),
) -> dict[str, Any]:
    setting = db.execute(select(UserSetting).where(UserSetting.scope == "global")).scalar_one_or_none()
    themes = (
        setting.params.get("watchlist_themes")
        if (setting and isinstance(setting.params, dict))
        else DEFAULT_INVESTMENT_PARAMS["watchlist_themes"]
    )
    return scanner.scan_market(
        db,
        candidate_pool_size=req.candidate_pool_size,
        tickers=req.tickers,
        sector=req.sector,
        asset_types=req.asset_types,
        include_leveraged=req.include_leveraged,
        min_score=req.min_score,
        max_volatility=req.max_volatility,
        min_dollar_volume=req.min_dollar_volume,
        watchlist_themes=themes,
        horizon_days=req.horizon_days,
    )


# ------------------------------------------------------------------
# Quantitative Models
# ------------------------------------------------------------------
@quant_router.get("/factors/{ticker}")
def get_ticker_factors(
    ticker: str,
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    sym = ticker.strip().upper()
    panel, _ = market_data.get_price_dataframe(["SPY", "QQQ", sym], lookback_days=360, db=db)
    if sym not in panel.columns:
        raise HTTPException(status_code=404, detail=f"No price series for {sym}.")
    fin = market_data.get_financial_metrics(sym)
    scores = StockFactorModel().score_universe(
        panel[[sym]], fundamentals={sym: fin}, spy_series=panel.get("SPY")
    )
    return asdict(scores[0]) if scores else {}


@quant_router.get("/forecasts/{ticker}")
def get_ticker_forecasts(
    ticker: str,
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    sym = ticker.strip().upper()
    bars, q_rep = market_data.get_historical_bars(sym, db=db)
    if not bars:
        raise HTTPException(status_code=404, detail=f"No historical bars for {sym}.")
    series = pd.Series({pd.Timestamp(b.bar_date): b.adj_close for b in bars}).sort_index()
    fcs = ReturnForecastEngine().forecast_horizons(
        sym, series, horizons=(5, 20, 60), data_quality_score=q_rep.quality_score
    )
    return {"ticker": sym, "quality": q_rep.model_dump(mode="json"), "forecasts": [asdict(f) for f in fcs]}


@quant_router.get("/forecasts/{ticker}/oos")
def get_ticker_forecast_oos(
    ticker: str,
    horizon_days: int = Query(default=20),
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    sym = ticker.strip().upper()
    end_d = datetime.now(UTC).date()
    start_d = end_d - timedelta(days=500)
    bars, _ = market_data.get_historical_bars(sym, start_d, end_d, db=db)
    if not bars:
        raise HTTPException(status_code=404, detail=f"No historical bars for {sym}.")
    series = pd.Series({pd.Timestamp(b.bar_date): b.adj_close for b in bars}).sort_index()
    metrics = RollingForecastValidator().evaluate(sym, series, horizon_days=horizon_days)
    return asdict(metrics)


@quant_router.get("/risk/{account_id}")
def get_account_risk(
    account_id: int,
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
    portfolio_svc: PortfolioService = Depends(get_portfolio_service),
) -> dict[str, Any]:
    val = portfolio_svc.compute_portfolio_valuation(db, account_id)
    if not val["has_confirmed_snapshot"]:
        raise HTTPException(status_code=404, detail=f"Account {account_id} has no confirmed snapshot.")
    tickers = ["SPY", *[p["ticker"] for p in val["positions"]]]
    panel, _ = market_data.get_price_dataframe(tickers, lookback_days=320, db=db)
    weights = {p["ticker"]: p["weight"] for p in val["positions"]}
    sectors = {p["ticker"]: p["sector"] for p in val["positions"]}
    levs = {p["ticker"]: p["leveraged_multiple"] for p in val["positions"]}
    invs = {p["ticker"]: p["inverse_flag"] for p in val["positions"]}
    report = PortfolioRiskEngine().analyze(
        weights=weights,
        price_panel=panel,
        total_equity=val["total_equity"],
        cash_ratio=val["cash_ratio"],
        sectors=sectors,
        leveraged_multiples=levs,
        inverse_flags=invs,
    )
    return asdict(report)


@quant_router.get("/models")
def list_registered_models(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = ModelRegistryService().list_models(db)
    return [
        {
            "id": r.id,
            "model_name": r.model_name,
            "version": r.version,
            "model_type": r.model_type,
            "oos_metrics": r.oos_metrics,
            "is_active": r.is_active,
            "trained_at": r.trained_at.isoformat(),
            "last_validated_at": r.last_validated_at.isoformat() if r.last_validated_at else None,
        }
        for r in rows
    ]


# ------------------------------------------------------------------
# Strategy Reports
# ------------------------------------------------------------------
@strategy_router.post("/generate/{account_id}")
def generate_strategy(
    account_id: int,
    req: StrategyGenerateRequest | None = None,
    db: Session = Depends(get_db),
    strategy_svc: StrategyReportService = Depends(get_strategy_service),
) -> dict[str, Any]:
    body = req or StrategyGenerateRequest()
    try:
        return strategy_svc.generate_strategy_report(
            db,
            account_id=account_id,
            candidate_tickers=body.candidate_tickers,
            persist=body.persist,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@strategy_router.get("/reports")
def list_strategy_reports(
    account_id: int | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    strategy_svc: StrategyReportService = Depends(get_strategy_service),
) -> list[dict[str, Any]]:
    rows = strategy_svc.list_reports(db, account_id=account_id, limit=limit)
    return [
        {
            "id": r.id,
            "account_id": r.account_id,
            "snapshot_id": r.snapshot_id,
            "action_summary": r.action_summary,
            "model_version": r.model_version,
            "data_timestamp": r.data_timestamp.isoformat(),
            "analysis_timestamp": r.analysis_timestamp.isoformat(),
            "report_payload": r.report_payload,
        }
        for r in rows
    ]


@strategy_router.get("/reports/{report_id}")
def get_strategy_report(report_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.get(StrategyReport, report_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"StrategyReport {report_id} not found.")
    return row.report_payload


# ------------------------------------------------------------------
# Research Reports
# ------------------------------------------------------------------
@research_router.post("/ticker/{ticker}")
def generate_research(
    ticker: str,
    db: Session = Depends(get_db),
    research_svc: ResearchService = Depends(get_research_service),
) -> dict[str, Any]:
    try:
        return research_svc.generate_ticker_research(db, ticker=ticker, persist=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@research_router.get("/reports")
def list_research_reports(
    subject: str | None = None,
    limit: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
    research_svc: ResearchService = Depends(get_research_service),
) -> list[dict[str, Any]]:
    rows = research_svc.list_reports(db, subject=subject, limit=limit)
    return [
        {
            "id": r.id,
            "subject": r.subject,
            "report_scope": r.report_scope,
            "mode": r.mode,
            "model_version": r.model_version,
            "data_timestamp": r.data_timestamp.isoformat(),
            "conclusion": r.conclusion,
            "report_payload": r.report_payload,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@research_router.get("/reports/{report_id}")
def get_research_report(report_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.get(ResearchReport, report_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"ResearchReport {report_id} not found.")
    return row.report_payload


# ------------------------------------------------------------------
# Events
# ------------------------------------------------------------------
@events_router.get("")
def list_events(
    severity: str | None = None,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    engine: EventEngine = Depends(get_event_engine),
) -> list[dict[str, Any]]:
    rows = engine.list_events(db, severity=severity, status=status_filter, limit=limit)
    return [
        {
            "id": r.id,
            "event_key": r.event_key,
            "event_type": r.event_type,
            "severity": r.severity,
            "title": r.title,
            "summary": r.summary,
            "affected_assets": r.affected_assets,
            "source": r.source,
            "status": r.status,
            "occurrence_count": r.occurrence_count,
            "retry_count": r.retry_count,
            "last_error": r.last_error,
            "detected_at": r.detected_at.isoformat(),
            "last_seen_at": r.last_seen_at.isoformat(),
            "processed_at": r.processed_at.isoformat() if r.processed_at else None,
        }
        for r in rows
    ]


@events_router.post("/scan")
def trigger_event_scan(
    req: EventScanRequest | None = None,
    db: Session = Depends(get_db),
    engine: EventEngine = Depends(get_event_engine),
) -> dict[str, Any]:
    body = req or EventScanRequest()
    events = engine.scan_for_events(db, account_id=body.account_id, extra_tickers=body.extra_tickers)
    processed: list[dict[str, Any]] = []
    if body.auto_process_p0:
        for ev in events:
            if ev.severity == "P0" and ev.status == "NEW":
                try:
                    processed.append(engine.process_event(db, ev.id, account_id=body.account_id))
                except Exception:
                    continue
    return {
        "detected_count": len(events),
        "processed_p0_count": len(processed),
        "events": [{"id": e.id, "severity": e.severity, "title": e.title, "status": e.status} for e in events],
    }


@events_router.post("/{event_id}/process")
def process_event_pipeline(
    event_id: int,
    account_id: int | None = None,
    db: Session = Depends(get_db),
    engine: EventEngine = Depends(get_event_engine),
) -> dict[str, Any]:
    try:
        return engine.process_event(db, event_id=event_id, account_id=account_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@events_router.get("/{event_id}/logs")
def get_event_logs(
    event_id: int,
    db: Session = Depends(get_db),
    engine: EventEngine = Depends(get_event_engine),
) -> list[dict[str, Any]]:
    logs = engine.get_execution_logs(db, event_id)
    return [
        {
            "step_number": lg.step_number,
            "step_name": lg.step_name,
            "status": lg.status,
            "details": lg.details,
            "executed_at": lg.executed_at.isoformat(),
        }
        for lg in logs
    ]


# ------------------------------------------------------------------
# Backtesting
# ------------------------------------------------------------------
@backtest_router.post("/run")
def run_backtest(
    req: BacktestRunRequest,
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    panel, _ = market_data.get_price_dataframe(req.tickers, lookback_days=req.lookback_days, db=db)
    if panel.empty:
        raise HTTPException(status_code=400, detail="No price data available for backtest universe.")

    prev_run = db.execute(
        select(BacktestRun)
        .where(BacktestRun.strategy_name == req.strategy_name)
        .order_by(BacktestRun.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()
    prev_metrics = prev_run.metrics if prev_run else None

    try:
        res = StrategyBacktester().run_walk_forward(
            price_panel=panel,
            strategy_name=req.strategy_name,
            rebalance_every_days=req.rebalance_every_days,
            warmup_days=req.warmup_days,
            transaction_cost_bps=req.transaction_cost_bps,
            slippage_bps=req.slippage_bps,
            min_cash_ratio=req.min_cash_ratio,
            max_single_weight=req.max_single_weight,
            previous_metrics=prev_metrics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    row = BacktestRun(
        strategy_name=res.strategy_name,
        model_version=res.model_version,
        start_date=res.start_date if isinstance(res.start_date, date) else date.today(),
        end_date=res.end_date if isinstance(res.end_date, date) else date.today(),
        parameters=req.model_dump(),
        metrics=asdict(res.metrics),
        benchmarks={k: asdict(v) for k, v in res.benchmarks.items()},
        delta_vs_previous=res.delta_vs_previous,
        equity_curve=res.equity_curve,
        warnings=res.warnings,
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return {
        "id": row.id,
        "strategy_name": row.strategy_name,
        "model_version": row.model_version,
        "start_date": row.start_date.isoformat(),
        "end_date": row.end_date.isoformat(),
        "metrics": row.metrics,
        "benchmarks": row.benchmarks,
        "delta_vs_previous": row.delta_vs_previous,
        "equity_curve": row.equity_curve,
        "warnings": row.warnings,
    }


@backtest_router.get("/runs")
def list_backtest_runs(limit: int = Query(default=20, ge=1, le=100), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.execute(select(BacktestRun).order_by(BacktestRun.created_at.desc()).limit(limit)).scalars().all()
    return [
        {
            "id": r.id,
            "strategy_name": r.strategy_name,
            "model_version": r.model_version,
            "start_date": r.start_date.isoformat(),
            "end_date": r.end_date.isoformat(),
            "metrics": r.metrics,
            "benchmarks": r.benchmarks,
            "delta_vs_previous": r.delta_vs_previous,
            "warnings": r.warnings,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@backtest_router.get("/runs/{run_id}")
def get_backtest_run(run_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    r = db.get(BacktestRun, run_id)
    if r is None:
        raise HTTPException(status_code=404, detail=f"BacktestRun {run_id} not found.")
    return {
        "id": r.id,
        "strategy_name": r.strategy_name,
        "model_version": r.model_version,
        "start_date": r.start_date.isoformat(),
        "end_date": r.end_date.isoformat(),
        "parameters": r.parameters,
        "metrics": r.metrics,
        "benchmarks": r.benchmarks,
        "delta_vs_previous": r.delta_vs_previous,
        "equity_curve": r.equity_curve,
        "warnings": r.warnings,
        "created_at": r.created_at.isoformat(),
    }
