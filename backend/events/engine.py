"""Event-Driven Engine: P0/P1/P2 detection, deduplication, retry tracking, and 9-step audit pipeline."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.ai.sanitizer import sanitize_untrusted_text
from backend.data.models import FinancialMetrics, PriceBarData
from backend.data.service import MarketDataService
from backend.portfolio.service import PortfolioService
from config.logging import get_logger
from database.models import EventExecutionLog, MarketEvent

logger = get_logger(__name__)

PIPELINE_STEPS: list[tuple[int, str]] = [
    (1, "Event Detection"),
    (2, "Event Classification"),
    (3, "Affected Assets Identification"),
    (4, "Relevant Data Retrieval"),
    (5, "AI Research"),
    (6, "Quantitative Re-evaluation"),
    (7, "Portfolio Optimization"),
    (8, "Strategy Comparison"),
    (9, "Report Generation"),
]


class EventEngine:
    """Detects, deduplicates, classifies, and executes the 9-step response pipeline."""

    def __init__(
        self,
        market_data: MarketDataService | None = None,
        portfolio_service: PortfolioService | None = None,
    ) -> None:
        self.market_data = market_data or MarketDataService()
        self.portfolio_service = portfolio_service or PortfolioService(self.market_data)

    @staticmethod
    def compute_event_key(event_type: str, primary_subject: str, bucket_date: str) -> str:
        raw = f"{event_type.upper()}::{primary_subject.upper()}::{bucket_date}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:48]

    def ingest_or_merge_event(
        self,
        db: Session,
        event_type: str,
        title: str,
        summary: str,
        affected_assets: list[str],
        source: str,
        held_tickers: set[str] | None = None,
        bucket_date: str | None = None,
        source_published_at: datetime | None = None,
        payload: dict[str, Any] | None = None,
        severity_override: str | None = None,
    ) -> tuple[MarketEvent, bool]:
        """Deduplicate/merge repeating events or insert a new MarketEvent with P0/P1/P2 severity."""
        held = {t.upper() for t in (held_tickers or set())}
        clean_assets = sorted({a.strip().upper() for a in affected_assets if a.strip()})
        primary = clean_assets[0] if clean_assets else event_type
        b_date = bucket_date or datetime.now(UTC).date().isoformat()
        ev_key = self.compute_event_key(event_type, primary, b_date)

        severity = severity_override or self.classify_severity(
            event_type=event_type,
            affected_assets=clean_assets,
            held_tickers=held,
            payload=payload or {},
        )

        existing = db.execute(
            select(MarketEvent).where(MarketEvent.event_key == ev_key)
        ).scalar_one_or_none()
        now = datetime.now(UTC)
        safe_title = sanitize_untrusted_text(title, 220) if source in {"yfinance_news", "finnhub", "web"} else title[:255]
        safe_summary = sanitize_untrusted_text(summary, 1500) if source in {"yfinance_news", "finnhub", "web"} else summary

        if existing is not None:
            merged_assets = sorted(set(existing.affected_assets or []) | set(clean_assets))
            existing.affected_assets = merged_assets
            existing.occurrence_count += 1
            existing.last_seen_at = now
            # Upgrade severity if P0 > P1 > P2
            sev_rank = {"P0": 0, "P1": 1, "P2": 2}
            if sev_rank.get(severity, 2) < sev_rank.get(existing.severity, 2):
                existing.severity = severity
            if payload:
                merged_payload = dict(existing.payload or {})
                merged_payload.update(payload)
                existing.payload = merged_payload
            db.commit()
            db.refresh(existing)
            return existing, False

        ev = MarketEvent(
            event_key=ev_key,
            event_type=event_type.upper(),
            severity=severity,
            title=safe_title[:255],
            summary=safe_summary,
            affected_assets=clean_assets,
            source=source,
            source_published_at=source_published_at,
            payload=payload or {},
            status="NEW",
            occurrence_count=1,
            detected_at=now,
            last_seen_at=now,
        )
        db.add(ev)
        db.commit()
        db.refresh(ev)
        return ev, True

    @staticmethod
    def classify_severity(
        event_type: str,
        affected_assets: list[str],
        held_tickers: set[str],
        payload: dict[str, Any],
    ) -> str:
        """Assign P0 (direct holding/fundamental shock), P1 (macro/sector), or P2 (routine)."""
        etype = event_type.upper()
        hits_holding = bool(set(affected_assets) & held_tickers)
        mag = abs(float(payload.get("daily_return", 0.0) or 0.0))

        if etype in {"PORTFOLIO_CHANGE", "HOLDING_EARNINGS"}:
            return "P0"
        if hits_holding and (
            etype in {"PRICE_ANOMALY", "VOLUME_ANOMALY", "SEC_FILING", "EARNINGS", "RISK_ALERT"}
            or mag >= 0.04
        ):
            return "P0"
        if etype in {"MACRO_SHOCK", "FED_POLICY", "YIELD_SHOCK", "VIX_SPIKE", "SECTOR_SHOCK", "SEC_FILING"}:
            return "P1"
        if hits_holding:
            return "P1"
        return "P2"

    def scan_for_events(
        self,
        db: Session,
        account_id: int | None = None,
        extra_tickers: list[str] | None = None,
        bars_override: dict[str, list[PriceBarData]] | None = None,
        macro_override: dict[str, list[float]] | None = None,
    ) -> list[MarketEvent]:
        """Run lightweight market, volume, filing, and macro anomaly scan."""
        held_tickers: set[str] = set()
        if account_id is not None:
            snap = self.portfolio_service.get_latest_confirmed_snapshot(db, account_id)
            if snap is not None:
                held_tickers = {p.ticker.upper() for p in snap.positions}

        watch_tickers = sorted(held_tickers | {"SPY", "QQQ", "IWM"} | {t.upper() for t in (extra_tickers or [])})
        detected: list[MarketEvent] = []

        # 1. Price & Volume anomaly scan
        for sym in watch_tickers:
            try:
                if bars_override and sym in bars_override:
                    bars = bars_override[sym]
                else:
                    bars, _ = self.market_data.get_historical_bars(sym, db=db)
                if len(bars) < 25:
                    continue
                ordered = sorted(bars, key=lambda b: b.bar_date)
                closes = np.array([b.adj_close for b in ordered], dtype=float)
                vols = np.array([b.volume for b in ordered], dtype=float)
                rets = np.diff(closes) / np.maximum(closes[:-1], 1e-9)
                last_ret = float(rets[-1])
                daily_vol = float(np.std(rets[-21:-1], ddof=0)) if len(rets) >= 21 else 0.015
                b_date = ordered[-1].bar_date.isoformat()

                if abs(last_ret) >= max(0.05, 3.0 * daily_vol):
                    ev, _ = self.ingest_or_merge_event(
                        db,
                        event_type="PRICE_ANOMALY",
                        title=f"{sym} unusual price move ({last_ret:+.2%})",
                        summary=f"{sym} moved {last_ret:+.2%} on {b_date} vs 20d daily sigma {daily_vol:.2%}.",
                        affected_assets=[sym],
                        source=ordered[-1].source,
                        held_tickers=held_tickers,
                        bucket_date=b_date,
                        payload={"daily_return": round(last_ret, 6), "daily_vol": round(daily_vol, 6)},
                    )
                    detected.append(ev)

                avg_vol20 = float(np.mean(vols[-21:-1])) if len(vols) >= 21 else 0.0
                if avg_vol20 > 0 and vols[-1] > 2.5 * avg_vol20:
                    ratio = float(vols[-1] / avg_vol20)
                    ev, _ = self.ingest_or_merge_event(
                        db,
                        event_type="VOLUME_ANOMALY",
                        title=f"{sym} volume surge ({ratio:.1f}x 20d avg)",
                        summary=f"{sym} trading volume reached {vols[-1]:,.0f} ({ratio:.1f}x trailing 20d average).",
                        affected_assets=[sym],
                        source=ordered[-1].source,
                        held_tickers=held_tickers,
                        bucket_date=b_date,
                        payload={"volume_ratio": round(ratio, 2), "daily_return": round(last_ret, 6)},
                    )
                    detected.append(ev)
            except Exception as exc:
                logger.debug("Price/volume event check skipped for %s: %s", sym, exc)

        # 2. Macro shock detection (VIX / 10Y yield / HY OAS)
        macro_checks = macro_override or {}
        if not macro_checks:
            for sid in ("VIXCLS", "DGS10", "BAMLH0A0HYM2"):
                try:
                    series, _ = self.market_data.get_macro_series(sid, db=db)
                    if len(series.points) >= 6:
                        macro_checks[sid] = [p.value for p in series.points[-10:]]
                except Exception:
                    continue

        today_str = datetime.now(UTC).date().isoformat()
        if "VIXCLS" in macro_checks and len(macro_checks["VIXCLS"]) >= 2:
            v_vals = macro_checks["VIXCLS"]
            v_last, v_prev = v_vals[-1], v_vals[-2]
            if v_last >= 25.0 or (v_prev > 0 and (v_last / v_prev - 1.0) >= 0.20):
                ev, _ = self.ingest_or_merge_event(
                    db,
                    event_type="VIX_SPIKE",
                    title=f"Volatility Alert: VIX at {v_last:.2f}",
                    summary=f"CBOE VIX reached {v_last:.2f} (prior {v_prev:.2f}), signaling elevated market risk.",
                    affected_assets=["SPY", "QQQ", "TQQQ"],
                    source="fred",
                    held_tickers=held_tickers,
                    bucket_date=today_str,
                    payload={"vix": v_last, "vix_prior": v_prev},
                )
                detected.append(ev)

        if "DGS10" in macro_checks and len(macro_checks["DGS10"]) >= 6:
            y_vals = macro_checks["DGS10"]
            delta_5d = y_vals[-1] - y_vals[-6]
            if abs(delta_5d) >= 0.20:
                ev, _ = self.ingest_or_merge_event(
                    db,
                    event_type="YIELD_SHOCK",
                    title=f"10Y Treasury Yield 5d Move ({delta_5d:+.2f}%)",
                    summary=f"US 10Y Treasury yield moved from {y_vals[-6]:.2f}% to {y_vals[-1]:.2f}% over 5 observations.",
                    affected_assets=["SPY", "QQQ", "TLT", "IWM"],
                    source="fred",
                    held_tickers=held_tickers,
                    bucket_date=today_str,
                    payload={"dgs10": y_vals[-1], "delta_5d": round(delta_5d, 4)},
                )
                detected.append(ev)

        # 3. Recent SEC filings on held assets
        if bars_override is None:
            for sym in sorted(held_tickers)[:10]:
                try:
                    cal_events = self.market_data.get_events(sym, limit=5)
                    cutoff = datetime.now(UTC) - timedelta(days=7)
                    for ce in cal_events:
                        ev_dt = ce.event_date if ce.event_date.tzinfo else ce.event_date.replace(tzinfo=UTC)
                        if ev_dt >= cutoff:
                            ev, _ = self.ingest_or_merge_event(
                                db,
                                event_type=ce.event_type,
                                title=ce.title,
                                summary=f"{ce.title} dated {ev_dt.date().isoformat()} from {ce.source}.",
                                affected_assets=[sym],
                                source=ce.source,
                                held_tickers=held_tickers,
                                bucket_date=ev_dt.date().isoformat(),
                                source_published_at=ev_dt,
                                payload=ce.details,
                            )
                            detected.append(ev)
                except Exception:
                    continue

        return detected

    def process_event(
        self,
        db: Session,
        event_id: int,
        account_id: int | None = None,
        price_panel_override: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Execute all 9 response pipeline steps with audit logging and retry support."""
        event = db.get(MarketEvent, event_id)
        if event is None:
            raise ValueError(f"MarketEvent {event_id} not found.")

        # Delayed circular imports cleanly avoided by importing services here
        from backend.decision.strategy_report import StrategyReportService
        from backend.research.service import ResearchService

        research_svc = ResearchService(market_data=self.market_data)
        strategy_svc = StrategyReportService(
            market_data=self.market_data, portfolio_service=self.portfolio_service
        )

        step_outputs: dict[int, dict[str, Any]] = {}
        try:
            # Step 1: Event Detection
            self._log_step(db, event.id, 1, "Event Detection", "SUCCESS", {"event_key": event.event_key})
            # Step 2: Event Classification
            self._log_step(
                db, event.id, 2, "Event Classification", "SUCCESS", {"severity": event.severity, "type": event.event_type}
            )
            # Step 3: Affected Assets Identification
            assets = list(event.affected_assets or ["SPY"])
            self._log_step(db, event.id, 3, "Affected Assets Identification", "SUCCESS", {"assets": assets})

            # Step 4: Relevant Data Retrieval
            primary_ticker = assets[0]
            if price_panel_override is None:
                panel, _ = self.market_data.get_price_dataframe(
                    list(dict.fromkeys(["SPY", "QQQ", "IWM", *assets])),
                    lookback_days=300,
                    db=db,
                )
            else:
                panel = price_panel_override
            self._log_step(
                db,
                event.id,
                4,
                "Relevant Data Retrieval",
                "SUCCESS",
                {"tickers_loaded": [str(c) for c in panel.columns], "rows": len(panel)},
            )

            # Step 5: AI Research (P0/P1 get deep research; P2 records lightweight log)
            research_summary: dict[str, Any] = {}
            if event.severity in {"P0", "P1"} and primary_ticker in panel.columns:
                offline_fin = (
                    FinancialMetrics(ticker=primary_ticker, source="offline_override")
                    if price_panel_override is not None
                    else None
                )
                offline_news = [] if price_panel_override is not None else None
                research_summary = research_svc.generate_ticker_research(
                    db,
                    primary_ticker,
                    price_panel_override=panel,
                    financials_override=offline_fin,
                    news_override=offline_news,
                    persist=True,
                )
                self._log_step(
                    db,
                    event.id,
                    5,
                    "AI Research",
                    "SUCCESS",
                    {"subject": primary_ticker, "report_id": research_summary.get("id"), "mode": research_summary.get("mode")},
                )
            else:
                self._log_step(
                    db,
                    event.id,
                    5,
                    "AI Research",
                    "SKIPPED",
                    {"reason": f"Severity {event.severity} or missing price series for {primary_ticker}."},
                )

            # Step 6, 7, 8, 9: Quantitative Re-evaluation -> Optimization -> Comparison -> Report Generation
            if account_id is not None and self.portfolio_service.get_latest_confirmed_snapshot(db, account_id) is not None:
                strategy_rep = strategy_svc.generate_strategy_report(
                    db,
                    account_id=account_id,
                    price_panel_override=panel,
                    macro_override={} if price_panel_override is not None else None,
                    candidate_tickers=list(panel.columns),
                )
                self._log_step(db, event.id, 6, "Quantitative Re-evaluation", "SUCCESS", {"regime": strategy_rep["market_overview"]["regime"]["trend_regime"]})
                self._log_step(db, event.id, 7, "Portfolio Optimization", "SUCCESS", {"action": strategy_rep["action_summary"]})
                self._log_step(db, event.id, 8, "Strategy Comparison", "SUCCESS", {"benchmarks_count": len(strategy_rep["optimal_portfolio"]["benchmarks"])})
                self._log_step(db, event.id, 9, "Report Generation", "SUCCESS", {"strategy_report_id": strategy_rep.get("id")})
                step_outputs["strategy_report_id"] = strategy_rep.get("id")
            else:
                for step_num, step_name in PIPELINE_STEPS[5:]:
                    self._log_step(
                        db,
                        event.id,
                        step_num,
                        step_name,
                        "SKIPPED",
                        {"reason": "No confirmed portfolio snapshot provided for account re-optimization."},
                    )

            event.status = "PROCESSED"
            event.processed_at = datetime.now(UTC)
            event.last_error = None
            db.commit()
            return {"event_id": event.id, "status": event.status, "severity": event.severity, "details": step_outputs}
        except Exception as exc:
            event.status = "FAILED"
            event.retry_count += 1
            event.last_error = str(exc)
            self._log_step(db, event.id, 9, "Pipeline Error", "FAILED", {"error": str(exc)})
            db.commit()
            raise

    def trigger_portfolio_change_reevaluation(
        self,
        db: Session,
        account_id: int,
        snapshot_id: int,
        price_panel_override: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Trigger immediate P0 re-evaluation whenever a confirmed account snapshot changes."""
        snap = self.portfolio_service.get_snapshot(db, snapshot_id)
        assets = [p.ticker for p in snap.positions] if snap else ["SPY"]
        ev, _ = self.ingest_or_merge_event(
            db,
            event_type="PORTFOLIO_CHANGE",
            title=f"Account {account_id} confirmed snapshot #{snapshot_id}",
            summary=f"Confirmed portfolio update across {len(assets)} holdings; re-evaluating strategy.",
            affected_assets=assets or ["SPY"],
            source="portfolio_service",
            held_tickers=set(assets),
            bucket_date=f"snap_{snapshot_id}",
            severity_override="P0",
            payload={"account_id": account_id, "snapshot_id": snapshot_id},
        )
        return self.process_event(
            db, ev.id, account_id=account_id, price_panel_override=price_panel_override
        )

    def list_events(
        self, db: Session, severity: str | None = None, status: str | None = None, limit: int = 100
    ) -> list[MarketEvent]:
        stmt = select(MarketEvent)
        if severity:
            stmt = stmt.where(MarketEvent.severity == severity.upper())
        if status:
            stmt = stmt.where(MarketEvent.status == status.upper())
        stmt = stmt.order_by(MarketEvent.severity.asc(), MarketEvent.last_seen_at.desc()).limit(limit)
        return list(db.execute(stmt).scalars().all())

    def get_execution_logs(self, db: Session, event_id: int) -> list[EventExecutionLog]:
        stmt = (
            select(EventExecutionLog)
            .where(EventExecutionLog.event_id == event_id)
            .order_by(EventExecutionLog.step_number.asc(), EventExecutionLog.id.asc())
        )
        return list(db.execute(stmt).scalars().all())

    @staticmethod
    def _log_step(
        db: Session,
        event_id: int,
        step_number: int,
        step_name: str,
        status: str,
        details: dict[str, Any],
    ) -> None:
        db.add(
            EventExecutionLog(
                event_id=event_id,
                step_number=step_number,
                step_name=step_name,
                status=status,
                details=details,
            )
        )
        db.flush()
