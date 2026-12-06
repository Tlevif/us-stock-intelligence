"""8-Section Investment Strategy & Decision Report Service."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.data.models import AssetType
from backend.data.service import MarketDataService
from backend.events.engine import EventEngine
from backend.portfolio.service import PortfolioService
from backend.quant.forecasting import ReturnForecastEngine
from backend.quant.optimizer import CVaRPortfolioOptimizer, OptimizationConstraints
from backend.quant.regime import RuleBasedRegimeEngine
from backend.quant.risk import PortfolioRiskEngine
from backend.scanner.service import DEFAULT_LIQUID_SCAN_UNIVERSE, MarketScannerService
from config.settings import DEFAULT_INVESTMENT_PARAMS, load_leveraged_etf_registry
from database.models import StrategyReport, UserSetting


class StrategyReportService:
    """Generates and persists complete 8-section Strategy Reports from confirmed snapshots."""

    MODEL_VERSION = "strategy_engine_v1.0"

    def __init__(
        self,
        market_data: MarketDataService | None = None,
        portfolio_service: PortfolioService | None = None,
    ) -> None:
        self.market_data = market_data or MarketDataService()
        self.portfolio_service = portfolio_service or PortfolioService(self.market_data)
        self.regime_engine = RuleBasedRegimeEngine()
        self.risk_engine = PortfolioRiskEngine()
        self.forecast_engine = ReturnForecastEngine()
        self.scanner = MarketScannerService(market_data=self.market_data, forecast_engine=self.forecast_engine)
        self.optimizer = CVaRPortfolioOptimizer(risk_engine=self.risk_engine)

    def generate_strategy_report(
        self,
        db: Session,
        account_id: int,
        candidate_tickers: list[str] | None = None,
        price_panel_override: pd.DataFrame | None = None,
        macro_override: dict[str, dict[str, Any]] | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Build full 8-section Strategy Report strictly from latest confirmed account snapshot."""
        snap = self.portfolio_service.get_latest_confirmed_snapshot(db, account_id)
        if snap is None:
            raise ValueError(
                f"Account {account_id} has no confirmed portfolio snapshot. Please confirm holdings and cash first."
            )

        settings_row = db.execute(
            select(UserSetting).where(UserSetting.scope == "global")
        ).scalar_one_or_none()
        cfg_params = dict(DEFAULT_INVESTMENT_PARAMS)
        if settings_row and isinstance(settings_row.params, dict):
            cfg_params.update(settings_row.params)

        horizon_days = int(cfg_params.get("investment_horizon_days", 20))
        pool_size = int(cfg_params.get("candidate_pool_size", 60))
        min_cash = float(cfg_params.get("min_cash_ratio", 0.10))
        max_single = float(cfg_params.get("max_single_position_weight", 0.25))
        max_sector = float(cfg_params.get("max_sector_weight", 0.40))
        max_lev = float(cfg_params.get("max_leveraged_etf_weight", 0.10))
        max_dd_target = float(cfg_params.get("target_drawdown_max", 0.20))

        held_tickers = [p.ticker.upper() for p in snap.positions]
        base_universe = candidate_tickers or DEFAULT_LIQUID_SCAN_UNIVERSE[:25]
        all_tickers = list(dict.fromkeys(["SPY", "QQQ", "IWM", "XLK", "XLF", "XLV", "XLE", "XLP", *held_tickers, *base_universe]))

        if price_panel_override is not None:
            price_panel = price_panel_override.copy()
            qualities = {}
        else:
            price_panel, qualities = self.market_data.get_price_dataframe(
                all_tickers, lookback_days=380, db=db
            )

        if price_panel.empty:
            raise ValueError("Unable to retrieve market data required for strategy analysis.")

        last_idx = pd.Timestamp(price_panel.index[-1])
        data_ts = (
            last_idx.to_pydatetime().replace(tzinfo=UTC)
            if last_idx.tzinfo is None
            else last_idx.tz_convert("UTC").to_pydatetime()
        )
        analysis_ts = datetime.now(UTC)

        # Latest prices from panel
        latest_prices = {
            str(col): float(price_panel[col].dropna().iloc[-1])
            for col in price_panel.columns
            if not price_panel[col].dropna().empty
        }

        # Macro summary for Regime Engine
        macro_latest: dict[str, dict[str, Any]] = dict(macro_override or {})
        if macro_override is None:
            for sid in ("DGS10", "DGS2", "T10Y2Y", "FEDFUNDS", "BAMLH0A0HYM2", "VIXCLS"):
                try:
                    series, _ = self.market_data.get_macro_series(sid, db=db)
                    if series.points:
                        pt = series.points[-1]
                        macro_latest[sid] = {"value": pt.value, "date": pt.observation_date.isoformat()}
                except Exception:
                    continue

        vix_series = None
        if "^VIX" in price_panel.columns:
            vix_series = price_panel["^VIX"]
        elif "VIXCLS" in macro_latest:
            pass

        # 1. Market Overview
        regime = self.regime_engine.evaluate(price_panel, macro_latest=macro_latest, vix_series=vix_series)
        event_engine = EventEngine(market_data=self.market_data, portfolio_service=self.portfolio_service)
        recent_events = event_engine.list_events(db, limit=10)
        market_overview = {
            "regime": {
                "trend_regime": regime.trend_regime,
                "volatility_regime": regime.volatility_regime,
                "risk_sentiment": regime.risk_sentiment,
                "composite_score": regime.composite_score,
                "indicators": regime.indicators,
                "warnings": regime.warnings,
            },
            "macro_indicators": macro_latest,
            "sector_relative_strength": regime.sector_relative_strength,
            "recent_events": [
                {
                    "id": ev.id,
                    "severity": ev.severity,
                    "title": ev.title,
                    "affected_assets": ev.affected_assets,
                    "detected_at": ev.detected_at.isoformat(),
                }
                for ev in recent_events
            ],
        }

        # 2. Account Overview (strictly from confirmed snapshot)
        valuation = self.portfolio_service.compute_portfolio_valuation(
            db, account_id, price_overrides=latest_prices
        )
        lev_registry = load_leveraged_etf_registry()
        current_shares: dict[str, float] = {p["ticker"]: float(p["quantity"]) for p in valuation["positions"]}
        current_weights: dict[str, float] = {p["ticker"]: float(p["weight"]) for p in valuation["positions"]}
        sectors_map: dict[str, str] = {p["ticker"]: str(p["sector"]) for p in valuation["positions"]}
        lev_mults: dict[str, float] = {p["ticker"]: float(p["leveraged_multiple"]) for p in valuation["positions"]}
        inv_flags: dict[str, bool] = {p["ticker"]: bool(p["inverse_flag"]) for p in valuation["positions"]}

        current_risk = self.risk_engine.analyze(
            weights=current_weights,
            price_panel=price_panel,
            total_equity=valuation["total_equity"],
            cash_ratio=valuation["cash_ratio"],
            sectors=sectors_map,
            leveraged_multiples=lev_mults,
            inverse_flags=inv_flags,
            min_cash_ratio=min_cash,
            max_sector_weight=max_sector,
            max_leveraged_etf_weight=max_lev,
            target_drawdown_max=max_dd_target,
        )
        account_overview = {
            "snapshot_id": valuation["snapshot_id"],
            "confirmed_at": valuation["confirmed_at"],
            "total_equity": valuation["total_equity"],
            "cash_balance": valuation["cash_balance"],
            "cash_ratio": valuation["cash_ratio"],
            "positions_market_value": valuation["positions_market_value"],
            "total_unrealized_pnl": valuation["total_unrealized_pnl"],
            "total_unrealized_pnl_pct": valuation["total_unrealized_pnl_pct"],
            "sector_exposure": valuation["sector_breakdown"],
            "asset_type_breakdown": valuation["asset_type_breakdown"],
            "risk_metrics": {
                "risk_level": current_risk.risk_level,
                "historical_volatility_ann": current_risk.historical_volatility_ann,
                "ewma_volatility_ann": current_risk.ewma_volatility_ann,
                "var_95_daily": current_risk.var_95_daily,
                "cvar_95_daily": current_risk.cvar_95_daily,
                "cvar_95_horizon": current_risk.cvar_95_horizon,
                "max_drawdown": current_risk.max_drawdown,
                "portfolio_beta": current_risk.portfolio_beta,
                "leveraged_etf_weight": current_risk.leveraged_etf_weight,
                "estimated_leveraged_drag_20d": current_risk.estimated_leveraged_drag_20d,
                "alerts": current_risk.alerts,
            },
        }

        # 4. New Opportunities (Full-Market Scanner)
        scan_res = self.scanner.scan_market(
            db,
            candidate_pool_size=min(pool_size, len(all_tickers)),
            tickers=[str(c) for c in price_panel.columns],
            watchlist_themes=cfg_params.get("watchlist_themes"),
            price_panel_override=price_panel,
            horizon_days=horizon_days,
        )
        scanner_by_ticker = {c["ticker"]: c for c in scan_res["candidates"]}

        # Build optimization candidate universe (all held tickers + top 12 scanned opportunities)
        top_opp_tickers = [c["ticker"] for c in scan_res["candidates"][:12]]
        opt_universe = list(dict.fromkeys([*held_tickers, *top_opp_tickers]))
        opt_universe = [t for t in opt_universe if t in price_panel.columns and t in latest_prices]

        exp_rets_horizon: dict[str, float] = {}
        opt_forecasts: dict[str, Any] = {}
        for t in opt_universe:
            q_score = qualities[t].quality_score if t in qualities else 1.0
            fcs = self.forecast_engine.forecast_horizons(
                t, price_panel[t].dropna(), horizons=(5, 20, 60), data_quality_score=q_score, data_timestamp=data_ts
            )
            fc_map = {f.horizon_days: f for f in fcs}
            opt_forecasts[t] = fc_map
            target_fc = fc_map.get(horizon_days) or fc_map[20]
            exp_rets_horizon[t] = target_fc.expected_return
            if t not in sectors_map:
                sc_info = scanner_by_ticker.get(t, {})
                sectors_map[t] = sc_info.get("sector") or lev_registry.get(t, {}).get("sector") or "Unclassified"
                lev_mults[t] = float(sc_info.get("leveraged_multiple", lev_registry.get(t, {}).get("multiple", 1.0)))
                inv_flags[t] = bool(sc_info.get("inverse_flag", lev_registry.get(t, {}).get("inverse_flag", False)))

        # 5 & 6. CVaR Optimization & Trade Plan
        opt_constraints = OptimizationConstraints(
            min_cash_ratio=min_cash,
            max_single_position_weight=max_single,
            max_sector_weight=max_sector,
            max_leveraged_etf_weight=max_lev,
            max_turnover=float(cfg_params.get("max_turnover", 0.50)),
            transaction_cost_bps=float(cfg_params.get("transaction_cost_bps", 5.0)),
            slippage_bps=float(cfg_params.get("slippage_bps", 5.0)),
            cvar_confidence=float(cfg_params.get("cvar_confidence", 0.95)),
            risk_aversion_lambda=float(cfg_params.get("risk_aversion_lambda", 2.0)),
            tx_cost_gamma=float(cfg_params.get("tx_cost_gamma", 1.0)),
            turnover_eta=float(cfg_params.get("turnover_eta", 0.5)),
            min_improvement_bps=float(cfg_params.get("min_improvement_bps", 25.0)),
            allow_fractional_shares=bool(cfg_params.get("allow_fractional_shares", False)),
            horizon_days=horizon_days,
        )
        opt_res = self.optimizer.optimize(
            expected_returns_horizon=exp_rets_horizon,
            price_panel=price_panel[opt_universe],
            current_shares=current_shares,
            current_prices=latest_prices,
            cash_balance=float(valuation["cash_balance"]),
            constraints=opt_constraints,
            sectors=sectors_map,
            leveraged_multiples=lev_mults,
            inverse_flags=inv_flags,
        )

        # Map target trades by ticker for holdings evaluation
        trade_by_ticker = {tr.ticker: tr for tr in opt_res.trades}

        # 3. Holdings Evaluation
        holdings_evaluation: list[dict[str, Any]] = []
        for pos in valuation["positions"]:
            t = pos["ticker"]
            s_series = price_panel[t].dropna() if t in price_panel.columns else pd.Series(dtype=float)
            ret_20 = float(s_series.iloc[-1] / s_series.iloc[-21] - 1.0) if len(s_series) > 20 else 0.0
            fc_h = opt_forecasts.get(t, {}).get(horizon_days) or opt_forecasts.get(t, {}).get(20)
            tr = trade_by_ticker.get(t)
            adjust_rec = tr.action if tr else "HOLD"
            holdings_evaluation.append(
                {
                    "ticker": t,
                    "quantity": pos["quantity"],
                    "current_weight": pos["weight"],
                    "market_value": pos["market_value"],
                    "unrealized_pnl": pos["unrealized_pnl"],
                    "asset_type": pos["asset_type"],
                    "sector": pos["sector"],
                    "hold_rationale": (
                        f"{t} contributes {pos['weight']:.1%} weight in {pos['sector']}; "
                        f"20d momentum is {ret_20:+.2%}."
                    ),
                    "fundamental_change": (
                        "Leveraged/inverse daily reset asset: monitor path decay closely."
                        if pos["asset_type"] in {AssetType.LEVERAGED_ETF.value, AssetType.INVERSE_ETF.value}
                        else "Standard equity/ETF monitoring active."
                    ),
                    "trend_change_20d": round(ret_20, 4),
                    "expected_return_horizon": fc_h.expected_return if fc_h else 0.0,
                    "prediction_interval": (
                        [fc_h.prediction_interval_low, fc_h.prediction_interval_high] if fc_h else [0.0, 0.0]
                    ),
                    "risk_note": (
                        f"Leverage {pos['leveraged_multiple']:+.1f}x path-dependency risk"
                        if abs(pos["leveraged_multiple"]) > 1.0 or pos["inverse_flag"]
                        else f"Volatility & correlation tracked within {pos['sector']}"
                    ),
                    "recommended_action": adjust_rec if opt_res.should_trade else "HOLD",
                    "target_weight": opt_res.executable_weights.get(t, pos["weight"]),
                }
            )

        # 4. New Opportunities formatted list
        new_opportunities = [
            {
                "ticker": c["ticker"],
                "company_name": c["company_name"],
                "sector": c["sector"],
                "asset_type": c["asset_type"],
                "current_price": c["last_price"],
                "price_timestamp": c["price_timestamp"],
                "is_delayed": c["is_delayed"],
                "score": c["composite_score"],
                "horizon_days": c["horizon_days"],
                "expected_return_horizon": c["expected_return_horizon"],
                "expected_return_interval": c["prediction_interval"],
                "volatility_60d": c["volatility_60d"],
                "matched_themes": c["matched_themes"],
                "catalysts": (
                    f"Composite factor score {c['composite_score']:.1f}/100; "
                    + (f"Themes: {', '.join(c['matched_themes'])}" if c["matched_themes"] else "Cross-sectional quantitative strength")
                ),
            }
            for c in scan_res["candidates"][:15]
        ]

        # 5. Optimal Portfolio summary
        optimal_portfolio = {
            "current_weights": current_weights,
            "suggested_weights": opt_res.executable_weights,
            "continuous_weights": opt_res.continuous_weights,
            "current_cash_ratio": valuation["cash_ratio"],
            "suggested_cash_ratio": opt_res.executable_cash_ratio,
            "suggested_cash_dollars": opt_res.executable_cash_dollars,
            "post_discretization_risk": opt_res.post_discretization_risk,
            "benchmarks": [asdict(b) for b in opt_res.benchmarks],
            "warnings": opt_res.warnings,
        }

        # 6. Explicit Trade Plan Table
        trade_plan = [
            {
                "ticker": tr.ticker,
                "action": tr.action,
                "current_shares": tr.current_shares,
                "target_shares": tr.target_shares,
                "change": tr.change_shares,
                "reference_price": tr.reference_price,
                "estimated_cost": tr.estimated_cost,
                "target_weight": tr.target_weight,
                "rationale": tr.rationale,
                "execution_conditions": (
                    f"Use limit order near ${tr.reference_price:.2f}; confirm live brokerage quote before placing."
                    if tr.action in {"BUY", "SELL"}
                    else "No order needed."
                ),
            }
            for tr in opt_res.trades
        ]

        # 7. Risk Scenarios (Bull / Base / Bear + Invalidation triggers)
        exp_h = opt_res.post_discretization_risk.get("expected_return_horizon", 0.0)
        cvar_h = opt_res.post_discretization_risk.get("cvar_95_horizon", 0.08)
        risk_scenarios = {
            "bull_case": {
                "scenario": f"Risk-on continuation ({regime.trend_regime}); expected portfolio return +{max(exp_h, 0.02):.1%} over {horizon_days}d.",
                "return_estimate": round(max(exp_h * 1.8, cvar_h * 0.8), 4),
            },
            "base_case": {
                "scenario": f"Baseline drift aligned with quantitative horizon expectation ({exp_h:+.2%}).",
                "return_estimate": round(exp_h, 4),
            },
            "bear_case": {
                "scenario": f"Tail risk / volatility expansion scenario aligned with {horizon_days}d 95% CVaR (-{cvar_h:.2%}).",
                "return_estimate": round(-cvar_h, 4),
            },
            "stress_tests": [asdict(st) for st in current_risk.stress_tests],
            "key_risks": current_risk.alerts or ["Broad equity beta & macro rate sensitivity."],
            "invalidation_conditions": [
                f"Re-evaluate immediately if SPY breaks below SMA200 or VIX exceeds 28 (currently {regime.indicators.get('vix_level')}).",
                f"Re-evaluate if realized portfolio drawdown approaches {max_dd_target:.0%} risk budget.",
                "Re-evaluate on any P0 holding earnings surprise, SEC 8-K, or confirmed cash/position change.",
            ],
        }

        # 8. Final Conclusion
        nonzero_trades = [tr for tr in trade_plan if tr["action"] in {"BUY", "SELL"}]
        top_trades = sorted(
            nonzero_trades, key=lambda x: abs(x["change"] * x["reference_price"]), reverse=True
        )[:3]
        final_conclusion = {
            "recommended_strategy": opt_res.action_summary,
            "should_trade": opt_res.should_trade,
            "reason": opt_res.reason,
            "top_trades": top_trades,
            "top_risk": (current_risk.alerts[0] if current_risk.alerts else f"{horizon_days}d CVaR {cvar_h:.1%}"),
            "retain_cash_recommendation": (
                f"Maintain at least {opt_res.executable_cash_ratio:.1%} cash (${opt_res.executable_cash_dollars:,.2f}) as risk buffer."
            ),
            "advisory_notice": "Advisory decision plan only; verify live quotes and place trades manually.",
        }

        full_report: dict[str, Any] = {
            "account_id": account_id,
            "snapshot_id": snap.id,
            "action_summary": opt_res.action_summary,
            "model_version": self.MODEL_VERSION,
            "data_timestamp": data_ts.isoformat(),
            "analysis_timestamp": analysis_ts.isoformat(),
            "market_overview": market_overview,
            "account_overview": account_overview,
            "holdings_evaluation": holdings_evaluation,
            "new_opportunities": new_opportunities,
            "optimal_portfolio": optimal_portfolio,
            "trade_plan": trade_plan,
            "risk_scenarios": risk_scenarios,
            "final_conclusion": final_conclusion,
        }

        if persist:
            row = StrategyReport(
                account_id=account_id,
                snapshot_id=snap.id,
                action_summary=opt_res.action_summary,
                model_version=self.MODEL_VERSION,
                data_timestamp=data_ts,
                analysis_timestamp=analysis_ts,
                report_payload=full_report,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            full_report["id"] = row.id

        return full_report

    def list_reports(self, db: Session, account_id: int | None = None, limit: int = 20) -> list[StrategyReport]:
        stmt = select(StrategyReport)
        if account_id is not None:
            stmt = stmt.where(StrategyReport.account_id == account_id)
        stmt = stmt.order_by(StrategyReport.created_at.desc()).limit(limit)
        return list(db.execute(stmt).scalars().all())
