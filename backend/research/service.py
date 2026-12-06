"""Research Engine: combines quantitative metrics, SEC/news context, and prompt-safe GPT synthesis."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.ai.client import OpenAIResearchClient
from backend.ai.sanitizer import sanitize_news_items, sanitize_untrusted_text
from backend.data.models import FinancialMetrics, NewsItemData
from backend.data.service import MarketDataService
from backend.quant.factors import ETFScoringModel, StockFactorModel
from backend.quant.forecasting import ReturnForecastEngine
from config.logging import get_logger
from database.models import ResearchReport

logger = get_logger(__name__)


class ResearchService:
    """Produces structured research reports explicitly separating facts, expectations, and inferences."""

    MODEL_VERSION = "research_engine_v1.0"

    def __init__(
        self,
        market_data: MarketDataService | None = None,
        ai_client: OpenAIResearchClient | None = None,
    ) -> None:
        self.market_data = market_data or MarketDataService()
        self.ai_client = ai_client or OpenAIResearchClient()
        self.stock_factor_model = StockFactorModel()
        self.etf_factor_model = ETFScoringModel()
        self.forecast_engine = ReturnForecastEngine()

    def generate_ticker_research(
        self,
        db: Session,
        ticker: str,
        price_panel_override: pd.DataFrame | None = None,
        financials_override: FinancialMetrics | None = None,
        news_override: list[NewsItemData] | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Generate structured research report for a stock or ETF (NO share count advice)."""
        symbol = ticker.strip().upper()
        now_utc = datetime.now(UTC)

        # 1. Gather price history & forecasts
        if price_panel_override is not None and symbol in price_panel_override.columns:
            prices = price_panel_override[symbol].dropna()
            quality_score = 1.0
        else:
            bars, q_rep = self.market_data.get_historical_bars(symbol, db=db)
            if not bars:
                raise ValueError(f"No historical market data available for {symbol}.")
            prices = pd.Series(
                {pd.Timestamp(b.bar_date): float(b.adj_close) for b in bars},
                name=symbol,
            ).sort_index()
            quality_score = q_rep.quality_score

        last_idx = pd.Timestamp(prices.index[-1])
        data_ts = (
            last_idx.to_pydatetime().replace(tzinfo=UTC)
            if last_idx.tzinfo is None
            else last_idx.tz_convert("UTC").to_pydatetime()
        )
        last_price = float(prices.iloc[-1])

        forecasts = self.forecast_engine.forecast_horizons(
            symbol,
            prices,
            horizons=(5, 20, 60),
            data_quality_score=quality_score,
            data_timestamp=data_ts,
        )

        # 2. Gather fundamentals & sanitized news
        fin = financials_override
        if fin is None:
            try:
                fin = self.market_data.get_financial_metrics(symbol)
            except Exception:
                fin = FinancialMetrics(ticker=symbol, source="unavailable")

        raw_news = news_override
        if raw_news is None:
            try:
                raw_news = self.market_data.get_company_news(symbol, limit=8)
            except Exception:
                raw_news = []

        safe_news = sanitize_news_items(raw_news, limit=8)
        sources = [
            {
                "source": n["publisher"],
                "title": n["title"],
                "published_at": n["published_at"],
                "url": n["url"],
            }
            for n in safe_news
        ]
        if fin.source != "unavailable":
            sources.append(
                {
                    "source": fin.source,
                    "title": f"{symbol} Fundamental Metrics",
                    "published_at": fin.fetched_at.isoformat(),
                    "url": "",
                }
            )

        # 3. Deterministic baseline facts/inferences
        fc_map = {f.horizon_days: f for f in forecasts}
        fc_20 = fc_map[20]
        fc_60 = fc_map[60]
        ret_20d = float(last_price / prices.iloc[-21] - 1.0) if len(prices) > 20 else 0.0
        ret_60d = float(last_price / prices.iloc[-61] - 1.0) if len(prices) > 60 else 0.0

        confirmed_facts = [
            f"{symbol} latest adjusted close: ${last_price:.2f} as of {data_ts.date().isoformat()} (delayed market data, quality={quality_score:.2f}).",
            f"Trailing returns: 20d {ret_20d:+.2%}, 60d {ret_60d:+.2%}; 20d EWMA vol {fc_20.volatility_ewma:.2%}, GARCH(1,1) vol {fc_20.volatility_garch:.2%}.",
        ]
        if fin.revenue is not None:
            confirmed_facts.append(
                f"Reported revenue ${fin.revenue:,.0f} (YoY growth {fin.revenue_growth_yoy:.1%})"
                if fin.revenue_growth_yoy is not None
                else f"Reported revenue ${fin.revenue:,.0f}."
            )
        if fin.operating_margin is not None or fin.pe_ratio is not None:
            confirmed_facts.append(
                f"Operating margin: {fin.operating_margin:.1%}"
                if fin.operating_margin is not None
                else f"Trailing P/E: {fin.pe_ratio:.1f}x"
            )

        market_expectations = [
            f"Recent headlines ({len(safe_news)} items) reflect current market narrative around {symbol}."
            if safe_news
            else f"No recent external news feeds available for {symbol}; market expectations inferred solely from price action."
        ]
        model_inferences = [
            f"20d forecast expects {fc_20.expected_return:+.2%} (80% interval [{fc_20.prediction_interval_low:+.2%}, {fc_20.prediction_interval_high:+.2%}], confidence {fc_20.forecast_confidence:.0%}).",
            f"60d forecast expects {fc_60.expected_return:+.2%} (Bull {fc_60.bullish_scenario:+.2%} / Base {fc_60.base_scenario:+.2%} / Bear {fc_60.bearish_scenario:+.2%}).",
        ]

        bullish_factors = []
        bearish_factors = []
        if fc_20.expected_return > 0:
            bullish_factors.append(f"Positive 20d quantitative drift signal ({fc_20.expected_return:+.2%}).")
        else:
            bearish_factors.append(f"Negative/weak 20d quantitative drift signal ({fc_20.expected_return:+.2%}).")
        if ret_60d > 0:
            bullish_factors.append(f"Positive 60d medium-term trend ({ret_60d:+.2%}).")
        else:
            bearish_factors.append(f"Negative 60d medium-term trend ({ret_60d:+.2%}).")
        if fin.operating_margin is not None and fin.operating_margin > 0.15:
            bullish_factors.append(f"Healthy operating profitability ({fin.operating_margin:.1%}).")
        if fin.debt_to_equity is not None and fin.debt_to_equity > 1.5:
            bearish_factors.append(f"Elevated balance-sheet leverage (D/E={fin.debt_to_equity:.2f}).")

        uncertainties = [
            "Forecast intervals carry statistical error and regime-shift sensitivity.",
            "Note: Share allocation quantities are decided strictly by the CVaR Quantitative Optimizer, never by narrative research.",
        ]
        if quality_score < 0.8:
            uncertainties.append("Degraded market data quality score reduces forecast reliability.")

        mode = "deterministic_fallback"
        conclusion = (
            f"{symbol} exhibits a 20d expected return of {fc_20.expected_return:+.2%} "
            f"(confidence {fc_20.forecast_confidence:.0%}) and 60d expected return of {fc_60.expected_return:+.2%}."
        )
        time_horizon = "20-60 trading days (swing to medium-term)"

        # 4. Upgrade with GPT AI synthesis when configured
        if self.ai_client.is_configured:
            try:
                ai_out = self.ai_client.synthesize_research(
                    {
                        "subject": symbol,
                        "confirmed_facts": confirmed_facts,
                        "forecasts": [
                            {
                                "horizon_days": f.horizon_days,
                                "expected_return": f.expected_return,
                                "interval": [f.prediction_interval_low, f.prediction_interval_high],
                                "confidence": f.forecast_confidence,
                            }
                            for f in forecasts
                        ],
                        "sanitized_news": safe_news,
                    }
                )
                mode = "openai_gpt"
                conclusion = sanitize_untrusted_text(str(ai_out.get("conclusion") or conclusion), 1500)
                confirmed_facts = list(ai_out.get("confirmed_facts") or confirmed_facts)
                market_expectations = list(ai_out.get("market_expectations") or market_expectations)
                model_inferences = list(ai_out.get("model_inferences") or model_inferences)
                bullish_factors = list(ai_out.get("bullish_factors") or bullish_factors)
                bearish_factors = list(ai_out.get("bearish_factors") or bearish_factors)
                uncertainties = list(ai_out.get("uncertainties") or uncertainties)
                time_horizon = str(ai_out.get("time_horizon") or time_horizon)
            except Exception as exc:
                logger.warning("OpenAI research synthesis failed for %s, using deterministic fallback: %s", symbol, exc)

        payload: dict[str, Any] = {
            "subject": symbol,
            "report_scope": "TICKER",
            "mode": mode,
            "conclusion": conclusion,
            "key_facts": confirmed_facts,
            "confirmed_facts": confirmed_facts,
            "market_expectations": market_expectations,
            "model_inferences": model_inferences,
            "bullish_factors": bullish_factors or ["Balanced risk-reward profile."],
            "bearish_factors": bearish_factors or ["Macro & broad market beta risk."],
            "uncertainties": uncertainties,
            "affected_assets": [symbol],
            "time_horizon": time_horizon,
            "sources": sources,
            "forecasts": [
                {
                    "horizon_days": f.horizon_days,
                    "expected_return": f.expected_return,
                    "volatility_ewma": f.volatility_ewma,
                    "volatility_garch": f.volatility_garch,
                    "prediction_interval_low": f.prediction_interval_low,
                    "prediction_interval_high": f.prediction_interval_high,
                    "bullish_scenario": f.bullish_scenario,
                    "base_scenario": f.base_scenario,
                    "bearish_scenario": f.bearish_scenario,
                    "prob_positive": f.prob_positive,
                    "forecast_confidence": f.forecast_confidence,
                }
                for f in forecasts
            ],
            "financials": fin.model_dump(mode="json"),
            "news": safe_news,
            "model_version": self.MODEL_VERSION,
            "data_timestamp": data_ts.isoformat(),
            "generated_at": now_utc.isoformat(),
        }

        if persist:
            row = ResearchReport(
                subject=symbol,
                report_scope="TICKER",
                mode=mode,
                model_version=self.MODEL_VERSION,
                data_timestamp=data_ts,
                conclusion=conclusion,
                report_payload=payload,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            payload["id"] = row.id

        return payload

    def list_reports(self, db: Session, subject: str | None = None, limit: int = 30) -> list[ResearchReport]:
        stmt = select(ResearchReport)
        if subject:
            stmt = stmt.where(ResearchReport.subject == subject.strip().upper())
        stmt = stmt.order_by(ResearchReport.created_at.desc()).limit(limit)
        return list(db.execute(stmt).scalars().all())
