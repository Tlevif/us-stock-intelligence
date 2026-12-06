"""Full US Market Scanner syncing NYSE/NASDAQ/NYSE Arca listings and ranking candidates."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.data.models import AssetType, FinancialMetrics, SecurityInfo
from backend.data.service import MarketDataService
from backend.quant.factors import ETFScoringModel, StockFactorModel
from backend.quant.forecasting import ReturnForecastEngine
from config.settings import DEFAULT_WATCHLIST_THEMES, load_leveraged_etf_registry
from database.models import Security

# Core broad-market benchmark + liquid multi-sector US equities & ETFs used when scanning quickly
DEFAULT_LIQUID_SCAN_UNIVERSE: list[str] = [
    "SPY", "QQQ", "IWM", "DIA",
    "XLK", "XLF", "XLV", "XLE", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC",
    "SOXX", "SMH", "TQQQ", "SQQQ", "SOXL", "SOXS",
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "AMD", "MU",
    "TSM", "ARM", "MRVL", "KLAC", "LRCX", "AMAT", "QCOM", "INTC",
    "JPM", "BAC", "GS", "BRK-B", "V", "MA",
    "UNH", "LLY", "JNJ", "ABBV", "MRK",
    "XOM", "CVX", "COP", "CAT", "GE", "HON", "COST", "WMT", "HD", "PG", "KO", "NFLX",
]

_THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "AI": ("NVDA", "MSFT", "GOOGL", "META", "AMZN", "PLTR", "AI", "ARTIFICIAL INTELLIGENCE", "SMH", "XLK"),
    "SEMICONDUCTORS": ("NVDA", "AMD", "AVGO", "TSM", "MU", "MRVL", "ARM", "KLAC", "LRCX", "AMAT", "QCOM", "INTC", "SOXX", "SMH", "SOXL", "SOXS"),
    "MEMORY": ("MU", "WDC", "STX", "MEMORY", "DRAM", "NAND"),
    "GPU": ("NVDA", "AMD", "NVDL", "NVDS", "GPU"),
    "TECHNOLOGY": ("XLK", "QQQ", "TQQQ", "SQQQ", "AAPL", "MSFT", "CRM", "ORCL", "ADBE"),
    "TQQQ": ("TQQQ", "SQQQ", "QQQ"),
    "SOXS": ("SOXS", "SOXL", "SOXX"),
}


class MarketScannerService:
    """Scans US-listed stocks and ETFs with separate scoring pipelines and risk controls."""

    def __init__(
        self,
        market_data: MarketDataService | None = None,
        stock_model: StockFactorModel | None = None,
        etf_model: ETFScoringModel | None = None,
        forecast_engine: ReturnForecastEngine | None = None,
    ) -> None:
        self.market_data = market_data or MarketDataService()
        self.stock_model = stock_model or StockFactorModel()
        self.etf_model = etf_model or ETFScoringModel()
        self.forecast_engine = forecast_engine or ReturnForecastEngine()

    def sync_universe(self, db: Session, max_rows: int | None = None) -> dict[str, Any]:
        """Download active NYSE/NASDAQ/NYSE Arca equities & ETFs and upsert into securities table."""
        items = self.market_data.universe.fetch_universe(include_special_issues=False)
        if max_rows is not None and max_rows > 0:
            items = items[:max_rows]

        existing_rows = {
            s.ticker: s for s in db.execute(select(Security)).scalars().all()
        }
        inserted = 0
        updated = 0

        for item in items:
            row = existing_rows.get(item.ticker)
            if row is None:
                db.add(
                    Security(
                        ticker=item.ticker,
                        company_name=item.company_name[:255],
                        exchange=item.exchange,
                        asset_type=item.asset_type,
                        sector=item.sector,
                        industry=item.industry,
                        currency=item.currency,
                        listing_status=item.listing_status,
                        leveraged_multiple=item.leveraged_multiple,
                        inverse_flag=item.inverse_flag,
                        cik=item.cik,
                        market_cap=item.market_cap,
                        avg_dollar_volume=item.avg_dollar_volume,
                        extra_metadata=item.extra_metadata,
                    )
                )
                inserted += 1
            else:
                row.company_name = item.company_name[:255]
                row.exchange = item.exchange
                row.asset_type = item.asset_type
                row.leveraged_multiple = item.leveraged_multiple
                row.inverse_flag = item.inverse_flag
                if item.sector and not row.sector:
                    row.sector = item.sector
                updated += 1

        db.commit()
        return {
            "total_processed": len(items),
            "inserted": inserted,
            "updated": updated,
            "synced_at": datetime.now(UTC).isoformat(),
        }

    def list_securities(
        self,
        db: Session,
        asset_types: list[str] | None = None,
        sector: str | None = None,
        limit: int = 200,
    ) -> list[Security]:
        stmt = select(Security).where(Security.listing_status == "ACTIVE")
        if asset_types:
            stmt = stmt.where(Security.asset_type.in_(asset_types))
        if sector:
            stmt = stmt.where(Security.sector == sector)
        stmt = stmt.order_by(Security.ticker.asc()).limit(limit)
        return list(db.execute(stmt).scalars().all())

    def scan_market(
        self,
        db: Session,
        candidate_pool_size: int = 60,
        tickers: list[str] | None = None,
        sector: str | None = None,
        asset_types: list[str] | None = None,
        include_leveraged: bool = True,
        min_score: float = 0.0,
        max_volatility: float | None = None,
        min_dollar_volume: float = 5_000_000.0,
        watchlist_themes: list[str] | None = None,
        price_panel_override: pd.DataFrame | None = None,
        fundamentals_override: dict[str, FinancialMetrics] | None = None,
        horizon_days: int = 20,
    ) -> dict[str, Any]:
        """Run full-market multi-stage screen, separating Stocks vs ETFs and flagging leveraged ETFs."""
        themes = watchlist_themes or list(DEFAULT_WATCHLIST_THEMES)
        lev_registry = load_leveraged_etf_registry()

        # Resolve scan universe from explicit list, DB securities, or core liquid US symbols
        sec_map: dict[str, SecurityInfo] = {}
        db_secs = db.execute(select(Security)).scalars().all()
        for s in db_secs:
            sec_map[s.ticker] = SecurityInfo(
                ticker=s.ticker,
                company_name=s.company_name,
                exchange=s.exchange,
                asset_type=s.asset_type,
                sector=s.sector,
                industry=s.industry,
                currency=s.currency,
                listing_status=s.listing_status,
                leveraged_multiple=s.leveraged_multiple,
                inverse_flag=s.inverse_flag,
                market_cap=s.market_cap,
                avg_dollar_volume=s.avg_dollar_volume,
            )

        if tickers:
            scan_tickers = [t.strip().upper() for t in tickers if t.strip()]
        elif db_secs:
            # Prioritize liquid known names plus DB entries up to manageable fetch batch
            db_list = [s.ticker for s in db_secs]
            scan_tickers = list(dict.fromkeys([*DEFAULT_LIQUID_SCAN_UNIVERSE, *db_list]))[:120]
        else:
            scan_tickers = list(DEFAULT_LIQUID_SCAN_UNIVERSE)

        if "SPY" not in scan_tickers:
            scan_tickers = ["SPY", *scan_tickers]

        # Populate fallback SecurityInfo metadata for tickers not yet in securities table
        for t in scan_tickers:
            if t not in sec_map:
                if t in lev_registry:
                    reg = lev_registry[t]
                    sec_map[t] = SecurityInfo(
                        ticker=t,
                        company_name=str(reg.get("name", t)),
                        exchange="NYSE Arca",
                        asset_type=(
                            AssetType.INVERSE_ETF.value
                            if reg.get("inverse_flag")
                            else AssetType.LEVERAGED_ETF.value
                        ),
                        sector=reg.get("sector"),
                        leveraged_multiple=float(reg.get("multiple", 1.0)),
                        inverse_flag=bool(reg.get("inverse_flag", False)),
                    )
                elif t in {"SPY", "QQQ", "IWM", "DIA"}:
                    sec_map[t] = SecurityInfo(
                        ticker=t,
                        company_name=f"{t} Index ETF",
                        exchange="NYSE Arca",
                        asset_type=AssetType.INDEX_ETF.value,
                        sector="Broad Index",
                    )
                elif t in {
                    "XLK", "XLF", "XLV", "XLE", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC", "SOXX", "SMH"
                }:
                    sec_map[t] = SecurityInfo(
                        ticker=t,
                        company_name=f"{t} Sector ETF",
                        exchange="NYSE Arca",
                        asset_type=AssetType.SECTOR_ETF.value,
                        sector="Technology" if t in {"XLK", "SOXX", "SMH"} else "Sector ETF",
                    )
                else:
                    sec_map[t] = SecurityInfo(
                        ticker=t,
                        company_name=t,
                        exchange="US",
                        asset_type=AssetType.COMMON_STOCK.value,
                    )

        # Fetch historical prices
        if price_panel_override is not None:
            price_panel = price_panel_override.copy()
            qualities = {}
            avg_dv: dict[str, float] = {}
        else:
            price_panel, qualities = self.market_data.get_price_dataframe(
                scan_tickers, lookback_days=380, db=db
            )
            avg_dv = {}

        if price_panel.empty:
            return {
                "scanned_at": datetime.now(UTC).isoformat(),
                "total_universe_evaluated": 0,
                "candidate_pool_size": candidate_pool_size,
                "candidates": [],
                "warnings": ["No historical price data returned for candidate universe."],
            }

        spy_series = price_panel["SPY"] if "SPY" in price_panel.columns else None
        stock_cols: list[str] = []
        etf_cols: list[str] = []
        for col in price_panel.columns:
            t = str(col)
            if price_panel[t].dropna().shape[0] < 30:
                continue
            info = sec_map.get(t)
            if info and info.asset_type != AssetType.COMMON_STOCK.value:
                etf_cols.append(t)
            else:
                stock_cols.append(t)

        # Fetch/merge fundamentals only for stocks passing Stage 1 liquidity
        fundamentals: dict[str, FinancialMetrics] = dict(fundamentals_override or {})
        if fundamentals_override is None and price_panel_override is None:
            for t in stock_cols[:40]:
                try:
                    fin = self.market_data.get_financial_metrics(t)
                    fundamentals[t] = fin
                    if fin.sector:
                        sec_map[t].sector = fin.sector
                    if fin.industry:
                        sec_map[t].industry = fin.industry
                    if fin.market_cap:
                        sec_map[t].market_cap = fin.market_cap
                except Exception:
                    continue

        stock_scores = (
            self.stock_model.score_universe(
                price_panel[stock_cols],
                fundamentals=fundamentals,
                securities=sec_map,
                spy_series=spy_series,
            )
            if stock_cols
            else []
        )
        etf_scores = (
            self.etf_model.score_universe(
                price_panel[etf_cols],
                securities=sec_map,
                avg_dollar_volumes=avg_dv,
                spy_series=spy_series,
            )
            if etf_cols
            else []
        )

        candidates: list[dict[str, Any]] = []
        for sc in stock_scores:
            item = self._build_candidate_row(
                ticker=sc.ticker,
                sec=sec_map.get(sc.ticker),
                price_series=price_panel[sc.ticker],
                composite_score=sc.composite_score,
                category_scores=sc.category_scores,
                raw_risk_vol=abs(sc.raw_factors.get("risk_neg_vol_60d") or 0.0),
                risk_warnings=[],
                themes=themes,
                horizon_days=horizon_days,
                quality_score=qualities[sc.ticker].quality_score if sc.ticker in qualities else 1.0,
            )
            candidates.append(item)

        for esc in etf_scores:
            vol_val = esc.raw_metrics.get("vol_60d") or 0.0
            item = self._build_candidate_row(
                ticker=esc.ticker,
                sec=sec_map.get(esc.ticker),
                price_series=price_panel[esc.ticker],
                composite_score=esc.composite_score,
                category_scores=esc.category_scores,
                raw_risk_vol=float(vol_val),
                risk_warnings=esc.risk_warnings,
                themes=themes,
                horizon_days=horizon_days,
                quality_score=qualities[esc.ticker].quality_score if esc.ticker in qualities else 1.0,
            )
            candidates.append(item)

        # Apply user-requested filters
        filtered: list[dict[str, Any]] = []
        for c in candidates:
            if not include_leveraged and (abs(c["leveraged_multiple"]) > 1.0 or c["inverse_flag"]):
                continue
            if asset_types and c["asset_type"] not in asset_types:
                continue
            if sector and (c["sector"] or "").lower() != sector.lower():
                continue
            if c["composite_score"] < min_score:
                continue
            if max_volatility is not None and c["volatility_60d"] > max_volatility:
                continue
            if c.get("avg_dollar_volume") is not None and c["avg_dollar_volume"] < min_dollar_volume:
                continue
            filtered.append(c)

        filtered.sort(key=lambda x: x["composite_score"], reverse=True)
        top_n = filtered[: max(1, candidate_pool_size)]

        return {
            "scanned_at": datetime.now(UTC).isoformat(),
            "total_universe_evaluated": len(candidates),
            "filtered_count": len(filtered),
            "candidate_pool_size": candidate_pool_size,
            "candidates": top_n,
            "warnings": [],
        }

    def _build_candidate_row(
        self,
        ticker: str,
        sec: SecurityInfo | None,
        price_series: pd.Series,
        composite_score: float,
        category_scores: dict[str, float],
        raw_risk_vol: float,
        risk_warnings: list[str],
        themes: list[str],
        horizon_days: int,
        quality_score: float,
    ) -> dict[str, Any]:
        clean = price_series.dropna()
        last_price = float(clean.iloc[-1])
        last_dt = pd.Timestamp(clean.index[-1])
        ts_iso = (
            last_dt.to_pydatetime().replace(tzinfo=UTC).isoformat()
            if last_dt.tzinfo is None
            else last_dt.tz_convert("UTC").to_pydatetime().isoformat()
        )
        fc = self.forecast_engine.forecast_horizons(
            ticker, clean, horizons=(horizon_days,), data_quality_score=quality_score
        )[0]

        name = sec.company_name if sec else ticker
        sector = (sec.sector if sec else None) or "Unclassified"
        asset_type = sec.asset_type if sec else AssetType.COMMON_STOCK.value
        lev_mult = sec.leveraged_multiple if sec else 1.0
        inv_flag = sec.inverse_flag if sec else False

        matched_themes = _match_themes(ticker, name, sector, themes)
        return {
            "ticker": ticker,
            "company_name": name,
            "exchange": sec.exchange if sec else "US",
            "asset_type": asset_type,
            "sector": sector,
            "last_price": round(last_price, 4),
            "price_timestamp": ts_iso,
            "is_delayed": True,
            "composite_score": composite_score,
            "category_scores": category_scores,
            "volatility_60d": round(float(raw_risk_vol), 4),
            "expected_return_horizon": fc.expected_return,
            "prediction_interval": [fc.prediction_interval_low, fc.prediction_interval_high],
            "horizon_days": horizon_days,
            "forecast_confidence": fc.forecast_confidence,
            "leveraged_multiple": lev_mult,
            "inverse_flag": inv_flag,
            "avg_dollar_volume": sec.avg_dollar_volume if sec else None,
            "matched_themes": matched_themes,
            "risk_warnings": risk_warnings,
            "data_quality_score": quality_score,
        }


def _match_themes(ticker: str, name: str, sector: str, themes: list[str]) -> list[str]:
    matched: list[str] = []
    upper_blob = f"{ticker} {name} {sector}".upper()
    for th in themes:
        key = th.strip().upper()
        kws = _THEME_KEYWORDS.get(key, (key,))
        if any(k in upper_blob or ticker == k for k in kws):
            matched.append(th)
    return matched
