"""Shared FastAPI service dependency providers (cleanly overridable for tests)."""

from __future__ import annotations

from functools import lru_cache

from backend.data.service import MarketDataService
from backend.decision.strategy_report import StrategyReportService
from backend.decision.whatif import WhatIfSimulator
from backend.events.engine import EventEngine
from backend.portfolio.service import PortfolioService
from backend.research.service import ResearchService
from backend.scanner.service import MarketScannerService


@lru_cache(maxsize=1)
def get_market_data_service() -> MarketDataService:
    return MarketDataService()


def get_portfolio_service() -> PortfolioService:
    return PortfolioService(market_data=get_market_data_service())


def get_scanner_service() -> MarketScannerService:
    return MarketScannerService(market_data=get_market_data_service())


def get_research_service() -> ResearchService:
    return ResearchService(market_data=get_market_data_service())


def get_event_engine() -> EventEngine:
    md = get_market_data_service()
    return EventEngine(market_data=md, portfolio_service=PortfolioService(market_data=md))


def get_strategy_service() -> StrategyReportService:
    md = get_market_data_service()
    return StrategyReportService(market_data=md, portfolio_service=PortfolioService(market_data=md))


def get_whatif_simulator() -> WhatIfSimulator:
    md = get_market_data_service()
    return WhatIfSimulator(market_data=md, portfolio_service=PortfolioService(market_data=md))
