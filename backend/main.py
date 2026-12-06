"""FastAPI application entrypoint for US Stock Intelligence."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes_core import (
    health_router,
    portfolio_router,
    settings_router,
    whatif_router,
)
from backend.api.routes_quant_and_research import (
    backtest_router,
    events_router,
    market_router,
    quant_router,
    research_router,
    scanner_router,
    strategy_router,
)
from backend.events.scheduler import EventSchedulerManager
from config.logging import configure_logging
from config.settings import get_settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    scheduler: EventSchedulerManager | None = None
    if settings.enable_scheduler:
        scheduler = EventSchedulerManager(interval_minutes=settings.event_check_interval_minutes)
        scheduler.start()
    try:
        yield
    finally:
        if scheduler is not None:
            scheduler.shutdown()


def create_app() -> FastAPI:
    app = FastAPI(
        title="US Stock Intelligence API",
        version="0.1.0",
        description="Personal US Equity & ETF AI-Assisted Quantitative Investment Decision API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    prefix = "/api/v1"
    app.include_router(health_router, prefix=prefix)
    app.include_router(settings_router, prefix=prefix)
    app.include_router(portfolio_router, prefix=prefix)
    app.include_router(whatif_router, prefix=prefix)
    app.include_router(market_router, prefix=prefix)
    app.include_router(scanner_router, prefix=prefix)
    app.include_router(quant_router, prefix=prefix)
    app.include_router(strategy_router, prefix=prefix)
    app.include_router(research_router, prefix=prefix)
    app.include_router(events_router, prefix=prefix)
    app.include_router(backtest_router, prefix=prefix)
    return app


app = create_app()
