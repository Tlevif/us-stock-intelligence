"""Centralized application configuration and default investment parameters."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(__file__).resolve().parent

DEFAULT_WATCHLIST_THEMES: list[str] = [
    "AI",
    "Semiconductors",
    "Memory",
    "GPU",
    "Technology",
    "TQQQ",
    "SOXS",
]

DEFAULT_FACTOR_WEIGHTS: dict[str, float] = {
    "momentum": 0.25,
    "trend": 0.20,
    "quality": 0.20,
    "growth": 0.15,
    "valuation": 0.10,
    "risk": 0.10,
}

DEFAULT_ETF_FACTOR_WEIGHTS: dict[str, float] = {
    "trend_momentum": 0.35,
    "volatility": 0.20,
    "liquidity": 0.20,
    "drawdown": 0.15,
    "diversification": 0.10,
}

DEFAULT_INVESTMENT_PARAMS: dict[str, Any] = {
    "market": "US_EQUITIES_AND_ETFS",
    "universe_scope": "ALL_US_MARKETS",
    "investment_horizon_days": 20,
    "secondary_horizon_days": 60,
    "risk_profile": "balanced",
    "target_drawdown_min": 0.10,
    "target_drawdown_max": 0.20,
    "allow_fractional_shares": False,
    "min_cash_ratio": 0.10,
    "max_single_position_weight": 0.25,
    "max_sector_weight": 0.40,
    "max_leveraged_etf_weight": 0.10,
    "max_turnover": 0.50,
    "transaction_cost_bps": 5.0,
    "slippage_bps": 5.0,
    "cvar_confidence": 0.95,
    "risk_aversion_lambda": 2.0,
    "tx_cost_gamma": 1.0,
    "turnover_eta": 0.5,
    "min_improvement_bps": 25.0,
    "candidate_pool_size": 60,
    "watchlist_themes": DEFAULT_WATCHLIST_THEMES,
    "factor_weights": DEFAULT_FACTOR_WEIGHTS,
    "etf_factor_weights": DEFAULT_ETF_FACTOR_WEIGHTS,
    "event_rebalance_enabled": True,
}


class AppSettings(BaseSettings):
    """Runtime settings populated from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "US Stock Intelligence"
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    api_base_url: str = Field(default="http://localhost:8000")

    database_url: str = Field(default="sqlite:///./us_stock_intelligence.db")
    redis_url: str = Field(default="redis://localhost:6379/0")

    enable_scheduler: bool = Field(default=False)
    event_check_interval_minutes: int = Field(default=30, ge=1, le=1440)

    openai_api_key: str | None = Field(default=None)
    openai_research_model: str = Field(default="gpt-4o-mini")
    openai_vision_model: str = Field(default="gpt-4o")
    openai_base_url: str | None = Field(default=None)

    sec_edgar_user_agent: str = Field(
        default="USStockIntelligence/1.0 contact@usstockintelligence.local"
    )

    polygon_api_key: str | None = Field(default=None)
    fmp_api_key: str | None = Field(default=None)
    finnhub_api_key: str | None = Field(default=None)
    fred_api_key: str | None = Field(default=None)

    def provider_status_summary(self) -> dict[str, dict[str, Any]]:
        """Return safe configuration status for external providers without leaking secrets."""
        return {
            "yfinance": {
                "configured": True,
                "requires_key": False,
                "role": "Delayed Market Data / Fundamentals / News",
            },
            "sec_edgar": {
                "configured": bool(self.sec_edgar_user_agent),
                "requires_key": False,
                "role": "Official SEC XBRL Financials & Filings",
            },
            "fred": {
                "configured": True,
                "requires_key": False,
                "role": "US Macro Indicators",
            },
            "nasdaq_trader": {
                "configured": True,
                "requires_key": False,
                "role": "US Listed Equities & ETFs Master Directory",
            },
            "openai": {
                "configured": bool(self.openai_api_key and self.openai_api_key.strip()),
                "requires_key": True,
                "role": "Vision Screenshot Parsing & AI Research Synthesis",
            },
            "polygon": {
                "configured": bool(self.polygon_api_key and self.polygon_api_key.strip()),
                "requires_key": True,
                "role": "Commercial US Equities Market Data",
            },
            "fmp": {
                "configured": bool(self.fmp_api_key and self.fmp_api_key.strip()),
                "requires_key": True,
                "role": "Commercial Financial Statements & Ratios",
            },
            "finnhub": {
                "configured": bool(self.finnhub_api_key and self.finnhub_api_key.strip()),
                "requires_key": True,
                "role": "Company News, Earnings & Event Calendar",
            },
        }


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached AppSettings instance."""
    return AppSettings()


@lru_cache(maxsize=1)
def load_leveraged_etf_registry() -> dict[str, dict[str, Any]]:
    """Load static metadata for major US leveraged & inverse ETFs."""
    path = CONFIG_DIR / "leveraged_etfs.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {k.upper(): v for k, v in data.items()}
