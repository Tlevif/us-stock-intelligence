"""Shared pytest fixtures (in-memory SQLite DB, synthetic OHLCV generator, test helpers)."""

from __future__ import annotations

from collections.abc import Generator
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import Session

from config.settings import DEFAULT_INVESTMENT_PARAMS
from database.base import Base, create_db_engine, create_session_factory
from database.models import UserSetting


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Yield a clean in-memory SQLite SQLAlchemy session per test."""
    engine = create_db_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    with factory() as session:
        session.add(UserSetting(scope="global", params=dict(DEFAULT_INVESTMENT_PARAMS)))
        session.commit()
        yield session
    engine.dispose()


def make_synthetic_prices(
    tickers: list[str] | None = None,
    n_days: int = 320,
    seed: int = 42,
    start_date: date = date(2025, 1, 2),
) -> pd.DataFrame:
    """Deterministic multi-asset daily adjusted-close panel for quant unit tests."""
    tickers = tickers or ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "XLK", "TQQQ", "SOXS"]
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)

    market = rng.normal(0.0005, 0.011, size=n_days)
    tech = market * 1.25 + rng.normal(0.0003, 0.008, size=n_days)
    semi = tech * 1.3 + rng.normal(0.0002, 0.012, size=n_days)

    series_map: dict[str, np.ndarray] = {}
    for sym in tickers:
        if sym == "SPY":
            rets = market
            p0 = 500.0
        elif sym in ("QQQ", "XLK"):
            rets = tech
            p0 = 420.0 if sym == "QQQ" else 200.0
        elif sym == "TQQQ":
            rets = np.clip(3.0 * tech, -0.5, 0.5)
            p0 = 60.0
        elif sym == "SOXS":
            rets = np.clip(-3.0 * semi, -0.5, 0.5)
            p0 = 30.0
        elif sym == "NVDA":
            rets = semi + rng.normal(0.0004, 0.012, size=n_days)
            p0 = 120.0
        else:
            rets = 0.9 * market + rng.normal(0.0002, 0.010, size=n_days)
            p0 = 180.0
        prices = p0 * np.cumprod(1.0 + rets)
        series_map[sym] = prices

    return pd.DataFrame(series_map, index=dates)
