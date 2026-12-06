"""SQLAlchemy ORM models for all 14 core US Stock Intelligence tables."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.base import Base, JSONType


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Account(Base):
    """Investment brokerage account container."""

    __tablename__ = "accounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    brokerage: Mapped[str] = mapped_column(String(120), nullable=False, default="Manual / Personal")
    account_type: Mapped[str] = mapped_column(String(40), nullable=False, default="TAXABLE")
    base_currency: Mapped[str] = mapped_column(String(10), nullable=False, default="USD")
    is_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    snapshots: Mapped[list[PortfolioSnapshot]] = relationship(
        back_populates="account", cascade="all, delete-orphan", passive_deletes=True
    )
    transactions: Mapped[list[Transaction]] = relationship(
        back_populates="account", cascade="all, delete-orphan", passive_deletes=True
    )
    strategy_reports: Mapped[list[StrategyReport]] = relationship(
        back_populates="account", cascade="all, delete-orphan", passive_deletes=True
    )


class PortfolioSnapshot(Base):
    """Point-in-time account state (pending_review -> confirmed/rejected/superseded)."""

    __tablename__ = "portfolio_snapshots"
    __table_args__ = (
        Index("ix_snapshots_account_status_confirmed", "account_id", "status", "confirmed_at"),
        Index("ix_snapshots_source_hash", "account_id", "source_hash"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_id: Mapped[int] = mapped_column(
        ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending_review")
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="manual")
    source_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cash_balance: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    currency: Mapped[str] = mapped_column(String(10), nullable=False, default="USD")
    reported_total_equity: Mapped[float | None] = mapped_column(Float, nullable=True)
    parsed_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_extraction: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    validation_warnings: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    snapshot_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    account: Mapped[Account] = relationship(back_populates="snapshots")
    positions: Mapped[list[Position]] = relationship(
        back_populates="snapshot", cascade="all, delete-orphan", passive_deletes=True
    )


class Position(Base):
    """Individual equity/ETF holding within a PortfolioSnapshot."""

    __tablename__ = "positions"
    __table_args__ = (Index("ix_positions_snapshot_ticker", "snapshot_id", "ticker"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("portfolio_snapshots.id", ondelete="CASCADE"), nullable=False, index=True
    )
    ticker: Mapped[str] = mapped_column(String(20), nullable=False)
    quantity: Mapped[float] = mapped_column(Float, nullable=False)
    average_cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    current_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    market_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    unrealized_pnl: Mapped[float | None] = mapped_column(Float, nullable=True)
    currency: Mapped[str] = mapped_column(String(10), nullable=False, default="USD")
    asset_type: Mapped[str] = mapped_column(String(32), nullable=False, default="COMMON_STOCK")
    sector: Mapped[str | None] = mapped_column(String(80), nullable=True)

    snapshot: Mapped[PortfolioSnapshot] = relationship(back_populates="positions")


class Transaction(Base):
    """Ledger of user-recorded trades and cash movements."""

    __tablename__ = "transactions"
    __table_args__ = (Index("ix_transactions_account_executed", "account_id", "executed_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_id: Mapped[int] = mapped_column(
        ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    ticker: Mapped[str | None] = mapped_column(String(20), nullable=True)
    action: Mapped[str] = mapped_column(String(32), nullable=False)  # BUY, SELL, DEPOSIT, WITHDRAW, DIVIDEND
    quantity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    price: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    fees: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_amount: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    currency: Mapped[str] = mapped_column(String(10), nullable=False, default="USD")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    account: Mapped[Account] = relationship(back_populates="transactions")


class Security(Base):
    """Master reference table for US-listed stocks and ETFs."""

    __tablename__ = "securities"
    __table_args__ = (
        Index("ix_securities_asset_type", "asset_type"),
        Index("ix_securities_sector", "sector"),
    )

    ticker: Mapped[str] = mapped_column(String(20), primary_key=True)
    company_name: Mapped[str] = mapped_column(String(255), nullable=False)
    exchange: Mapped[str] = mapped_column(String(40), nullable=False, default="UNKNOWN")
    asset_type: Mapped[str] = mapped_column(String(32), nullable=False, default="COMMON_STOCK")
    sector: Mapped[str | None] = mapped_column(String(80), nullable=True)
    industry: Mapped[str | None] = mapped_column(String(120), nullable=True)
    currency: Mapped[str] = mapped_column(String(10), nullable=False, default="USD")
    listing_status: Mapped[str] = mapped_column(String(24), nullable=False, default="ACTIVE")
    leveraged_multiple: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    inverse_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cik: Mapped[str | None] = mapped_column(String(16), nullable=True)
    market_cap: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_dollar_volume: Mapped[float | None] = mapped_column(Float, nullable=True)
    extra_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class PriceBar(Base):
    """Historical daily OHLCV market bars with explicit provenance."""

    __tablename__ = "price_bars"
    __table_args__ = (
        UniqueConstraint("ticker", "bar_date", "interval", "source", name="uq_price_bar_key"),
        Index("ix_price_bars_ticker_date", "ticker", "bar_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(20), nullable=False)
    bar_date: Mapped[date] = mapped_column(Date, nullable=False)
    interval: Mapped[str] = mapped_column(String(16), nullable=False, default="1d")
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    adj_close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    dividends: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    stock_splits: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="yfinance")
    is_delayed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class MacroObservation(Base):
    """Macroeconomic time-series observation (FRED / official series)."""

    __tablename__ = "macro_observations"
    __table_args__ = (
        UniqueConstraint("series_id", "observation_date", "source", name="uq_macro_obs_key"),
        Index("ix_macro_series_date", "series_id", "observation_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    series_id: Mapped[str] = mapped_column(String(32), nullable=False)
    observation_date: Mapped[date] = mapped_column(Date, nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    units: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="fred")
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class UserSetting(Base):
    """Persisted configurable investment parameters (Settings page)."""

    __tablename__ = "user_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, default="global")
    params: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class ModelRegistryEntry(Base):
    """Governance registry tracking model versions, parameters, and OOS metrics."""

    __tablename__ = "model_registry"
    __table_args__ = (
        UniqueConstraint("model_name", "version", name="uq_model_name_version"),
        Index("ix_model_registry_active", "model_name", "is_active"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    version: Mapped[str] = mapped_column(String(40), nullable=False)
    model_type: Mapped[str] = mapped_column(String(40), nullable=False)
    input_schema: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    parameters: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    oos_metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    benchmark_comparison: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_validated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class MarketEvent(Base):
    """Deduplicated event detected across holdings, market, or macro series."""

    __tablename__ = "market_events"
    __table_args__ = (
        Index("ix_market_events_severity_detected", "severity", "detected_at"),
        Index("ix_market_events_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    event_type: Mapped[str] = mapped_column(String(48), nullable=False)
    severity: Mapped[str] = mapped_column(String(8), nullable=False, default="P2")  # P0, P1, P2
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    affected_assets: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    source_published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="NEW")  # NEW, PROCESSED, FAILED
    occurrence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    execution_logs: Mapped[list[EventExecutionLog]] = relationship(
        back_populates="event", cascade="all, delete-orphan", passive_deletes=True
    )


class EventExecutionLog(Base):
    """Step-level audit record for the 9-step event processing pipeline."""

    __tablename__ = "event_execution_logs"
    __table_args__ = (Index("ix_event_exec_event_step", "event_id", "step_number"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("market_events.id", ondelete="CASCADE"), nullable=False, index=True
    )
    step_number: Mapped[int] = mapped_column(Integer, nullable=False)
    step_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)  # SUCCESS, SKIPPED, FAILED
    details: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    event: Mapped[MarketEvent] = relationship(back_populates="execution_logs")


class ResearchReport(Base):
    """Structured investment research report (fact/expectation/inference separated)."""

    __tablename__ = "research_reports"
    __table_args__ = (Index("ix_research_subject_created", "subject", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    subject: Mapped[str] = mapped_column(String(64), nullable=False)
    report_scope: Mapped[str] = mapped_column(String(32), nullable=False, default="TICKER")
    mode: Mapped[str] = mapped_column(String(32), nullable=False, default="deterministic_fallback")
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    data_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    conclusion: Mapped[str] = mapped_column(Text, nullable=False)
    report_payload: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class StrategyReport(Base):
    """Complete 8-section portfolio decision & trade-plan report."""

    __tablename__ = "strategy_reports"
    __table_args__ = (Index("ix_strategy_account_created", "account_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_id: Mapped[int] = mapped_column(
        ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("portfolio_snapshots.id", ondelete="CASCADE"), nullable=False
    )
    action_summary: Mapped[str] = mapped_column(String(32), nullable=False)  # REBALANCE, HOLD / NO TRADE
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    data_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    analysis_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    report_payload: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    account: Mapped[Account] = relationship(back_populates="strategy_reports")


class BacktestRun(Base):
    """Persisted walk-forward backtest run with benchmark comparison & upgrade delta."""

    __tablename__ = "backtest_runs"
    __table_args__ = (Index("ix_backtest_strategy_created", "strategy_name", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    strategy_name: Mapped[str] = mapped_column(String(80), nullable=False)
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    parameters: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    benchmarks: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    delta_vs_previous: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    equity_curve: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False, default=list)
    warnings: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
