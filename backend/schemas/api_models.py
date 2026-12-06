"""Canonical Pydantic v2 API request and response contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AccountCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    brokerage: str = Field(default="Personal Brokerage", max_length=120)
    account_type: str = Field(default="TAXABLE", max_length=40)
    base_currency: str = Field(default="USD", max_length=10)
    is_default: bool = False
    notes: str | None = None


class AccountResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    brokerage: str
    account_type: str
    base_currency: str
    is_default: bool
    notes: str | None = None
    created_at: datetime
    updated_at: datetime


class PositionPayload(BaseModel):
    ticker: str
    quantity: float
    average_cost: float | None = None
    current_price: float | None = None
    market_value: float | None = None
    unrealized_pnl: float | None = None
    currency: str = "USD"
    asset_type: str = "COMMON_STOCK"
    sector: str | None = None


class PositionResponse(PositionPayload):
    model_config = ConfigDict(from_attributes=True)
    id: int


class ManualSnapshotRequest(BaseModel):
    cash_balance: float = Field(..., ge=0.0)
    currency: str = "USD"
    reported_total_equity: float | None = None
    positions: list[PositionPayload] = Field(default_factory=list)
    notes: str | None = None


class CashUpdateRequest(BaseModel):
    cash_balance: float = Field(..., ge=0.0)
    notes: str | None = None


class SnapshotConfirmRequest(BaseModel):
    cash_balance: float | None = Field(default=None, ge=0.0)
    currency: str | None = None
    positions: list[PositionPayload] | None = None
    notes: str | None = None


class SnapshotResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    account_id: int
    status: str
    source_type: str
    source_hash: str | None = None
    cash_balance: float
    currency: str
    reported_total_equity: float | None = None
    parsed_confidence: float | None = None
    validation_warnings: list[str] = Field(default_factory=list)
    notes: str | None = None
    snapshot_at: datetime
    confirmed_at: datetime | None = None
    created_at: datetime
    positions: list[PositionResponse] = Field(default_factory=list)


class TransactionCreateRequest(BaseModel):
    action: str
    ticker: str | None = None
    quantity: float = 0.0
    price: float = 0.0
    fees: float = 0.0
    currency: str = "USD"
    notes: str | None = None


class ScannerRequest(BaseModel):
    candidate_pool_size: int = Field(default=60, ge=5, le=200)
    tickers: list[str] | None = None
    sector: str | None = None
    asset_types: list[str] | None = None
    include_leveraged: bool = True
    min_score: float = Field(default=0.0, ge=0.0, le=100.0)
    max_volatility: float | None = Field(default=None, gt=0.0)
    min_dollar_volume: float = Field(default=5_000_000.0, ge=0.0)
    horizon_days: int = Field(default=20)


class StrategyGenerateRequest(BaseModel):
    candidate_tickers: list[str] | None = None
    persist: bool = True


class EventScanRequest(BaseModel):
    account_id: int | None = None
    extra_tickers: list[str] | None = None
    auto_process_p0: bool = True


class WhatIfRequest(BaseModel):
    share_deltas: dict[str, float] = Field(default_factory=dict)
    cash_delta: float = 0.0
    weight_overrides: dict[str, float] | None = None
    market_shock_pct: float = Field(default=0.0, ge=-0.95, le=2.0)
    sector_shock_name: str | None = None
    sector_shock_pct: float = Field(default=0.0, ge=-0.95, le=2.0)
    leveraged_vol_multiplier: float = Field(default=1.0, ge=0.5, le=5.0)
    leveraged_chop_days: int = Field(default=20, ge=5, le=90)


class BacktestRunRequest(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "XLK"])
    strategy_name: str = "CVaR Factor Strategy"
    lookback_days: int = Field(default=365, ge=140, le=1800)
    rebalance_every_days: int = Field(default=20, ge=5, le=90)
    warmup_days: int = Field(default=90, ge=40, le=252)
    transaction_cost_bps: float = Field(default=5.0, ge=0.0, le=100.0)
    slippage_bps: float = Field(default=5.0, ge=0.0, le=100.0)
    min_cash_ratio: float = Field(default=0.10, ge=0.0, le=0.90)
    max_single_weight: float = Field(default=0.25, ge=0.05, le=1.0)


class SettingsUpdateRequest(BaseModel):
    params: dict[str, Any]
