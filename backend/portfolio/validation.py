"""Portfolio snapshot validation, duplicate detection, and reconciliation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from pydantic import BaseModel

TICKER_REGEX = re.compile(r"^[A-Z]{1,6}([.-][A-Z])?$")
SUPPORTED_CURRENCIES = {"USD", "EUR", "GBP", "CAD", "HKD", "JPY", "CNH", "CNY"}


class PositionInput(BaseModel):
    """Canonical position input for manual entry, CSV import, or confirmed screenshot."""

    ticker: str
    quantity: float
    average_cost: float | None = None
    current_price: float | None = None
    market_value: float | None = None
    unrealized_pnl: float | None = None
    currency: str = "USD"
    asset_type: str = "COMMON_STOCK"
    sector: str | None = None


@dataclass
class SnapshotValidationResult:
    """Result of validating a snapshot payload."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    normalized_positions: list[PositionInput] = field(default_factory=list)
    normalized_cash: float = 0.0
    normalized_currency: str = "USD"


def compute_source_hash(raw_bytes: bytes) -> str:
    """Compute SHA-256 fingerprint for duplicate CSV/screenshot import detection."""
    return hashlib.sha256(raw_bytes).hexdigest()


def validate_snapshot_payload(
    positions: list[PositionInput],
    cash_balance: float,
    currency: str = "USD",
    reported_total_equity: float | None = None,
    allow_fractional_shares: bool = False,
    existing_hashes: set[str] | None = None,
    source_hash: str | None = None,
) -> SnapshotValidationResult:
    """Validate positions, cash, prices, currency, total equity, and duplicate imports."""
    errors: list[str] = []
    warnings: list[str] = []

    curr = currency.strip().upper()
    if curr not in SUPPORTED_CURRENCIES:
        errors.append(f"Unsupported currency '{currency}'.")
    elif curr != "USD":
        warnings.append(f"Non-USD currency '{curr}' detected; US equity analytics assume USD.")

    if cash_balance < 0:
        errors.append(f"Cash balance cannot be negative ({cash_balance}).")

    if source_hash and existing_hashes and source_hash in existing_hashes:
        warnings.append("Duplicate import detected: identical file/screenshot hash already exists.")

    seen_tickers: dict[str, int] = {}
    normalized: list[PositionInput] = []
    positions_market_value = 0.0

    for idx, pos in enumerate(positions):
        sym = pos.ticker.strip().upper()
        if not TICKER_REGEX.match(sym):
            errors.append(f"Row {idx + 1}: invalid US ticker symbol '{pos.ticker}'.")
            continue

        if pos.quantity <= 0:
            errors.append(f"{sym}: share quantity must be > 0 (got {pos.quantity}).")
            continue

        if not allow_fractional_shares and abs(pos.quantity - round(pos.quantity)) > 1e-6:
            warnings.append(
                f"{sym}: fractional quantity ({pos.quantity}) detected while whole-share mode is enabled."
            )

        if pos.current_price is not None and pos.current_price <= 0:
            errors.append(f"{sym}: current_price must be positive (got {pos.current_price}).")
        if pos.average_cost is not None and pos.average_cost < 0:
            errors.append(f"{sym}: average_cost cannot be negative (got {pos.average_cost}).")

        pos_curr = pos.currency.strip().upper()
        if pos_curr not in SUPPORTED_CURRENCIES:
            errors.append(f"{sym}: unsupported position currency '{pos.currency}'.")

        mv = pos.market_value
        if mv is None and pos.current_price is not None:
            mv = pos.quantity * pos.current_price
        elif mv is not None and pos.current_price is not None:
            expected_mv = pos.quantity * pos.current_price
            if expected_mv > 0 and abs(mv - expected_mv) / expected_mv > 0.03:
                warnings.append(
                    f"{sym}: market_value ({mv:.2f}) differs from qty * price ({expected_mv:.2f})."
                )

        if mv is not None:
            positions_market_value += mv

        if sym in seen_tickers:
            warnings.append(f"Duplicate ticker '{sym}' merged into single position entry.")
            prev = normalized[seen_tickers[sym]]
            total_qty = prev.quantity + pos.quantity
            avg_cost = prev.average_cost
            if prev.average_cost is not None and pos.average_cost is not None:
                avg_cost = (
                    (prev.quantity * prev.average_cost) + (pos.quantity * pos.average_cost)
                ) / total_qty
            prev.quantity = total_qty
            prev.average_cost = avg_cost
            if mv is not None:
                prev.market_value = (prev.market_value or 0.0) + mv
            continue

        seen_tickers[sym] = len(normalized)
        normalized.append(
            PositionInput(
                ticker=sym,
                quantity=float(pos.quantity),
                average_cost=float(pos.average_cost) if pos.average_cost is not None else None,
                current_price=float(pos.current_price) if pos.current_price is not None else None,
                market_value=float(mv) if mv is not None else None,
                unrealized_pnl=float(pos.unrealized_pnl) if pos.unrealized_pnl is not None else None,
                currency=pos_curr,
                asset_type=pos.asset_type.strip().upper(),
                sector=pos.sector,
            )
        )

    if reported_total_equity is not None and reported_total_equity > 0 and positions_market_value > 0:
        computed_total = cash_balance + positions_market_value
        diff_pct = abs(computed_total - reported_total_equity) / reported_total_equity
        if diff_pct > 0.02:
            warnings.append(
                f"Computed total equity ({computed_total:,.2f}) differs from reported ({reported_total_equity:,.2f}) by {diff_pct:.1%}."
            )

    return SnapshotValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        normalized_positions=normalized,
        normalized_cash=float(cash_balance),
        normalized_currency=curr,
    )
