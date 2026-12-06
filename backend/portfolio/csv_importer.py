"""Flexible brokerage CSV importer producing pending_review snapshot drafts."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field

from backend.portfolio.validation import PositionInput, compute_source_hash

_ALIAS_MAP = {
    "ticker": {"ticker", "symbol", "stock", "code", "security"},
    "quantity": {"quantity", "qty", "shares", "units", "position"},
    "average_cost": {"average_cost", "avg_cost", "cost_basis", "avg_price", "cost", "unit_cost"},
    "current_price": {"current_price", "price", "last", "last_price", "mark", "close"},
    "market_value": {"market_value", "value", "mv", "equity", "position_value"},
    "unrealized_pnl": {"unrealized_pnl", "unrealized_pl", "pnl", "gain_loss", "open_pnl"},
    "currency": {"currency", "ccy"},
    "asset_type": {"asset_type", "type"},
    "sector": {"sector"},
}


@dataclass
class CsvParseResult:
    positions: list[PositionInput] = field(default_factory=list)
    cash_balance: float = 0.0
    currency: str = "USD"
    source_hash: str = ""
    warnings: list[str] = field(default_factory=list)


def _clean_number(raw: str | None) -> float | None:
    if raw is None:
        return None
    txt = str(raw).strip()
    if not txt or txt in ("-", "--", "N/A", "nan", "NaN"):
        return None
    negative = txt.startswith("(") and txt.endswith(")")
    cleaned = re.sub(r"[$,%\s()]", "", txt)
    if not cleaned:
        return None
    val = float(cleaned)
    return -abs(val) if negative else val


def _resolve_col(header: list[str]) -> dict[str, int]:
    normalized = [re.sub(r"[^a-z0-9]+", "_", h.strip().lower()).strip("_") for h in header]
    mapping: dict[str, int] = {}
    for canonical, aliases in _ALIAS_MAP.items():
        for idx, col in enumerate(normalized):
            if col in aliases:
                mapping[canonical] = idx
                break
    return mapping


def parse_brokerage_csv(csv_bytes: bytes) -> CsvParseResult:
    """Parse brokerage CSV bytes into structured PositionInputs and separate cash."""
    src_hash = compute_source_hash(csv_bytes)
    text = csv_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if len(rows) < 2:
        return CsvParseResult(
            source_hash=src_hash,
            warnings=["CSV contains no data rows."],
        )

    col_map = _resolve_col(rows[0])
    warnings: list[str] = []
    if "ticker" not in col_map or "quantity" not in col_map:
        warnings.append("CSV header missing required Ticker/Symbol or Quantity/Shares columns.")
        return CsvParseResult(source_hash=src_hash, warnings=warnings)

    positions: list[PositionInput] = []
    cash_balance = 0.0
    currency = "USD"

    for r_idx, row in enumerate(rows[1:], start=2):
        def _cell(key: str, current_row: list[str] = row) -> str | None:
            idx = col_map.get(key)
            if idx is None or idx >= len(current_row):
                return None
            return current_row[idx]

        sym_raw = (_cell("ticker") or "").strip().upper()
        if not sym_raw:
            continue

        # Treat explicit cash rows separately from securities
        if sym_raw in {"CASH", "USD", "SPAXX", "FCASH", "MMF", "SWVXX"}:
            mv = _clean_number(_cell("market_value")) or _clean_number(_cell("quantity")) or 0.0
            cash_balance += max(0.0, mv)
            continue

        qty = _clean_number(_cell("quantity"))
        if qty is None or qty <= 0:
            warnings.append(f"Row {r_idx} ({sym_raw}): skipped due to missing/non-positive quantity.")
            continue

        row_curr = (_cell("currency") or "USD").strip().upper() or "USD"
        currency = row_curr
        positions.append(
            PositionInput(
                ticker=sym_raw,
                quantity=qty,
                average_cost=_clean_number(_cell("average_cost")),
                current_price=_clean_number(_cell("current_price")),
                market_value=_clean_number(_cell("market_value")),
                unrealized_pnl=_clean_number(_cell("unrealized_pnl")),
                currency=row_curr,
                asset_type=(_cell("asset_type") or "COMMON_STOCK").strip().upper(),
                sector=_cell("sector") or None,
            )
        )

    return CsvParseResult(
        positions=positions,
        cash_balance=round(cash_balance, 2),
        currency=currency,
        source_hash=src_hash,
        warnings=warnings,
    )
