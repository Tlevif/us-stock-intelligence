"""Portfolio Management Service: accounts, snapshots, pending review, transactions, live valuation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.data.models import AssetType
from backend.data.service import MarketDataService
from backend.portfolio.csv_importer import parse_brokerage_csv
from backend.portfolio.screenshot_parser import VisionClient, parse_brokerage_screenshot
from backend.portfolio.validation import PositionInput, validate_snapshot_payload
from config.settings import load_leveraged_etf_registry
from database.models import Account, PortfolioSnapshot, Position, Security, Transaction


class PortfolioService:
    """Manages accounts, immutable snapshot history, pending imports, cash, and live valuation."""

    def __init__(self, market_data: MarketDataService | None = None) -> None:
        self.market_data = market_data

    # ------------------------------------------------------------------
    # Accounts
    # ------------------------------------------------------------------
    def create_account(
        self,
        db: Session,
        name: str,
        brokerage: str = "Personal Brokerage",
        account_type: str = "TAXABLE",
        base_currency: str = "USD",
        is_default: bool = False,
        notes: str | None = None,
    ) -> Account:
        if is_default:
            existing_defaults = db.execute(select(Account).where(Account.is_default.is_(True))).scalars().all()
            for acc in existing_defaults:
                acc.is_default = False

        existing_count = len(db.execute(select(Account.id)).scalars().all())
        account = Account(
            name=name.strip(),
            brokerage=brokerage.strip(),
            account_type=account_type.strip().upper(),
            base_currency=base_currency.strip().upper(),
            is_default=is_default or (existing_count == 0),
            notes=notes,
        )
        db.add(account)
        db.commit()
        db.refresh(account)
        return account

    def list_accounts(self, db: Session) -> list[Account]:
        return list(
            db.execute(select(Account).order_by(Account.is_default.desc(), Account.id.asc())).scalars().all()
        )

    def get_account(self, db: Session, account_id: int) -> Account | None:
        return db.get(Account, account_id)

    def delete_account(self, db: Session, account_id: int) -> bool:
        acc = db.get(Account, account_id)
        if acc is None:
            return False
        db.delete(acc)
        db.commit()
        return True

    # ------------------------------------------------------------------
    # Confirmed Snapshot Queries (strictly ignores pending_review / rejected)
    # ------------------------------------------------------------------
    def get_latest_confirmed_snapshot(self, db: Session, account_id: int) -> PortfolioSnapshot | None:
        stmt = (
            select(PortfolioSnapshot)
            .options(selectinload(PortfolioSnapshot.positions))
            .where(
                PortfolioSnapshot.account_id == account_id,
                PortfolioSnapshot.status == "confirmed",
            )
            .order_by(PortfolioSnapshot.confirmed_at.desc(), PortfolioSnapshot.id.desc())
            .limit(1)
            .execution_options(populate_existing=True)
        )
        return db.execute(stmt).scalar_one_or_none()

    def list_snapshots(
        self, db: Session, account_id: int, status: str | None = None
    ) -> list[PortfolioSnapshot]:
        stmt = (
            select(PortfolioSnapshot)
            .options(selectinload(PortfolioSnapshot.positions))
            .where(PortfolioSnapshot.account_id == account_id)
        )
        if status:
            stmt = stmt.where(PortfolioSnapshot.status == status)
        stmt = stmt.order_by(
            PortfolioSnapshot.created_at.desc(), PortfolioSnapshot.id.desc()
        ).execution_options(populate_existing=True)
        return list(db.execute(stmt).scalars().all())

    def get_snapshot(self, db: Session, snapshot_id: int) -> PortfolioSnapshot | None:
        stmt = (
            select(PortfolioSnapshot)
            .options(selectinload(PortfolioSnapshot.positions))
            .where(PortfolioSnapshot.id == snapshot_id)
            .execution_options(populate_existing=True)
        )
        return db.execute(stmt).scalar_one_or_none()

    # ------------------------------------------------------------------
    # Manual & Pending Snapshot Creation / Confirmation
    # ------------------------------------------------------------------
    def create_manual_snapshot(
        self,
        db: Session,
        account_id: int,
        cash_balance: float,
        positions: list[PositionInput],
        currency: str = "USD",
        reported_total_equity: float | None = None,
        allow_fractional_shares: bool = False,
        notes: str | None = None,
    ) -> PortfolioSnapshot:
        """Create and immediately confirm a manual user-entered snapshot."""
        account = db.get(Account, account_id)
        if account is None:
            raise ValueError(f"Account {account_id} not found.")

        validation = validate_snapshot_payload(
            positions=positions,
            cash_balance=cash_balance,
            currency=currency,
            reported_total_equity=reported_total_equity,
            allow_fractional_shares=allow_fractional_shares,
        )
        if not validation.is_valid:
            raise ValueError("; ".join(validation.errors))

        return self._persist_confirmed_snapshot(
            db=db,
            account_id=account_id,
            source_type="manual",
            cash_balance=validation.normalized_cash,
            currency=validation.normalized_currency,
            positions=validation.normalized_positions,
            reported_total_equity=reported_total_equity,
            warnings=validation.warnings,
            notes=notes,
        )

    def update_cash_balance(
        self,
        db: Session,
        account_id: int,
        new_cash_balance: float,
        notes: str | None = None,
    ) -> PortfolioSnapshot:
        """Update cash balance cleanly while preserving existing confirmed positions."""
        if new_cash_balance < 0:
            raise ValueError("Cash balance cannot be negative.")
        latest = self.get_latest_confirmed_snapshot(db, account_id)
        existing_positions: list[PositionInput] = []
        currency = "USD"
        if latest is not None:
            currency = latest.currency
            existing_positions = [
                PositionInput(
                    ticker=p.ticker,
                    quantity=p.quantity,
                    average_cost=p.average_cost,
                    current_price=p.current_price,
                    market_value=p.market_value,
                    unrealized_pnl=p.unrealized_pnl,
                    currency=p.currency,
                    asset_type=p.asset_type,
                    sector=p.sector,
                )
                for p in latest.positions
            ]
        return self._persist_confirmed_snapshot(
            db=db,
            account_id=account_id,
            source_type="manual_cash_update",
            cash_balance=float(new_cash_balance),
            currency=currency,
            positions=existing_positions,
            warnings=[],
            notes=notes or "Updated cash balance",
        )

    def create_pending_snapshot_from_csv(
        self,
        db: Session,
        account_id: int,
        csv_bytes: bytes,
        allow_fractional_shares: bool = False,
    ) -> PortfolioSnapshot:
        """Parse brokerage CSV into a pending_review snapshot requiring explicit confirmation."""
        account = db.get(Account, account_id)
        if account is None:
            raise ValueError(f"Account {account_id} not found.")

        parsed = parse_brokerage_csv(csv_bytes)
        existing_hashes = self._existing_hashes(db, account_id)
        validation = validate_snapshot_payload(
            positions=parsed.positions,
            cash_balance=parsed.cash_balance,
            currency=parsed.currency,
            allow_fractional_shares=allow_fractional_shares,
            existing_hashes=existing_hashes,
            source_hash=parsed.source_hash,
        )
        warnings = [*parsed.warnings, *validation.warnings, *validation.errors]

        snap = PortfolioSnapshot(
            account_id=account_id,
            status="pending_review",
            source_type="csv",
            source_hash=parsed.source_hash,
            cash_balance=validation.normalized_cash,
            currency=validation.normalized_currency,
            parsed_confidence=1.0 if validation.is_valid else 0.5,
            raw_extraction={"row_count": len(parsed.positions)},
            validation_warnings=warnings,
        )
        db.add(snap)
        db.flush()
        for pos in validation.normalized_positions:
            self._add_position_row(db, snap.id, pos)
        db.commit()
        return self.get_snapshot(db, snap.id)  # type: ignore[return-value]

    def create_pending_snapshot_from_screenshot(
        self,
        db: Session,
        account_id: int,
        image_bytes: bytes,
        vision_client: VisionClient | None = None,
        allow_fractional_shares: bool = False,
    ) -> PortfolioSnapshot:
        """Parse brokerage screenshot into a pending_review snapshot; NEVER auto-confirms."""
        account = db.get(Account, account_id)
        if account is None:
            raise ValueError(f"Account {account_id} not found.")

        extraction = parse_brokerage_screenshot(image_bytes, vision_client=vision_client)
        existing_hashes = self._existing_hashes(db, account_id)
        validation = validate_snapshot_payload(
            positions=extraction.positions,
            cash_balance=extraction.cash_balance,
            currency=extraction.currency,
            reported_total_equity=extraction.reported_total_equity,
            allow_fractional_shares=allow_fractional_shares,
            existing_hashes=existing_hashes,
            source_hash=extraction.source_hash,
        )
        warnings = [*extraction.warnings, *validation.warnings, *validation.errors]

        snap = PortfolioSnapshot(
            account_id=account_id,
            status="pending_review",
            source_type="screenshot",
            source_hash=extraction.source_hash,
            cash_balance=validation.normalized_cash,
            currency=validation.normalized_currency,
            reported_total_equity=extraction.reported_total_equity,
            parsed_confidence=extraction.confidence,
            raw_extraction=extraction.raw_payload,
            validation_warnings=warnings,
        )
        db.add(snap)
        db.flush()
        for pos in validation.normalized_positions:
            self._add_position_row(db, snap.id, pos)
        db.commit()
        return self.get_snapshot(db, snap.id)  # type: ignore[return-value]

    def update_and_confirm_snapshot(
        self,
        db: Session,
        snapshot_id: int,
        cash_balance: float | None = None,
        positions: list[PositionInput] | None = None,
        currency: str | None = None,
        allow_fractional_shares: bool = False,
        notes: str | None = None,
    ) -> PortfolioSnapshot:
        """Apply user corrections to a pending_review snapshot and confirm it."""
        snap = self.get_snapshot(db, snapshot_id)
        if snap is None:
            raise ValueError(f"Snapshot {snapshot_id} not found.")
        if snap.status not in {"pending_review", "confirmed"}:
            raise ValueError(f"Snapshot {snapshot_id} has status '{snap.status}' and cannot be confirmed.")

        final_cash = snap.cash_balance if cash_balance is None else float(cash_balance)
        final_curr = (currency or snap.currency).strip().upper()
        final_positions = (
            positions
            if positions is not None
            else [
                PositionInput(
                    ticker=p.ticker,
                    quantity=p.quantity,
                    average_cost=p.average_cost,
                    current_price=p.current_price,
                    market_value=p.market_value,
                    unrealized_pnl=p.unrealized_pnl,
                    currency=p.currency,
                    asset_type=p.asset_type,
                    sector=p.sector,
                )
                for p in snap.positions
            ]
        )

        validation = validate_snapshot_payload(
            positions=final_positions,
            cash_balance=final_cash,
            currency=final_curr,
            reported_total_equity=snap.reported_total_equity,
            allow_fractional_shares=allow_fractional_shares,
        )
        if not validation.is_valid:
            raise ValueError("; ".join(validation.errors))

        self._supersede_previous_confirmed(db, snap.account_id, exclude_id=snap.id)

        # Replace positions cleanly with user-confirmed rows
        snap.positions.clear()
        db.flush()

        snap.cash_balance = validation.normalized_cash
        snap.currency = validation.normalized_currency
        snap.validation_warnings = validation.warnings
        snap.status = "confirmed"
        snap.confirmed_at = datetime.now(UTC)
        if notes is not None:
            snap.notes = notes

        for pos in validation.normalized_positions:
            self._add_position_row(db, snap.id, pos)

        db.commit()
        db.expire(snap, ["positions"])
        return self.get_snapshot(db, snap.id)  # type: ignore[return-value]

    def reject_snapshot(self, db: Session, snapshot_id: int) -> PortfolioSnapshot:
        snap = self.get_snapshot(db, snapshot_id)
        if snap is None:
            raise ValueError(f"Snapshot {snapshot_id} not found.")
        snap.status = "rejected"
        db.commit()
        db.refresh(snap)
        return snap

    # ------------------------------------------------------------------
    # Transactions & Snapshot Diff
    # ------------------------------------------------------------------
    def record_transaction(
        self,
        db: Session,
        account_id: int,
        action: str,
        ticker: str | None = None,
        quantity: float = 0.0,
        price: float = 0.0,
        fees: float = 0.0,
        currency: str = "USD",
        notes: str | None = None,
        executed_at: datetime | None = None,
    ) -> Transaction:
        tx = Transaction(
            account_id=account_id,
            ticker=ticker.strip().upper() if ticker else None,
            action=action.strip().upper(),
            quantity=float(quantity),
            price=float(price),
            fees=float(fees),
            total_amount=float(quantity * price + fees),
            currency=currency.strip().upper(),
            notes=notes,
            executed_at=executed_at or datetime.now(UTC),
        )
        db.add(tx)
        db.commit()
        db.refresh(tx)
        return tx

    def list_transactions(self, db: Session, account_id: int, limit: int = 100) -> list[Transaction]:
        stmt = (
            select(Transaction)
            .where(Transaction.account_id == account_id)
            .order_by(Transaction.executed_at.desc(), Transaction.id.desc())
            .limit(limit)
        )
        return list(db.execute(stmt).scalars().all())

    def get_snapshot_diff(
        self, db: Session, base_snapshot_id: int, target_snapshot_id: int
    ) -> dict[str, Any]:
        s1 = self.get_snapshot(db, base_snapshot_id)
        s2 = self.get_snapshot(db, target_snapshot_id)
        if s1 is None or s2 is None:
            raise ValueError("One or both snapshots not found.")

        m1 = {p.ticker: p.quantity for p in s1.positions}
        m2 = {p.ticker: p.quantity for p in s2.positions}
        all_tickers = sorted(set(m1) | set(m2))
        changes = []
        for t in all_tickers:
            q1 = m1.get(t, 0.0)
            q2 = m2.get(t, 0.0)
            if abs(q2 - q1) > 1e-6:
                changes.append({"ticker": t, "from_qty": q1, "to_qty": q2, "delta_qty": q2 - q1})

        return {
            "base_snapshot_id": s1.id,
            "target_snapshot_id": s2.id,
            "cash_delta": round(s2.cash_balance - s1.cash_balance, 2),
            "position_changes": changes,
        }

    # ------------------------------------------------------------------
    # Live Valuation (strictly uses latest confirmed snapshot + real prices)
    # ------------------------------------------------------------------
    def compute_portfolio_valuation(
        self,
        db: Session,
        account_id: int,
        price_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Value latest confirmed snapshot using live/latest market prices and sector breakdown."""
        snap = self.get_latest_confirmed_snapshot(db, account_id)
        if snap is None:
            return {
                "account_id": account_id,
                "has_confirmed_snapshot": False,
                "snapshot_id": None,
                "cash_balance": 0.0,
                "positions_market_value": 0.0,
                "total_equity": 0.0,
                "cash_ratio": 0.0,
                "total_unrealized_pnl": 0.0,
                "positions": [],
                "sector_breakdown": {},
                "asset_type_breakdown": {},
                "data_timestamps": {},
                "warnings": ["No confirmed portfolio snapshot exists for this account yet."],
            }

        lev_registry = load_leveraged_etf_registry()
        sec_rows = {
            s.ticker: s
            for s in db.execute(
                select(Security).where(Security.ticker.in_([p.ticker for p in snap.positions]))
            )
            .scalars()
            .all()
        }

        valued_positions: list[dict[str, Any]] = []
        sector_values: dict[str, float] = {}
        asset_type_values: dict[str, float] = {}
        data_timestamps: dict[str, str] = {}
        warnings: list[str] = list(snap.validation_warnings or [])

        positions_mv = 0.0
        total_cost_basis = 0.0
        total_unrealized_pnl = 0.0
        has_cost_basis = False

        for pos in snap.positions:
            price = None
            is_delayed = True
            source = "snapshot"
            ts_iso = snap.snapshot_at.isoformat()

            if price_overrides and pos.ticker in price_overrides:
                price = float(price_overrides[pos.ticker])
                source = "override"
                ts_iso = datetime.now(UTC).isoformat()
            elif self.market_data is not None:
                try:
                    quote, q_rep = self.market_data.get_quote(pos.ticker)
                    price = quote.price
                    is_delayed = quote.is_delayed
                    source = quote.source
                    ts_iso = quote.data_timestamp.isoformat()
                    if q_rep.is_stale:
                        warnings.extend(q_rep.warnings)
                except Exception as exc:
                    warnings.append(f"{pos.ticker}: live quote unavailable ({exc}); using snapshot price.")

            if price is None:
                price = pos.current_price
                if price is None and pos.market_value and pos.quantity > 0:
                    price = pos.market_value / pos.quantity

            if price is None:
                warnings.append(f"{pos.ticker}: missing price; valued at 0.0.")
                price = 0.0

            mv = float(pos.quantity * price)
            positions_mv += mv

            pnl = None
            pnl_pct = None
            if pos.average_cost is not None and pos.average_cost > 0:
                has_cost_basis = True
                cost = pos.quantity * pos.average_cost
                total_cost_basis += cost
                pnl = mv - cost
                pnl_pct = pnl / cost
                total_unrealized_pnl += pnl

            sec_meta = sec_rows.get(pos.ticker)
            lev_meta = lev_registry.get(pos.ticker)

            sector = pos.sector or (sec_meta.sector if sec_meta else None) or (lev_meta["sector"] if lev_meta else None) or "Unclassified"
            asset_type = pos.asset_type
            if lev_meta:
                asset_type = (
                    AssetType.INVERSE_ETF.value
                    if lev_meta.get("inverse_flag")
                    else AssetType.LEVERAGED_ETF.value
                )
            elif sec_meta:
                asset_type = sec_meta.asset_type

            sector_values[sector] = sector_values.get(sector, 0.0) + mv
            asset_type_values[asset_type] = asset_type_values.get(asset_type, 0.0) + mv
            data_timestamps[pos.ticker] = ts_iso

            valued_positions.append(
                {
                    "ticker": pos.ticker,
                    "quantity": pos.quantity,
                    "average_cost": pos.average_cost,
                    "current_price": round(price, 4),
                    "market_value": round(mv, 2),
                    "unrealized_pnl": round(pnl, 2) if pnl is not None else None,
                    "unrealized_pnl_pct": round(pnl_pct, 4) if pnl_pct is not None else None,
                    "sector": sector,
                    "asset_type": asset_type,
                    "leveraged_multiple": float(lev_meta["multiple"]) if lev_meta else (sec_meta.leveraged_multiple if sec_meta else 1.0),
                    "inverse_flag": bool(lev_meta["inverse_flag"]) if lev_meta else (sec_meta.inverse_flag if sec_meta else False),
                    "source": source,
                    "is_delayed": is_delayed,
                    "data_timestamp": ts_iso,
                }
            )

        total_equity = float(snap.cash_balance + positions_mv)
        cash_ratio = (snap.cash_balance / total_equity) if total_equity > 0 else 1.0

        for item in valued_positions:
            item["weight"] = round(item["market_value"] / total_equity, 6) if total_equity > 0 else 0.0

        sector_breakdown = (
            {k: round(v / total_equity, 4) for k, v in sorted(sector_values.items(), key=lambda x: -x[1])}
            if total_equity > 0
            else {}
        )
        asset_type_breakdown = (
            {k: round(v / total_equity, 4) for k, v in sorted(asset_type_values.items(), key=lambda x: -x[1])}
            if total_equity > 0
            else {}
        )

        return {
            "account_id": account_id,
            "has_confirmed_snapshot": True,
            "snapshot_id": snap.id,
            "confirmed_at": snap.confirmed_at.isoformat() if snap.confirmed_at else None,
            "cash_balance": round(snap.cash_balance, 2),
            "positions_market_value": round(positions_mv, 2),
            "total_equity": round(total_equity, 2),
            "cash_ratio": round(cash_ratio, 4),
            "total_unrealized_pnl": round(total_unrealized_pnl, 2) if has_cost_basis else 0.0,
            "total_unrealized_pnl_pct": (
                round(total_unrealized_pnl / total_cost_basis, 4)
                if (has_cost_basis and total_cost_basis > 0)
                else 0.0
            ),
            "currency": snap.currency,
            "positions": valued_positions,
            "sector_breakdown": sector_breakdown,
            "asset_type_breakdown": asset_type_breakdown,
            "data_timestamps": data_timestamps,
            "warnings": warnings,
        }

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------
    def _persist_confirmed_snapshot(
        self,
        db: Session,
        account_id: int,
        source_type: str,
        cash_balance: float,
        currency: str,
        positions: list[PositionInput],
        reported_total_equity: float | None = None,
        warnings: list[str] | None = None,
        notes: str | None = None,
    ) -> PortfolioSnapshot:
        self._supersede_previous_confirmed(db, account_id)
        now = datetime.now(UTC)
        snap = PortfolioSnapshot(
            account_id=account_id,
            status="confirmed",
            source_type=source_type,
            cash_balance=cash_balance,
            currency=currency,
            reported_total_equity=reported_total_equity,
            parsed_confidence=1.0,
            validation_warnings=warnings or [],
            notes=notes,
            snapshot_at=now,
            confirmed_at=now,
        )
        db.add(snap)
        db.flush()
        for pos in positions:
            self._add_position_row(db, snap.id, pos)
        db.commit()
        return self.get_snapshot(db, snap.id)  # type: ignore[return-value]

    @staticmethod
    def _supersede_previous_confirmed(
        db: Session, account_id: int, exclude_id: int | None = None
    ) -> None:
        stmt = select(PortfolioSnapshot).where(
            PortfolioSnapshot.account_id == account_id,
            PortfolioSnapshot.status == "confirmed",
        )
        if exclude_id is not None:
            stmt = stmt.where(PortfolioSnapshot.id != exclude_id)
        rows = db.execute(stmt).scalars().all()
        for r in rows:
            r.status = "superseded"

    @staticmethod
    def _existing_hashes(db: Session, account_id: int) -> set[str]:
        rows = (
            db.execute(
                select(PortfolioSnapshot.source_hash).where(
                    PortfolioSnapshot.account_id == account_id,
                    PortfolioSnapshot.source_hash.is_not(None),
                )
            )
            .scalars()
            .all()
        )
        return {h for h in rows if h}

    @staticmethod
    def _add_position_row(db: Session, snapshot_id: int, pos: PositionInput) -> None:
        lev_registry = load_leveraged_etf_registry()
        lev = lev_registry.get(pos.ticker)
        asset_type = pos.asset_type
        sector = pos.sector
        if lev:
            asset_type = (
                AssetType.INVERSE_ETF.value if lev.get("inverse_flag") else AssetType.LEVERAGED_ETF.value
            )
            sector = sector or lev.get("sector")

        mv = pos.market_value
        if mv is None and pos.current_price is not None:
            mv = pos.quantity * pos.current_price

        db.add(
            Position(
                snapshot_id=snapshot_id,
                ticker=pos.ticker,
                quantity=pos.quantity,
                average_cost=pos.average_cost,
                current_price=pos.current_price,
                market_value=mv,
                unrealized_pnl=pos.unrealized_pnl,
                currency=pos.currency,
                asset_type=asset_type,
                sector=sector,
            )
        )
