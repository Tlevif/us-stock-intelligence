"""Health, Settings, Portfolio, and What-If FastAPI endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.api.deps import (
    get_event_engine,
    get_market_data_service,
    get_portfolio_service,
    get_whatif_simulator,
)
from backend.data.service import MarketDataService
from backend.decision.whatif import WhatIfSimulator
from backend.events.engine import EventEngine
from backend.portfolio.service import PortfolioService
from backend.portfolio.validation import PositionInput
from backend.schemas.api_models import (
    AccountCreateRequest,
    AccountResponse,
    CashUpdateRequest,
    ManualSnapshotRequest,
    SettingsUpdateRequest,
    SnapshotConfirmRequest,
    SnapshotResponse,
    TransactionCreateRequest,
    WhatIfRequest,
)
from config.settings import DEFAULT_INVESTMENT_PARAMS, get_settings
from database.base import get_db
from database.models import UserSetting

health_router = APIRouter(tags=["Health"])
settings_router = APIRouter(prefix="/settings", tags=["Settings"])
portfolio_router = APIRouter(prefix="/portfolio", tags=["Portfolio"])
whatif_router = APIRouter(prefix="/whatif", tags=["What-If"])


def _get_global_params(db: Session) -> dict[str, Any]:
    row = db.execute(select(UserSetting).where(UserSetting.scope == "global")).scalar_one_or_none()
    merged = dict(DEFAULT_INVESTMENT_PARAMS)
    if row and isinstance(row.params, dict):
        merged.update(row.params)
    return merged


@health_router.get("/health")
def health_check(
    db: Session = Depends(get_db),
    market_data: MarketDataService = Depends(get_market_data_service),
) -> dict[str, Any]:
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    settings = get_settings()
    return {
        "status": "ok" if db_ok else "degraded",
        "timestamp": datetime.now(UTC).isoformat(),
        "database_connected": db_ok,
        "redis_connected": market_data.cache.using_redis,
        "scheduler_enabled": settings.enable_scheduler,
        "providers": settings.provider_status_summary(),
    }


@settings_router.get("")
def get_user_settings(db: Session = Depends(get_db)) -> dict[str, Any]:
    settings = get_settings()
    return {
        "scope": "global",
        "params": _get_global_params(db),
        "providers": settings.provider_status_summary(),
    }


@settings_router.put("")
def update_user_settings(
    payload: SettingsUpdateRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    row = db.execute(select(UserSetting).where(UserSetting.scope == "global")).scalar_one_or_none()
    merged = dict(DEFAULT_INVESTMENT_PARAMS)
    if row and isinstance(row.params, dict):
        merged.update(row.params)
    merged.update(payload.params)

    if row is None:
        row = UserSetting(scope="global", params=merged)
        db.add(row)
    else:
        row.params = merged
    db.commit()
    db.refresh(row)
    return {
        "scope": "global",
        "params": row.params,
        "updated_at": row.updated_at.isoformat(),
        "providers": get_settings().provider_status_summary(),
    }


# ------------------------------------------------------------------
# Portfolio Endpoints
# ------------------------------------------------------------------
@portfolio_router.post("/accounts", response_model=AccountResponse, status_code=status.HTTP_201_CREATED)
def create_account(
    req: AccountCreateRequest,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> AccountResponse:
    acc = svc.create_account(
        db,
        name=req.name,
        brokerage=req.brokerage,
        account_type=req.account_type,
        base_currency=req.base_currency,
        is_default=req.is_default,
        notes=req.notes,
    )
    return AccountResponse.model_validate(acc)


@portfolio_router.get("/accounts", response_model=list[AccountResponse])
def list_accounts(
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> list[AccountResponse]:
    return [AccountResponse.model_validate(a) for a in svc.list_accounts(db)]


@portfolio_router.get("/accounts/{account_id}", response_model=AccountResponse)
def get_account(
    account_id: int,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> AccountResponse:
    acc = svc.get_account(db, account_id)
    if acc is None:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found.")
    return AccountResponse.model_validate(acc)


@portfolio_router.delete("/accounts/{account_id}")
def delete_account(
    account_id: int,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> dict[str, Any]:
    deleted = svc.delete_account(db, account_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found.")
    return {"deleted": True, "account_id": account_id}


@portfolio_router.get("/accounts/{account_id}/confirmed", response_model=SnapshotResponse | None)
def get_confirmed_snapshot(
    account_id: int,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> SnapshotResponse | None:
    snap = svc.get_latest_confirmed_snapshot(db, account_id)
    return SnapshotResponse.model_validate(snap) if snap else None


def _record_portfolio_change_event(
    db: Session,
    event_engine: EventEngine,
    account_id: int,
    snapshot_id: int,
    tickers: list[str],
    cash_balance: float,
) -> None:
    assets = sorted({t.upper() for t in tickers if t}) or ["CASH"]
    event_engine.ingest_or_merge_event(
        db,
        event_type="PORTFOLIO_CHANGE",
        title=f"Account {account_id} confirmed snapshot #{snapshot_id}",
        summary=(
            f"Confirmed snapshot #{snapshot_id} updated ({len(tickers)} positions, cash ${cash_balance:,.2f}); "
            "strategy re-evaluation recommended."
        ),
        affected_assets=assets,
        source="portfolio_service",
        held_tickers=set(assets),
        bucket_date=f"snap_{snapshot_id}",
        severity_override="P0",
        payload={"account_id": account_id, "snapshot_id": snapshot_id, "cash_balance": cash_balance},
    )


@portfolio_router.post("/accounts/{account_id}/snapshots/manual", response_model=SnapshotResponse)
def create_manual_snapshot(
    account_id: int,
    req: ManualSnapshotRequest,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
    event_engine: EventEngine = Depends(get_event_engine),
) -> SnapshotResponse:
    params = _get_global_params(db)
    allow_frac = bool(params.get("allow_fractional_shares", False))
    try:
        snap = svc.create_manual_snapshot(
            db,
            account_id=account_id,
            cash_balance=req.cash_balance,
            positions=[PositionInput(**p.model_dump()) for p in req.positions],
            currency=req.currency,
            reported_total_equity=req.reported_total_equity,
            allow_fractional_shares=allow_frac,
            notes=req.notes,
        )
        _record_portfolio_change_event(
            db,
            event_engine,
            account_id=account_id,
            snapshot_id=snap.id,
            tickers=[p.ticker for p in snap.positions],
            cash_balance=snap.cash_balance,
        )
        return SnapshotResponse.model_validate(snap)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@portfolio_router.post("/accounts/{account_id}/cash", response_model=SnapshotResponse)
def update_cash(
    account_id: int,
    req: CashUpdateRequest,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
    event_engine: EventEngine = Depends(get_event_engine),
) -> SnapshotResponse:
    try:
        snap = svc.update_cash_balance(db, account_id, req.cash_balance, notes=req.notes)
        _record_portfolio_change_event(
            db,
            event_engine,
            account_id=account_id,
            snapshot_id=snap.id,
            tickers=[p.ticker for p in snap.positions],
            cash_balance=snap.cash_balance,
        )
        return SnapshotResponse.model_validate(snap)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@portfolio_router.post("/accounts/{account_id}/snapshots/csv", response_model=SnapshotResponse)
async def upload_csv_snapshot(
    account_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> SnapshotResponse:
    params = _get_global_params(db)
    allow_frac = bool(params.get("allow_fractional_shares", False))
    raw = await file.read()
    try:
        snap = svc.create_pending_snapshot_from_csv(
            db, account_id=account_id, csv_bytes=raw, allow_fractional_shares=allow_frac
        )
        return SnapshotResponse.model_validate(snap)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@portfolio_router.post("/accounts/{account_id}/snapshots/screenshot", response_model=SnapshotResponse)
async def upload_screenshot_snapshot(
    account_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> SnapshotResponse:
    params = _get_global_params(db)
    allow_frac = bool(params.get("allow_fractional_shares", False))
    raw = await file.read()
    try:
        snap = svc.create_pending_snapshot_from_screenshot(
            db, account_id=account_id, image_bytes=raw, allow_fractional_shares=allow_frac
        )
        return SnapshotResponse.model_validate(snap)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@portfolio_router.get("/accounts/{account_id}/snapshots", response_model=list[SnapshotResponse])
def list_snapshots(
    account_id: int,
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> list[SnapshotResponse]:
    snaps = svc.list_snapshots(db, account_id, status=status_filter)
    return [SnapshotResponse.model_validate(s) for s in snaps]


@portfolio_router.get("/accounts/{account_id}/snapshots/diff")
def diff_snapshots(
    account_id: int,
    base_id: int,
    target_id: int,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> dict[str, Any]:
    _ = account_id
    try:
        return svc.get_snapshot_diff(db, base_id, target_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@portfolio_router.put("/snapshots/{snapshot_id}/confirm", response_model=SnapshotResponse)
def confirm_snapshot(
    snapshot_id: int,
    req: SnapshotConfirmRequest,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
    event_engine: EventEngine = Depends(get_event_engine),
) -> SnapshotResponse:
    params = _get_global_params(db)
    allow_frac = bool(params.get("allow_fractional_shares", False))
    try:
        positions = (
            [PositionInput(**p.model_dump()) for p in req.positions]
            if req.positions is not None
            else None
        )
        snap = svc.update_and_confirm_snapshot(
            db,
            snapshot_id=snapshot_id,
            cash_balance=req.cash_balance,
            positions=positions,
            currency=req.currency,
            allow_fractional_shares=allow_frac,
            notes=req.notes,
        )
        _record_portfolio_change_event(
            db,
            event_engine,
            account_id=snap.account_id,
            snapshot_id=snap.id,
            tickers=[p.ticker for p in snap.positions],
            cash_balance=snap.cash_balance,
        )
        return SnapshotResponse.model_validate(snap)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@portfolio_router.post("/snapshots/{snapshot_id}/reject", response_model=SnapshotResponse)
def reject_snapshot(
    snapshot_id: int,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> SnapshotResponse:
    try:
        snap = svc.reject_snapshot(db, snapshot_id)
        return SnapshotResponse.model_validate(snap)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@portfolio_router.post("/accounts/{account_id}/transactions")
def create_transaction(
    account_id: int,
    req: TransactionCreateRequest,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> dict[str, Any]:
    tx = svc.record_transaction(
        db,
        account_id=account_id,
        action=req.action,
        ticker=req.ticker,
        quantity=req.quantity,
        price=req.price,
        fees=req.fees,
        currency=req.currency,
        notes=req.notes,
    )
    return {
        "id": tx.id,
        "account_id": tx.account_id,
        "action": tx.action,
        "ticker": tx.ticker,
        "quantity": tx.quantity,
        "price": tx.price,
        "fees": tx.fees,
        "total_amount": tx.total_amount,
        "executed_at": tx.executed_at.isoformat(),
    }


@portfolio_router.get("/accounts/{account_id}/transactions")
def list_transactions(
    account_id: int,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> list[dict[str, Any]]:
    rows = svc.list_transactions(db, account_id)
    return [
        {
            "id": r.id,
            "account_id": r.account_id,
            "action": r.action,
            "ticker": r.ticker,
            "quantity": r.quantity,
            "price": r.price,
            "fees": r.fees,
            "total_amount": r.total_amount,
            "currency": r.currency,
            "notes": r.notes,
            "executed_at": r.executed_at.isoformat(),
        }
        for r in rows
    ]


@portfolio_router.get("/accounts/{account_id}/valuation")
def get_valuation(
    account_id: int,
    db: Session = Depends(get_db),
    svc: PortfolioService = Depends(get_portfolio_service),
) -> dict[str, Any]:
    return svc.compute_portfolio_valuation(db, account_id)


@whatif_router.post("/simulate/{account_id}")
def simulate_whatif(
    account_id: int,
    req: WhatIfRequest,
    db: Session = Depends(get_db),
    sim: WhatIfSimulator = Depends(get_whatif_simulator),
) -> dict[str, Any]:
    try:
        return sim.simulate(
            db,
            account_id=account_id,
            share_deltas=req.share_deltas,
            cash_delta=req.cash_delta,
            weight_overrides=req.weight_overrides,
            market_shock_pct=req.market_shock_pct,
            sector_shock_name=req.sector_shock_name,
            sector_shock_pct=req.sector_shock_pct,
            leveraged_vol_multiplier=req.leveraged_vol_multiplier,
            leveraged_chop_days=req.leveraged_chop_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
