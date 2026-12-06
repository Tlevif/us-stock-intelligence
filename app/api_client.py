"""HTTP API client isolating Streamlit UI completely from backend business logic."""

from __future__ import annotations

import os
from typing import Any

import httpx


class ApiClientError(RuntimeError):
    """Raised when the FastAPI backend returns an error or cannot be reached."""


class ApiClient:
    """Thin HTTP client targeting FastAPI /api/v1 endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 45.0) -> None:
        raw = base_url or os.getenv("API_BASE_URL", "http://localhost:8000")
        self.base_url = raw.rstrip("/") + "/api/v1"
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiClientError(f"Cannot connect to backend API at {self.base_url}: {exc}") from exc

        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            raise ApiClientError(f"API HTTP {resp.status_code}: {detail}")

        if not resp.content:
            return None
        return resp.json()

    # Health & Settings
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def get_settings(self) -> dict[str, Any]:
        return self._request("GET", "/settings")

    def update_settings(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", "/settings", json={"params": params})

    # Portfolio
    def list_accounts(self) -> list[dict[str, Any]]:
        return self._request("GET", "/portfolio/accounts")

    def create_account(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/portfolio/accounts", json=payload)

    def delete_account(self, account_id: int) -> dict[str, Any]:
        return self._request("DELETE", f"/portfolio/accounts/{account_id}")

    def get_valuation(self, account_id: int) -> dict[str, Any]:
        return self._request("GET", f"/portfolio/accounts/{account_id}/valuation")

    def create_manual_snapshot(self, account_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/portfolio/accounts/{account_id}/snapshots/manual", json=payload)

    def update_cash(self, account_id: int, cash_balance: float, notes: str | None = None) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/portfolio/accounts/{account_id}/cash",
            json={"cash_balance": cash_balance, "notes": notes},
        )

    def upload_csv_snapshot(self, account_id: int, filename: str, content: bytes) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/portfolio/accounts/{account_id}/snapshots/csv",
            files={"file": (filename, content, "text/csv")},
        )

    def upload_screenshot_snapshot(self, account_id: int, filename: str, content: bytes) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/portfolio/accounts/{account_id}/snapshots/screenshot",
            files={"file": (filename, content, "image/png")},
        )

    def list_snapshots(self, account_id: int, status: str | None = None) -> list[dict[str, Any]]:
        params = {"status": status} if status else {}
        return self._request("GET", f"/portfolio/accounts/{account_id}/snapshots", params=params)

    def confirm_snapshot(self, snapshot_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", f"/portfolio/snapshots/{snapshot_id}/confirm", json=payload)

    def reject_snapshot(self, snapshot_id: int) -> dict[str, Any]:
        return self._request("POST", f"/portfolio/snapshots/{snapshot_id}/reject")

    def list_transactions(self, account_id: int) -> list[dict[str, Any]]:
        return self._request("GET", f"/portfolio/accounts/{account_id}/transactions")

    def create_transaction(self, account_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/portfolio/accounts/{account_id}/transactions", json=payload)

    # Market & Quant
    def get_market_regime(self) -> dict[str, Any]:
        return self._request("GET", "/market/regime")

    def get_providers(self) -> list[dict[str, Any]]:
        return self._request("GET", "/market/providers")

    def get_account_risk(self, account_id: int) -> dict[str, Any]:
        return self._request("GET", f"/quant/risk/{account_id}")

    def get_ticker_factors(self, ticker: str) -> dict[str, Any]:
        return self._request("GET", f"/quant/factors/{ticker}")

    def get_ticker_forecasts(self, ticker: str) -> dict[str, Any]:
        return self._request("GET", f"/quant/forecasts/{ticker}")

    def get_ticker_forecast_oos(self, ticker: str, horizon_days: int = 20) -> dict[str, Any]:
        return self._request("GET", f"/quant/forecasts/{ticker}/oos", params={"horizon_days": horizon_days})

    def list_models(self) -> list[dict[str, Any]]:
        return self._request("GET", "/quant/models")

    # Scanner
    def sync_universe(self, max_rows: int | None = None) -> dict[str, Any]:
        params = {"max_rows": max_rows} if max_rows else {}
        return self._request("POST", "/scanner/sync-universe", params=params)

    def scan_market(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/scanner/scan", json=payload)

    # Research
    def generate_research(self, ticker: str) -> dict[str, Any]:
        return self._request("POST", f"/research/ticker/{ticker}")

    def list_research_reports(self, subject: str | None = None) -> list[dict[str, Any]]:
        params = {"subject": subject} if subject else {}
        return self._request("GET", "/research/reports", params=params)

    # Strategy & Backtest & What-If
    def generate_strategy(self, account_id: int, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("POST", f"/strategy/generate/{account_id}", json=payload or {})

    def list_strategy_reports(self, account_id: int | None = None) -> list[dict[str, Any]]:
        params = {"account_id": account_id} if account_id is not None else {}
        return self._request("GET", "/strategy/reports", params=params)

    def simulate_whatif(self, account_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/whatif/simulate/{account_id}", json=payload)

    def run_backtest(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/backtest/run", json=payload)

    def list_backtest_runs(self) -> list[dict[str, Any]]:
        return self._request("GET", "/backtest/runs")

    # Events
    def list_events(self, severity: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if severity:
            params["severity"] = severity
        if status:
            params["status"] = status
        return self._request("GET", "/events", params=params)

    def trigger_event_scan(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("POST", "/events/scan", json=payload or {})

    def process_event(self, event_id: int, account_id: int | None = None) -> dict[str, Any]:
        params = {"account_id": account_id} if account_id is not None else {}
        return self._request("POST", f"/events/{event_id}/process", params=params)

    def get_event_logs(self, event_id: int) -> list[dict[str, Any]]:
        return self._request("GET", f"/events/{event_id}/logs")
