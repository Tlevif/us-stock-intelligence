"""Live Docker Compose HTTP E2E verification script (cleans up smoke-test account afterward)."""

from __future__ import annotations

import io
import sys

import httpx
from PIL import Image


def main() -> None:
    base_api = "http://localhost:8000/api/v1"
    base_ui = "http://localhost:8501"

    with httpx.Client(timeout=60.0) as client:
        # 1. Health & OpenAPI & Streamlit
        h = client.get(f"{base_api}/health")
        h.raise_for_status()
        health = h.json()
        print("Health:", health)
        assert health["database_connected"] is True, "Postgres must be connected!"
        assert health["redis_connected"] is True, "Redis must be connected!"

        oa = client.get("http://localhost:8000/openapi.json")
        oa.raise_for_status()
        assert "/api/v1/portfolio/accounts" in oa.json()["paths"]

        ui_h = client.get(f"{base_ui}/_stcore/health")
        ui_h.raise_for_status()
        print("Streamlit health:", ui_h.text.strip())

        # 2. Create temporary test account -> manual snapshot -> screenshot pending_review -> confirm -> cleanup
        acc_resp = client.post(
            f"{base_api}/portfolio/accounts",
            json={"name": "__SMOKE_VERIFY_TEMP__", "brokerage": "Verification"},
        )
        acc_resp.raise_for_status()
        acc_id = acc_resp.json()["id"]
        print(f"Created temp verification account id={acc_id}")

        try:
            # Manual snapshot with cash + real tickers
            m_resp = client.post(
                f"{base_api}/portfolio/accounts/{acc_id}/snapshots/manual",
                json={
                    "cash_balance": 10000.0,
                    "positions": [
                        {"ticker": "SPY", "quantity": 10, "average_cost": 500.0},
                        {"ticker": "NVDA", "quantity": 20, "average_cost": 110.0, "sector": "Technology"},
                    ],
                },
            )
            m_resp.raise_for_status()
            assert m_resp.json()["status"] == "confirmed"

            # Screenshot upload -> must enter pending_review without altering confirmed snapshot
            img = Image.new("RGB", (300, 200), color=(15, 23, 42))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            ss_resp = client.post(
                f"{base_api}/portfolio/accounts/{acc_id}/snapshots/screenshot",
                files={"file": ("smoke.png", buf.getvalue(), "image/png")},
            )
            ss_resp.raise_for_status()
            ss_id = ss_resp.json()["id"]
            assert ss_resp.json()["status"] == "pending_review"

            # Confirm screenshot draft with updated cash/holdings
            c_resp = client.put(
                f"{base_api}/portfolio/snapshots/{ss_id}/confirm",
                json={
                    "cash_balance": 12000.0,
                    "positions": [
                        {"ticker": "SPY", "quantity": 10, "average_cost": 500.0},
                        {"ticker": "NVDA", "quantity": 25, "average_cost": 115.0, "sector": "Technology"},
                    ],
                },
            )
            c_resp.raise_for_status()
            assert c_resp.json()["status"] == "confirmed"

            # Live valuation against real quotes
            v_resp = client.get(f"{base_api}/portfolio/accounts/{acc_id}/valuation")
            v_resp.raise_for_status()
            val = v_resp.json()
            print(f"Live Valuation: total_equity=${val['total_equity']:,.2f}, cash=${val['cash_balance']:,.2f}")
            assert val["total_equity"] > 12000.0

            # Regime, Risk, Strategy Report, What-If, Events
            reg_resp = client.get(f"{base_api}/market/regime")
            reg_resp.raise_for_status()
            print("Live Regime:", reg_resp.json()["trend_regime"], reg_resp.json()["volatility_regime"])

            risk_resp = client.get(f"{base_api}/quant/risk/{acc_id}")
            risk_resp.raise_for_status()
            print("Risk Level:", risk_resp.json()["risk_level"])

            strat_resp = client.post(
                f"{base_api}/strategy/generate/{acc_id}",
                json={"candidate_tickers": ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "TQQQ"]},
            )
            strat_resp.raise_for_status()
            print("Strategy Decision:", strat_resp.json()["action_summary"])

            wi_resp = client.post(
                f"{base_api}/whatif/simulate/{acc_id}",
                json={"share_deltas": {"AAPL": 5}, "market_shock_pct": -0.10},
            )
            wi_resp.raise_for_status()
            print("What-If Shock P&L:", wi_resp.json()["scenario_impact"]["estimated_shock_pnl"])

            ev_resp = client.post(f"{base_api}/events/scan", json={"account_id": acc_id, "auto_process_p0": False})
            ev_resp.raise_for_status()
            print("Events scanned:", ev_resp.json()["detected_count"])
        finally:
            # Always clean up temporary verification account so production DB holds zero fake accounts
            del_resp = client.delete(f"{base_api}/portfolio/accounts/{acc_id}")
            del_resp.raise_for_status()
            print(f"Cleaned up temporary verification account id={acc_id}.")

    print("DOCKER STACK HTTP E2E VERIFICATION PASSED!")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"E2E verification failed: {exc}", file=sys.stderr)
        sys.exit(1)
