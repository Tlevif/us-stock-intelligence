"""UI verification: compilation check, strict backend decoupling check, and Streamlit AppTest smoke."""

from __future__ import annotations

import ast
import py_compile
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent.parent / "app"


def test_all_streamlit_pages_compile_and_do_not_import_backend() -> None:
    py_files = [APP_DIR / "Home.py", *sorted((APP_DIR / "pages").glob("*.py"))]
    assert len(py_files) == 9  # Home.py + 8 numbered pages

    for file_path in py_files:
        py_compile.compile(str(file_path), doraise=True)
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("backend"), f"{file_path} imports backend directly!"
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("backend"):
                    raise AssertionError(f"{file_path} imports {node.module} directly!")


def test_all_streamlit_pages_render_cleanly_with_mocked_api() -> None:
    fake_accounts = [{"id": 1, "name": "Test Account", "brokerage": "Fidelity", "account_type": "TAXABLE"}]
    fake_health = {
        "status": "ok",
        "database_connected": True,
        "redis_connected": False,
        "scheduler_enabled": False,
        "providers": {
            "yfinance": {"configured": True, "requires_key": False, "role": "Market Data"},
            "openai": {"configured": False, "requires_key": True, "role": "Vision & Research"},
        },
    }
    fake_valuation = {
        "account_id": 1,
        "has_confirmed_snapshot": True,
        "snapshot_id": 1,
        "cash_balance": 5000.0,
        "positions_market_value": 5000.0,
        "total_equity": 10000.0,
        "cash_ratio": 0.5,
        "total_unrealized_pnl": 250.0,
        "total_unrealized_pnl_pct": 0.05,
        "positions": [
            {
                "ticker": "NVDA",
                "quantity": 20.0,
                "average_cost": 237.5,
                "current_price": 250.0,
                "market_value": 5000.0,
                "unrealized_pnl": 250.0,
                "weight": 0.5,
                "sector": "Technology",
                "asset_type": "COMMON_STOCK",
            }
        ],
        "sector_breakdown": {"Technology": 0.5},
        "warnings": [],
    }
    fake_risk = {
        "risk_level": "MODERATE",
        "historical_volatility_ann": 0.16,
        "ewma_volatility_ann": 0.15,
        "cvar_95_horizon": 0.07,
        "portfolio_beta": 1.1,
        "leveraged_etf_weight": 0.0,
        "alerts": [],
    }
    fake_regime = {
        "trend_regime": "Bull Market",
        "volatility_regime": "Normal Volatility",
        "risk_sentiment": "Risk-on",
        "composite_score": 35.0,
        "indicators": {"vix_level": 16.5, "sector_breadth_above_sma50": 0.72},
        "data_timestamp": "2026-12-04T00:00:00+00:00",
    }
    fake_settings = {
        "scope": "global",
        "params": {
            "investment_horizon_days": 20,
            "secondary_horizon_days": 60,
            "risk_profile": "balanced",
            "allow_fractional_shares": False,
            "target_drawdown_min": 0.10,
            "target_drawdown_max": 0.20,
            "min_cash_ratio": 0.10,
            "max_single_position_weight": 0.25,
            "max_sector_weight": 0.40,
            "max_leveraged_etf_weight": 0.10,
            "max_turnover": 0.50,
            "candidate_pool_size": 60,
            "transaction_cost_bps": 5.0,
            "slippage_bps": 5.0,
            "risk_aversion_lambda": 2.0,
            "min_improvement_bps": 25.0,
            "watchlist_themes": ["AI", "Semiconductors", "TQQQ"],
        },
        "providers": fake_health["providers"],
    }

    with (
        patch("app.api_client.ApiClient.health", return_value=fake_health),
        patch("app.api_client.ApiClient.list_accounts", return_value=fake_accounts),
        patch("app.api_client.ApiClient.get_valuation", return_value=fake_valuation),
        patch("app.api_client.ApiClient.get_account_risk", return_value=fake_risk),
        patch("app.api_client.ApiClient.get_market_regime", return_value=fake_regime),
        patch("app.api_client.ApiClient.list_strategy_reports", return_value=[]),
        patch("app.api_client.ApiClient.list_events", return_value=[]),
        patch("app.api_client.ApiClient.list_snapshots", return_value=[]),
        patch("app.api_client.ApiClient.list_transactions", return_value=[]),
        patch("app.api_client.ApiClient.get_settings", return_value=fake_settings),
    ):
        pages = [APP_DIR / "Home.py", *sorted((APP_DIR / "pages").glob("*.py"))]
        for page_path in pages:
            at = AppTest.from_file(str(page_path), default_timeout=20)
            at.run()
            assert not at.exception, f"UI error rendering {page_path.name}: {at.exception}"
