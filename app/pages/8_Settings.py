"""Page 8: Settings — Investment Parameters, Risk Budgets, Constraints & Provider Key Status."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.theme import inject_terminal_theme, sidebar_account_selector

st.set_page_config(page_title="Settings | US Stock Intelligence", layout="wide")
client = ApiClient()
inject_terminal_theme(
    "8. Investment & System Settings",
    "Configure investment horizon, drawdown risk budget, position/sector/leveraged caps, whole-share rule, and inspect API provider readiness.",
)
sidebar_account_selector(client)

try:
    settings_data = client.get_settings()
    params = settings_data["params"]
    providers = settings_data["providers"]
except ApiClientError as exc:
    st.error(str(exc))
    st.stop()

st.info(
    "Note: The 10%–20% drawdown range is a **risk-management budget** used for alerts and portfolio sizing—not a return or drawdown guarantee."
)

with st.form("settings_form"):
    st.markdown("### Investment Mandate & Trading Rules")
    c1, c2, c3, c4 = st.columns(4)
    horizon_days = c1.selectbox("Primary Horizon (days)", [5, 20, 60], index=[5, 20, 60].index(int(params.get("investment_horizon_days", 20))))
    sec_horizon = c2.selectbox("Secondary Horizon (days)", [20, 60], index=[20, 60].index(int(params.get("secondary_horizon_days", 60))))
    risk_profile = c3.selectbox("Risk Profile", ["conservative", "balanced", "growth"], index=["conservative", "balanced", "growth"].index(params.get("risk_profile", "balanced")))
    allow_frac = c4.checkbox("Allow Fractional Shares", value=bool(params.get("allow_fractional_shares", False)))

    st.markdown("### Portfolio Risk & Optimization Constraints")
    r1, r2, r3, r4 = st.columns(4)
    dd_min = r1.number_input("Target Drawdown Min", min_value=0.02, max_value=0.40, value=float(params.get("target_drawdown_min", 0.10)), step=0.01)
    dd_max = r2.number_input("Target Drawdown Max", min_value=0.05, max_value=0.50, value=float(params.get("target_drawdown_max", 0.20)), step=0.01)
    min_cash = r3.number_input("Min Cash Ratio", min_value=0.0, max_value=0.80, value=float(params.get("min_cash_ratio", 0.10)), step=0.02)
    max_single = r4.number_input("Max Single Position Weight", min_value=0.05, max_value=1.0, value=float(params.get("max_single_position_weight", 0.25)), step=0.05)

    p1, p2, p3, p4 = st.columns(4)
    max_sector = p1.number_input("Max Sector Weight", min_value=0.10, max_value=1.0, value=float(params.get("max_sector_weight", 0.40)), step=0.05)
    max_lev = p2.number_input("Max Leveraged ETF Weight", min_value=0.0, max_value=0.50, value=float(params.get("max_leveraged_etf_weight", 0.10)), step=0.02)
    max_to = p3.number_input("Max Rebalance Turnover", min_value=0.05, max_value=1.0, value=float(params.get("max_turnover", 0.50)), step=0.05)
    pool_size = p4.number_input("Scanner Candidate Pool Size", min_value=10, max_value=200, value=int(params.get("candidate_pool_size", 60)), step=10)

    o1, o2, o3, o4 = st.columns(4)
    tx_bps = o1.number_input("Transaction Cost (bps)", min_value=0.0, max_value=100.0, value=float(params.get("transaction_cost_bps", 5.0)), step=1.0)
    slip_bps = o2.number_input("Slippage Assumption (bps)", min_value=0.0, max_value=100.0, value=float(params.get("slippage_bps", 5.0)), step=1.0)
    lam = o3.number_input("CVaR Risk Aversion (Lambda)", min_value=0.1, max_value=10.0, value=float(params.get("risk_aversion_lambda", 2.0)), step=0.25)
    min_imp_bps = o4.number_input("Min Trade Hurdle (bps)", min_value=0.0, max_value=500.0, value=float(params.get("min_improvement_bps", 25.0)), step=5.0)

    themes_str = st.text_input(
        "Watchlist Research Themes (comma-separated; does NOT restrict full-market scanning)",
        value=", ".join(params.get("watchlist_themes", [])),
    )

    save_btn = st.form_submit_button("Save Investment Settings", type="primary")
    if save_btn:
        updated = {
            "investment_horizon_days": int(horizon_days),
            "secondary_horizon_days": int(sec_horizon),
            "risk_profile": risk_profile,
            "allow_fractional_shares": bool(allow_frac),
            "target_drawdown_min": float(dd_min),
            "target_drawdown_max": float(dd_max),
            "min_cash_ratio": float(min_cash),
            "max_single_position_weight": float(max_single),
            "max_sector_weight": float(max_sector),
            "max_leveraged_etf_weight": float(max_lev),
            "max_turnover": float(max_to),
            "candidate_pool_size": int(pool_size),
            "transaction_cost_bps": float(tx_bps),
            "slippage_bps": float(slip_bps),
            "risk_aversion_lambda": float(lam),
            "min_improvement_bps": float(min_imp_bps),
            "watchlist_themes": [x.strip() for x in themes_str.split(",") if x.strip()],
        }
        try:
            client.update_settings(updated)
            st.success("Settings saved to PostgreSQL/DB.")
        except ApiClientError as exc:
            st.error(str(exc))

st.markdown("### External Data & AI Provider Configuration (Secrets Managed via `.env`)")
prov_table = [
    {
        "Provider": k,
        "Configured": "YES" if v.get("configured") else "NO",
        "Key Required": "Yes" if v.get("requires_key") else "No (Free)",
        "Role": v.get("role", ""),
    }
    for k, v in providers.items()
]
st.dataframe(pd.DataFrame(prov_table), use_container_width=True, hide_index=True)
