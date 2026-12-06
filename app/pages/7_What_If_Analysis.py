"""Page 7: Interactive What-If Scenario Simulator (Non-Mutating Sandbox)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.theme import inject_terminal_theme, render_kpi_card, sidebar_account_selector

st.set_page_config(page_title="What-If Analysis | US Stock Intelligence", layout="wide")
client = ApiClient()
inject_terminal_theme(
    "7. What-If Portfolio & Stress Simulator",
    "Test hypothetical buys/sells, cash injections, market shocks, sector shocks, and leveraged ETF volatility decay without altering confirmed holdings.",
)
account = sidebar_account_selector(client)

if account is None:
    st.stop()
account_id = account["id"]

with st.form("whatif_form"):
    st.markdown("#### Position & Cash Adjustments")
    c1, c2 = st.columns(2)
    share_deltas_raw = c1.text_input(
        "Share Deltas (JSON map e.g. {\"NVDA\": -5, \"AAPL\": 10})",
        value="{}",
    )
    cash_delta = c2.number_input("Cash Deposit / Withdrawal ($)", value=0.0, step=500.0)

    st.markdown("#### Market, Sector & Leveraged ETF Stress Shocks")
    s1, s2, s3, s4 = st.columns(4)
    market_shock = s1.slider("Market Shock (%)", min_value=-40, max_value=30, value=-10, step=5) / 100.0
    sector_name = s2.text_input("Sector Shock Target (optional)", value="Technology")
    sector_shock = s3.slider("Sector Shock (%)", min_value=-40, max_value=30, value=0, step=5) / 100.0
    lev_vol_mult = s4.slider("Leveraged ETF Vol Multiplier", min_value=1.0, max_value=4.0, value=2.0, step=0.5)

    run_sim = st.form_submit_button("Run What-If Simulation", type="primary")

if run_sim:
    try:
        deltas = json.loads(share_deltas_raw or "{}")
    except json.JSONDecodeError:
        st.error("Share Deltas must be valid JSON.")
        deltas = {}

    try:
        sim_res = client.simulate_whatif(
            account_id,
            {
                "share_deltas": deltas,
                "cash_delta": float(cash_delta),
                "market_shock_pct": float(market_shock),
                "sector_shock_name": sector_name.strip() or None,
                "sector_shock_pct": float(sector_shock),
                "leveraged_vol_multiplier": float(lev_vol_mult),
                "leveraged_chop_days": 20,
            },
        )
        st.session_state["whatif_result"] = sim_res
    except ApiClientError as exc:
        st.error(str(exc))

res = st.session_state.get("whatif_result")
if res:
    for w in res.get("warnings", []):
        st.warning(w)
    before = res["before"]
    after = res["after"]
    imp = res["scenario_impact"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Before Equity", f"${before['total_equity']:,.2f}", f"Cash {before['cash_ratio']:.1%} · Risk {before['risk_level']}")
    with k2:
        render_kpi_card("After Equity (Pre-Shock)", f"${after['total_equity']:,.2f}", f"Cash {after['cash_ratio']:.1%} · Risk {after['risk_level']}")
    with k3:
        render_kpi_card(
            "Stressed Equity",
            f"${imp['stressed_total_equity']:,.2f}",
            f"Shock P&L ${imp['estimated_shock_pnl']:+,.2f} ({imp['estimated_shock_return']:+.2%})",
            positive=imp["estimated_shock_pnl"] >= 0,
        )
    with k4:
        render_kpi_card(
            "20d 95% CVaR Change",
            f"{after['cvar_95_horizon']:.2%}",
            f"Before: {before['cvar_95_horizon']:.2%}",
            positive=after["cvar_95_horizon"] <= before["cvar_95_horizon"],
        )

    cmp_rows = [
        {
            "Metric": "Total Equity ($)",
            "Before": before["total_equity"],
            "After": after["total_equity"],
        },
        {
            "Metric": "Cash Balance ($)",
            "Before": before["cash_balance"],
            "After": after["cash_balance"],
        },
        {
            "Metric": "Ann. Volatility",
            "Before": f"{before['volatility_ann']:.2%}",
            "After": f"{after['volatility_ann']:.2%}",
        },
        {
            "Metric": "Daily 95% VaR",
            "Before": f"{before['var_95_daily']:.2%}",
            "After": f"{after['var_95_daily']:.2%}",
        },
        {
            "Metric": "20d 95% CVaR",
            "Before": f"{before['cvar_95_horizon']:.2%}",
            "After": f"{after['cvar_95_horizon']:.2%}",
        },
        {
            "Metric": "Portfolio Beta vs SPY",
            "Before": before["portfolio_beta"],
            "After": after["portfolio_beta"],
        },
    ]
    st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("#### Before Risk Alerts")
        for al in before.get("alerts", []) or ["None"]:
            st.write(f"- {al}")
    with c_r:
        st.markdown("#### After Risk Alerts")
        for al in after.get("alerts", []) or ["None"]:
            st.write(f"- {al}")
