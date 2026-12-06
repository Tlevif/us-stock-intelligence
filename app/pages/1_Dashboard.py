"""Page 1: Executive Dashboard — Account Valuation, Risk, Regime, Strategy & Events."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.charts import plot_allocation_donut, plot_sector_bar
from app.components.theme import (
    badge_html,
    inject_terminal_theme,
    render_kpi_card,
    sidebar_account_selector,
)

st.set_page_config(page_title="Dashboard | US Stock Intelligence", layout="wide")
client = ApiClient()
inject_terminal_theme("1. Dashboard", "Confirmed account summary, risk exposure, market regime, latest strategy, and active events.")
account = sidebar_account_selector(client)

if account is None:
    st.info("Create an account on the Portfolio page to populate your dashboard.")
    st.stop()

account_id = account["id"]
try:
    val = client.get_valuation(account_id)
except ApiClientError as exc:
    st.error(str(exc))
    st.stop()

if not val.get("has_confirmed_snapshot"):
    st.warning("No confirmed snapshot exists yet for this account. Go to Portfolio to enter or confirm holdings & cash.")
else:
    pnl = float(val.get("total_unrealized_pnl", 0.0))
    pnl_pct = float(val.get("total_unrealized_pnl_pct", 0.0))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Equity", f"${val['total_equity']:,.2f}", f"Confirmed Snapshot #{val['snapshot_id']}")
    with c2:
        render_kpi_card("Cash Balance", f"${val['cash_balance']:,.2f}", f"{val['cash_ratio']:.1%} of total equity")
    with c3:
        render_kpi_card("Holdings Market Value", f"${val['positions_market_value']:,.2f}", f"{len(val['positions'])} position(s)")
    with c4:
        render_kpi_card(
            "Unrealized P&L",
            f"${pnl:+,.2f}",
            f"{pnl_pct:+.2%} vs cost basis",
            positive=pnl >= 0,
        )

    for w in val.get("warnings", []):
        st.warning(w)

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            plot_allocation_donut(val["positions"], val["cash_balance"]),
            use_container_width=True,
        )
    with col_right:
        if val.get("sector_breakdown"):
            st.plotly_chart(plot_sector_bar(val["sector_breakdown"]), use_container_width=True)
        else:
            st.info("Portfolio is currently 100% cash.")

    st.markdown("### Confirmed Positions")
    if val["positions"]:
        pos_df = pd.DataFrame(val["positions"])
        st.dataframe(pos_df, use_container_width=True, hide_index=True)

# Risk, Market Regime, Latest Strategy & P0/P1 Events
col_a, col_b = st.columns(2)
with col_a:
    st.markdown("### Portfolio Risk Level")
    if val.get("has_confirmed_snapshot"):
        try:
            risk = client.get_account_risk(account_id)
            lvl = risk.get("risk_level", "MODERATE")
            st.markdown(f"Risk Classification: {badge_html(lvl, lvl.lower())}", unsafe_allow_html=True)
            st.write(
                {
                    "Ann. Volatility": f"{risk.get('historical_volatility_ann', 0.0):.2%}",
                    "EWMA Volatility": f"{risk.get('ewma_volatility_ann', 0.0):.2%}",
                    "20d 95% CVaR": f"{risk.get('cvar_95_horizon', 0.0):.2%}",
                    "Beta vs SPY": risk.get("portfolio_beta"),
                    "Leveraged ETF Weight": f"{risk.get('leveraged_etf_weight', 0.0):.1%}",
                }
            )
            for al in risk.get("alerts", []):
                st.warning(al)
        except ApiClientError as exc:
            st.info(f"Risk telemetry unavailable: {exc}")

with col_b:
    st.markdown("### Latest Market Regime")
    try:
        regime = client.get_market_regime()
        tr = regime.get("trend_regime", "Sideways Market")
        variant = "bull" if "Bull" in tr else ("bear" if "Bear" in tr else "sideways")
        st.markdown(
            f"{badge_html(tr, variant)} &nbsp; "
            f"{badge_html(regime.get('volatility_regime', ''), 'elevated' if 'High' in regime.get('volatility_regime', '') else 'low')} &nbsp; "
            f"{badge_html(regime.get('risk_sentiment', ''), 'info')}",
            unsafe_allow_html=True,
        )
        st.write(
            {
                "Composite Score (-100..+100)": regime.get("composite_score"),
                "VIX": regime.get("indicators", {}).get("vix_level"),
                "Sector Breadth > SMA50": f"{regime.get('indicators', {}).get('sector_breadth_above_sma50', 0):.0%}",
                "Data Timestamp": regime.get("data_timestamp"),
            }
        )
    except ApiClientError as exc:
        st.info(f"Market regime unavailable: {exc}")

col_s, col_e = st.columns(2)
with col_s:
    st.markdown("### Latest Strategy Decision")
    try:
        reports = client.list_strategy_reports(account_id=account_id)
        if reports:
            rep = reports[0]
            concl = rep.get("report_payload", {}).get("final_conclusion", {})
            st.success(f"Action: **{rep['action_summary']}** ({rep['analysis_timestamp']})")
            st.write(concl.get("reason", ""))
        else:
            st.info("No strategy report generated yet. Visit the Strategy page to run optimization.")
    except ApiClientError as exc:
        st.info(f"Strategy reports unavailable: {exc}")

with col_e:
    st.markdown("### Important Events (P0 / P1)")
    try:
        events = client.list_events()
        important = [e for e in events if e["severity"] in {"P0", "P1"}][:8]
        if important:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Severity": e["severity"],
                            "Title": e["title"],
                            "Assets": ", ".join(e["affected_assets"]),
                            "Count": e["occurrence_count"],
                            "Status": e["status"],
                        }
                        for e in important
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No P0/P1 events logged yet. Scan in Event Center.")
    except ApiClientError as exc:
        st.info(f"Events unavailable: {exc}")
