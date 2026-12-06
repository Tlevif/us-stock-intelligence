"""US Stock Intelligence — Dark Financial Terminal Entrypoint."""

from __future__ import annotations

import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.theme import (
    badge_html,
    inject_terminal_theme,
    render_kpi_card,
    sidebar_account_selector,
)

st.set_page_config(
    page_title="US Stock Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

client = ApiClient()
inject_terminal_theme(
    "US Stock Intelligence — Personal AI & Quant Decision Terminal",
    "Full-market US equities & ETFs research, risk diagnostics, CVaR optimization, and event-driven re-evaluation.",
)
account = sidebar_account_selector(client)

try:
    health = client.health()
except ApiClientError as exc:
    st.error(f"Backend unreachable: {exc}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("API Status", health.get("status", "unknown").upper(), "FastAPI v1", positive=health.get("status") == "ok")
with c2:
    db_up = bool(health.get("database_connected"))
    render_kpi_card("PostgreSQL / DB", "ONLINE" if db_up else "OFFLINE", "SQLAlchemy + Alembic", positive=db_up)
with c3:
    rd_up = bool(health.get("redis_connected"))
    render_kpi_card("Redis Cache", "CONNECTED" if rd_up else "IN-MEMORY FALLBACK", "Optional acceleration", positive=rd_up)
with c4:
    sch_up = bool(health.get("scheduler_enabled"))
    render_kpi_card("Event Scheduler", "ACTIVE" if sch_up else "MANUAL / API", "APScheduler", positive=sch_up)

st.markdown("### Platform Modules")
nav_cols = st.columns(4)
modules = [
    ("1_Dashboard", "Dashboard", "Equity, cash, sector exposure, risk level, market regime & P0/P1 events."),
    ("2_Portfolio", "Portfolio", "Manual entry, CSV & screenshot OCR pending_review -> confirm, snapshots."),
    ("3_Market_Scanner", "Market Scanner", "NYSE / NASDAQ / Arca scan with Stock vs ETF & leveraged scoring."),
    ("4_Research", "Research", "5d/20d/60d forecasts, EWMA/GARCH, factors, prompt-safe AI synthesis."),
    ("5_Strategy", "Strategy", "CVaR optimal portfolio vs benchmarks, Trade Plan & Walk-Forward Backtest."),
    ("6_Event_Center", "Event Center", "P0/P1/P2 event detection, dedup, 9-step re-evaluation & audit logs."),
    ("7_What_If_Analysis", "What-If Analysis", "Simulate trades, cash changes, market/sector shocks & 3x ETF decay."),
    ("8_Settings", "Settings", "Customize horizon, risk budget, constraints, costs & provider readiness."),
]
for idx, (page_slug, title, desc) in enumerate(modules):
    with nav_cols[idx % 4]:
        st.markdown(f"**{title}**")
        st.caption(desc)
        st.page_link(f"pages/{page_slug}.py", label=f"Open {title} →")

st.markdown("### Data & AI Provider Readiness")
providers = health.get("providers", {})
prov_rows = []
for name, info in providers.items():
    status_str = "READY" if info.get("configured") else "KEY MISSING (OPTIONAL)"
    prov_rows.append(
        {
            "Provider": name,
            "Status": status_str,
            "Requires API Key": "Yes" if info.get("requires_key") else "No (Free)",
            "Role": info.get("role", ""),
        }
    )
st.dataframe(prov_rows, use_container_width=True, hide_index=True)

if account:
    st.markdown(f"Active Account: {badge_html(account['name'], 'info')}", unsafe_allow_html=True)
