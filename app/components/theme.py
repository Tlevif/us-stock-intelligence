"""Dark financial terminal styling, badges, banners, and account selector helpers."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.api_client import ApiClient, ApiClientError

TERMINAL_CSS = """
<style>
    .stApp {
        background-color: #0B0F17;
        color: #E5E7EB;
    }
    .kpi-card {
        background: linear-gradient(145deg, #111827, #0F172A);
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F9FAFB;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .kpi-sub {
        font-size: 0.80rem;
        margin-top: 2px;
    }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }
    .badge-bull, .badge-low { background-color: rgba(16,185,129,0.18); color: #34D399; border: 1px solid #10B981; }
    .badge-bear, .badge-high, .badge-p0 { background-color: rgba(239,68,68,0.18); color: #F87171; border: 1px solid #EF4444; }
    .badge-sideways, .badge-elevated, .badge-p1 { background-color: rgba(245,158,11,0.18); color: #FBBF24; border: 1px solid #F59E0B; }
    .badge-info, .badge-p2, .badge-moderate { background-color: rgba(34,211,238,0.15); color: #22D3EE; border: 1px solid #06B6D4; }
    .advisory-bar {
        background-color: #111827;
        border-left: 3px solid #22D3EE;
        padding: 8px 12px;
        font-size: 0.82rem;
        color: #CBD5E1;
        margin-bottom: 14px;
        border-radius: 0 6px 6px 0;
    }
</style>
"""


def inject_terminal_theme(title: str, subtitle: str = "") -> None:
    """Apply dark terminal CSS and render page header + non-auto-trading advisory banner."""
    st.markdown(TERMINAL_CSS, unsafe_allow_html=True)
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)
    st.markdown(
        '<div class="advisory-bar">'
        "Research & Decision Support Terminal — Advisory only (no automated brokerage execution). "
        "Free market feeds (yfinance) are delayed; verify live brokerage quotes before placing trades."
        "</div>",
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta_text: str = "", positive: bool | None = None) -> None:
    color = "#9CA3AF"
    if positive is True:
        color = "#34D399"
    elif positive is False:
        color = "#F87171"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub" style="color: {color};">{delta_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(text: str, variant: str = "info") -> str:
    return f'<span class="badge badge-{variant.lower()}">{text}</span>'


def sidebar_account_selector(client: ApiClient) -> dict[str, Any] | None:
    """Render shared sidebar account selector and backend health status."""
    with st.sidebar:
        st.markdown("### Account Context")
        try:
            accounts = client.list_accounts()
        except ApiClientError as exc:
            st.error(str(exc))
            return None

        if not accounts:
            st.info("No portfolio account created yet. Go to Portfolio page to create one.")
            return None

        labels = {a["id"]: f"{a['name']} ({a['brokerage']})" for a in accounts}
        default_id = st.session_state.get("selected_account_id", accounts[0]["id"])
        if default_id not in labels:
            default_id = accounts[0]["id"]

        chosen_id = st.selectbox(
            "Active Account",
            options=list(labels.keys()),
            format_func=lambda i: labels[i],
            index=list(labels.keys()).index(default_id),
            key="sidebar_account_select",
        )
        st.session_state["selected_account_id"] = chosen_id
        selected = next(a for a in accounts if a["id"] == chosen_id)
        return selected
