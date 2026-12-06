"""Page 3: Full US Market Scanner — Equities & ETFs (including Sector/Index/Leveraged/Inverse)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.theme import inject_terminal_theme, sidebar_account_selector

st.set_page_config(page_title="Market Scanner | US Stock Intelligence", layout="wide")
client = ApiClient()
inject_terminal_theme(
    "3. US Market Scanner",
    "All-US-market quantitative screening across NYSE, NASDAQ, and NYSE Arca with separate Stock vs ETF scoring.",
)
sidebar_account_selector(client)

col_sync, col_info = st.columns([1, 3])
with col_sync:
    if st.button("Sync Full US Universe (Nasdaq Trader)"):
        with st.spinner("Downloading Nasdaq Trader directory..."):
            try:
                sync_res = client.sync_universe()
                st.success(
                    f"Synced {sync_res['total_processed']} securities "
                    f"(inserted {sync_res['inserted']}, updated {sync_res['updated']})."
                )
            except ApiClientError as exc:
                st.error(str(exc))
with col_info:
    st.caption("Watchlist themes (AI, Semiconductors, Memory, GPU, Technology, TQQQ, SOXS) are highlighted as tags without restricting the full-market scan.")

with st.form("scanner_filters"):
    f1, f2, f3, f4 = st.columns(4)
    pool_size = f1.slider("Candidate Pool Size", min_value=10, max_value=100, value=40, step=5)
    min_score = f2.slider("Min Composite Score", min_value=0.0, max_value=95.0, value=0.0, step=5.0)
    horizon_days = f3.selectbox("Forecast Horizon (days)", [5, 20, 60], index=1)
    include_lev = f4.checkbox("Include Leveraged / Inverse ETFs", value=True)

    f5, f6, f7 = st.columns(3)
    asset_types = f5.multiselect(
        "Asset Types (leave empty for all)",
        ["COMMON_STOCK", "ETF", "SECTOR_ETF", "INDEX_ETF", "LEVERAGED_ETF", "INVERSE_ETF"],
        default=[],
    )
    sector_filter = f6.text_input("Sector Filter (optional)", value="")
    custom_tickers = f7.text_input(
        "Custom Ticker Subset (optional comma-separated)",
        value="",
        placeholder="Leave blank for liquid US scan",
    )
    run_scan = st.form_submit_button("Run Full-Market Scan", type="primary")

if run_scan:
    payload = {
        "candidate_pool_size": pool_size,
        "min_score": min_score,
        "horizon_days": horizon_days,
        "include_leveraged": include_lev,
        "asset_types": asset_types or None,
        "sector": sector_filter.strip() or None,
        "tickers": [t.strip().upper() for t in custom_tickers.split(",") if t.strip()] or None,
    }
    with st.spinner("Scoring equities and ETFs..."):
        try:
            st.session_state["last_scan"] = client.scan_market(payload)
        except ApiClientError as exc:
            st.error(str(exc))

scan_res = st.session_state.get("last_scan")
if scan_res:
    cands = scan_res.get("candidates", [])
    st.success(
        f"Evaluated {scan_res['total_universe_evaluated']} assets → "
        f"{scan_res['filtered_count']} matched filters → showing top {len(cands)}."
    )
    if cands:
        df = pd.DataFrame(
            [
                {
                    "Ticker": c["ticker"],
                    "Name": c["company_name"][:40],
                    "Type": c["asset_type"],
                    "Sector": c["sector"],
                    "Price ($)": c["last_price"],
                    "Score": c["composite_score"],
                    f"Exp Ret ({c['horizon_days']}d)": f"{c['expected_return_horizon']:+.2%}",
                    "60d Vol": f"{c['volatility_60d']:.1%}",
                    "Lev Multiple": c["leveraged_multiple"],
                    "Themes": ", ".join(c["matched_themes"]),
                    "Delayed": "Yes" if c["is_delayed"] else "No",
                }
                for c in cands
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

        top_plot = pd.DataFrame(cands[:20])
        fig = px.bar(
            top_plot,
            x="ticker",
            y="composite_score",
            color="asset_type",
            title="Top Scanned Candidates — Composite Factor Score",
            template="plotly_dark",
        )
        fig.update_layout(paper_bgcolor="#0B0F17", plot_bgcolor="#111827")
        st.plotly_chart(fig, use_container_width=True)
