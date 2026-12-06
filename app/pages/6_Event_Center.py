"""Page 6: Event Center — P0/P1/P2 Event Feed, Deduplication, 9-Step Pipeline & Audit Logs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.theme import badge_html, inject_terminal_theme, sidebar_account_selector

st.set_page_config(page_title="Event Center | US Stock Intelligence", layout="wide")
client = ApiClient()
inject_terminal_theme(
    "6. Event-Driven Intelligence Center",
    "Monitors holdings, abnormal price/volume moves, SEC filings, and macro shocks with P0/P1/P2 severity routing.",
)
account = sidebar_account_selector(client)
acc_id = account["id"] if account else None

c1, c2, c3 = st.columns([2, 1, 1])
extra = c1.text_input("Extra Watch Tickers (optional)", value="NVDA,TQQQ,SOXS")
auto_p0 = c2.checkbox("Auto-Process P0 Events", value=True)
c3.write("")
if c3.button("Trigger Event Scan", type="primary"):
    with st.spinner("Scanning price/volume anomalies, macro series, and SEC filings..."):
        try:
            scan_out = client.trigger_event_scan(
                {
                    "account_id": acc_id,
                    "extra_tickers": [t.strip().upper() for t in extra.split(",") if t.strip()],
                    "auto_process_p0": auto_p0,
                }
            )
            st.success(
                f"Detected {scan_out['detected_count']} event(s); processed {scan_out['processed_p0_count']} P0 event(s)."
            )
        except ApiClientError as exc:
            st.error(str(exc))

f1, f2 = st.columns(2)
sev_filter = f1.selectbox("Filter Severity", ["ALL", "P0", "P1", "P2"])
status_filter = f2.selectbox("Filter Status", ["ALL", "NEW", "PROCESSED", "FAILED"])

try:
    events = client.list_events(
        severity=None if sev_filter == "ALL" else sev_filter,
        status=None if status_filter == "ALL" else status_filter,
    )
except ApiClientError as exc:
    st.error(str(exc))
    events = []

if not events:
    st.info("No events matching filter criteria.")
else:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "ID": e["id"],
                    "Severity": e["severity"],
                    "Type": e["event_type"],
                    "Title": e["title"],
                    "Assets": ", ".join(e["affected_assets"]),
                    "Occurrences": e["occurrence_count"],
                    "Status": e["status"],
                    "Retries": e["retry_count"],
                    "Last Seen": e["last_seen_at"],
                }
                for e in events
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Inspect Event & Trigger 9-Step Pipeline")
    sel_ev_id = st.selectbox(
        "Select Event ID",
        options=[e["id"] for e in events],
        format_func=lambda eid: next(f"#{e['id']} [{e['severity']}] {e['title']}" for e in events if e["id"] == eid),
    )
    selected_ev = next(e for e in events if e["id"] == sel_ev_id)
    st.markdown(
        f"{badge_html(selected_ev['severity'], selected_ev['severity'].lower())} "
        f"**{selected_ev['title']}** — {selected_ev['summary']}",
        unsafe_allow_html=True,
    )

    if st.button("Execute / Re-run 9-Step Response Pipeline"):
        with st.spinner("Executing 9-step event pipeline..."):
            try:
                res = client.process_event(sel_ev_id, account_id=acc_id)
                st.success(f"Event #{sel_ev_id} status: {res['status']}")
            except ApiClientError as exc:
                st.error(str(exc))

    try:
        logs = client.get_event_logs(sel_ev_id)
        if logs:
            st.markdown("#### 9-Step Execution Audit Log")
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
    except ApiClientError as exc:
        st.error(str(exc))
