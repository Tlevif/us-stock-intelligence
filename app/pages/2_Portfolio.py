"""Page 2: Portfolio Management — Manual Entry, CSV & Screenshot Review, Snapshots & Ledger."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.theme import inject_terminal_theme, sidebar_account_selector

st.set_page_config(page_title="Portfolio | US Stock Intelligence", layout="wide")
client = ApiClient()
inject_terminal_theme(
    "2. Portfolio Management",
    "Manage multiple accounts, cash balances, manual holdings, brokerage screenshot OCR (pending_review -> confirm), and snapshot history.",
)

with st.expander("Create or Delete Account", expanded=False):
    c_new, c_del = st.columns(2)
    with c_new:
        with st.form("create_account_form"):
            acc_name = st.text_input("Account Name", placeholder="e.g., Personal Taxable")
            brokerage = st.text_input("Brokerage", value="Fidelity")
            acc_type = st.selectbox("Account Type", ["TAXABLE", "IRA", "ROTH_IRA", "MARGIN"])
            submitted = st.form_submit_button("Create Account")
            if submitted and acc_name.strip():
                try:
                    created = client.create_account(
                        {"name": acc_name.strip(), "brokerage": brokerage.strip(), "account_type": acc_type}
                    )
                    st.session_state["selected_account_id"] = created["id"]
                    st.success(f"Created account '{created['name']}' (ID {created['id']}).")
                    st.rerun()
                except ApiClientError as exc:
                    st.error(str(exc))

account = sidebar_account_selector(client)
if account is None:
    st.stop()

account_id = account["id"]
with c_del:
    st.write(f"Selected: **{account['name']}** ({account['brokerage']}, ID `{account_id}`)")
    if st.button("Delete Active Account", type="secondary"):
        try:
            client.delete_account(account_id)
            st.session_state.pop("selected_account_id", None)
            st.success("Account deleted.")
            st.rerun()
        except ApiClientError as exc:
            st.error(str(exc))

tab_manual, tab_csv, tab_ss, tab_hist, tab_tx = st.tabs(
    ["Manual Entry & Cash", "CSV Import", "Screenshot OCR Review", "Snapshot History", "Transactions"]
)

with tab_manual:
    st.markdown("#### Quick Cash Update (Separated from Holdings)")
    try:
        val = client.get_valuation(account_id)
        curr_cash = float(val.get("cash_balance", 0.0))
        curr_pos = val.get("positions", [])
    except ApiClientError:
        curr_cash = 0.0
        curr_pos = []

    c1, c2 = st.columns([2, 1])
    with c1:
        new_cash = st.number_input("Confirmed Cash Balance ($)", min_value=0.0, value=curr_cash, step=100.0)
    with c2:
        st.write("")
        st.write("")
        if st.button("Save Cash Balance"):
            try:
                client.update_cash(account_id, new_cash, notes="Updated via Portfolio UI")
                st.success(f"Confirmed cash balance updated to ${new_cash:,.2f}.")
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))

    st.markdown("#### Holdings Editor (Creates New Confirmed Snapshot)")
    init_rows = [
        {
            "ticker": p["ticker"],
            "quantity": float(p["quantity"]),
            "average_cost": float(p["average_cost"]) if p.get("average_cost") is not None else 0.0,
            "current_price": float(p["current_price"]) if p.get("current_price") is not None else 0.0,
            "sector": p.get("sector") or "",
        }
        for p in curr_pos
    ] or [{"ticker": "NVDA", "quantity": 0.0, "average_cost": 0.0, "current_price": 0.0, "sector": "Technology"}]

    edited_df = st.data_editor(
        pd.DataFrame(init_rows),
        num_rows="dynamic",
        use_container_width=True,
        key=f"manual_editor_{account_id}",
    )
    manual_cash = st.number_input("Snapshot Cash Balance ($)", min_value=0.0, value=curr_cash, step=100.0, key="manual_snap_cash")
    if st.button("Confirm & Save Manual Snapshot", type="primary"):
        payload_positions = []
        for _, row in edited_df.iterrows():
            sym = str(row.get("ticker") or "").strip().upper()
            qty = float(row.get("quantity") or 0.0)
            if not sym or qty <= 0:
                continue
            avg_c = float(row.get("average_cost") or 0.0)
            cur_p = float(row.get("current_price") or 0.0)
            payload_positions.append(
                {
                    "ticker": sym,
                    "quantity": qty,
                    "average_cost": avg_c if avg_c > 0 else None,
                    "current_price": cur_p if cur_p > 0 else None,
                    "sector": str(row.get("sector") or "").strip() or None,
                }
            )
        try:
            snap = client.create_manual_snapshot(
                account_id,
                {"cash_balance": manual_cash, "positions": payload_positions, "notes": "Manual UI snapshot"},
            )
            st.success(f"Confirmed snapshot #{snap['id']} saved ({len(snap['positions'])} positions).")
            st.rerun()
        except ApiClientError as exc:
            st.error(str(exc))

with tab_csv:
    st.markdown("Upload a brokerage CSV export. Imports always land in **pending_review** until confirmed below.")
    csv_file = st.file_uploader("Brokerage CSV", type=["csv"])
    if csv_file is not None and st.button("Parse CSV into Pending Review"):
        try:
            pending = client.upload_csv_snapshot(account_id, csv_file.name, csv_file.getvalue())
            st.success(f"CSV parsed into Pending Review Snapshot #{pending['id']}.")
            st.rerun()
        except ApiClientError as exc:
            st.error(str(exc))

with tab_ss:
    st.markdown("Upload a brokerage screenshot (PNG/JPG). Vision OCR extracts positions & cash into **pending_review** for your verification.")
    img_file = st.file_uploader("Brokerage Screenshot", type=["png", "jpg", "jpeg", "webp"])
    if img_file is not None:
        st.image(img_file, caption="Uploaded Screenshot Preview", width=420)
        if st.button("Parse Screenshot into Pending Review", type="primary"):
            try:
                pending = client.upload_screenshot_snapshot(account_id, img_file.name, img_file.getvalue())
                st.success(f"Screenshot parsed into Pending Review Snapshot #{pending['id']}.")
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))

    st.markdown("#### Pending Review Drafts (Edit Before Confirming)")
    try:
        pending_list = client.list_snapshots(account_id, status="pending_review")
    except ApiClientError as exc:
        pending_list = []
        st.error(str(exc))

    if not pending_list:
        st.info("No pending imports awaiting review.")
    for snap in pending_list:
        with st.expander(
            f"Pending Snapshot #{snap['id']} ({snap['source_type'].upper()}) — Confidence {snap.get('parsed_confidence') or 0:.0%}",
            expanded=True,
        ):
            for w in snap.get("validation_warnings", []):
                st.warning(w)
            p_cash = st.number_input(
                "Cash Balance ($)",
                min_value=0.0,
                value=float(snap["cash_balance"]),
                key=f"pend_cash_{snap['id']}",
            )
            p_rows = [
                {
                    "ticker": p["ticker"],
                    "quantity": float(p["quantity"]),
                    "average_cost": float(p["average_cost"]) if p.get("average_cost") is not None else 0.0,
                    "current_price": float(p["current_price"]) if p.get("current_price") is not None else 0.0,
                    "sector": p.get("sector") or "",
                }
                for p in snap.get("positions", [])
            ] or [{"ticker": "", "quantity": 0.0, "average_cost": 0.0, "current_price": 0.0, "sector": ""}]

            p_df = st.data_editor(
                pd.DataFrame(p_rows),
                num_rows="dynamic",
                use_container_width=True,
                key=f"pend_editor_{snap['id']}",
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button(f"Confirm Snapshot #{snap['id']}", type="primary", key=f"btn_conf_{snap['id']}"):
                    pos_payload = []
                    for _, r in p_df.iterrows():
                        sym = str(r.get("ticker") or "").strip().upper()
                        qty = float(r.get("quantity") or 0.0)
                        if sym and qty > 0:
                            avg_c = float(r.get("average_cost") or 0.0)
                            cur_p = float(r.get("current_price") or 0.0)
                            pos_payload.append(
                                {
                                    "ticker": sym,
                                    "quantity": qty,
                                    "average_cost": avg_c if avg_c > 0 else None,
                                    "current_price": cur_p if cur_p > 0 else None,
                                    "sector": str(r.get("sector") or "").strip() or None,
                                }
                            )
                    try:
                        client.confirm_snapshot(snap["id"], {"cash_balance": p_cash, "positions": pos_payload})
                        st.success(f"Snapshot #{snap['id']} confirmed!")
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(str(exc))
            with b2:
                if st.button(f"Reject Snapshot #{snap['id']}", key=f"btn_rej_{snap['id']}"):
                    client.reject_snapshot(snap["id"])
                    st.info(f"Snapshot #{snap['id']} rejected.")
                    st.rerun()

with tab_hist:
    st.markdown("#### Historical Account Snapshots")
    try:
        snaps = client.list_snapshots(account_id)
        if snaps:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": s["id"],
                            "Status": s["status"],
                            "Source": s["source_type"],
                            "Cash ($)": s["cash_balance"],
                            "Positions": len(s["positions"]),
                            "Confirmed At": s.get("confirmed_at") or "",
                            "Created At": s["created_at"],
                        }
                        for s in snaps
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No snapshots recorded yet.")
    except ApiClientError as exc:
        st.error(str(exc))

with tab_tx:
    st.markdown("#### Transaction Ledger")
    with st.form("tx_form"):
        tc1, tc2, tc3, tc4 = st.columns(4)
        action = tc1.selectbox("Action", ["BUY", "SELL", "DEPOSIT", "WITHDRAW", "DIVIDEND"])
        tx_ticker = tc2.text_input("Ticker (optional for cash)", value="")
        tx_qty = tc3.number_input("Quantity", min_value=0.0, value=0.0)
        tx_px = tc4.number_input("Price / Amount", min_value=0.0, value=0.0)
        tx_notes = st.text_input("Notes", value="")
        if st.form_submit_button("Log Transaction"):
            try:
                client.create_transaction(
                    account_id,
                    {
                        "action": action,
                        "ticker": tx_ticker.strip().upper() or None,
                        "quantity": tx_qty,
                        "price": tx_px,
                        "notes": tx_notes,
                    },
                )
                st.success("Transaction recorded.")
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))

    try:
        txs = client.list_transactions(account_id)
        if txs:
            st.dataframe(pd.DataFrame(txs), use_container_width=True, hide_index=True)
        else:
            st.info("No transactions logged yet.")
    except ApiClientError as exc:
        st.error(str(exc))
