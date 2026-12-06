"""Page 5: Strategy & Optimization — 8-Section Strategy Report, Benchmarks, Trade Plan & Backtester."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.charts import (
    plot_backtest_equity_curve,
    plot_strategy_benchmark_comparison,
    plot_stress_tests,
)
from app.components.theme import inject_terminal_theme, render_kpi_card, sidebar_account_selector

st.set_page_config(page_title="Strategy | US Stock Intelligence", layout="wide")
client = ApiClient()
inject_terminal_theme(
    "5. Portfolio Strategy & Optimization",
    "CVaR-constrained portfolio optimization, benchmark comparison, executable Trade Plan, and Walk-Forward Backtest.",
)
account = sidebar_account_selector(client)

if account is None:
    st.stop()
account_id = account["id"]

tab_opt, tab_bt = st.tabs(["Strategy Report & Trade Plan", "Walk-Forward Backtester"])

with tab_opt:
    c1, c2 = st.columns([1, 3])
    if c1.button("Generate New Strategy Report", type="primary"):
        with st.spinner("Running market regime, multi-factor scan, 5d/20d/60d forecasts, and CVaR optimizer..."):
            try:
                rep = client.generate_strategy(account_id)
                st.session_state["latest_strategy_report"] = rep
                st.success(f"Generated Strategy Report #{rep.get('id')} ({rep['action_summary']}).")
            except ApiClientError as exc:
                st.error(str(exc))

    rep = st.session_state.get("latest_strategy_report")
    if rep is None:
        try:
            hist = client.list_strategy_reports(account_id=account_id)
            if hist:
                rep = hist[0]["report_payload"]
        except ApiClientError:
            rep = None

    if not rep:
        st.info("No strategy report available yet. Click 'Generate New Strategy Report' above.")
    else:
        concl = rep["final_conclusion"]
        action = rep["action_summary"]
        if action == "HOLD / NO TRADE":
            st.warning(f"**FINAL DECISION: HOLD / NO TRADE** — {concl.get('reason', '')}")
        elif action == "CASH_CONSTRAINED_ALTERNATIVE":
            st.info(f"**FINAL DECISION: EXECUTABLE SMALL-ACCOUNT ALTERNATIVE** — {concl.get('reason', '')}")
        else:
            st.success(f"**FINAL DECISION: {action}** — {concl.get('reason', '')}")

        st.caption(
            f"Model Version: `{rep['model_version']}` · Data Timestamp: `{rep['data_timestamp']}` · Analysis Time: `{rep['analysis_timestamp']}`"
        )

        # 6. Explicit Trade Plan Table
        st.markdown("### 6. Actionable Trade Plan (User Confirmation Required)")
        tp_rows = rep.get("trade_plan", [])
        if tp_rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Ticker": r["ticker"],
                            "Action": r["action"],
                            "Current Shares": r["current_shares"],
                            "Target Shares": r["target_shares"],
                            "Change": r["change"],
                            "Reference Price ($)": r["reference_price"],
                            "Estimated Cost ($)": r["estimated_cost"],
                            "Target Weight": f"{r.get('target_weight', 0.0):.1%}",
                            "Rationale": r["rationale"],
                            "Execution Conditions": r["execution_conditions"],
                        }
                        for r in tp_rows
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Zero trades required.")

        # 5. Optimal Portfolio vs Benchmarks
        opt_sec = rep["optimal_portfolio"]
        st.markdown("### 5. Optimal Portfolio vs Benchmarks")
        benchmarks = opt_sec.get("benchmarks", [])
        if benchmarks:
            st.plotly_chart(plot_strategy_benchmark_comparison(benchmarks), use_container_width=True)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Strategy": b["name"],
                            "Cash Weight": f"{b['cash_weight']:.1%}",
                            "Exp Horizon Return": f"{b['expected_return_horizon']:+.2%}",
                            "Ann Volatility": f"{b['volatility_ann']:.2%}",
                            "95% Horizon CVaR": f"{b['cvar_95_horizon']:.2%}",
                            "Max Drawdown": f"{b['max_drawdown']:.2%}",
                            "Est Tx Cost ($)": b["transaction_cost_dollars"],
                            "Turnover": f"{b['turnover']:.1%}",
                        }
                        for b in benchmarks
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        # Remaining sections in structured tabs
        t1, t2, t3, t4, t5 = st.tabs(
            ["1. Market & 2. Account", "3. Holdings Evaluation", "4. New Opportunities", "7. Risk & Stress Scenarios", "8. Final Conclusion & Export"]
        )
        with t1:
            m_ov = rep["market_overview"]
            a_ov = rep["account_overview"]
            col_m, col_a = st.columns(2)
            with col_m:
                st.markdown("#### Market Regime")
                st.json(m_ov["regime"])
                st.markdown("#### Macro Indicators")
                st.json(m_ov["macro_indicators"])
            with col_a:
                st.markdown("#### Account Summary")
                st.json({k: v for k, v in a_ov.items() if k != "risk_metrics"})
                st.markdown("#### Current Portfolio Risk")
                st.json(a_ov["risk_metrics"])

        with t2:
            he = rep.get("holdings_evaluation", [])
            if he:
                st.dataframe(pd.DataFrame(he), use_container_width=True, hide_index=True)

        with t3:
            opps = rep.get("new_opportunities", [])
            if opps:
                st.dataframe(pd.DataFrame(opps), use_container_width=True, hide_index=True)

        with t4:
            rs = rep["risk_scenarios"]
            sc1, sc2, sc3 = st.columns(3)
            sc1.success(f"Bull Case ({rs['bull_case']['return_estimate']:+.2%}): {rs['bull_case']['scenario']}")
            sc2.info(f"Base Case ({rs['base_case']['return_estimate']:+.2%}): {rs['base_case']['scenario']}")
            sc3.error(f"Bear Case ({rs['bear_case']['return_estimate']:+.2%}): {rs['bear_case']['scenario']}")
            if rs.get("stress_tests"):
                st.plotly_chart(plot_stress_tests(rs["stress_tests"]), use_container_width=True)
            st.markdown("#### Strategy Invalidation Conditions")
            for inv in rs.get("invalidation_conditions", []):
                st.warning(inv)

        with t5:
            st.json(concl)
            st.download_button(
                "Download Full Strategy Report (JSON)",
                data=json.dumps(rep, indent=2, default=str),
                file_name=f"strategy_report_acc{account_id}.json",
                mime="application/json",
            )

with tab_bt:
    st.markdown("### Independent Walk-Forward Backtest")
    with st.form("backtest_form"):
        b1, b2, b3, b4 = st.columns(4)
        bt_tickers = b1.text_input("Universe (comma-separated)", value="SPY,QQQ,NVDA,AAPL,MSFT,XLK")
        bt_lookback = b2.number_input("Lookback Days", min_value=150, max_value=1500, value=365)
        bt_reb = b3.number_input("Rebalance Every (days)", min_value=5, max_value=60, value=20)
        bt_cost = b4.number_input("Tx Cost (bps)", min_value=0.0, max_value=50.0, value=5.0)
        run_bt = st.form_submit_button("Run Walk-Forward Backtest", type="primary")

    if run_bt:
        with st.spinner("Running walk-forward out-of-sample simulation..."):
            try:
                bt_res = client.run_backtest(
                    {
                        "tickers": [t.strip().upper() for t in bt_tickers.split(",") if t.strip()],
                        "lookback_days": int(bt_lookback),
                        "rebalance_every_days": int(bt_reb),
                        "transaction_cost_bps": float(bt_cost),
                    }
                )
                st.session_state["last_backtest"] = bt_res
            except ApiClientError as exc:
                st.error(str(exc))

    bt_res = st.session_state.get("last_backtest")
    if bt_res:
        for w in bt_res.get("warnings", []):
            st.warning(w)
        met = bt_res["metrics"]
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card("CAGR", f"{met['cagr']:+.2%}", f"Total {met['total_return']:+.2%}", positive=met["cagr"] >= 0)
        with k2:
            render_kpi_card("Sharpe", f"{met['sharpe']:.2f}", f"Sortino {met['sortino']:.2f}", positive=met["sharpe"] >= 1.0)
        with k3:
            render_kpi_card("Max Drawdown", f"-{met['max_drawdown']:.2%}", f"Calmar {met['calmar']:.2f}", positive=False)
        with k4:
            render_kpi_card("Ann Turnover", f"{met['annualized_turnover']:.1%}", f"Win Rate {met['win_rate']:.1%}")
        with k5:
            render_kpi_card("Profit Factor", f"{met['profit_factor']:.2f}", f"95% Daily CVaR {met['cvar_95_daily']:.2%}")

        if bt_res.get("equity_curve"):
            st.plotly_chart(plot_backtest_equity_curve(bt_res["equity_curve"]), use_container_width=True)

        bench_rows = [{"Strategy": "CVaR Factor Strategy", **met}]
        for bname, bmet in bt_res.get("benchmarks", {}).items():
            bench_rows.append({"Strategy": bname, **bmet})
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)
