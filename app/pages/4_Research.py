"""Page 4: Deep Investment Research — Factors, 5d/20d/60d Forecasts, OOS Metrics & AI Synthesis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.api_client import ApiClient, ApiClientError
from app.components.charts import plot_forecast_fan
from app.components.theme import inject_terminal_theme, sidebar_account_selector

st.set_page_config(page_title="Research | US Stock Intelligence", layout="wide")
client = ApiClient()
inject_terminal_theme(
    "4. Investment Research Engine",
    "Quantitative factors, multi-horizon (5d/20d/60d) return forecasts, OOS validation, and prompt-injection-safe AI research.",
)
sidebar_account_selector(client)

col_in, col_btn, col_oos = st.columns([2, 1, 1])
ticker_input = col_in.text_input("Ticker Symbol", value="NVDA").strip().upper()
run_res = col_btn.button("Generate Research Report", type="primary")
run_oos = col_oos.button("Run Rolling OOS Forecast Check")

if run_res and ticker_input:
    with st.spinner(f"Analyzing {ticker_input}..."):
        try:
            st.session_state["active_research"] = client.generate_research(ticker_input)
        except ApiClientError as exc:
            st.error(str(exc))

if run_oos and ticker_input:
    with st.spinner(f"Running walk-forward OOS validation for {ticker_input}..."):
        try:
            st.session_state["active_oos"] = client.get_ticker_forecast_oos(ticker_input, horizon_days=20)
        except ApiClientError as exc:
            st.error(str(exc))

oos = st.session_state.get("active_oos")
if oos:
    st.markdown(f"#### Rolling Out-of-Sample Forecast Validation ({oos['ticker']}, {oos['horizon_days']}d)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("OOS Samples", oos["n_observations"])
    m2.metric("MAE", f"{oos['mae']:.2%}")
    m3.metric("RMSE", f"{oos['rmse']:.2%}")
    m4.metric("Directional Acc", f"{oos['directional_accuracy']:.1%}")
    m5.metric("Brier Score", f"{oos['brier_score']:.4f}")

rep = st.session_state.get("active_research")
if rep:
    st.markdown(f"### Research Report: {rep['subject']} ({rep['mode']})")
    st.caption(f"Model: `{rep['model_version']}` · Data Timestamp: `{rep['data_timestamp']}` · Horizon: {rep['time_horizon']}")
    st.info(rep["conclusion"])

    forecasts = rep.get("forecasts", [])
    if forecasts:
        st.plotly_chart(plot_forecast_fan(forecasts, rep["subject"]), use_container_width=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Horizon (Days)": f["horizon_days"],
                        "Expected Return": f"{f['expected_return']:+.2%}",
                        "80% Interval": f"[{f['prediction_interval_low']:+.2%}, {f['prediction_interval_high']:+.2%}]",
                        "Bullish (90th)": f"{f['bullish_scenario']:+.2%}",
                        "Base (50th)": f"{f['base_scenario']:+.2%}",
                        "Bearish (10th)": f"{f['bearish_scenario']:+.2%}",
                        "EWMA Vol": f"{f['volatility_ewma']:.2%}",
                        "GARCH Vol": f"{f['volatility_garch']:.2%}",
                        "P(>0)": f"{f['prob_positive']:.1%}",
                        "Confidence": f"{f['forecast_confidence']:.0%}",
                    }
                    for f in forecasts
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### Confirmed Facts")
        for item in rep.get("confirmed_facts", []):
            st.markdown(f"- {item}")
    with c2:
        st.markdown("#### Market Expectations")
        for item in rep.get("market_expectations", []):
            st.markdown(f"- {item}")
    with c3:
        st.markdown("#### Model Inferences")
        for item in rep.get("model_inferences", []):
            st.markdown(f"- {item}")

    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown("#### Bullish Factors")
        for x in rep.get("bullish_factors", []):
            st.success(x)
    with b2:
        st.markdown("#### Bearish Factors")
        for x in rep.get("bearish_factors", []):
            st.error(x)
    with b3:
        st.markdown("#### Key Uncertainties")
        for x in rep.get("uncertainties", []):
            st.warning(x)

    if rep.get("sources"):
        st.markdown("#### Sources & Timestamps")
        st.dataframe(pd.DataFrame(rep["sources"]), use_container_width=True, hide_index=True)
