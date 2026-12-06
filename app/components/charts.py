"""Plotly dark-terminal visualizations for portfolio, risk, forecasts, strategy, and backtests."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

_LAYOUT_BASE: dict[str, Any] = {
    "template": "plotly_dark",
    "paper_bgcolor": "#0B0F17",
    "plot_bgcolor": "#111827",
    "font": {"color": "#E5E7EB", "size": 12},
    "margin": {"l": 40, "r": 20, "t": 40, "b": 40},
}


def plot_allocation_donut(positions: list[dict[str, Any]], cash_balance: float) -> go.Figure:
    labels = [p["ticker"] for p in positions] + ["CASH"]
    values = [p["market_value"] for p in positions] + [cash_balance]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(title="Portfolio Allocation (Confirmed Snapshot)", **_LAYOUT_BASE)
    return fig


def plot_sector_bar(sector_breakdown: dict[str, float]) -> go.Figure:
    sectors = list(sector_breakdown.keys())
    weights = [v * 100.0 for v in sector_breakdown.values()]
    fig = go.Figure(
        data=[go.Bar(x=sectors, y=weights, marker_color="#22D3EE")]
    )
    fig.update_layout(
        title="Sector Exposure (%)",
        yaxis_title="Weight (%)",
        **_LAYOUT_BASE,
    )
    return fig


def plot_correlation_heatmap(corr_matrix: dict[str, dict[str, float]]) -> go.Figure:
    tickers = list(corr_matrix.keys())
    z = [[corr_matrix[r].get(c, 0.0) for c in tickers] for r in tickers]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=tickers,
            y=tickers,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
        )
    )
    fig.update_layout(title="Asset Return Correlation Matrix", **_LAYOUT_BASE)
    return fig


def plot_forecast_fan(forecasts: list[dict[str, Any]], ticker: str) -> go.Figure:
    horizons = [f"{f['horizon_days']}d" for f in forecasts]
    exp_r = [f["expected_return"] * 100.0 for f in forecasts]
    lo = [f["prediction_interval_low"] * 100.0 for f in forecasts]
    hi = [f["prediction_interval_high"] * 100.0 for f in forecasts]
    bull = [f["bullish_scenario"] * 100.0 for f in forecasts]
    bear = [f["bearish_scenario"] * 100.0 for f in forecasts]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=horizons, y=hi, mode="lines", line={"width": 0}, showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=horizons,
            y=lo,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(34,211,238,0.18)",
            name="80% Prediction Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=horizons,
            y=exp_r,
            mode="lines+markers",
            line={"color": "#22D3EE", "width": 3},
            name="Expected Return",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=horizons,
            y=bull,
            mode="markers",
            marker={"color": "#10B981", "size": 9, "symbol": "triangle-up"},
            name="Bullish (90th pct)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=horizons,
            y=bear,
            mode="markers",
            marker={"color": "#EF4444", "size": 9, "symbol": "triangle-down"},
            name="Bearish (10th pct)",
        )
    )
    fig.update_layout(title=f"{ticker} Multi-Horizon Return Forecast (%)", yaxis_title="Return (%)", **_LAYOUT_BASE)
    return fig


def plot_strategy_benchmark_comparison(benchmarks: list[dict[str, Any]]) -> go.Figure:
    names = [b["name"] for b in benchmarks]
    exp_ret = [b["expected_return_horizon"] * 100.0 for b in benchmarks]
    cvar = [b["cvar_95_horizon"] * 100.0 for b in benchmarks]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Expected Return (%)", x=names, y=exp_ret, marker_color="#10B981"))
    fig.add_trace(go.Bar(name="95% Horizon CVaR (%)", x=names, y=cvar, marker_color="#EF4444"))
    fig.update_layout(barmode="group", title="CVaR Optimal vs Benchmarks", **_LAYOUT_BASE)
    return fig


def plot_stress_tests(stress_tests: list[dict[str, Any]]) -> go.Figure:
    names = [s["name"] for s in stress_tests]
    rets = [s["estimated_portfolio_return"] * 100.0 for s in stress_tests]
    colors = ["#10B981" if r >= 0 else "#EF4444" for r in rets]
    fig = go.Figure(data=[go.Bar(x=names, y=rets, marker_color=colors)])
    fig.update_layout(title="Portfolio Stress Scenario Impact (%)", yaxis_title="Estimated Return (%)", **_LAYOUT_BASE)
    return fig


def plot_backtest_equity_curve(curve: list[dict[str, Any]]) -> go.Figure:
    dates = [c["date"] for c in curve]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=[c["strategy"] for c in curve], name="CVaR Factor Strategy", line={"color": "#22D3EE", "width": 2.5}))
    fig.add_trace(go.Scatter(x=dates, y=[c["spy"] for c in curve], name="SPY Buy & Hold", line={"color": "#9CA3AF", "dash": "dot"}))
    fig.add_trace(go.Scatter(x=dates, y=[c["equal_weight"] for c in curve], name="Equal Weight", line={"color": "#F59E0B", "dash": "dash"}))
    fig.update_layout(title="Walk-Forward OOS Cumulative Wealth (Growth of $1.00)", yaxis_title="Portfolio Value ($)", **_LAYOUT_BASE)
    return fig
