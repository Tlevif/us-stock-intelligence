"""Cross-sectional Multi-Factor Stock Model and separate ETF Scoring Model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from backend.data.models import FinancialMetrics, SecurityInfo
from config.settings import DEFAULT_ETF_FACTOR_WEIGHTS, DEFAULT_FACTOR_WEIGHTS


@dataclass
class FactorScoreResult:
    """Computed factor breakdown and composite score for an individual equity."""

    ticker: str
    sector: str
    asset_type: str
    composite_score: float  # 0 to 100
    category_scores: dict[str, float]
    raw_factors: dict[str, float | None]
    z_factors: dict[str, float]
    factor_coverage: float
    model_version: str = "stock_factor_v1.0"


@dataclass
class ETFScoreResult:
    """Computed ETF score with explicit leverage/inverse & liquidity metrics."""

    ticker: str
    asset_type: str
    sector: str
    composite_score: float  # 0 to 100
    category_scores: dict[str, float]
    raw_metrics: dict[str, float | None]
    leveraged_multiple: float
    inverse_flag: bool
    correlation_to_spy: float | None
    risk_warnings: list[str] = field(default_factory=list)
    model_version: str = "etf_factor_v1.0"


@dataclass
class OOSFactorValidationResult:
    """Rolling out-of-sample Rank Information Coefficient validation summary."""

    horizon_days: int
    n_rebalance_dates: int
    mean_ic: float
    ic_std: float
    ic_ir: float
    positive_ic_rate: float
    category_mean_ic: dict[str, float]
    suggested_weights: dict[str, float]


def _winsorize_series(series: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    valid = series.dropna()
    if len(valid) < 3:
        return series
    lo = float(valid.quantile(lower_q))
    hi = float(valid.quantile(upper_q))
    return series.clip(lower=lo, upper=hi)


def _sector_relative_zscore(values: pd.Series, sectors: pd.Series) -> pd.Series:
    """Standardize within sector when sector size >= 3, falling back to market-wide z-score."""
    wins = _winsorize_series(values.astype(float))
    valid_all = wins.dropna()
    if len(valid_all) < 2:
        return pd.Series(0.0, index=values.index)

    global_mean = float(valid_all.mean())
    global_std = float(valid_all.std(ddof=0))
    if global_std < 1e-12:
        global_std = 1.0

    z = pd.Series(np.nan, index=values.index, dtype=float)
    for _sec_name, idx in sectors.groupby(sectors).groups.items():
        sub = wins.loc[idx].dropna()
        if len(sub) >= 3 and float(sub.std(ddof=0)) > 1e-12:
            mu = float(sub.mean())
            sd = float(sub.std(ddof=0))
            z.loc[idx] = (wins.loc[idx] - mu) / sd
        else:
            z.loc[idx] = (wins.loc[idx] - global_mean) / global_std

    # Missing values imputed to neutral 0.0 after z-scoring
    return z.fillna(0.0).clip(-3.0, 3.0)


def _compute_price_indicators(
    prices: pd.Series,
    spy_prices: pd.Series | None = None,
) -> dict[str, float | None]:
    """Compute strictly causal momentum, trend, and risk indicators from trailing price series."""
    clean = prices.dropna()
    n = len(clean)
    if n < 2:
        return {}

    def _ret(lookback: int) -> float | None:
        if n <= lookback or float(clean.iloc[-1 - lookback]) <= 0:
            return None
        return float(clean.iloc[-1] / clean.iloc[-1 - lookback] - 1.0)

    mom_1m = _ret(21)
    mom_3m = _ret(63)
    mom_6m = _ret(126)
    mom_12m = _ret(252)

    mom_12_1: float | None = None
    if n > 252 and float(clean.iloc[-253]) > 0 and float(clean.iloc[-22]) > 0:
        mom_12_1 = float(clean.iloc[-22] / clean.iloc[-253] - 1.0)

    ema20 = float(clean.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(clean.ewm(span=50, adjust=False).mean().iloc[-1])
    trend_ema = (ema20 / ema50 - 1.0) if ema50 > 0 else None

    sma200 = float(clean.rolling(200, min_periods=min(60, n)).mean().iloc[-1])
    trend_sma200 = (float(clean.iloc[-1]) / sma200 - 1.0) if sma200 > 0 else None

    ema12 = clean.ewm(span=12, adjust=False).mean()
    ema26 = clean.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = float((macd.iloc[-1] - signal.iloc[-1]) / clean.iloc[-1]) if float(clean.iloc[-1]) > 0 else None

    rets = clean.pct_change().dropna()
    vol_60d = float(rets.tail(60).std(ddof=0) * np.sqrt(252)) if len(rets) >= 20 else None

    tail_252 = clean.tail(252)
    running_max = tail_252.cummax()
    dd = tail_252 / running_max - 1.0
    max_dd_252d = float(abs(dd.min())) if len(dd) > 0 else None

    rs_63d: float | None = None
    beta_252d: float | None = None
    corr_spy: float | None = None
    if spy_prices is not None and not spy_prices.dropna().empty:
        aligned = pd.concat([clean.rename("asset"), spy_prices.rename("spy")], axis=1).dropna()
        if len(aligned) > 63 and float(aligned["spy"].iloc[-64]) > 0 and float(aligned["asset"].iloc[-64]) > 0:
            r_asset = float(aligned["asset"].iloc[-1] / aligned["asset"].iloc[-64] - 1.0)
            r_spy = float(aligned["spy"].iloc[-1] / aligned["spy"].iloc[-64] - 1.0)
            rs_63d = (1.0 + r_asset) / (1.0 + r_spy) - 1.0
        aligned_rets = aligned.pct_change().dropna().tail(252)
        if len(aligned_rets) >= 30:
            var_spy = float(aligned_rets["spy"].var(ddof=0))
            if var_spy > 1e-12:
                cov = float(aligned_rets["asset"].cov(aligned_rets["spy"], ddof=0))
                beta_252d = cov / var_spy
            corr_val = aligned_rets["asset"].corr(aligned_rets["spy"])
            if pd.notna(corr_val):
                corr_spy = float(corr_val)

    return {
        "mom_1m": mom_1m,
        "mom_3m": mom_3m,
        "mom_6m": mom_6m,
        "mom_12m": mom_12m,
        "mom_12_1": mom_12_1,
        "trend_ema_20_50": trend_ema,
        "trend_sma200_dist": trend_sma200,
        "trend_macd_hist": macd_hist,
        "trend_rs_63d": rs_63d,
        "vol_60d": vol_60d,
        "beta_252d": beta_252d,
        "max_dd_252d": max_dd_252d,
        "corr_spy": corr_spy,
    }


class StockFactorModel:
    """Cross-sectional 6-category factor scoring engine for US common stocks."""

    CATEGORY_FACTORS: dict[str, list[str]] = {
        "momentum": ["mom_1m", "mom_3m", "mom_6m", "mom_12m", "mom_12_1"],
        "trend": ["trend_ema_20_50", "trend_sma200_dist", "trend_macd_hist", "trend_rs_63d"],
        "quality": ["qual_roic", "qual_op_margin", "qual_fcf_margin", "qual_neg_debt_equity"],
        "growth": ["growth_rev_yoy", "growth_eps_yoy"],
        "valuation": ["val_earnings_yield", "val_sales_yield", "val_fcf_yield"],
        "risk": ["risk_neg_vol_60d", "risk_neg_beta_252d", "risk_neg_maxdd_252d"],
    }

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        model_version: str = "stock_factor_v1.0",
    ) -> None:
        raw_w = dict(DEFAULT_FACTOR_WEIGHTS)
        if weights:
            raw_w.update(weights)
        total = sum(max(0.0, v) for v in raw_w.values()) or 1.0
        self.weights = {k: max(0.0, v) / total for k, v in raw_w.items()}
        self.model_version = model_version

    def score_universe(
        self,
        price_panel: pd.DataFrame,
        fundamentals: dict[str, FinancialMetrics] | None = None,
        securities: dict[str, SecurityInfo] | None = None,
        spy_series: pd.Series | None = None,
    ) -> list[FactorScoreResult]:
        """Compute cross-sectional factor scores across all equity tickers in price_panel."""
        fundamentals = fundamentals or {}
        securities = securities or {}
        if spy_series is None and "SPY" in price_panel.columns:
            spy_series = price_panel["SPY"]

        rows: list[dict[str, Any]] = []
        all_factor_names = [f for fs in self.CATEGORY_FACTORS.values() for f in fs]

        for ticker in price_panel.columns:
            sec = securities.get(ticker)
            fin = fundamentals.get(ticker)
            asset_type = sec.asset_type if sec else "COMMON_STOCK"
            sector = (fin.sector if fin and fin.sector else None) or (sec.sector if sec and sec.sector else None) or "Unclassified"

            ind = _compute_price_indicators(price_panel[ticker], spy_prices=spy_series)
            raw: dict[str, float | None] = {
                "mom_1m": ind.get("mom_1m"),
                "mom_3m": ind.get("mom_3m"),
                "mom_6m": ind.get("mom_6m"),
                "mom_12m": ind.get("mom_12m"),
                "mom_12_1": ind.get("mom_12_1"),
                "trend_ema_20_50": ind.get("trend_ema_20_50"),
                "trend_sma200_dist": ind.get("trend_sma200_dist"),
                "trend_macd_hist": ind.get("trend_macd_hist"),
                "trend_rs_63d": ind.get("trend_rs_63d"),
                "qual_roic": fin.roic if fin else None,
                "qual_op_margin": fin.operating_margin if fin else None,
                "qual_fcf_margin": fin.fcf_margin if fin else None,
                "qual_neg_debt_equity": (
                    -fin.debt_to_equity if (fin and fin.debt_to_equity is not None) else None
                ),
                "growth_rev_yoy": fin.revenue_growth_yoy if fin else None,
                "growth_eps_yoy": fin.eps_growth_yoy if fin else None,
                "val_earnings_yield": (
                    (1.0 / fin.pe_ratio) if (fin and fin.pe_ratio and fin.pe_ratio > 0) else None
                ),
                "val_sales_yield": (
                    (1.0 / fin.ps_ratio) if (fin and fin.ps_ratio and fin.ps_ratio > 0) else None
                ),
                "val_fcf_yield": fin.fcf_yield if fin else None,
                "risk_neg_vol_60d": (-ind["vol_60d"] if ind.get("vol_60d") is not None else None),
                "risk_neg_beta_252d": (-ind["beta_252d"] if ind.get("beta_252d") is not None else None),
                "risk_neg_maxdd_252d": (-ind["max_dd_252d"] if ind.get("max_dd_252d") is not None else None),
            }
            available_cnt = sum(1 for f in all_factor_names if raw.get(f) is not None)
            coverage = available_cnt / len(all_factor_names)

            row_entry: dict[str, Any] = {
                "ticker": ticker,
                "sector": sector,
                "asset_type": asset_type,
                "coverage": coverage,
                "_raw": raw,
            }
            row_entry.update(raw)
            rows.append(row_entry)

        if not rows:
            return []

        df = pd.DataFrame(rows).set_index("ticker")
        sectors = df["sector"]

        z_df = pd.DataFrame(index=df.index)
        for fname in all_factor_names:
            z_df[fname] = _sector_relative_zscore(df[fname], sectors)

        cat_scores_df = pd.DataFrame(index=df.index)
        for cat, fnames in self.CATEGORY_FACTORS.items():
            cat_scores_df[cat] = z_df[fnames].mean(axis=1)

        composite_z = pd.Series(0.0, index=df.index)
        for cat, weight in self.weights.items():
            if cat in cat_scores_df.columns:
                composite_z = composite_z + weight * cat_scores_df[cat]

        # Re-standardize composite z-score across universe so CDF spans cleanly [0, 100]
        if len(composite_z) >= 2 and float(composite_z.std(ddof=0)) > 1e-12:
            norm_z = (composite_z - float(composite_z.mean())) / float(composite_z.std(ddof=0))
        else:
            norm_z = composite_z

        results: list[FactorScoreResult] = []
        for ticker in df.index:
            score_0_100 = float(np.clip(norm.cdf(float(norm_z.loc[ticker])) * 100.0, 0.0, 100.0))
            results.append(
                FactorScoreResult(
                    ticker=str(ticker),
                    sector=str(df.loc[ticker, "sector"]),
                    asset_type=str(df.loc[ticker, "asset_type"]),
                    composite_score=round(score_0_100, 2),
                    category_scores={
                        cat: round(float(cat_scores_df.loc[ticker, cat]), 4)
                        for cat in self.CATEGORY_FACTORS
                    },
                    raw_factors=dict(df.loc[ticker, "_raw"]),
                    z_factors={f: round(float(z_df.loc[ticker, f]), 4) for f in all_factor_names},
                    factor_coverage=round(float(df.loc[ticker, "coverage"]), 3),
                    model_version=self.model_version,
                )
            )
        results.sort(key=lambda r: r.composite_score, reverse=True)
        return results


class ETFScoringModel:
    """Dedicated scoring model for ETFs, Sector/Index ETFs, Leveraged ETFs, and Inverse ETFs."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        model_version: str = "etf_factor_v1.0",
    ) -> None:
        raw_w = dict(DEFAULT_ETF_FACTOR_WEIGHTS)
        if weights:
            raw_w.update(weights)
        total = sum(max(0.0, v) for v in raw_w.values()) or 1.0
        self.weights = {k: max(0.0, v) / total for k, v in raw_w.items()}
        self.model_version = model_version

    def score_universe(
        self,
        price_panel: pd.DataFrame,
        securities: dict[str, SecurityInfo] | None = None,
        avg_dollar_volumes: dict[str, float] | None = None,
        spy_series: pd.Series | None = None,
    ) -> list[ETFScoreResult]:
        securities = securities or {}
        avg_dollar_volumes = avg_dollar_volumes or {}
        if spy_series is None and "SPY" in price_panel.columns:
            spy_series = price_panel["SPY"]

        records: list[dict[str, Any]] = []
        for ticker in price_panel.columns:
            sec = securities.get(ticker)
            ind = _compute_price_indicators(price_panel[ticker], spy_prices=spy_series)
            lev_mult = sec.leveraged_multiple if sec else 1.0
            inv_flag = sec.inverse_flag if sec else False
            asset_type = sec.asset_type if sec else "ETF"
            sector = (sec.sector if sec and sec.sector else None) or "Broad Market / ETF"

            adv = avg_dollar_volumes.get(ticker) or (sec.avg_dollar_volume if sec else None)
            log_liq = float(np.log10(max(1.0, adv))) if adv and adv > 0 else None

            mom_parts = [v for v in (ind.get("mom_1m"), ind.get("mom_3m"), ind.get("mom_6m")) if v is not None]
            trend_mom = float(np.mean(mom_parts)) if mom_parts else None
            if trend_mom is not None and ind.get("trend_ema_20_50") is not None:
                trend_mom = 0.7 * trend_mom + 0.3 * float(ind["trend_ema_20_50"])

            corr_spy = ind.get("corr_spy")
            div_score = (1.0 - abs(corr_spy)) if corr_spy is not None else None

            risk_warnings: list[str] = []
            if abs(lev_mult) > 1.0 or inv_flag:
                risk_warnings.append(
                    f"Daily-reset {'inverse ' if inv_flag else ''}leveraged ETF ({lev_mult:+.1f}x): subject to volatility decay and path dependency."
                )

            records.append(
                {
                    "ticker": ticker,
                    "asset_type": asset_type,
                    "sector": sector,
                    "leveraged_multiple": lev_mult,
                    "inverse_flag": inv_flag,
                    "corr_spy": corr_spy,
                    "risk_warnings": risk_warnings,
                    "trend_momentum": trend_mom,
                    "volatility": (-ind["vol_60d"] if ind.get("vol_60d") is not None else None),
                    "liquidity": log_liq,
                    "drawdown": (-ind["max_dd_252d"] if ind.get("max_dd_252d") is not None else None),
                    "diversification": div_score,
                    "_raw": {
                        "mom_1m": ind.get("mom_1m"),
                        "mom_3m": ind.get("mom_3m"),
                        "mom_6m": ind.get("mom_6m"),
                        "vol_60d": ind.get("vol_60d"),
                        "max_dd_252d": ind.get("max_dd_252d"),
                        "avg_dollar_volume": adv,
                        "corr_spy": corr_spy,
                    },
                }
            )

        if not records:
            return []

        df = pd.DataFrame(records).set_index("ticker")
        sectors = pd.Series("ETF", index=df.index)
        z_cols: dict[str, pd.Series] = {}
        for col in ("trend_momentum", "volatility", "liquidity", "drawdown", "diversification"):
            z_cols[col] = _sector_relative_zscore(df[col], sectors)

        composite_z = pd.Series(0.0, index=df.index)
        for col, w in self.weights.items():
            if col in z_cols:
                composite_z = composite_z + w * z_cols[col]

        # Penalize high daily leverage slightly in risk-adjusted ranking
        for ticker in df.index:
            mult = abs(float(df.loc[ticker, "leveraged_multiple"]))
            if mult > 1.0:
                composite_z.loc[ticker] -= 0.15 * (mult - 1.0)

        if len(composite_z) >= 2 and float(composite_z.std(ddof=0)) > 1e-12:
            norm_z = (composite_z - float(composite_z.mean())) / float(composite_z.std(ddof=0))
        else:
            norm_z = composite_z

        out: list[ETFScoreResult] = []
        for ticker in df.index:
            score_val = float(np.clip(norm.cdf(float(norm_z.loc[ticker])) * 100.0, 0.0, 100.0))
            out.append(
                ETFScoreResult(
                    ticker=str(ticker),
                    asset_type=str(df.loc[ticker, "asset_type"]),
                    sector=str(df.loc[ticker, "sector"]),
                    composite_score=round(score_val, 2),
                    category_scores={k: round(float(z_cols[k].loc[ticker]), 4) for k in z_cols},
                    raw_metrics=dict(df.loc[ticker, "_raw"]),
                    leveraged_multiple=float(df.loc[ticker, "leveraged_multiple"]),
                    inverse_flag=bool(df.loc[ticker, "inverse_flag"]),
                    correlation_to_spy=(
                        float(df.loc[ticker, "corr_spy"])
                        if pd.notna(df.loc[ticker, "corr_spy"])
                        else None
                    ),
                    risk_warnings=list(df.loc[ticker, "risk_warnings"]),
                    model_version=self.model_version,
                )
            )
        out.sort(key=lambda r: r.composite_score, reverse=True)
        return out


def validate_factor_weights_oos(
    price_panel: pd.DataFrame,
    horizon_days: int = 20,
    rebalance_step: int = 20,
    min_history: int = 120,
    securities: dict[str, SecurityInfo] | None = None,
) -> OOSFactorValidationResult:
    """Walk-forward out-of-sample Rank IC validation across price-derived factor categories."""
    clean = price_panel.sort_index().dropna(axis=1, how="all")
    n_days = len(clean)
    if n_days < min_history + horizon_days + 5 or clean.shape[1] < 4:
        return OOSFactorValidationResult(
            horizon_days=horizon_days,
            n_rebalance_dates=0,
            mean_ic=0.0,
            ic_std=0.0,
            ic_ir=0.0,
            positive_ic_rate=0.0,
            category_mean_ic={},
            suggested_weights=dict(DEFAULT_FACTOR_WEIGHTS),
        )

    model = StockFactorModel()
    composite_ics: list[float] = []
    cat_ics: dict[str, list[float]] = {"momentum": [], "trend": [], "risk": []}

    for idx in range(min_history, n_days - horizon_days, rebalance_step):
        sub_prices = clean.iloc[: idx + 1]  # Strictly causal slice <= t
        fwd_ret = clean.iloc[idx + horizon_days] / clean.iloc[idx] - 1.0
        scores = model.score_universe(sub_prices, securities=securities)
        if len(scores) < 4:
            continue

        s_df = pd.DataFrame(
            [
                {
                    "ticker": r.ticker,
                    "composite": r.composite_score,
                    "momentum": r.category_scores["momentum"],
                    "trend": r.category_scores["trend"],
                    "risk": r.category_scores["risk"],
                }
                for r in scores
            ]
        ).set_index("ticker")
        joined = s_df.join(fwd_ret.rename("fwd"), how="inner").dropna()
        if len(joined) < 4:
            continue

        ic, _ = spearmanr(joined["composite"], joined["fwd"])
        if pd.notna(ic):
            composite_ics.append(float(ic))
        for cat in ("momentum", "trend", "risk"):
            c_ic, _ = spearmanr(joined[cat], joined["fwd"])
            if pd.notna(c_ic):
                cat_ics[cat].append(float(c_ic))

    if not composite_ics:
        return OOSFactorValidationResult(
            horizon_days=horizon_days,
            n_rebalance_dates=0,
            mean_ic=0.0,
            ic_std=0.0,
            ic_ir=0.0,
            positive_ic_rate=0.0,
            category_mean_ic={},
            suggested_weights=dict(DEFAULT_FACTOR_WEIGHTS),
        )

    mean_ic = float(np.mean(composite_ics))
    ic_std = float(np.std(composite_ics, ddof=1)) if len(composite_ics) > 1 else 0.0
    ic_ir = (mean_ic / ic_std) if ic_std > 1e-9 else 0.0
    pos_rate = float(np.mean([1.0 if x > 0 else 0.0 for x in composite_ics]))
    cat_means = {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in cat_ics.items()}

    # Suggest lightly tilting price-based factor weights toward positive OOS IC
    suggested = dict(DEFAULT_FACTOR_WEIGHTS)
    pos_signal = {k: max(0.05, cat_means.get(k, 0.0) + 0.15) for k in ("momentum", "trend", "risk")}
    price_budget = suggested["momentum"] + suggested["trend"] + suggested["risk"]
    tot_sig = sum(pos_signal.values())
    for k in ("momentum", "trend", "risk"):
        suggested[k] = round(price_budget * pos_signal[k] / tot_sig, 4)

    return OOSFactorValidationResult(
        horizon_days=horizon_days,
        n_rebalance_dates=len(composite_ics),
        mean_ic=round(mean_ic, 4),
        ic_std=round(ic_std, 4),
        ic_ir=round(ic_ir, 4),
        positive_ic_rate=round(pos_rate, 4),
        category_mean_ic=cat_means,
        suggested_weights=suggested,
    )
