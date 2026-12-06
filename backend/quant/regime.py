"""Market Regime Engine: explainable rule-based classifier + Gaussian HMM OOS comparator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp

SECTOR_ETFS = ("XLK", "XLF", "XLV", "XLE", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC")
CYCLICAL_SECTORS = ("XLK", "XLY", "XLI", "XLF")
DEFENSIVE_SECTORS = ("XLP", "XLU", "XLV")


@dataclass
class RegimeAssessment:
    """Structured market regime output with indicator audit trail."""

    trend_regime: str  # Bull Market | Bear Market | Sideways Market
    volatility_regime: str  # High Volatility | Normal Volatility
    risk_sentiment: str  # Risk-on | Risk-off
    composite_score: float  # -100 to +100
    indicators: dict[str, Any]
    sector_relative_strength: dict[str, float]
    macro_summary: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    data_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    model_version: str = "regime_rules_v1.0"


@dataclass
class HMMComparisonResult:
    """Out-of-sample comparison between Rule-Based Regime Engine and 3-state Gaussian HMM."""

    n_oos_days: int
    hmm_state_stats: dict[str, dict[str, float]]
    rule_state_stats: dict[str, dict[str, float]]
    hmm_oos_log_likelihood: float
    hmm_beats_rules: bool
    recommendation: str


class RuleBasedRegimeEngine:
    """Explainable rule-based Market Regime detector combining index trends, VIX, breadth, and macro."""

    def __init__(self, model_version: str = "regime_rules_v1.0") -> None:
        self.model_version = model_version

    def evaluate(
        self,
        price_panel: pd.DataFrame,
        macro_latest: dict[str, dict[str, Any]] | None = None,
        vix_series: pd.Series | None = None,
    ) -> RegimeAssessment:
        macro_latest = macro_latest or {}
        warnings: list[str] = []
        indicators: dict[str, Any] = {}

        if price_panel.empty:
            return RegimeAssessment(
                trend_regime="Sideways Market",
                volatility_regime="Normal Volatility",
                risk_sentiment="Risk-off",
                composite_score=0.0,
                indicators={},
                sector_relative_strength={},
                macro_summary=macro_latest,
                warnings=["No market index price data available."],
                model_version=self.model_version,
            )

        last_idx = pd.Timestamp(price_panel.index[-1])
        data_ts = (
            last_idx.to_pydatetime().replace(tzinfo=UTC)
            if last_idx.tzinfo is None
            else last_idx.tz_convert("UTC").to_pydatetime()
        )

        # 1. Index trends (SPY, QQQ, IWM)
        index_scores: list[float] = []
        for idx_sym in ("SPY", "QQQ", "IWM"):
            if idx_sym not in price_panel.columns:
                warnings.append(f"Index {idx_sym} missing from price panel.")
                continue
            s = price_panel[idx_sym].dropna()
            if len(s) < 30:
                continue
            last_p = float(s.iloc[-1])
            sma50 = float(s.rolling(50, min_periods=20).mean().iloc[-1])
            sma200 = float(s.rolling(200, min_periods=min(60, len(s))).mean().iloc[-1])
            ret_20d = float(last_p / s.iloc[-21] - 1.0) if len(s) > 20 else 0.0
            ret_60d = float(last_p / s.iloc[-61] - 1.0) if len(s) > 60 else 0.0

            sc = 0.0
            sc += 1.0 if last_p > sma50 else -1.0
            sc += 1.0 if last_p > sma200 else -1.0
            sc += 0.5 if sma50 > sma200 else -0.5
            sc += float(np.clip(ret_20d / 0.05, -1.0, 1.0))
            sc += float(np.clip(ret_60d / 0.10, -1.0, 1.0))
            index_scores.append(sc / 4.5)  # normalized [-1, +1]
            indicators[f"{idx_sym}_vs_sma50"] = round(last_p / sma50 - 1.0, 4)
            indicators[f"{idx_sym}_vs_sma200"] = round(last_p / sma200 - 1.0, 4)
            indicators[f"{idx_sym}_ret_20d"] = round(ret_20d, 4)

        avg_index_score = float(np.mean(index_scores)) if index_scores else 0.0

        # 2. VIX / Volatility Regime
        vix_level: float | None = None
        vix_20d_chg: float | None = None
        if vix_series is not None and not vix_series.dropna().empty:
            vs = vix_series.dropna()
            vix_level = float(vs.iloc[-1])
            if len(vs) > 20 and float(vs.iloc[-21]) > 0:
                vix_20d_chg = float(vix_level / float(vs.iloc[-21]) - 1.0)
        elif "^VIX" in price_panel.columns and not price_panel["^VIX"].dropna().empty:
            vs = price_panel["^VIX"].dropna()
            vix_level = float(vs.iloc[-1])
        elif "VIX" in price_panel.columns and not price_panel["VIX"].dropna().empty:
            vs = price_panel["VIX"].dropna()
            vix_level = float(vs.iloc[-1])
        elif _macro_val(macro_latest, "VIXCLS") is not None:
            vix_level = _macro_val(macro_latest, "VIXCLS")
        elif "SPY" in price_panel.columns:
            spy_rets = price_panel["SPY"].dropna().pct_change().dropna()
            if len(spy_rets) >= 20:
                vix_level = float(spy_rets.tail(20).std(ddof=0) * np.sqrt(252) * 100.0)
                warnings.append("VIX series absent; approximated from SPY 20d realized volatility.")

        indicators["vix_level"] = round(vix_level, 2) if vix_level is not None else None
        indicators["vix_20d_chg"] = round(vix_20d_chg, 4) if vix_20d_chg is not None else None

        high_vol = False
        if vix_level is not None and (vix_level >= 24.0 or (vix_20d_chg is not None and vix_20d_chg >= 0.35)):
            high_vol = True
        volatility_regime = "High Volatility" if high_vol else "Normal Volatility"

        # 3. Market Breadth & Sector Relative Strength
        spy_ret_60d = 0.0
        if "SPY" in price_panel.columns and len(price_panel["SPY"].dropna()) > 60:
            spy_s = price_panel["SPY"].dropna()
            spy_ret_60d = float(spy_s.iloc[-1] / spy_s.iloc[-61] - 1.0)

        sector_rs: dict[str, float] = {}
        above_sma50_flags: list[float] = []
        for sec in SECTOR_ETFS:
            if sec not in price_panel.columns:
                continue
            s = price_panel[sec].dropna()
            if len(s) < 30:
                continue
            sma50 = float(s.rolling(50, min_periods=20).mean().iloc[-1])
            above_sma50_flags.append(1.0 if float(s.iloc[-1]) > sma50 else 0.0)
            if len(s) > 60:
                r60 = float(s.iloc[-1] / s.iloc[-61] - 1.0)
                sector_rs[sec] = round((1.0 + r60) / (1.0 + spy_ret_60d) - 1.0, 4)

        breadth = float(np.mean(above_sma50_flags)) if above_sma50_flags else 0.5
        indicators["sector_breadth_above_sma50"] = round(breadth, 4)

        cyc_rs = [sector_rs[s] for s in CYCLICAL_SECTORS if s in sector_rs]
        def_rs = [sector_rs[s] for s in DEFENSIVE_SECTORS if s in sector_rs]
        cyc_vs_def = (float(np.mean(cyc_rs)) - float(np.mean(def_rs))) if (cyc_rs and def_rs) else 0.0
        indicators["cyclical_vs_defensive_rs"] = round(cyc_vs_def, 4)

        # 4. Macro score (yield curve T10Y2Y, credit spread BAMLH0A0HYM2, Fed Funds, CPI/PCE)
        macro_score = 0.0
        macro_signals = 0
        t10y2y = _macro_val(macro_latest, "T10Y2Y")
        hy_oas = _macro_val(macro_latest, "BAMLH0A0HYM2")
        fed_funds = _macro_val(macro_latest, "FEDFUNDS")
        cpi_yoy = _macro_val(macro_latest, "CPI_YOY")

        if t10y2y is not None:
            macro_signals += 1
            macro_score += 0.5 if t10y2y >= 0 else -0.5
        if hy_oas is not None:
            macro_signals += 1
            if hy_oas < 3.8:
                macro_score += 0.8
            elif hy_oas > 5.5:
                macro_score -= 1.0
        if fed_funds is not None:
            macro_signals += 1
            macro_score += 0.2 if fed_funds < 4.5 else -0.2
        if cpi_yoy is not None:
            macro_signals += 1
            macro_score += 0.4 if cpi_yoy <= 0.03 else -0.4

        norm_macro = (macro_score / macro_signals) if macro_signals > 0 else 0.0
        if macro_signals == 0:
            warnings.append("Macro series unavailable; regime based primarily on price, VIX, and breadth.")

        # Composite score in [-100, +100]
        breadth_centered = (breadth - 0.5) * 2.0
        vix_penalty = -0.6 if high_vol else 0.2
        raw_composite = (
            0.50 * avg_index_score
            + 0.20 * breadth_centered
            + 0.15 * float(np.clip(cyc_vs_def / 0.08, -1.0, 1.0))
            + 0.15 * norm_macro
        )
        composite_score = float(np.clip((raw_composite + 0.15 * vix_penalty) * 100.0, -100.0, 100.0))

        if composite_score >= 20.0:
            trend_regime = "Bull Market"
        elif composite_score <= -20.0:
            trend_regime = "Bear Market"
        else:
            trend_regime = "Sideways Market"

        risk_on = (composite_score >= 5.0) and (not high_vol or avg_index_score > 0.25)
        risk_sentiment = "Risk-on" if risk_on else "Risk-off"

        return RegimeAssessment(
            trend_regime=trend_regime,
            volatility_regime=volatility_regime,
            risk_sentiment=risk_sentiment,
            composite_score=round(composite_score, 2),
            indicators=indicators,
            sector_relative_strength=dict(sorted(sector_rs.items(), key=lambda x: -x[1])),
            macro_summary=macro_latest,
            warnings=warnings,
            data_timestamp=data_ts,
            model_version=self.model_version,
        )


class GaussianHMMRegimeComparator:
    """Pure-NumPy 3-state diagonal Gaussian HMM + OOS comparison against Rule-Based Regime Engine."""

    def __init__(self, n_states: int = 3, max_iter: int = 35, seed: int = 42) -> None:
        self.n_states = n_states
        self.max_iter = max_iter
        self.seed = seed
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.transmat_: np.ndarray | None = None
        self.startprob_: np.ndarray | None = None
        self.state_labels_: dict[int, str] = {}

    @staticmethod
    def build_features(spy_prices: pd.Series) -> pd.DataFrame:
        rets = spy_prices.dropna().pct_change()
        vol20 = rets.rolling(20, min_periods=10).std(ddof=0)
        df = pd.DataFrame({"ret": rets, "vol20": vol20}).dropna()
        return df

    def fit(self, X: np.ndarray) -> GaussianHMMRegimeComparator:
        n_samples, n_features = X.shape
        k = self.n_states
        rng = np.random.default_rng(self.seed)

        # Initialize state means by return quantiles
        q_edges = np.quantile(X[:, 0], np.linspace(0, 1, k + 1))
        means = np.zeros((k, n_features))
        vars_ = np.ones((k, n_features)) * np.maximum(np.var(X, axis=0), 1e-6)
        for s in range(k):
            mask = (X[:, 0] >= q_edges[s]) & (X[:, 0] <= q_edges[s + 1])
            if np.sum(mask) >= 3:
                means[s] = np.mean(X[mask], axis=0)
                vars_[s] = np.maximum(np.var(X[mask], axis=0), 1e-6)
            else:
                means[s] = np.mean(X, axis=0) + rng.normal(0, 1e-4, size=n_features)

        startprob = np.full(k, 1.0 / k)
        transmat = np.full((k, k), 0.1 / max(1, k - 1))
        np.fill_diagonal(transmat, 0.9)

        for _ in range(self.max_iter):
            log_emit = self._log_emission(X, means, vars_)
            log_alpha, ll = self._forward(log_emit, np.log(startprob + 1e-12), np.log(transmat + 1e-12))
            log_beta = self._backward(log_emit, np.log(transmat + 1e-12))

            log_gamma = log_alpha + log_beta
            log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)

            # Transition posteriors
            xi_sum = np.zeros((k, k))
            log_A = np.log(transmat + 1e-12)
            for t in range(n_samples - 1):
                log_xi_t = (
                    log_alpha[t, :, None] + log_A + log_emit[t + 1, None, :] + log_beta[t + 1, None, :] - ll
                )
                xi_sum += np.exp(log_xi_t)

            startprob = np.maximum(gamma[0], 1e-6)
            startprob /= startprob.sum()

            row_sums = np.maximum(gamma[:-1].sum(axis=0)[:, None], 1e-8)
            transmat = np.maximum(xi_sum / row_sums, 1e-6)
            transmat /= transmat.sum(axis=1, keepdims=True)

            gamma_sum = np.maximum(gamma.sum(axis=0)[:, None], 1e-8)
            means = (gamma.T @ X) / gamma_sum
            diff_sq = (X[:, None, :] - means[None, :, :]) ** 2
            vars_ = np.maximum((gamma[:, :, None] * diff_sq).sum(axis=0) / gamma_sum, 1e-6)

        # Sort states ascending by mean return -> Bear (0), Sideways (1), Bull (2)
        order = np.argsort(means[:, 0])
        self.means_ = means[order]
        self.vars_ = vars_[order]
        self.startprob_ = startprob[order]
        self.transmat_ = transmat[order][:, order]
        self.state_labels_ = {0: "Bear Market", 1: "Sideways Market", 2: "Bull Market"}
        return self

    def predict_states(self, X: np.ndarray) -> tuple[list[str], float]:
        assert self.means_ is not None and self.vars_ is not None
        assert self.startprob_ is not None and self.transmat_ is not None
        log_emit = self._log_emission(X, self.means_, self.vars_)
        log_alpha, ll = self._forward(
            log_emit, np.log(self.startprob_ + 1e-12), np.log(self.transmat_ + 1e-12)
        )
        log_beta = self._backward(log_emit, np.log(self.transmat_ + 1e-12))
        post = log_alpha + log_beta
        states = np.argmax(post, axis=1)
        return [self.state_labels_.get(int(s), "Sideways Market") for s in states], float(ll)

    @staticmethod
    def _log_emission(X: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
        # Shape: (T, K)
        diff = X[:, None, :] - means[None, :, :]
        return -0.5 * np.sum(np.log(2.0 * np.pi * vars_[None, :, :]) + (diff**2) / vars_[None, :, :], axis=2)

    @staticmethod
    def _forward(
        log_emit: np.ndarray, log_pi: np.ndarray, log_A: np.ndarray
    ) -> tuple[np.ndarray, float]:
        T, K = log_emit.shape
        log_alpha = np.zeros((T, K))
        log_alpha[0] = log_pi + log_emit[0]
        for t in range(1, T):
            log_alpha[t] = logsumexp(log_alpha[t - 1, :, None] + log_A, axis=0) + log_emit[t]
        ll = float(logsumexp(log_alpha[-1]))
        return log_alpha, ll

    @staticmethod
    def _backward(log_emit: np.ndarray, log_A: np.ndarray) -> np.ndarray:
        T, K = log_emit.shape
        log_beta = np.zeros((T, K))
        for t in range(T - 2, -1, -1):
            log_beta[t] = logsumexp(log_A + log_emit[t + 1, None, :] + log_beta[t + 1, None, :], axis=1)
        return log_beta

    def compare_oos_with_rules(
        self,
        price_panel: pd.DataFrame,
        train_ratio: float = 0.65,
    ) -> HMMComparisonResult:
        """Compare OOS regime return separation of 3-state HMM vs Rule-Based Regime Engine."""
        if "SPY" not in price_panel.columns:
            raise ValueError("SPY series required for HMM vs rule-based regime comparison.")

        feat_df = self.build_features(price_panel["SPY"])
        if len(feat_df) < 90:
            raise ValueError("At least 90 daily observations needed for HMM OOS comparison.")

        split = max(60, int(len(feat_df) * train_ratio))
        X_train = feat_df.iloc[:split].to_numpy()
        X_oos = feat_df.iloc[split:].to_numpy()
        oos_dates = feat_df.index[split:]

        self.fit(X_train)
        hmm_labels, oos_ll = self.predict_states(X_oos)
        hmm_stats = _regime_perf_stats(feat_df["ret"].iloc[split:].to_numpy(), hmm_labels)

        rule_engine = RuleBasedRegimeEngine()
        rule_labels: list[str] = []
        for dt in oos_dates:
            sub_panel = price_panel.loc[:dt]
            assessment = rule_engine.evaluate(sub_panel)
            rule_labels.append(assessment.trend_regime)
        rule_stats = _regime_perf_stats(feat_df["ret"].iloc[split:].to_numpy(), rule_labels)

        hmm_spread = (
            hmm_stats.get("Bull Market", {}).get("ann_return", 0.0)
            - hmm_stats.get("Bear Market", {}).get("ann_return", 0.0)
        )
        rule_spread = (
            rule_stats.get("Bull Market", {}).get("ann_return", 0.0)
            - rule_stats.get("Bear Market", {}).get("ann_return", 0.0)
        )
        hmm_beats = bool(hmm_spread > rule_spread and len(hmm_stats) >= 2)
        rec = (
            "HMM showed stronger OOS Bull-Bear separation; eligible for registry review."
            if hmm_beats
            else "Keep Rule-Based Regime Engine active; HMM did not exceed OOS benchmark separation."
        )

        return HMMComparisonResult(
            n_oos_days=len(oos_dates),
            hmm_state_stats=hmm_stats,
            rule_state_stats=rule_stats,
            hmm_oos_log_likelihood=round(oos_ll, 2),
            hmm_beats_rules=hmm_beats,
            recommendation=rec,
        )


def _regime_perf_stats(returns: np.ndarray, labels: list[str]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    arr_lbl = np.asarray(labels)
    for state in ("Bull Market", "Sideways Market", "Bear Market"):
        mask = arr_lbl == state
        if np.sum(mask) < 2:
            continue
        sub = returns[mask]
        ann_ret = float(np.mean(sub) * 252.0)
        ann_vol = float(np.std(sub, ddof=1) * np.sqrt(252.0))
        stats[state] = {
            "days": float(np.sum(mask)),
            "ann_return": round(ann_ret, 4),
            "ann_vol": round(ann_vol, 4),
        }
    return stats


def _macro_val(macro_latest: dict[str, dict[str, Any]], key: str) -> float | None:
    item = macro_latest.get(key)
    if not item:
        return None
    val = item.get("value")
    return float(val) if val is not None else None
