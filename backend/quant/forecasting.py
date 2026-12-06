"""Multi-horizon return forecasting (5d/20d/60d) with EWMA/GARCH volatility and OOS calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SUPPORTED_HORIZONS = (5, 20, 60)


@dataclass
class HorizonForecast:
    """Structured multi-horizon forecast with intervals, scenarios, and uncertainty."""

    ticker: str
    horizon_days: int
    expected_return: float
    volatility_ewma: float
    volatility_garch: float
    prediction_interval_low: float
    prediction_interval_high: float
    bullish_scenario: float
    base_scenario: float
    bearish_scenario: float
    prob_positive: float
    forecast_confidence: float
    model_version: str
    data_timestamp: datetime
    components: dict[str, Any] = field(default_factory=dict)


@dataclass
class OOSForecastMetrics:
    """Walk-forward out-of-sample accuracy and probability calibration metrics."""

    ticker: str
    horizon_days: int
    n_observations: int
    mae: float
    rmse: float
    directional_accuracy: float
    interval_coverage: float
    brier_score: float


def compute_ewma_volatility(returns: pd.Series, decay: float = 0.94, horizon_days: int = 20) -> float:
    """Compute RiskMetrics EWMA conditional volatility scaled to horizon_days."""
    r = returns.dropna().to_numpy(dtype=float)
    if len(r) < 5:
        return 0.02 * np.sqrt(horizon_days)
    var = float(np.var(r[: min(20, len(r))]))
    if var <= 1e-12:
        var = float(np.var(r))
    for ret in r:
        var = decay * var + (1.0 - decay) * (ret * ret)
    daily_vol = float(np.sqrt(max(var, 1e-10)))
    return float(daily_vol * np.sqrt(horizon_days))


def compute_garch_volatility(returns: pd.Series, horizon_days: int = 20) -> tuple[float, bool]:
    """Fit GARCH(1,1) conditional volatility forecast scaled to horizon_days."""
    r = returns.dropna().to_numpy(dtype=float)
    if len(r) < 90 or float(np.std(r)) < 1e-7:
        return compute_ewma_volatility(returns, horizon_days=horizon_days), False

    scaled = r * 100.0
    try:
        am = arch_model(scaled, vol="Garch", p=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        fcast = res.forecast(horizon=1, reindex=False)
        next_var_pct2 = float(fcast.variance.iloc[-1, 0])
        daily_vol = float(np.sqrt(max(next_var_pct2, 1e-8)) / 100.0)
        # Guard against explosive fallback fits
        ewma_vol_daily = compute_ewma_volatility(returns, horizon_days=1)
        if not np.isfinite(daily_vol) or daily_vol <= 0 or daily_vol > 4.0 * max(ewma_vol_daily, 0.005):
            return compute_ewma_volatility(returns, horizon_days=horizon_days), False
        return float(daily_vol * np.sqrt(horizon_days)), True
    except Exception:
        return compute_ewma_volatility(returns, horizon_days=horizon_days), False


def _build_causal_features(prices: pd.Series) -> pd.DataFrame:
    """Build strictly backward-looking technical/momentum features at every index t."""
    rets = prices.pct_change()
    ema12 = prices.ewm(span=12, adjust=False).mean()
    ema26 = prices.ewm(span=26, adjust=False).mean()
    features = pd.DataFrame(
        {
            "mom_5": prices.pct_change(5),
            "mom_20": prices.pct_change(20),
            "mom_60": prices.pct_change(60),
            "ema_spread": (ema12 - ema26) / prices.replace(0, np.nan),
            "vol_20": rets.rolling(20, min_periods=10).std(ddof=0),
        },
        index=prices.index,
    )
    return features


class ReturnForecastEngine:
    """Multi-horizon (5d, 20d, 60d) return forecasting combining regression, momentum, scenarios, EWMA/GARCH."""

    def __init__(self, model_version: str = "forecast_ridge_ewma_garch_v1.0") -> None:
        self.model_version = model_version

    def forecast_horizons(
        self,
        ticker: str,
        prices: pd.Series,
        horizons: tuple[int, ...] = SUPPORTED_HORIZONS,
        data_quality_score: float = 1.0,
        data_timestamp: datetime | None = None,
    ) -> list[HorizonForecast]:
        clean = prices.dropna().sort_index()
        ts = data_timestamp
        if ts is None:
            if len(clean) > 0:
                last_idx = pd.Timestamp(clean.index[-1])
                ts = (
                    last_idx.to_pydatetime().replace(tzinfo=UTC)
                    if last_idx.tzinfo is None
                    else last_idx.tz_convert("UTC").to_pydatetime()
                )
            else:
                ts = datetime.now(UTC)

        return [
            self._forecast_single_horizon(
                ticker=ticker,
                prices=clean,
                horizon_days=h,
                data_quality_score=data_quality_score,
                data_timestamp=ts,
            )
            for h in horizons
        ]

    def _forecast_single_horizon(
        self,
        ticker: str,
        prices: pd.Series,
        horizon_days: int,
        data_quality_score: float,
        data_timestamp: datetime,
    ) -> HorizonForecast:
        rets = prices.pct_change().dropna()
        vol_ewma = compute_ewma_volatility(rets, horizon_days=horizon_days)
        vol_garch, garch_converged = compute_garch_volatility(rets, horizon_days=horizon_days)
        sigma_h = max(0.005, 0.55 * vol_ewma + 0.45 * vol_garch)

        # Historical empirical h-day forward return distribution (strictly realized within sample)
        fwd_hist = prices.pct_change(horizon_days).dropna()
        if len(fwd_hist) >= 10:
            tail_hist = fwd_hist.tail(750)
            bearish = float(np.quantile(tail_hist, 0.10))
            base = float(np.quantile(tail_hist, 0.50))
            bullish = float(np.quantile(tail_hist, 0.90))
            r_hist = float(tail_hist.mean())
        else:
            bearish = -1.28 * sigma_h
            base = 0.0
            bullish = 1.28 * sigma_h
            r_hist = 0.0

        # Momentum signal scaled softly to horizon
        r_mom = 0.0
        if len(prices) > 60:
            m20 = float(prices.iloc[-1] / prices.iloc[-21] - 1.0)
            m60 = float(prices.iloc[-1] / prices.iloc[-61] - 1.0)
            ann_signal = np.clip(0.5 * (m20 * (252 / 20)) + 0.5 * (m60 * (252 / 60)), -0.35, 0.35)
            r_mom = float(ann_signal * (horizon_days / 252.0))

        # Rolling causal Ridge regression: targets only use rows t + horizon_days <= current end
        r_reg = r_hist
        reg_samples = 0
        feats = _build_causal_features(prices)
        target = prices.shift(-horizon_days) / prices - 1.0
        train_df = feats.copy()
        train_df["target"] = target
        train_df = train_df.dropna()

        if len(train_df) >= 35 and not feats.iloc[-1].isna().any():
            train_window = train_df.tail(500)
            X_train = train_window[["mom_5", "mom_20", "mom_60", "ema_spread", "vol_20"]].to_numpy()
            y_train = np.clip(train_window["target"].to_numpy(), -0.6, 0.6)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_train)
            ridge = Ridge(alpha=50.0)
            ridge.fit(X_scaled, y_train)

            x_curr = feats[["mom_5", "mom_20", "mom_60", "ema_spread", "vol_20"]].iloc[[-1]].to_numpy()
            pred_raw = float(ridge.predict(scaler.transform(x_curr))[0])
            r_reg = float(np.clip(pred_raw, -1.5 * sigma_h, 1.5 * sigma_h))
            reg_samples = len(train_window)

        expected_ret = float(
            np.clip(0.35 * r_reg + 0.35 * r_mom + 0.30 * r_hist, -0.35, 0.35)
        )

        # 80% prediction interval blending parametric & empirical distribution
        z80 = 1.2816
        pi_low = float(0.6 * (expected_ret - z80 * sigma_h) + 0.4 * bearish)
        pi_high = float(0.6 * (expected_ret + z80 * sigma_h) + 0.4 * bullish)
        if pi_low > pi_high:
            pi_low, pi_high = pi_high, pi_low

        prob_pos = float(np.clip(norm.cdf(expected_ret / max(sigma_h, 1e-6)), 0.01, 0.99))

        sample_factor = min(1.0, len(prices) / 252.0)
        vol_agreement = 1.0 - min(
            0.4, abs(vol_ewma - vol_garch) / max(vol_ewma, vol_garch, 0.01)
        )
        confidence = float(
            np.clip(
                0.35 + 0.35 * sample_factor + 0.20 * vol_agreement + 0.10 * data_quality_score,
                0.05,
                0.95,
            )
        )

        return HorizonForecast(
            ticker=ticker.upper(),
            horizon_days=horizon_days,
            expected_return=round(expected_ret, 6),
            volatility_ewma=round(vol_ewma, 6),
            volatility_garch=round(vol_garch, 6),
            prediction_interval_low=round(pi_low, 6),
            prediction_interval_high=round(pi_high, 6),
            bullish_scenario=round(bullish, 6),
            base_scenario=round(base, 6),
            bearish_scenario=round(bearish, 6),
            prob_positive=round(prob_pos, 4),
            forecast_confidence=round(confidence, 4),
            model_version=self.model_version,
            data_timestamp=data_timestamp,
            components={
                "regression_return": round(r_reg, 6),
                "momentum_return": round(r_mom, 6),
                "historical_mean_return": round(r_hist, 6),
                "garch_converged": garch_converged,
                "regression_samples": reg_samples,
            },
        )


class RollingForecastValidator:
    """Strict walk-forward out-of-sample evaluator for ReturnForecastEngine."""

    def __init__(self, engine: ReturnForecastEngine | None = None) -> None:
        self.engine = engine or ReturnForecastEngine()

    def evaluate(
        self,
        ticker: str,
        prices: pd.Series,
        horizon_days: int = 20,
        min_train_days: int = 120,
        step_days: int = 5,
    ) -> OOSForecastMetrics:
        clean = prices.dropna().sort_index()
        n = len(clean)
        if n < min_train_days + horizon_days + 2:
            return OOSForecastMetrics(
                ticker=ticker.upper(),
                horizon_days=horizon_days,
                n_observations=0,
                mae=0.0,
                rmse=0.0,
                directional_accuracy=0.0,
                interval_coverage=0.0,
                brier_score=0.25,
            )

        preds: list[float] = []
        actuals: list[float] = []
        in_interval: list[float] = []
        briers: list[float] = []

        for t in range(min_train_days, n - horizon_days, step_days):
            hist_slice = clean.iloc[: t + 1]  # Strictly causal <= t
            fc = self.engine.forecast_horizons(ticker, hist_slice, horizons=(horizon_days,))[0]
            realized = float(clean.iloc[t + horizon_days] / clean.iloc[t] - 1.0)

            preds.append(fc.expected_return)
            actuals.append(realized)
            in_interval.append(
                1.0 if (fc.prediction_interval_low <= realized <= fc.prediction_interval_high) else 0.0
            )
            outcome = 1.0 if realized > 0 else 0.0
            briers.append((fc.prob_positive - outcome) ** 2)

        errs = np.asarray(preds) - np.asarray(actuals)
        mae = float(np.mean(np.abs(errs)))
        rmse = float(np.sqrt(np.mean(errs**2)))
        dir_acc = float(
            np.mean([(1.0 if (p >= 0) == (a >= 0) else 0.0) for p, a in zip(preds, actuals, strict=True)])
        )

        return OOSForecastMetrics(
            ticker=ticker.upper(),
            horizon_days=horizon_days,
            n_observations=len(preds),
            mae=round(mae, 6),
            rmse=round(rmse, 6),
            directional_accuracy=round(dir_acc, 4),
            interval_coverage=round(float(np.mean(in_interval)), 4),
            brier_score=round(float(np.mean(briers)), 4),
        )
