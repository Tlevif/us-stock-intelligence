"""Data quality checks: freshness, missing trading-day gaps, outlier detection, and scoring."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from backend.data.models import DataQualityReport, MacroSeriesData, PriceBarData, QuoteData


def assess_price_series_quality(
    ticker: str,
    bars: list[PriceBarData],
    reference_date: date | None = None,
    stale_after_days: int = 4,
    outlier_return_threshold: float = 0.35,
) -> DataQualityReport:
    """Audit historical daily OHLCV bars for completeness, staleness, and non-split outliers."""
    if not bars:
        return DataQualityReport(
            subject=ticker,
            source="unknown",
            is_delayed=True,
            is_stale=True,
            missing_ratio=1.0,
            quality_score=0.0,
            warnings=[f"No historical bars available for {ticker}."],
        )

    ordered = sorted(bars, key=lambda b: b.bar_date)
    ref_day = reference_date or datetime.now(UTC).date()
    latest_date = ordered[-1].bar_date
    source = ordered[-1].source
    is_delayed = any(b.is_delayed for b in ordered)
    warnings: list[str] = []

    age_days = (ref_day - latest_date).days
    # Allow weekends/holidays (~4 calendar days for daily EOD bars)
    is_stale = age_days > stale_after_days
    if is_stale:
        warnings.append(
            f"Latest price bar for {ticker} is {age_days} days old ({latest_date.isoformat()})."
        )

    # Approximate expected US business days between first and last bar
    expected_bdays = max(1, len(pd.bdate_range(ordered[0].bar_date, latest_date)))
    observed_days = len({b.bar_date for b in ordered})
    # Account for ~9 US market holidays/year (~3.5% of business days)
    expected_trading_days = max(1, int(round(expected_bdays * 0.96)))
    gap_days = max(0, expected_trading_days - observed_days)
    missing_ratio = float(min(1.0, gap_days / expected_trading_days))
    if missing_ratio > 0.05:
        warnings.append(
            f"Detected ~{gap_days} missing trading days ({missing_ratio:.1%} gap ratio) for {ticker}."
        )

    # Check non-split extreme daily returns & invalid OHLC values
    outlier_dates: list[str] = []
    invalid_ohlc = 0
    adj_closes: list[float] = []
    dates: list[date] = []
    splits: list[float] = []
    for bar in ordered:
        if bar.close <= 0 or bar.adj_close <= 0 or bar.high < bar.low:
            invalid_ohlc += 1
        adj_closes.append(bar.adj_close)
        dates.append(bar.bar_date)
        splits.append(bar.stock_splits)

    if invalid_ohlc > 0:
        warnings.append(f"Detected {invalid_ohlc} invalid OHLC bars for {ticker}.")

    arr = np.asarray(adj_closes, dtype=float)
    if len(arr) >= 2:
        prev = np.where(arr[:-1] > 0, arr[:-1], np.nan)
        rets = (arr[1:] - prev) / prev
        # Robust MAD check combined with hard non-split return threshold
        valid_rets = rets[~np.isnan(rets)]
        med = float(np.median(valid_rets)) if len(valid_rets) else 0.0
        mad = float(np.median(np.abs(valid_rets - med))) if len(valid_rets) else 0.0
        robust_scale = max(mad * 1.4826, 0.02)

        for idx, r in enumerate(rets):
            if np.isnan(r):
                continue
            has_split = splits[idx + 1] not in (0.0, 1.0)
            z_robust = abs(r - med) / robust_scale
            if not has_split and abs(r) > outlier_return_threshold and z_robust > 8.0:
                outlier_dates.append(dates[idx + 1].isoformat())

    if outlier_dates:
        warnings.append(
            f"Flagged {len(outlier_dates)} anomalous price jump(s) without recorded split: {', '.join(outlier_dates[:5])}."
        )

    penalty = 0.0
    if is_stale:
        penalty += 0.30
    penalty += min(0.40, missing_ratio)
    penalty += min(0.20, 0.05 * len(outlier_dates))
    penalty += min(0.20, 0.05 * invalid_ohlc)
    quality_score = float(max(0.0, round(1.0 - penalty, 3)))

    return DataQualityReport(
        subject=ticker,
        source=source,
        is_delayed=is_delayed,
        is_stale=is_stale,
        missing_ratio=round(missing_ratio, 4),
        outlier_dates=outlier_dates,
        gap_days=gap_days,
        latest_data_date=latest_date,
        quality_score=quality_score,
        warnings=warnings,
    )


def assess_quote_quality(
    quote: QuoteData,
    now: datetime | None = None,
    stale_after_hours: float = 96.0,
) -> DataQualityReport:
    """Validate quote freshness while strictly respecting delayed provenance."""
    current = now or datetime.now(UTC)
    ts = quote.data_timestamp
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    age_hours = max(0.0, (current - ts).total_seconds() / 3600.0)
    is_stale = age_hours > stale_after_hours
    warnings = list(quote.warnings)
    if quote.is_delayed:
        warnings.append(f"Quote from {quote.source} is delayed (not real-time).")
    if is_stale:
        warnings.append(f"Quote timestamp is stale ({age_hours:.1f}h old).")
    if quote.price <= 0:
        warnings.append("Invalid non-positive quote price.")

    score = 1.0
    if is_stale:
        score -= 0.35
    if quote.price <= 0:
        score -= 0.65
    return DataQualityReport(
        subject=quote.ticker,
        source=quote.source,
        is_delayed=quote.is_delayed,
        is_stale=is_stale,
        latest_data_date=ts.date(),
        quality_score=max(0.0, round(score, 3)),
        warnings=warnings,
    )


def assess_macro_quality(
    series: MacroSeriesData,
    reference_date: date | None = None,
    max_age_days: int = 45,
) -> DataQualityReport:
    """Audit macro time series for missing observations or excessive staleness."""
    if not series.points:
        return DataQualityReport(
            subject=series.series_id,
            source=series.source,
            is_delayed=True,
            is_stale=True,
            missing_ratio=1.0,
            quality_score=0.0,
            warnings=[f"No macro observations found for {series.series_id}."],
        )
    ref_day = reference_date or datetime.now(UTC).date()
    latest = max(p.observation_date for p in series.points)
    age_days = (ref_day - latest).days
    is_stale = age_days > max_age_days
    warnings = list(series.warnings)
    if is_stale:
        warnings.append(
            f"Macro series {series.series_id} latest observation is {age_days} days old ({latest})."
        )
    return DataQualityReport(
        subject=series.series_id,
        source=series.source,
        is_delayed=True,
        is_stale=is_stale,
        latest_data_date=latest,
        quality_score=0.6 if is_stale else 1.0,
        warnings=warnings,
    )
