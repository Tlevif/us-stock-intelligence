"""FRED Macroeconomic Data Provider (CSV public endpoint, no key required)."""

from __future__ import annotations

import csv
import io
from datetime import date

import httpx

from backend.data.cache import TokenBucketRateLimiter, retry_with_backoff
from backend.data.interfaces import MacroDataProvider, ProviderError
from backend.data.models import MacroPoint, MacroSeriesData, ProviderMetadata

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

FRED_SERIES_CATALOG: dict[str, dict[str, str]] = {
    "DGS10": {"name": "10-Year Treasury Constant Maturity Rate", "units": "Percent", "frequency": "Daily"},
    "DGS2": {"name": "2-Year Treasury Constant Maturity Rate", "units": "Percent", "frequency": "Daily"},
    "T10Y2Y": {"name": "10Y-2Y Treasury Yield Spread", "units": "Percent", "frequency": "Daily"},
    "FEDFUNDS": {"name": "Effective Federal Funds Rate", "units": "Percent", "frequency": "Monthly"},
    "CPIAUCSL": {"name": "Consumer Price Index (All Urban)", "units": "Index 1982-1984=100", "frequency": "Monthly"},
    "PCEPI": {"name": "Personal Consumption Expenditures Price Index", "units": "Index 2017=100", "frequency": "Monthly"},
    "BAMLH0A0HYM2": {"name": "ICE BofA US High Yield Index OAS", "units": "Percent", "frequency": "Daily"},
    "VIXCLS": {"name": "CBOE Volatility Index (VIX)", "units": "Index", "frequency": "Daily"},
    "UNRATE": {"name": "US Unemployment Rate", "units": "Percent", "frequency": "Monthly"},
}


class FredMacroProvider(MacroDataProvider):
    """Fetch macroeconomic series from FRED public CSV endpoints."""

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._limiter = TokenBucketRateLimiter(rate_per_second=3.0, capacity=6.0)
        self._client = http_client

    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="fred",
            interfaces=["MacroDataProvider"],
            coverage="US Treasury yields, Fed Funds, CPI, PCE, Credit Spreads, VIX, Unemployment",
            latency="Daily / Monthly per official release schedule",
            rate_limits="Public CSV download; throttled locally to ~3 req/s",
            pricing="Free",
            history_length="30-70+ years",
            licensing_terms="Federal Reserve Bank of St. Louis; personal & research use permitted",
            configured=True,
            requires_api_key=False,
        )

    @staticmethod
    def parse_fred_csv(
        series_id: str,
        csv_text: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> MacroSeriesData:
        """Parse FRED CSV text (observation_date,VALUE or DATE,VALUE) cleanly."""
        meta = FRED_SERIES_CATALOG.get(
            series_id.upper(),
            {"name": series_id.upper(), "units": None, "frequency": None},
        )
        points: list[MacroPoint] = []
        reader = csv.reader(io.StringIO(csv_text))
        header = next(reader, None)
        if header is None:
            return MacroSeriesData(
                series_id=series_id.upper(),
                name=meta["name"],
                units=meta["units"],
                frequency=meta["frequency"],
                points=[],
                is_stale=True,
                warnings=[f"Empty FRED CSV payload for {series_id}"],
            )

        for row in reader:
            if len(row) < 2:
                continue
            obs_str, val_str = row[0].strip(), row[1].strip()
            if not obs_str or val_str in ("", ".", "NA", "NaN"):
                continue
            try:
                obs_dt = date.fromisoformat(obs_str)
                val = float(val_str)
            except ValueError:
                continue
            if start_date and obs_dt < start_date:
                continue
            if end_date and obs_dt > end_date:
                continue
            points.append(
                MacroPoint(
                    series_id=series_id.upper(),
                    observation_date=obs_dt,
                    value=val,
                    source="fred",
                )
            )

        points.sort(key=lambda p: p.observation_date)
        return MacroSeriesData(
            series_id=series_id.upper(),
            name=meta["name"],
            units=meta["units"],
            frequency=meta["frequency"],
            points=points,
            source="fred",
            is_stale=len(points) == 0,
        )

    def get_macro_series(
        self,
        series_id: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> MacroSeriesData:
        sid = series_id.strip().upper()
        url = FRED_CSV_URL.format(series_id=sid)

        def _req() -> str:
            self._limiter.acquire()
            if self._client is not None:
                resp = self._client.get(url, timeout=15.0)
            else:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.get(url)
            resp.raise_for_status()
            return resp.text

        try:
            csv_text = retry_with_backoff(_req, max_attempts=3, base_delay_seconds=0.5)
            return self.parse_fred_csv(sid, csv_text, start_date=start_date, end_date=end_date)
        except Exception as exc:
            raise ProviderError(f"FRED macro series failed for {sid}: {exc}") from exc
