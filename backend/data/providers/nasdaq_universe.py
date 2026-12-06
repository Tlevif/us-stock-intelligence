"""US Equity & ETF Universe Discovery via Official Nasdaq Trader Symbol Directory."""

from __future__ import annotations

import re
from typing import Any

import httpx

from backend.data.cache import retry_with_backoff
from backend.data.interfaces import ProviderError
from backend.data.models import AssetType, ProviderMetadata, SecurityInfo
from config.settings import load_leveraged_etf_registry

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

EXCHANGE_CODE_MAP = {
    "N": "NYSE",
    "P": "NYSE Arca",
    "A": "NYSE American",
    "Z": "CBOE BZX",
    "V": "IEX",
    "Q": "NASDAQ",
    "G": "NASDAQ",
    "S": "NASDAQ",
}

_SECTOR_ETF_MAP = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "Healthcare",
    "XLE": "Energy",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLU": "Utilities",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
    "SOXX": "Semiconductors",
    "SMH": "Semiconductors",
    "XBI": "Biotechnology",
    "KRE": "Regional Banks",
}

_INDEX_ETF_SET = {"SPY", "IVV", "VOO", "QQQ", "QQQM", "DIA", "IWM", "VTI", "VT", "VXUS", "TLT", "IEF", "HYG", "LQD", "GLD"}


class NasdaqUniverseProvider:
    """Downloads and classifies all US-listed stocks and ETFs (NYSE, NASDAQ, NYSE Arca, etc.)."""

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._client = http_client

    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="nasdaq_trader",
            interfaces=["UniverseDiscoveryProvider"],
            coverage="NASDAQ, NYSE, NYSE Arca, NYSE American, CBOE BZX, IEX",
            latency="Daily symbol directory update",
            rate_limits="Lightweight daily pull",
            pricing="Free",
            history_length="Current active US listings",
            licensing_terms="Official Nasdaq Trader Symbol Directory",
            configured=True,
            requires_api_key=False,
        )

    def fetch_universe(self, include_special_issues: bool = False) -> list[SecurityInfo]:
        """Download both nasdaqlisted.txt and otherlisted.txt and return unified Securities."""
        try:
            nasdaq_txt = self._download(NASDAQ_LISTED_URL)
            other_txt = self._download(OTHER_LISTED_URL)
        except Exception as exc:
            raise ProviderError(f"Failed to download Nasdaq Trader symbol directory: {exc}") from exc

        securities: dict[str, SecurityInfo] = {}
        for sec in self.parse_nasdaq_listed(nasdaq_txt, include_special_issues=include_special_issues):
            securities[sec.ticker] = sec
        for sec in self.parse_other_listed(other_txt, include_special_issues=include_special_issues):
            securities.setdefault(sec.ticker, sec)
        return list(securities.values())

    def _download(self, url: str) -> str:
        def _req() -> str:
            if self._client is not None:
                resp = self._client.get(url, timeout=20.0)
            else:
                with httpx.Client(timeout=20.0) as client:
                    resp = client.get(url)
            resp.raise_for_status()
            return resp.text

        return retry_with_backoff(_req, max_attempts=3, base_delay_seconds=0.5)

    @classmethod
    def parse_nasdaq_listed(
        cls, raw_text: str, include_special_issues: bool = False
    ) -> list[SecurityInfo]:
        lines = raw_text.strip().splitlines()
        if len(lines) < 2:
            return []
        header = [h.strip() for h in lines[0].split("|")]
        idx_map = {col: i for i, col in enumerate(header)}
        out: list[SecurityInfo] = []
        for line in lines[1:]:
            if line.startswith("File Creation Time"):
                continue
            parts = line.split("|")
            if len(parts) < len(header):
                continue
            symbol = parts[idx_map["Symbol"]].strip().upper()
            name = parts[idx_map["Security Name"]].strip()
            test_issue = parts[idx_map["Test Issue"]].strip().upper()
            etf_flag = parts[idx_map["ETF"]].strip().upper() == "Y"
            if not symbol or test_issue == "Y":
                continue
            if not include_special_issues and _is_non_common_derivative(symbol, name, etf_flag):
                continue
            out.append(cls._classify_security(symbol, name, exchange="NASDAQ", is_etf=etf_flag))
        return out

    @classmethod
    def parse_other_listed(
        cls, raw_text: str, include_special_issues: bool = False
    ) -> list[SecurityInfo]:
        lines = raw_text.strip().splitlines()
        if len(lines) < 2:
            return []
        header = [h.strip() for h in lines[0].split("|")]
        idx_map = {col: i for i, col in enumerate(header)}
        out: list[SecurityInfo] = []
        for line in lines[1:]:
            if line.startswith("File Creation Time"):
                continue
            parts = line.split("|")
            if len(parts) < len(header):
                continue
            symbol = parts[idx_map["ACT Symbol"]].strip().upper()
            name = parts[idx_map["Security Name"]].strip()
            exch_code = parts[idx_map["Exchange"]].strip().upper()
            etf_flag = parts[idx_map["ETF"]].strip().upper() == "Y"
            test_issue = parts[idx_map["Test Issue"]].strip().upper()
            if not symbol or test_issue == "Y":
                continue
            # Keep clean US ticker syntax (allow single dot/dash share classes like BRK.B)
            if not re.match(r"^[A-Z]{1,5}([.-][A-Z])?$", symbol):
                continue
            if not include_special_issues and _is_non_common_derivative(symbol, name, etf_flag):
                continue
            exchange = EXCHANGE_CODE_MAP.get(exch_code, exch_code or "NYSE")
            out.append(cls._classify_security(symbol, name, exchange=exchange, is_etf=etf_flag))
        return out

    @classmethod
    def _classify_security(
        cls, ticker: str, name: str, exchange: str, is_etf: bool
    ) -> SecurityInfo:
        registry = load_leveraged_etf_registry()
        reg_entry: dict[str, Any] | None = registry.get(ticker)
        upper_name = name.upper()

        multiple = 1.0
        inverse_flag = False
        sector: str | None = None
        asset_type = AssetType.COMMON_STOCK.value

        if reg_entry:
            multiple = float(reg_entry.get("multiple", 1.0))
            inverse_flag = bool(reg_entry.get("inverse_flag", False))
            sector = reg_entry.get("sector")
            asset_type = (
                AssetType.INVERSE_ETF.value if inverse_flag else AssetType.LEVERAGED_ETF.value
            )
        elif is_etf:
            inferred_mult, inferred_inv = _infer_leverage_from_name(upper_name)
            multiple = inferred_mult
            inverse_flag = inferred_inv
            if inverse_flag:
                asset_type = AssetType.INVERSE_ETF.value
            elif abs(multiple) > 1.0:
                asset_type = AssetType.LEVERAGED_ETF.value
            elif ticker in _SECTOR_ETF_MAP:
                asset_type = AssetType.SECTOR_ETF.value
                sector = _SECTOR_ETF_MAP[ticker]
            elif ticker in _INDEX_ETF_SET:
                asset_type = AssetType.INDEX_ETF.value
                sector = "Broad Index"
            else:
                asset_type = AssetType.ETF.value

        return SecurityInfo(
            ticker=ticker,
            company_name=name,
            exchange=exchange,
            asset_type=asset_type,
            sector=sector,
            currency="USD",
            listing_status="ACTIVE",
            leveraged_multiple=multiple,
            inverse_flag=inverse_flag,
        )


def _is_non_common_derivative(symbol: str, name: str, is_etf: bool) -> bool:
    if is_etf:
        return False
    upper = name.upper()
    if any(tok in upper for tok in ("WARRANT", "RIGHTS", " UNIT ", "- UNITS", "PREFERRED STOCK")):
        return True
    if len(symbol) == 5 and symbol.endswith(("W", "R", "U")):
        return True
    return False


def _infer_leverage_from_name(upper_name: str) -> tuple[float, bool]:
    inverse = any(
        kw in upper_name
        for kw in ("INVERSE", "ULTRASHORT", "BEAR ", "SHORT ", "-1X", "-2X", "-3X")
    )
    if "3X" in upper_name or "ULTRAPRO" in upper_name:
        return (-3.0 if inverse else 3.0), inverse
    if "2X" in upper_name or "ULTRA " in upper_name:
        return (-2.0 if inverse else 2.0), inverse
    if "1.5X" in upper_name:
        return (-1.5 if inverse else 1.5), inverse
    if inverse:
        return -1.0, True
    return 1.0, False
