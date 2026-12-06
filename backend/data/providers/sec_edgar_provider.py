"""SEC EDGAR provider for official XBRL fundamentals and 10-K/10-Q/8-K filings."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import httpx

from backend.data.cache import TokenBucketRateLimiter, retry_with_backoff
from backend.data.interfaces import EventCalendarProvider, FinancialDataProvider, ProviderError
from backend.data.models import CalendarEventData, FinancialMetrics, ProviderMetadata
from config.settings import get_settings

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"


class SecEdgarProvider(FinancialDataProvider, EventCalendarProvider):
    """Official SEC EDGAR XBRL & Submissions adapter respecting SEC Fair Access rate limits."""

    def __init__(self, user_agent: str | None = None, http_client: httpx.Client | None = None) -> None:
        self._user_agent = user_agent or get_settings().sec_edgar_user_agent
        # SEC allows max 10 req/s; keep conservatively at 8 req/s
        self._limiter = TokenBucketRateLimiter(rate_per_second=8.0, capacity=8.0)
        self._client = http_client
        self._cik_map: dict[str, str] | None = None

    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="sec_edgar",
            interfaces=["FinancialDataProvider", "EventCalendarProvider"],
            coverage="SEC-reporting US public companies (10-K, 10-Q, 8-K, XBRL facts)",
            latency="Official filing time upon SEC EDGAR acceptance",
            rate_limits="Max 10 requests/second; descriptive User-Agent required",
            pricing="Free (US Government public data)",
            history_length="10-15+ years of XBRL filings",
            licensing_terms="Public domain under SEC EDGAR Fair Access policy",
            configured=bool(self._user_agent),
            requires_api_key=False,
        )

    def _get_json(self, url: str) -> dict[str, Any]:
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }

        def _req() -> dict[str, Any]:
            self._limiter.acquire()
            if self._client is not None:
                resp = self._client.get(url, headers=headers, timeout=15.0)
            else:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.json()

        return retry_with_backoff(_req, max_attempts=3, base_delay_seconds=0.5)

    def resolve_cik(self, ticker: str) -> str | None:
        """Resolve ticker symbol (e.g., AAPL) to 10-digit zero-padded CIK string."""
        t = ticker.strip().upper().replace(".", "-")
        if self._cik_map is None:
            data = self._get_json(SEC_TICKERS_URL)
            mapping: dict[str, str] = {}
            for row in data.values():
                sym = str(row.get("ticker", "")).strip().upper()
                cik_int = row.get("cik_str")
                if sym and cik_int is not None:
                    mapping[sym] = f"{int(cik_int):010d}"
            self._cik_map = mapping
        return self._cik_map.get(t) or self._cik_map.get(ticker.strip().upper())

    @staticmethod
    def parse_company_facts(ticker: str, facts_json: dict[str, Any]) -> FinancialMetrics:
        """Parse SEC XBRL companyfacts JSON into canonical FinancialMetrics."""
        us_gaap = facts_json.get("facts", {}).get("us-gaap", {})

        rev_curr, rev_prev, rev_date, rev_period = _extract_latest_and_prior(
            us_gaap,
            [
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "Revenues",
                "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax",
            ],
            unit="USD",
        )
        op_inc, _, op_date, _ = _extract_latest_and_prior(
            us_gaap, ["OperatingIncomeLoss"], unit="USD"
        )
        net_inc, _, _, _ = _extract_latest_and_prior(us_gaap, ["NetIncomeLoss"], unit="USD")
        ocf, _, _, _ = _extract_latest_and_prior(
            us_gaap, ["NetCashProvidedByUsedInOperatingActivities"], unit="USD"
        )
        capex, _, _, _ = _extract_latest_and_prior(
            us_gaap, ["PaymentsToAcquirePropertyPlantAndEquipment"], unit="USD"
        )
        lt_debt, _, _, _ = _extract_latest_and_prior(
            us_gaap, ["LongTermDebtNoncurrent", "LongTermDebt"], unit="USD", instant_ok=True
        )
        st_debt, _, _, _ = _extract_latest_and_prior(
            us_gaap, ["DebtCurrent", "ShortTermBorrowings"], unit="USD", instant_ok=True
        )
        equity, _, _, _ = _extract_latest_and_prior(
            us_gaap,
            ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
            unit="USD",
            instant_ok=True,
        )
        eps_curr, eps_prev, _, _ = _extract_latest_and_prior(
            us_gaap, ["EarningsPerShareDiluted", "EarningsPerShareBasic"], unit="USD/shares"
        )

        total_debt: float | None = None
        if lt_debt is not None or st_debt is not None:
            total_debt = (lt_debt or 0.0) + (st_debt or 0.0)

        fcf: float | None = None
        if ocf is not None:
            fcf = ocf - abs(capex or 0.0)

        op_margin = (op_inc / rev_curr) if (op_inc is not None and rev_curr and rev_curr > 0) else None
        fcf_margin = (fcf / rev_curr) if (fcf is not None and rev_curr and rev_curr > 0) else None
        debt_to_equity = (
            (total_debt / equity) if (total_debt is not None and equity and equity > 0) else None
        )

        invested_capital = None
        if equity is not None:
            invested_capital = equity + (total_debt or 0.0)
        roic = (
            (op_inc * 0.79 / invested_capital)
            if (op_inc is not None and invested_capital and invested_capital > 0)
            else None
        )

        rev_growth = (
            ((rev_curr - rev_prev) / abs(rev_prev))
            if (rev_curr is not None and rev_prev is not None and rev_prev != 0)
            else None
        )
        eps_growth = (
            ((eps_curr - eps_prev) / abs(eps_prev))
            if (eps_curr is not None and eps_prev is not None and eps_prev != 0)
            else None
        )

        return FinancialMetrics(
            ticker=ticker.upper(),
            as_of_date=rev_date or op_date,
            fiscal_period=rev_period,
            revenue=rev_curr,
            operating_income=op_inc,
            net_income=net_inc,
            operating_cash_flow=ocf,
            capex=capex,
            free_cash_flow=fcf,
            total_debt=total_debt,
            total_equity=equity,
            diluted_eps=eps_curr,
            roic=roic,
            operating_margin=op_margin,
            fcf_margin=fcf_margin,
            debt_to_equity=debt_to_equity,
            revenue_growth_yoy=rev_growth,
            eps_growth_yoy=eps_growth,
            source="sec_edgar",
        )

    def get_financial_metrics(self, ticker: str) -> FinancialMetrics:
        try:
            cik = self.resolve_cik(ticker)
            if not cik:
                raise ProviderError(f"SEC CIK not found for ticker {ticker}")
            facts_json = self._get_json(SEC_COMPANYFACTS_URL.format(cik=cik))
            return self.parse_company_facts(ticker, facts_json)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"SEC EDGAR financials failed for {ticker}: {exc}") from exc

    @staticmethod
    def parse_submissions_events(
        ticker: str,
        submissions_json: dict[str, Any],
        limit: int = 20,
        forms: tuple[str, ...] = ("10-K", "10-Q", "8-K"),
    ) -> list[CalendarEventData]:
        """Parse recent SEC 10-K/10-Q/8-K filings from submissions JSON."""
        recent = submissions_json.get("filings", {}).get("recent", {})
        form_list = recent.get("form", [])
        date_list = recent.get("filingDate", [])
        acc_list = recent.get("accessionNumber", [])
        desc_list = recent.get("primaryDocDescription", [])

        events: list[CalendarEventData] = []
        for idx, form_name in enumerate(form_list):
            if form_name not in forms:
                continue
            fdate_str = date_list[idx] if idx < len(date_list) else None
            if not fdate_str:
                continue
            dt = datetime.fromisoformat(fdate_str).replace(tzinfo=UTC)
            acc = acc_list[idx] if idx < len(acc_list) else ""
            desc = desc_list[idx] if idx < len(desc_list) else ""
            events.append(
                CalendarEventData(
                    ticker=ticker.upper(),
                    event_type="SEC_FILING",
                    title=f"{ticker.upper()} SEC Form {form_name}",
                    event_date=dt,
                    source="sec_edgar",
                    details={"form": form_name, "accession": acc, "description": desc},
                )
            )
            if len(events) >= limit:
                break
        return events

    def get_events(self, ticker: str | None = None, limit: int = 20) -> list[CalendarEventData]:
        if not ticker:
            return []
        try:
            cik = self.resolve_cik(ticker)
            if not cik:
                return []
            sub_json = self._get_json(SEC_SUBMISSIONS_URL.format(cik=cik))
            return self.parse_submissions_events(ticker, sub_json, limit=limit)
        except Exception as exc:
            raise ProviderError(f"SEC EDGAR events failed for {ticker}: {exc}") from exc


def _extract_latest_and_prior(
    us_gaap: dict[str, Any],
    concepts: list[str],
    unit: str,
    instant_ok: bool = False,
) -> tuple[float | None, float | None, date | None, str | None]:
    """Extract most recent annual (10-K) and prior-year comparable XBRL value."""
    for concept in concepts:
        node = us_gaap.get(concept)
        if not node:
            continue
        entries = node.get("units", {}).get(unit, [])
        if not entries:
            continue

        annual = [
            e
            for e in entries
            if e.get("form") == "10-K"
            and e.get("val") is not None
            and e.get("end")
            and (instant_ok or e.get("fp") == "FY")
        ]
        if not annual and instant_ok:
            annual = [e for e in entries if e.get("form") in ("10-K", "10-Q") and e.get("val") is not None]
        if not annual:
            continue

        # Sort by end date then filed date, deduplicate by fiscal end date
        annual.sort(key=lambda e: (str(e.get("end", "")), str(e.get("filed", ""))))
        by_end: dict[str, dict[str, Any]] = {}
        for item in annual:
            by_end[str(item["end"])] = item
        unique_sorted = [by_end[k] for k in sorted(by_end.keys())]

        latest = unique_sorted[-1]
        prior = unique_sorted[-2] if len(unique_sorted) >= 2 else None
        latest_val = float(latest["val"])
        prior_val = float(prior["val"]) if prior is not None else None
        end_date = date.fromisoformat(str(latest["end"]))
        fp = str(latest.get("fp") or "FY")
        return latest_val, prior_val, end_date, fp
    return None, None, None, None
