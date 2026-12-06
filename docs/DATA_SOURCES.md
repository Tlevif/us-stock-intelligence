# Market & Macro Data Sources — US Stock Intelligence

All external providers implement unified interfaces defined in `backend/data/interfaces.py` and emit standardized canonical models (`backend/data/models.py`) with explicit provenance (`source`, `is_delayed`, `data_timestamp`, `quality_score`).

---

## 1. Provider Comparison Matrix

| Provider | Role / Interfaces | Coverage | Freshness / Latency | Rate Limits & Quotas | Cost | History Length | Licensing & ToS Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **yfinance** | `MarketDataProvider`, `FinancialDataProvider`, `NewsDataProvider`, `EventCalendarProvider` | US Stocks, ETFs, Index ETFs, Leveraged/Inverse ETFs, VIX | **Delayed (~15 min)** intraday / EOD; always marked `is_delayed=True` | Unofficial endpoint; rate-limited via token bucket (~1–2 req/s + retries) | Free | 20+ years daily bars | Intended for personal research & prototyping only; not licensed for commercial redistribution |
| **SEC EDGAR** | `FinancialDataProvider`, `EventCalendarProvider` | All SEC-reporting US public companies (10-K, 10-Q, 8-K, XBRL CompanyFacts) | Official filing timestamps (near real-time upon SEC acceptance) | **Max 10 req/sec**; requires descriptive `User-Agent` header (enforced at 8 req/s) | Free | 10–15+ years XBRL | Official US government public domain data under SEC Fair Access rules |
| **FRED** | `MacroDataProvider` | US Treasury yields (`DGS10`, `DGS2`, `T10Y2Y`), Fed Funds (`FEDFUNDS`), `CPIAUCSL`, `PCEPI`, High Yield OAS (`BAMLH0A0HYM2`), `VIXCLS`, `UNRATE` | Daily / Monthly depending on series release schedule | CSV endpoint reliable with light caching; optional API key for JSON API | Free | 30–70+ years | Federal Reserve Bank of St. Louis; personal & research use permitted (cite source; individual series may carry third-party terms like BofA HY OAS) |
| **Nasdaq Trader SymDir** | Universe Discovery | Full NYSE, NASDAQ, NYSE Arca, NYSE American, BATS/CBOE, IEX listed equities & ETFs | Daily symbol directory refresh | Lightweight HTTP download | Free | Current active listings | Official Nasdaq Trader Symbol Directory (`nasdaqlisted.txt`, `otherlisted.txt`) |
| **Polygon.io / Massive** | `MarketDataProvider` (key-gated) | Full US Equities & ETFs (SIP / Consolidated Tape) | Real-time or 15-min delayed depending on tier | Free tier: 5 calls/min; Paid: unlimited | Freemium / Paid | 2–20+ years by tier | Commercial API license required (`POLYGON_API_KEY`) |
| **Financial Modeling Prep (FMP)** | `FinancialDataProvider` (key-gated) | US & Global fundamentals, ratios, DCF, earnings | EOD / Quarterly filings | Free tier: 250 req/day | Freemium / Paid | 5–30+ years by tier | Commercial API license (`FMP_API_KEY`) |
| **Finnhub** | `NewsDataProvider`, `EventCalendarProvider` (key-gated) | Company news, earnings calendar, market news | Near real-time | Free tier: 60 calls/min | Freemium / Paid | 1+ year news / multi-year calendar | Commercial API license (`FINNHUB_API_KEY`) |

---

## 2. Fallback & Quality Enforcement Policy

1. **Market Data Chain**:
   - Primary: `PolygonProvider` (if `POLYGON_API_KEY` configured) $\to$ `YFinanceProvider` (default free delayed research provider) $\to$ Local DB `price_bars` cache when fresh.
   - Delayed data is **never** labeled real-time. Every quote/bar carries `is_delayed` and `data_timestamp`.
2. **Financial Data Chain**:
   - Primary: `FMPProvider` (if configured) $\to$ `SecEdgarProvider` (authoritative XBRL facts for stocks) $\to$ `YFinanceProvider` summary info.
3. **Macro Data Chain**:
   - `FredMacroProvider` persisted into PostgreSQL `macro_observations` with TTL caching.
4. **Quality Scoring (`backend/data/quality.py`)**:
   - Checks trading-day gaps, data staleness (> 3 calendar days for daily bars), and suspicious non-split price jumps ($|r| > 35\%$).
   - Low-quality or stale series emit explicit `warnings` and scale down `forecast_confidence` in downstream models.
