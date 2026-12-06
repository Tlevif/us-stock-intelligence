# System Architecture — US Stock Intelligence

## 1. Overview & Design Principles

**US Stock Intelligence** is a modular personal investment research and quantitative portfolio decision-support platform for US equities and ETFs. It is **not** an automated trading bot: every trade plan is explicitly advisory and requires user review and manual execution.

Core architectural boundaries:
1. **Strict UI / Backend Decoupling**: `app/` (Streamlit financial terminal) communicates exclusively with `backend/` via REST JSON APIs (`app/api_client.py`). `backend/` never imports `streamlit`.
2. **Quant Engine Purity**: `backend/quant/` operates strictly on canonical pandas/numpy structures and typed dataclasses, independent of HTTP or DB sessions.
3. **Provider Adapter Pattern**: `backend/data/` defines clean abstract interfaces (`MarketDataProvider`, `FinancialDataProvider`, `NewsDataProvider`, `MacroDataProvider`, `EventCalendarProvider`), isolating upstream API schemas from business logic.
4. **Account Snapshot Integrity**: Manual inputs, CSV imports, and Vision-parsed brokerage screenshots never overwrite active holdings silently. Imports always land as `status="pending_review"`, require explicit user confirmation, and promote cleanly to `status="confirmed"` while retaining full historical snapshot lineage.
5. **AI Guardrails**: External news, filings, and web text pass through `backend/ai/sanitizer.py` before reaching LLM prompts, preventing prompt injection. AI Research synthesizes qualitative context and uncertainty; **share counts are computed strictly by the quantitative optimizer (`backend/quant/optimizer.py`)**.

---

## 2. High-Level Component Diagram

```
+-------------------------------------------------------------------+
|               Streamlit Dark Terminal Frontend (app/)             |
|  Dashboard | Portfolio | Scanner | Research | Strategy | Events   |
|  What-If Analysis | Settings                                      |
+---------------------------------+---------------------------------+
                                  | HTTP/JSON (httpx)
                                  v
+-------------------------------------------------------------------+
|                   FastAPI Application (backend/)                  |
|  /portfolio  /market  /scanner  /quant  /research  /strategy      |
|  /events     /backtest /whatif  /settings  /health                |
+--------+------------------+-------------------+-------------------+
         |                  |                   |
         v                  v                   v
+----------------+  +----------------+  +---------------------------+
| Portfolio &    |  | Quant &        |  | Research, Events &        |
| Decision Layer |  | Backtest Core  |  | Market Scanner            |
| - Validation   |  | - Multi-Factor |  | - Nasdaq US Universe Sync |
| - Vision Parse |  | - 5/20/60d Fcst|  | - Prompt Sanitizer        |
| - Strategy Rpt |  | - Regime + HMM |  | - 9-Step Event Pipeline   |
| - What-If Sim  |  | - Risk & CVaR  |  | - APScheduler Light Checks|
+--------+-------+  +-------+--------+  +-------------+-------------+
         |                  |                         |
         +------------------+-------------------------+
                            |
                            v
+-------------------------------------------------------------------+
|               Unified Market Data Layer (backend/data/)           |
|  Cache (Memory + Optional Redis) | Rate Limiter | Quality Scorer  |
|  Providers: yfinance | SEC EDGAR | FRED | Nasdaq | Polygon/FMP/FH |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|               PostgreSQL 16 (SQLAlchemy 2 + Alembic)              |
|  14 Tables: accounts, portfolio_snapshots, positions,             |
|  transactions, securities, price_bars, macro_observations,        |
|  user_settings, model_registry, market_events, event_logs,        |
|  research_reports, strategy_reports, backtest_runs                |
+-------------------------------------------------------------------+
```

---

## 3. Database Schema (14 Tables)

| Table | Purpose |
| :--- | :--- |
| `accounts` | Multi-account container (name, brokerage, base currency, default flag) |
| `portfolio_snapshots` | Versioned account state (`pending_review`, `confirmed`, `rejected`, `superseded`), `cash_balance`, `source_type`, `source_hash` |
| `positions` | Snapshot holdings (`ticker`, `quantity`, `average_cost`, `current_price`, `market_value`, `unrealized_pnl`, `sector`, `asset_type`) |
| `transactions` | Immutable audit log of executed/recorded buys, sells, dividends, cash deposits/withdrawals |
| `securities` | US market master list (NYSE, NASDAQ, NYSE Arca, etc.) with `asset_type`, `sector`, `industry`, `leveraged_multiple`, `inverse_flag` |
| `price_bars` | Historical OHLCV + adjusted close + dividends + splits + provider provenance (`source`, `is_delayed`) |
| `macro_observations` | Time-series macro observations from FRED (`DGS10`, `DGS2`, `T10Y2Y`, `FEDFUNDS`, `CPIAUCSL`, `PCEPI`, `BAMLH0A0HYM2`, `VIXCLS`, `UNRATE`) |
| `user_settings` | Persisted investment parameters (horizon, risk profile, drawdown target, whole-share rule, caps, transaction costs, factor weights, themes) |
| `model_registry` | Model version tracking, hyperparameters, input signatures, OOS metrics, benchmark promotion flags |
| `market_events` | Deduplicated event records (`event_key`, `severity` P0/P1/P2, `occurrence_count`, `affected_assets`, `status`, `retry_count`) |
| `event_execution_logs` | Step-by-step audit log for the 9-step event response pipeline |
| `research_reports` | Structured qualitative & quantitative research synthesis (separated confirmed facts, market expectations, model inferences) |
| `strategy_reports` | Complete 8-section Strategy Reports with data/model/analysis timestamps and executable trade plan |
| `backtest_runs` | Walk-forward / OOS backtest summaries, metrics, equity curves, benchmark comparisons, and deltas vs previous runs |

---

## 4. Security & Data Integrity Controls

- **Secrets Management**: API keys live solely in `.env` / environment variables; `config/logging.py` strips secret patterns from logs; `/api/v1/settings` returns boolean `configured` status only—never raw secret strings.
- **No Unconfirmed Data Leakage**: Queries for current valuation, risk, what-if, and strategy optimization select `PortfolioSnapshot.status == "confirmed"` ordered by `confirmed_at DESC`.
- **Delayed Quote Integrity**: Free `yfinance` data is explicitly flagged `is_delayed=True` with its bar/quote timestamp propagated into UI badges and reports.
- **Prompt Injection Defense**: `backend/ai/sanitizer.py` removes role-override strings and wraps external text inside explicit `<UNTRUSTED_EXTERNAL_DATA>` delimiters while instructing the LLM to treat enclosed text strictly as inert data.
