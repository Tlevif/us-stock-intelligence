# US Stock Intelligence — Implementation Roadmap

> Status legend: `[x]` Completed & verified · `[~]` In progress · `[ ]` Planned

---

## Milestone 1: Project Initialization, Docs, Config, Database Schema & Migrations
- [x] Inspect environment (Python 3.12, `uv`, Docker Engine, PostgreSQL/Redis readiness, live market/macro/SEC endpoints)
- [x] Initialize Git repository (`main`) and Python 3.12 virtual environment (`.venv`)
- [x] Define `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`, `.dockerignore`
- [x] Implement `config/settings.py`, `config/logging.py`, and `config/leveraged_etfs.json`
- [x] Author architectural & specification docs (`ROADMAP.md`, `ARCHITECTURE.md`, `MODEL_SPEC.md`, `DATA_SOURCES.md`, `DEPLOYMENT.md`, `README.md`)
- [x] Implement SQLAlchemy 2.x ORM models (14 tables) & Alembic migration `0001_initial_schema`
- [x] Verify Alembic upgrade + `scripts/bootstrap_db.py` + `ruff check` + commit

## Milestone 2: Market Data System & Portfolio Management (with Screenshot Import)
- [ ] Implement canonical data contracts (`backend/data/models.py`) and Provider Adapter ABCs (`backend/data/interfaces.py`)
- [ ] Implement cache, token-bucket rate limiter, exponential backoff retry, and data quality scoring (`backend/data/cache.py`, `quality.py`)
- [ ] Implement `yfinance` provider (delayed quotes/bars/actions/news, MultiIndex-safe)
- [ ] Implement SEC EDGAR provider (CIK map, XBRL CompanyFacts fundamentals, Submissions filings)
- [ ] Implement FRED macro provider (`DGS10`, `DGS2`, `T10Y2Y`, `FEDFUNDS`, `CPIAUCSL`, `PCEPI`, `BAMLH0A0HYM2`, `VIXCLS`, `UNRATE`)
- [ ] Implement Nasdaq Trader US universe provider (`nasdaqlisted.txt` + `otherlisted.txt`, leveraged/inverse classification)
- [ ] Implement commercial provider adapters (`Polygon`, `FMP`, `Finnhub`) with graceful key-gated error handling & mock tests
- [ ] Implement Portfolio Management (`validation.py`, `csv_importer.py`, `screenshot_parser.py`, `service.py`) with strict `pending_review -> confirmed` workflow, cash separation, multi-account, historical snapshots, and live valuation
- [ ] Write & pass unit/integration tests (`test_data_providers.py`, `test_portfolio.py`, `test_screenshot_import.py`) + commit

## Milestone 3: Quantitative Core Engine & Independent Backtester
- [ ] Implement Cross-Sectional Multi-Factor Model (`backend/quant/factors.py`) for Stocks (6 categories, sector-relative z-scores, winsorization) & ETFs + OOS Rank IC validation
- [ ] Implement Multi-Horizon Return Forecast Engine (`backend/quant/forecasting.py`) for 5d/20d/60d + EWMA/GARCH(1,1) + strict walk-forward OOS metrics (MAE, RMSE, Directional Accuracy, Coverage, Brier)
- [ ] Implement Market Regime Engine (`backend/quant/regime.py`): Rule-Based engine + 3-state Gaussian HMM OOS comparator
- [ ] Implement Portfolio Risk Engine (`backend/quant/risk.py`): Historical/EWMA vol, Ledoit-Wolf shrinkage covariance, correlation matrix, VaR/CVaR, Max Drawdown, Beta, Leveraged ETF path/drag & Stress Testing
- [ ] Implement CVaR-Constrained Portfolio Optimizer (`backend/quant/optimizer.py`): `cvxpy` Rockafellar-Uryasev CVaR + Equal Weight + Risk Parity (`skfolio`) + Current Portfolio benchmarks, integer-share discretization, post-discretization risk recomputation, small-account feasibility fallback, and HOLD / NO TRADE gate
- [ ] Implement Model Registry (`backend/quant/model_registry.py`) & Walk-Forward Backtesting Engine (`backend/quant/backtest.py`) with anti-look-ahead, tx cost/slippage, and survivorship controls
- [ ] Write & pass quant/backtest tests (including anti-look-ahead invariance test) + commit

## Milestone 4: Market Scanner, AI Research, Event Engine, Strategy Report, What-If & FastAPI
- [ ] Implement US Market Scanner (`backend/scanner/service.py`) syncing full US equities/ETFs and ranking top N candidates
- [ ] Implement Prompt-Injection Sanitizer & AI Research Engine (`backend/ai/`, `backend/research/service.py`) separating confirmed facts, market expectations, and model inferences
- [ ] Implement Event-Driven Engine & APScheduler (`backend/events/engine.py`, `scheduler.py`) with P0/P1/P2 severity, dedup/merge, retry tracking, and 9-step audit trail
- [ ] Implement 8-section Strategy Report & What-If Simulator (`backend/decision/strategy_report.py`, `whatif.py`)
- [ ] Implement FastAPI REST API (`backend/schemas/`, `backend/api/`, `backend/main.py`)
- [ ] Write & pass scanner, research, event, strategy, what-if, and FastAPI integration tests + commit

## Milestone 5: 8-Page Dark Financial Terminal UI, Docker Compose, Real-Data Smoke & CI
- [ ] Implement dark-first Streamlit theme, Plotly charts, HTTP API client, and all 8 pages (`Dashboard`, `Portfolio`, `Market Scanner`, `Research`, `Strategy`, `Event Center`, `What-If Analysis`, `Settings`)
- [ ] Implement `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, CI workflow (`.github/workflows/ci.yml`), `scripts/sync_universe.py`, `scripts/run_smoke_real.py`
- [ ] Verify real live data end-to-end (`scripts/run_smoke_real.py` + `pytest -m real_data`)
- [ ] Verify full Docker Compose stack (`postgres`, `redis`, `backend`, `frontend`) healthy & end-to-end HTTP verification (leaving DB clean of temporary smoke accounts)
- [ ] Finalize documentation, verify 0 lint/test failures, and commit
