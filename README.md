# US Stock Intelligence

**Personal US Equity & ETF AI-Assisted Quantitative Investment Decision System**

> **Important Disclaimer**: US Stock Intelligence is an investment research, portfolio analytics, and trade-plan simulation platform—**not** an automated trading bot and **not** personalized financial advice. It does not connect to brokerage execution APIs or place trades automatically. Target drawdown ranges (e.g., 10%–20%) are risk-management budgets, never guarantees.

---

## Key Capabilities

1. **Portfolio Management & Screenshot Review**: Multi-account tracking, strict separation of cash and positions, manual editing, CSV import, Vision LLM brokerage screenshot parsing (`pending_review -> user edit/confirm`), full historical snapshot lineage, and live valuation.
2. **Unified Market & Macro Data Layer**: Provider Adapter pattern across `yfinance` (delayed quotes/bars/actions/news), `SEC EDGAR` (XBRL fundamentals & filings), `FRED` (US rates, CPI/PCE, credit spreads, VIX), `Nasdaq Trader` (full NYSE/NASDAQ/NYSE Arca equity & ETF universe), plus optional commercial adapters (`Polygon`, `FMP`, `Finnhub`).
3. **Quantitative Core Engine (`backend/quant/`)**:
   - **Cross-Sectional Multi-Factor Model**: 6 stock factor groups (Momentum, Trend, Quality, Growth, Valuation, Risk) with sector-relative z-scores + separate ETF scoring + OOS Rank IC validation.
   - **Multi-Horizon Return Forecasting**: 5d, 20d, and 60d expected returns combining rolling Ridge factor regression, momentum, historical empirical scenarios, EWMA, and GARCH(1,1) volatility, verified with walk-forward OOS error & calibration metrics.
   - **Market Regime Engine**: Explainable rule-based regime detector (`Bull`/`Bear`/`Sideways`, `High`/`Normal Volatility`, `Risk-on`/`Risk-off`) + Gaussian HMM comparator.
   - **Portfolio Risk Engine**: Ledoit-Wolf shrinkage covariance, VaR/CVaR, Beta, correlation clustering, leveraged/inverse ETF daily-reset volatility drag, and stress testing.
   - **CVaR-Constrained Portfolio Optimizer**: Exact `cvxpy` Rockafellar-Uryasev CVaR optimization with cash reserve, single-asset/sector/leveraged ETF caps, turnover & transaction cost penalties, Equal Weight & Risk Parity (`skfolio`) & Current benchmarks, whole-share discretization with post-discretization risk recomputation, and explicit `HOLD / NO TRADE` gating.
   - **Walk-Forward Backtesting Engine**: Anti-look-ahead guarded simulation with transaction costs, slippage, adjusted returns, and survivorship controls.
4. **Full US Market Scanner, AI Research & 9-Step Event Engine**: Full-market screening (stocks + sector/index/leveraged/inverse ETFs), prompt-injection-hardened AI research separating confirmed facts / market expectations / model inferences, and APScheduler-driven P0/P1/P2 event detection & re-evaluation.
5. **8-Page Dark Financial Terminal (Streamlit)**: `Dashboard`, `Portfolio`, `Market Scanner`, `Research`, `Strategy`, `Event Center`, `What-If Analysis`, and `Settings`.

---

## Quick Start (Local Development)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Run migrations and seed default settings
alembic upgrade head
python scripts/bootstrap_db.py

# Terminal 1: FastAPI backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2: Streamlit frontend
streamlit run app/Home.py --server.port 8501
```

Or launch everything with Docker Compose (`postgres`, `redis`, `backend`, `frontend`):

```bash
cp .env.example .env
docker compose up -d --build
```

---

## Verification & Testing

```bash
# Run unit & integration test suite
pytest -v -m "not real_data"

# Run live market/macro/SEC smoke verification
python scripts/run_smoke_real.py
pytest -v -m real_data

# Lint check
ruff check .
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/MODEL_SPEC.md](docs/MODEL_SPEC.md), [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md), [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), and [docs/ROADMAP.md](docs/ROADMAP.md) for complete documentation.
