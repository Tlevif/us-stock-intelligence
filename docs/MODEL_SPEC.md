# Quantitative Model Specification — US Stock Intelligence

All models under `backend/quant/` are deterministic given input data, strictly free of look-ahead bias, version-tagged (`model_version`), and audited with data timestamps.

---

## 3.1 Cross-Sectional Multi-Factor Model (`backend/quant/factors.py`)

### Stock Factors (6 Categories)
1. **Momentum**:
   - $R_{1M}$ (21 trading days), $R_{3M}$ (63d), $R_{6M}$ (126d), $R_{12M}$ (252d)
   - $R_{12-1}$: cumulative return from $t-252$ to $t-21$ (avoids short-term reversal)
2. **Trend**:
   - $\text{EMA}_{20} / \text{EMA}_{50} - 1$
   - $\text{Close} / \text{SMA}_{200} - 1$
   - Normalized MACD Histogram: $(\text{EMA}_{12} - \text{EMA}_{26} - \text{Signal}_9) / \text{Close}$
   - 63-day Relative Strength vs `SPY`: $(1 + R_{63,i}) / (1 + R_{63,\text{SPY}}) - 1$
3. **Quality**:
   - ROIC ($\text{Operating Income} / \text{Invested Capital}$)
   - Operating Margin ($\text{Operating Income} / \text{Revenue}$)
   - Free Cash Flow Margin ($(\text{OCF} - \text{CapEx}) / \text{Revenue}$)
   - Debt Ratio inverted ($-\text{Debt} / \text{Equity}$)
4. **Growth**:
   - Revenue YoY Growth, Diluted EPS YoY Growth
5. **Valuation**:
   - Earnings Yield ($1 / \text{PE}$ when $\text{PE} > 0$), Sales Yield ($1 / \text{PS}$), FCF Yield
6. **Risk** (inverted so lower risk = higher factor score):
   - $-\sigma_{60d,\text{ann}}$, $-\beta_{252d,\text{SPY}}$, $-|\text{MaxDrawdown}_{252d}|$

### Standardization, Outliers & Missing Data
- Each raw factor $f$ is winsorized cross-sectionally at $[1\%, 99\%]$ percentiles.
- **Sector-Relative Z-Score**: For sectors with $n \ge 3$ securities, $z_{i,s} = (f_i - \mu_s)/\sigma_s$; smaller sectors fall back to cross-market z-score. Z-scores are clipped to $[-3, +3]$.
- **Missing Value Handling**: Missing sub-factors are imputed to neutral $z=0$ within category while tracking `factor_coverage` $\in [0, 1]$ so incomplete fundamentals reduce confidence without silently fabricating strength.
- **Composite Score**: Category scores are weighted by configurable `factor_weights` (default: Momentum 0.25, Trend 0.20, Quality 0.20, Growth 0.15, Valuation 0.10, Risk 0.10) and mapped to a $[0, 100]$ percentile/CDF score.

### Separate ETF Scoring Model
ETFs are scored independently on:
- Trend & Momentum (`1M`, `3M`, `6M`, `EMA20/50`, `Close/SMA200`)
- Volatility (60d annualized inverted)
- Liquidity ($\log_{10}(\text{ADV}_{20\$})$)
- Max Drawdown (252d inverted)
- Diversification ($1 - |\rho(\text{ETF}, \text{SPY})|$)
- Explicit flags for `leveraged_multiple` and `inverse_flag`, applying a path-dependency/volatility-drag risk alert for $|L| > 1$.

### Out-of-Sample Weight Validation
`validate_factor_weights_oos` measures rolling Spearman Rank Information Coefficient ($\text{IC}_t = \rho_{\text{Spearman}}(\text{Score}_t, R_{t\to t+h})$) across non-overlapping/rolling windows and computes mean IC, IC Information Ratio, and hit rate.

---

## 3.2 Multi-Horizon Return Forecast Engine (`backend/quant/forecasting.py`)

Forecasts are produced for **$h \in \{5, 20, 60\}$ trading days** using strictly causal features available at $t$:

1. **Rolling Ridge Factor Regression**: Ridge regression ($\alpha=10.0$) fit strictly on lagged features ($t - \text{window} \dots t - h$) predicting forward $h$-day excess return.
2. **Momentum Signal**: Volatility-scaled multi-horizon trend return clipped to sensible bounds.
3. **Historical Empirical Scenario Distribution**: Rolling $h$-day return blocks from trailing history (252–750 days) yielding empirical 10th (`bearish_scenario`), 50th (`base_scenario`), and 90th (`bullish_scenario`) percentiles.
4. **Volatility Models**:
   - **EWMA Volatility** (RiskMetrics $\lambda = 0.94$): $\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1-\lambda) r_{t-1}^2$, scaled by $\sqrt{h}$.
   - **GARCH(1,1)** (`arch.arch_model(..., vol='Garch', p=1, q=1)`): benchmark conditional volatility model; gracefully falls back to EWMA if sample length $< 90$ or variance is degenerate.
5. **Prediction Intervals & Calibration**:
   - $\mu_h = w_{\text{reg}} \hat{r}_{\text{reg}} + w_{\text{mom}} \hat{r}_{\text{mom}} + w_{\text{hist}} \hat{r}_{\text{hist}}$
   - 80% / 90% intervals: $\mu_h \pm z \cdot \sigma_h$, combined with empirical tail quantiles.
   - `forecast_confidence` $\in [0, 1]$ reflects sample size, data quality, and agreement between EWMA/GARCH and model components.
   - Walk-forward OOS validation outputs `MAE`, `RMSE`, `directional_accuracy`, `interval_coverage`, and `brier_score` for $P(R_h > 0)$.

---

## 3.3 Market Regime Engine (`backend/quant/regime.py`)

### Rule-Based Regime Classifier (v1 Primary)
Evaluates:
- `SPY`, `QQQ`, `IWM` trend scores (price vs `SMA50` / `SMA200`, 20d/60d returns)
- `VIX` level and 20d change (`> 25` or spike triggers `High Volatility`)
- Sector breadth (% of 11 SPDR sector ETFs above `SMA50`)
- Sector Relative Strength spread (Cyclicals vs Defensives: XLK/XLY/XLI vs XLP/XLU/XLV)
- Macro rates & credit from FRED: `T10Y2Y` yield curve slope, `DGS10` 60d delta, `BAMLH0A0HYM2` high-yield OAS, `FEDFUNDS` policy stance, `CPIAUCSL` / `PCEPI` YoY trends

Outputs:
- `trend_regime`: `Bull Market` | `Bear Market` | `Sideways Market`
- `volatility_regime`: `High Volatility` | `Normal Volatility`
- `risk_sentiment`: `Risk-on` | `Risk-off`

### Hidden Markov Model Comparator
Implements a 3-state diagonal Gaussian HMM (Baum-Welch EM on trailing return + realized volatility) and `compare_oos_with_rules`, comparing out-of-sample regime separation before any promotion in `ModelRegistry`.

---

## 3.4 Portfolio Risk Engine (`backend/quant/risk.py`)

- **Covariance Estimation**: Ledoit-Wolf shrinkage (`sklearn.covariance.LedoitWolf`) guaranteeing positive semi-definiteness even when $N$ assets is comparable to $T$ days, alongside EWMA volatility ($\lambda = 0.94$).
- **Tail Risk**: Historical VaR & CVaR at 95% and 99% confidence, Parametric Gaussian CVaR, Maximum Drawdown, Portfolio Beta vs `SPY`.
- **Leveraged & Inverse ETF Path Dependency**:
  - Approximates expected daily-reset volatility drag over horizon $T$ (years):
    $$\text{Drag} \approx -\frac{1}{2} L(L-1)\sigma_{\text{underlying}}^2 T$$
  - Runs daily compounded path simulation under stressed volatility scenarios (e.g., $2\times$ volatility flat-market chop).
- **Risk Concentration Alerts**: Sector concentration (`> max_sector_weight`), high-correlation clusters ($\rho_{ij} > 0.80$), leveraged/inverse exposure (`> max_leveraged_etf_weight`), and cash reserve shortfalls (`< min_cash_ratio`).

---

## 3.5 CVaR-Constrained Portfolio Optimization (`backend/quant/optimizer.py`)

Using historical/bootstrap return scenarios $s \in \{1,\dots,S\}$ ($p_s = 1/S$) via Rockafellar-Uryasev linear formulation in **CVXPY** (`CLARABEL` / `HIGHS` / `SCS`):

$$\max_{w, \zeta, u \ge 0} \; \mu^T w + r_{\text{cash}} \left(1 - \mathbf{1}^T w\right) - (0.15\lambda) \left(\zeta + \frac{1}{(1-\alpha)S}\sum_{s=1}^S u_s\right) - \gamma \cdot c_{\text{tx}}^T |w - w_0| - (0.01\eta) \cdot \frac{1}{2}\|w - w_0\|_1$$

*(Note: scaling factors $0.15$ on $\lambda$ and $0.01$ on $\eta$ place CVaR and turnover regularization on the same return scale as 20-day expected returns $\mu \sim 1\%\text{–}5\%$.)*

Subject to:
- $u_s \ge -r_s^T w - \zeta, \; u_s \ge 0$
- $w_i \ge 0$ (long-only by default)
- $\sum_i w_i \le 1 - w_{\text{cash,min}}$
- $w_i \le w_{\max}$ (single-asset cap)
- $\sum_{i \in \text{sector } k} w_i \le w_{\text{sector},\max}$
- $\sum_{i \in \text{leveraged}} w_i \le w_{\text{lev},\max}$
- $\frac{1}{2}\sum_i |w_i - w_{0,i}| \le \tau_{\max}$ (turnover cap)

### Benchmarks & Discretization
- Benchmarks computed on the identical asset universe: **Equal Weight**, **Risk Parity** (`skfolio.optimization.RiskBudgeting` with ERC fallback), and **Current Portfolio**.
- When `allow_fractional_shares = False`, continuous weights $w^*$ are mapped to integer share counts $\lfloor w_i^* V / P_i \rfloor$ (with greedy residual allocation respecting cash reserve and all concentration caps).
- If cash is insufficient for a minimum whole share of the highest-ranked asset, an executable smaller-ticket alternative or cash-hold plan is emitted.
- **Post-discretization Risk Recomputation**: Volatility, VaR, CVaR, expected return, and transaction cost are recomputed on the **actual discrete share portfolio**.
- **HOLD / NO TRADE Gate**: If all integer share deltas are zero OR risk-adjusted utility gain net of transaction costs is below `min_improvement_bps`, the decision explicitly returns `HOLD / NO TRADE`.

---

## 3.6 Independent Backtesting Engine (`backend/quant/backtest.py`)

- Strictly causal walk-forward simulation: at rebalance date $t$, strategies receive ONLY `prices.loc[:t]` and apply resulting weights to $(t, t_{\text{next}}]$.
- Deducts configured `transaction_cost_bps + slippage_bps` per dollar traded on each rebalance.
- Uses adjusted close prices for corporate actions (splits/dividends).
- Supports dynamic `active_universe_by_date` for survivorship-bias control and explicitly flags static-universe backtests.
- Computes `CAGR`, `Sharpe`, `Sortino`, `Max Drawdown`, `Calmar`, `CVaR 95%`, `Annualized Turnover`, `Win Rate`, `Profit Factor`, and records incremental deltas vs previous backtest runs.
