"""What-If Portfolio & Risk Scenario Simulator (non-mutating interactive sandbox)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.data.service import MarketDataService
from backend.portfolio.service import PortfolioService
from backend.quant.risk import PortfolioRiskEngine
from config.settings import load_leveraged_etf_registry


class WhatIfSimulator:
    """Simulates trades, cash changes, market/sector shocks, and leveraged ETF paths without mutating DB."""

    def __init__(
        self,
        market_data: MarketDataService | None = None,
        portfolio_service: PortfolioService | None = None,
        risk_engine: PortfolioRiskEngine | None = None,
    ) -> None:
        self.market_data = market_data or MarketDataService()
        self.portfolio_service = portfolio_service or PortfolioService(self.market_data)
        self.risk_engine = risk_engine or PortfolioRiskEngine()

    def simulate(
        self,
        db: Session,
        account_id: int,
        share_deltas: dict[str, float] | None = None,
        cash_delta: float = 0.0,
        weight_overrides: dict[str, float] | None = None,
        market_shock_pct: float = 0.0,
        sector_shock_name: str | None = None,
        sector_shock_pct: float = 0.0,
        leveraged_vol_multiplier: float = 1.0,
        leveraged_chop_days: int = 20,
        price_panel_override: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Run side-by-side Before vs After simulation on latest confirmed snapshot."""
        snap = self.portfolio_service.get_latest_confirmed_snapshot(db, account_id)
        if snap is None:
            raise ValueError(f"Account {account_id} has no confirmed snapshot to simulate.")

        share_deltas = {k.strip().upper(): float(v) for k, v in (share_deltas or {}).items()}
        weight_overrides = {k.strip().upper(): float(v) for k, v in (weight_overrides or {}).items()}
        lev_reg = load_leveraged_etf_registry()

        # Gather all tickers involved (current + hypothetical buys)
        current_shares: dict[str, float] = {p.ticker.upper(): float(p.quantity) for p in snap.positions}
        sectors_map: dict[str, str] = {
            p.ticker.upper(): (p.sector or lev_reg.get(p.ticker.upper(), {}).get("sector") or "Unclassified")
            for p in snap.positions
        }
        all_tickers = list(
            dict.fromkeys(["SPY", *current_shares.keys(), *share_deltas.keys(), *weight_overrides.keys()])
        )

        if price_panel_override is not None:
            price_panel = price_panel_override.copy()
        else:
            price_panel, _ = self.market_data.get_price_dataframe(all_tickers, lookback_days=300, db=db)

        prices_map: dict[str, float] = {}
        for p in snap.positions:
            if p.current_price:
                prices_map[p.ticker.upper()] = float(p.current_price)
        for col in price_panel.columns:
            s = price_panel[col].dropna()
            if not s.empty:
                prices_map[str(col).upper()] = float(s.iloc[-1])

        for t in set(share_deltas) | set(weight_overrides):
            if t not in sectors_map:
                sectors_map[t] = lev_reg.get(t, {}).get("sector") or "Unclassified"

        lev_mults = {t: float(lev_reg.get(t, {}).get("multiple", 1.0)) for t in all_tickers}
        inv_flags = {t: bool(lev_reg.get(t, {}).get("inverse_flag", False)) for t in all_tickers}

        # 1. BEFORE state
        before_mv = sum(current_shares[t] * prices_map.get(t, 0.0) for t in current_shares)
        before_cash = float(snap.cash_balance)
        before_equity = before_cash + before_mv
        before_weights = (
            {t: (current_shares[t] * prices_map.get(t, 0.0)) / before_equity for t in current_shares}
            if before_equity > 0
            else {}
        )
        before_cash_ratio = (before_cash / before_equity) if before_equity > 0 else 1.0

        before_risk = self.risk_engine.analyze(
            weights=before_weights,
            price_panel=price_panel,
            total_equity=before_equity,
            cash_ratio=before_cash_ratio,
            sectors=sectors_map,
            leveraged_multiples=lev_mults,
            inverse_flags=inv_flags,
        )

        # 2. Apply trades / cash delta / weight overrides -> AFTER shares & cash
        warnings: list[str] = []
        after_shares = dict(current_shares)
        after_cash = before_cash + float(cash_delta)

        if weight_overrides:
            # Convert target weights directly into hypothetical shares around before_equity + cash_delta
            base_eq = max(0.0, before_equity + float(cash_delta))
            sum_w = sum(max(0.0, w) for w in weight_overrides.values())
            if sum_w > 1.0:
                warnings.append("Requested weight overrides exceed 100%; normalizing to 100%.")
                weight_overrides = {k: max(0.0, v) / sum_w for k, v in weight_overrides.items()}
                sum_w = 1.0
            after_shares = {}
            for t, w in weight_overrides.items():
                px = prices_map.get(t, 0.0)
                if px > 0 and w > 0:
                    after_shares[t] = round((w * base_eq) / px, 4)
            after_cash = max(0.0, base_eq * (1.0 - sum_w))
        else:
            for t, delta in share_deltas.items():
                px = prices_map.get(t, 0.0)
                if px <= 0:
                    warnings.append(f"Missing price for {t}; skipped trade delta.")
                    continue
                new_q = after_shares.get(t, 0.0) + delta
                if new_q < 0:
                    warnings.append(f"Cannot sell more {t} than held; clamped to 0 shares.")
                    delta = -after_shares.get(t, 0.0)
                    new_q = 0.0
                after_cash -= delta * px
                if new_q > 0:
                    after_shares[t] = new_q
                else:
                    after_shares.pop(t, None)

        if after_cash < 0:
            warnings.append(
                f"Hypothetical trades leave negative cash (${after_cash:,.2f}); insufficient cash to execute as specified."
            )

        # 3. Apply market / sector / leveraged vol-chop shocks to AFTER equity
        after_positions_mv = 0.0
        stressed_positions_mv = 0.0
        for t, qty in after_shares.items():
            px = prices_map.get(t, 0.0)
            mv = qty * px
            after_positions_mv += mv

            # Compute shock impact per position
            mult = lev_mults.get(t, 1.0)
            shock_r = float(np.clip(market_shock_pct * mult, -0.95, 3.0))
            if sector_shock_name and sectors_map.get(t, "").lower() == sector_shock_name.lower():
                shock_r += float(np.clip(sector_shock_pct * mult, -0.95, 3.0))
            if abs(mult) > 1.0 and leveraged_vol_multiplier > 1.0:
                daily_sig = 0.015 * leveraged_vol_multiplier
                rng = np.random.default_rng(17)
                path = rng.normal(0.0, daily_sig, size=max(5, leveraged_chop_days))
                path = path - np.mean(path)
                shock_r += self.risk_engine.simulate_leveraged_etf_path_decay(path, mult)

            shock_r = float(np.clip(shock_r, -0.95, 3.0))
            stressed_positions_mv += mv * (1.0 + shock_r)

        after_equity = after_cash + after_positions_mv
        stressed_equity = after_cash + stressed_positions_mv
        shock_pnl = stressed_equity - after_equity

        after_weights = (
            {t: (after_shares[t] * prices_map.get(t, 0.0)) / after_equity for t in after_shares}
            if after_equity > 0
            else {}
        )
        after_cash_ratio = (after_cash / after_equity) if after_equity > 0 else 1.0

        after_risk = self.risk_engine.analyze(
            weights=after_weights,
            price_panel=price_panel,
            total_equity=max(after_equity, 1.0),
            cash_ratio=after_cash_ratio,
            sectors=sectors_map,
            leveraged_multiples=lev_mults,
            inverse_flags=inv_flags,
        )

        return {
            "account_id": account_id,
            "before": {
                "total_equity": round(before_equity, 2),
                "cash_balance": round(before_cash, 2),
                "cash_ratio": round(before_cash_ratio, 4),
                "weights": {k: round(v, 4) for k, v in before_weights.items()},
                "sector_exposure": before_risk.sector_exposure,
                "volatility_ann": before_risk.historical_volatility_ann,
                "var_95_daily": before_risk.var_95_daily,
                "cvar_95_daily": before_risk.cvar_95_daily,
                "cvar_95_horizon": before_risk.cvar_95_horizon,
                "portfolio_beta": before_risk.portfolio_beta,
                "risk_level": before_risk.risk_level,
                "alerts": before_risk.alerts,
            },
            "after": {
                "total_equity": round(after_equity, 2),
                "cash_balance": round(after_cash, 2),
                "cash_ratio": round(after_cash_ratio, 4),
                "shares": {k: round(v, 4) for k, v in after_shares.items()},
                "weights": {k: round(v, 4) for k, v in after_weights.items()},
                "sector_exposure": after_risk.sector_exposure,
                "volatility_ann": after_risk.historical_volatility_ann,
                "var_95_daily": after_risk.var_95_daily,
                "cvar_95_daily": after_risk.cvar_95_daily,
                "cvar_95_horizon": after_risk.cvar_95_horizon,
                "portfolio_beta": after_risk.portfolio_beta,
                "risk_level": after_risk.risk_level,
                "alerts": after_risk.alerts,
            },
            "scenario_impact": {
                "market_shock_pct": market_shock_pct,
                "sector_shock_name": sector_shock_name,
                "sector_shock_pct": sector_shock_pct,
                "leveraged_vol_multiplier": leveraged_vol_multiplier,
                "stressed_total_equity": round(stressed_equity, 2),
                "estimated_shock_pnl": round(shock_pnl, 2),
                "estimated_shock_return": round(shock_pnl / after_equity, 4) if after_equity > 0 else 0.0,
            },
            "warnings": warnings,
        }
