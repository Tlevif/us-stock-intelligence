"""Quantitative modeling core: factors, forecasting, regime, risk, optimization, backtesting."""

from backend.quant.backtest import BacktestResult, StrategyBacktester
from backend.quant.factors import (
    ETFScoreResult,
    ETFScoringModel,
    FactorScoreResult,
    OOSFactorValidationResult,
    StockFactorModel,
    validate_factor_weights_oos,
)
from backend.quant.forecasting import (
    HorizonForecast,
    OOSForecastMetrics,
    ReturnForecastEngine,
    RollingForecastValidator,
)
from backend.quant.model_registry import ModelRegistryService
from backend.quant.optimizer import (
    BenchmarkPortfolioMetrics,
    CVaRPortfolioOptimizer,
    OptimizationConstraints,
    OptimizationResult,
    TradeOrder,
)
from backend.quant.regime import (
    GaussianHMMRegimeComparator,
    HMMComparisonResult,
    RegimeAssessment,
    RuleBasedRegimeEngine,
)
from backend.quant.risk import PortfolioRiskEngine, PortfolioRiskReport, StressScenarioResult

__all__ = [
    "BacktestResult",
    "BenchmarkPortfolioMetrics",
    "CVaRPortfolioOptimizer",
    "ETFScoreResult",
    "ETFScoringModel",
    "FactorScoreResult",
    "GaussianHMMRegimeComparator",
    "HMMComparisonResult",
    "HorizonForecast",
    "ModelRegistryService",
    "OOSFactorValidationResult",
    "OOSForecastMetrics",
    "OptimizationConstraints",
    "OptimizationResult",
    "PortfolioRiskEngine",
    "PortfolioRiskReport",
    "RegimeAssessment",
    "ReturnForecastEngine",
    "RollingForecastValidator",
    "RuleBasedRegimeEngine",
    "StockFactorModel",
    "StrategyBacktester",
    "StressScenarioResult",
    "TradeOrder",
    "validate_factor_weights_oos",
]
