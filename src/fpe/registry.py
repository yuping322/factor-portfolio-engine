"""Central registration of the two independent decision pipelines:
- paper (STRATEGY_BUDGET)
- live  (STOCK_TARGET)

Importing this module registers both decision models and all built-in input
providers, then freezes both registries.
"""

from __future__ import annotations

from fpe.core.provider_base import freeze_providers, load_provider_entry_points, register_provider
from fpe.core.registry import CapabilityManifest, CapabilityRegistry
from fpe.live.model import StockTargetModel
from fpe.live.providers.alpha_parquet import AlphaSnapshotProvider
from fpe.live.providers.cost_linear import CostModelProvider
from fpe.live.providers.portfolio_state import PortfolioStateProvider
from fpe.live.providers.restrictions import TradingRestrictionsProvider
from fpe.live.providers.risk_factor import RiskModelProvider
from fpe.live.providers.strategy_release import StrategyReleaseProvider
from fpe.paper.model import StrategyBudgetModel
from fpe.paper.provider import ShortAlphaStrategyInputsProvider
from fpe.paper.runtime_context import StrategyRuntimeContextProvider

# Paper (STRATEGY_BUDGET) providers
register_provider(ShortAlphaStrategyInputsProvider())
register_provider(StrategyRuntimeContextProvider())

# Live (STOCK_TARGET) providers
register_provider(StrategyReleaseProvider())
register_provider(AlphaSnapshotProvider())
register_provider(PortfolioStateProvider())
register_provider(RiskModelProvider())
register_provider(CostModelProvider())
register_provider(TradingRestrictionsProvider())
load_provider_entry_points()
freeze_providers()

_registry = CapabilityRegistry()
_registry.register(
    CapabilityManifest(
        plugin_id=StrategyBudgetModel.plugin_id,
        plugin_version=StrategyBudgetModel.plugin_version,
        spi_version="1.0",
        capability="DECISION_MODEL",
        deterministic=True,
        decision_level=StrategyBudgetModel.decision_level,
    ),
    StrategyBudgetModel,
)
_registry.register(
    CapabilityManifest(
        plugin_id=StockTargetModel.plugin_id,
        plugin_version=StockTargetModel.plugin_version,
        spi_version="1.0",
        capability="DECISION_MODEL",
        deterministic=True,
        decision_level=StockTargetModel.decision_level,
    ),
    StockTargetModel,
)
_registry.load_entry_points("models")
_registry.freeze()


def default_registry() -> CapabilityRegistry:
    return _registry
