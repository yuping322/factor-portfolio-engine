"""Versioned business capability packs, and the module-level capability
registry singleton every application-layer caller resolves models from."""

from __future__ import annotations

from fpe.kernel.registry import CapabilityManifest, CapabilityRegistry
from fpe.packs.multi_period_v1 import MultiPeriodStockTargetModel
from fpe.packs.stock_target_v1 import StockTargetModel
from fpe.packs.strategy_budget_v1 import StrategyBudgetModel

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
_registry.register(
    CapabilityManifest(
        plugin_id=MultiPeriodStockTargetModel.plugin_id,
        plugin_version=MultiPeriodStockTargetModel.plugin_version,
        spi_version="1.0",
        capability="DECISION_MODEL",
        deterministic=True,
        decision_level=MultiPeriodStockTargetModel.decision_level,
    ),
    MultiPeriodStockTargetModel,
)
_registry.load_entry_points("models")
_registry.freeze()


def default_registry() -> CapabilityRegistry:
    return _registry
