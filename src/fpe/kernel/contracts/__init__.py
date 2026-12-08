"""Kernel contracts: types shared by every decision mode.

Mode-specific data shapes live in their owning pack, not here — the kernel
must stay decision-model agnostic. See docs/architecture/target-system.md
section 9 and implementation-plan.md W-P0-1 (packs/strategy_budget_v1/types.py
holds that mode's own dataset and solution types).
"""

from __future__ import annotations

from fpe.kernel.contracts.common import (
    AuditResult,
    DecisionLevel,
    DecisionSolution,
    Diagnostic,
    FileReference,
    RunContext,
    RunStatus,
    Severity,
    ValidationResult,
)
from fpe.kernel.contracts.cost import CostModelSnapshot, SymbolCostParams
from fpe.kernel.contracts.evidence import EvidenceRecord
from fpe.kernel.contracts.execution import ExecutionBundleRef, ExecutionEvent, ExecutionEventType
from fpe.kernel.contracts.market import IndicatorEstimate, MarketStateSnapshot
from fpe.kernel.contracts.portfolio import Holding, PendingOrder, PortfolioState
from fpe.kernel.contracts.restrictions import SymbolRestriction, TradingRestrictions
from fpe.kernel.contracts.risk import RiskModelSnapshot
from fpe.kernel.contracts.strategy import (
    ApprovedBounds,
    StrategyContextEntry,
    StrategyReleaseEntry,
    StrategyReleaseSet,
    StrategyRuntimeContext,
    ThresholdCondition,
)

__all__ = [
    "ApprovedBounds",
    "AuditResult",
    "CostModelSnapshot",
    "DecisionLevel",
    "DecisionSolution",
    "Diagnostic",
    "EvidenceRecord",
    "ExecutionBundleRef",
    "ExecutionEvent",
    "ExecutionEventType",
    "FileReference",
    "Holding",
    "IndicatorEstimate",
    "MarketStateSnapshot",
    "PendingOrder",
    "PortfolioState",
    "RiskModelSnapshot",
    "RunContext",
    "RunStatus",
    "Severity",
    "StrategyContextEntry",
    "StrategyReleaseEntry",
    "StrategyReleaseSet",
    "StrategyRuntimeContext",
    "SymbolCostParams",
    "SymbolRestriction",
    "ThresholdCondition",
    "TradingRestrictions",
    "ValidationResult",
]

