"""Core contracts shared across decision pipelines."""

from __future__ import annotations

from fpe.core.contracts.common import (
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
from fpe.core.contracts.cost import CostModelSnapshot, SymbolCostParams
from fpe.core.contracts.evidence import EvidenceRecord
from fpe.core.contracts.execution import ExecutionBundleRef, ExecutionEvent, ExecutionEventType
from fpe.core.contracts.market import IndicatorEstimate, MarketStateSnapshot
from fpe.core.contracts.portfolio import Holding, PendingOrder, PortfolioState
from fpe.core.contracts.restrictions import SymbolRestriction, TradingRestrictions
from fpe.core.contracts.risk import RiskModelSnapshot
from fpe.core.contracts.strategy import (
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
    "EvidenceRecord",
    "ExecutionBundleRef",
    "ExecutionEvent",
    "ExecutionEventType",
    "DecisionLevel",
    "DecisionSolution",
    "Diagnostic",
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
