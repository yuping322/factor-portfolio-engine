from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping

from fpe.kernel.errors import ContractError, TemporalError


class DecisionLevel(StrEnum):
    STRATEGY_BUDGET = "STRATEGY_BUDGET"
    STOCK_TARGET = "STOCK_TARGET"


class RunStatus(StrEnum):
    VALID = "VALID"
    OPTIMAL = "OPTIMAL"
    OPTIMAL_INACCURATE = "OPTIMAL_INACCURATE"
    SOFT_RELAXED = "SOFT_RELAXED"
    ANCHOR_FALLBACK = "ANCHOR_FALLBACK"
    CASH_FALLBACK = "CASH_FALLBACK"
    DATA_BLOCKED = "DATA_BLOCKED"
    MODEL_BLOCKED = "MODEL_BLOCKED"
    INFEASIBLE = "INFEASIBLE"
    SOLVER_FAILED = "SOLVER_FAILED"
    AUDIT_FAILED = "AUDIT_FAILED"
    NO_DECISION = "NO_DECISION"


class Severity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Severity
    component_id: str
    message: str
    evidence_refs: tuple[str, ...] = ()
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "component_id": self.component_id,
            "message": self.message,
            "evidence_refs": list(self.evidence_refs),
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class FileReference:
    path: Path
    expected_sha256: str | None = None


@dataclass(frozen=True)
class RunContext:
    run_id: str
    decision_at: datetime
    known_at_cutoff: datetime
    decision_level: DecisionLevel
    policy_sha256: str
    seed: int
    publish_root: Path

    def __post_init__(self) -> None:
        if not self.run_id or "/" in self.run_id or ".." in self.run_id:
            raise ContractError("run_id must be a non-empty safe path component")
        if self.decision_at.tzinfo is None or self.known_at_cutoff.tzinfo is None:
            raise TemporalError("decision_at and known_at_cutoff must include a timezone")
        if self.known_at_cutoff > self.decision_at:
            raise TemporalError("known_at_cutoff must not be after decision_at")


@dataclass(frozen=True)
class RoleEvidence:
    strategy_id: str
    eligibility_state: str
    intended_functions: tuple[str, ...]
    qualified_functions: tuple[str, ...]
    implementation_form: str
    return_sources: tuple[str, ...]
    evidence_id: str
    logic_status: str
    empirical_status: str
    base_strategy_id: str | None = None
    limits: Mapping[str, float] = field(default_factory=dict)

    @property
    def is_eligible_standalone(self) -> bool:
        return (
            self.eligibility_state == "ELIGIBLE"
            and self.logic_status == "PASS"
            and self.empirical_status == "PASS"
            and bool(self.qualified_functions)
            and self.implementation_form == "STANDALONE"
        )


@dataclass(frozen=True)
class StrategyMetadata:
    strategy_id: str
    version: str
    family_id: str | None
    max_weight: float
    card_sha256: str
    current_weight: float
    role: RoleEvidence


@dataclass(frozen=True)
class StrategyDataset:
    strategy_ids: tuple[str, ...]
    dates: tuple[str, ...]
    returns: Any
    metadata: Mapping[str, StrategyMetadata]
    source_hashes: Mapping[str, str]
    scenario_id: str


@dataclass(frozen=True)
class AllocationRow:
    strategy_id: str
    version: str
    family_id: str | None
    allocation: float
    selected: bool
    qualified_functions: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "version": self.version,
            "family_id": self.family_id,
            "allocation": self.allocation,
            "selected": self.selected,
            "qualified_functions": list(self.qualified_functions),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class StrategyBudgetSolution:
    status: RunStatus
    allocations: tuple[AllocationRow, ...]
    expected_daily_return: float
    expected_annual_return: float
    predicted_annual_volatility: float
    predicted_daily_cvar: float
    cash_weight: float
    objective_value: float
    solver_metadata: Mapping[str, Any]
    audit: Mapping[str, Any]
    diagnostics: tuple[Diagnostic, ...] = ()

    def decision_payload(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "allocations": [row.to_dict() for row in self.allocations],
            "expected_daily_return": self.expected_daily_return,
            "expected_annual_return": self.expected_annual_return,
            "predicted_annual_volatility": self.predicted_annual_volatility,
            "predicted_daily_cvar": self.predicted_daily_cvar,
            "cash_weight": self.cash_weight,
            "objective_value": self.objective_value,
            "solver_metadata": dict(self.solver_metadata),
            "audit": dict(self.audit),
            "diagnostics": [item.to_dict() for item in self.diagnostics],
        }
