from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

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
class ValidationResult:
    """Result of DecisionModel.validate_inputs: fast, model-specific input checks
    that run before optimization is attempted."""

    ok: bool
    diagnostics: tuple[Diagnostic, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "diagnostics": [d.to_dict() for d in self.diagnostics]}


@dataclass(frozen=True)
class AuditResult:
    """Result of an audit pass (a model's own self-audit, or the independent
    post-solve auditor). ``violations`` non-empty means the audit failed."""

    status: str
    violations: tuple[str, ...] = ()
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "violations": list(self.violations), "detail": dict(self.detail)}


@runtime_checkable
class DecisionSolution(Protocol):
    """Structural contract every decision-mode solution type must satisfy.

    ``authoritative_payload`` is the narrow, quantized target that enters
    ``decision_sha256`` (weights/trades, decision_level, validity — never
    solver internals). ``diagnostic_payload`` is everything else useful for
    review but excluded from the hash. ``decision_payload`` is the full
    union, used for the human/SAA-facing portfolio_release.json.
    """

    status: RunStatus
    diagnostics: tuple[Diagnostic, ...]

    def authoritative_payload(self) -> dict[str, Any]: ...

    def diagnostic_payload(self) -> dict[str, Any]: ...

    def decision_payload(self) -> dict[str, Any]: ...
