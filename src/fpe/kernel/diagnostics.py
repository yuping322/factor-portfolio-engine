from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping

from fpe.kernel.contracts import Diagnostic, Severity
from fpe.kernel.errors import PolicyError


class DiagnosticCode(StrEnum):
    """Registered diagnostic codes. Business code must use these, never a raw string,
    so that severity floors and remediation text stay centrally governed."""

    STALE_INPUT = "STALE_INPUT"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    EXECUTION_DIVERGED = "EXECUTION_DIVERGED"
    FUTURE_DATA_REJECTED = "FUTURE_DATA_REJECTED"
    APPLICABILITY_REDUCED = "APPLICABILITY_REDUCED"
    APPLICABILITY_ZERO = "APPLICABILITY_ZERO"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONSTRAINT_BINDING = "CONSTRAINT_BINDING"
    FALLBACK_STAGE_ENTERED = "FALLBACK_STAGE_ENTERED"
    COST_MODEL_EXTRAPOLATED = "COST_MODEL_EXTRAPOLATED"
    ALPHA_EXTRAPOLATED = "ALPHA_EXTRAPOLATED"
    RISK_MODEL_COVERAGE_LOW = "RISK_MODEL_COVERAGE_LOW"
    DATA_QUALITY_WARNING = "DATA_QUALITY_WARNING"
    DATA_QUALITY_BLOCKED = "DATA_QUALITY_BLOCKED"
    FAMILY_CANDIDATE_SOLVER_FAILED = "FAMILY_CANDIDATE_SOLVER_FAILED"
    SOLVER_CROSS_CHECK_MISMATCH = "SOLVER_CROSS_CHECK_MISMATCH"
    PENDING_ORDER_NETTED = "PENDING_ORDER_NETTED"
    STRATEGY_KILLED = "STRATEGY_KILLED"
    STRATEGY_DEGRADED = "STRATEGY_DEGRADED"
    BELOW_MIN_LOT = "BELOW_MIN_LOT"


# Floor severities: a Policy may only raise a code's severity, never lower it below its floor.
_FLOORS: Mapping[DiagnosticCode, Severity] = {
    DiagnosticCode.FUTURE_DATA_REJECTED: Severity.BLOCK,
    DiagnosticCode.EXECUTION_DIVERGED: Severity.WARNING,
    DiagnosticCode.STALE_INPUT: Severity.WARNING,
    DiagnosticCode.APPROVAL_REQUIRED: Severity.WARNING,
    DiagnosticCode.APPLICABILITY_REDUCED: Severity.INFO,
    DiagnosticCode.APPLICABILITY_ZERO: Severity.WARNING,
    DiagnosticCode.INSUFFICIENT_EVIDENCE: Severity.WARNING,
    DiagnosticCode.CONSTRAINT_BINDING: Severity.INFO,
    DiagnosticCode.FALLBACK_STAGE_ENTERED: Severity.WARNING,
    DiagnosticCode.COST_MODEL_EXTRAPOLATED: Severity.WARNING,
    DiagnosticCode.ALPHA_EXTRAPOLATED: Severity.WARNING,
    DiagnosticCode.RISK_MODEL_COVERAGE_LOW: Severity.WARNING,
    DiagnosticCode.DATA_QUALITY_WARNING: Severity.WARNING,
    DiagnosticCode.DATA_QUALITY_BLOCKED: Severity.BLOCK,
    DiagnosticCode.FAMILY_CANDIDATE_SOLVER_FAILED: Severity.WARNING,
    DiagnosticCode.SOLVER_CROSS_CHECK_MISMATCH: Severity.WARNING,
    DiagnosticCode.PENDING_ORDER_NETTED: Severity.INFO,
    DiagnosticCode.STRATEGY_KILLED: Severity.WARNING,
    DiagnosticCode.STRATEGY_DEGRADED: Severity.INFO,
    DiagnosticCode.BELOW_MIN_LOT: Severity.INFO,
}

_SEVERITY_ORDER: Mapping[Severity, int] = {Severity.INFO: 0, Severity.WARNING: 1, Severity.BLOCK: 2}

_REMEDIATION: Mapping[DiagnosticCode, str] = {
    DiagnosticCode.STALE_INPUT: "Refresh the snapshot or widen the Policy staleness grace window explicitly.",
    DiagnosticCode.APPROVAL_REQUIRED: "Route the candidate through governance approval before consumption.",
    DiagnosticCode.EXECUTION_DIVERGED: "Reconcile the affected layer and attach a stable reason code.",
    DiagnosticCode.FUTURE_DATA_REJECTED: "Regenerate the snapshot without observations after known_at_cutoff.",
    DiagnosticCode.APPLICABILITY_REDUCED: "No action required; strength was reduced within approved bounds.",
    DiagnosticCode.APPLICABILITY_ZERO: "Strategy contributes zero this run; review evidence if unexpected.",
    DiagnosticCode.INSUFFICIENT_EVIDENCE: "Increase sample support before raising applicability above the floor.",
    DiagnosticCode.CONSTRAINT_BINDING: "Informational: this constraint is active at the optimum.",
    DiagnosticCode.FALLBACK_STAGE_ENTERED: "Primary stage failed; review solver/audit failure evidence.",
    DiagnosticCode.COST_MODEL_EXTRAPOLATED: "ADV or cost inputs were extrapolated beyond calibrated range.",
    DiagnosticCode.ALPHA_EXTRAPOLATED: "Raw score fell outside the calibration fit interval.",
    DiagnosticCode.RISK_MODEL_COVERAGE_LOW: "Increase risk model coverage or tighten exposure to affected names.",
    DiagnosticCode.DATA_QUALITY_WARNING: "Review the data quality audit for the affected field.",
    DiagnosticCode.DATA_QUALITY_BLOCKED: "Input fails minimum data quality thresholds; run cannot proceed as-is.",
    DiagnosticCode.FAMILY_CANDIDATE_SOLVER_FAILED: "One family candidate failed to solve; others were tried.",
    DiagnosticCode.SOLVER_CROSS_CHECK_MISMATCH: "Two solver backends disagree beyond tolerance; investigate.",
    DiagnosticCode.PENDING_ORDER_NETTED: "An opposing pending order was suggested for cancellation instead of a hedge.",
    DiagnosticCode.STRATEGY_KILLED: "A StrategyRelease kill condition triggered; strategy forced to zero.",
    DiagnosticCode.STRATEGY_DEGRADED: "A StrategyRelease degradation condition triggered; strength reduced.",
    DiagnosticCode.BELOW_MIN_LOT: "Suggested trade is below the minimum tradable unit; execution will drop it.",
}


def make_diagnostic(
    code: DiagnosticCode,
    *,
    component_id: str,
    message: str,
    severity: Severity | None = None,
    evidence_refs: tuple[str, ...] = (),
    overrides: "DiagnosticSeverityOverrides | None" = None,
) -> Diagnostic:
    """Construct a Diagnostic from a registered code, applying the severity
    floor. ``overrides`` is a Policy's compiled DiagnosticSeverityOverrides
    (kernel/policy.py's CompiledPolicy.diagnostic_severity_overrides); when
    given, it replaces the code's hardcoded floor with the Policy-raised one
    (never lower, since DiagnosticSeverityOverrides itself already enforces
    that at compile time)."""
    floor = overrides.resolve(code) if overrides is not None else _FLOORS[code]
    resolved = severity if severity is not None else floor
    if _SEVERITY_ORDER[resolved] < _SEVERITY_ORDER[floor]:
        raise PolicyError(
            f"diagnostic severity for {code.value} may not be lowered below its floor "
            f"{floor.value} (requested {resolved.value})"
        )
    return Diagnostic(
        code=code.value,
        severity=resolved,
        component_id=component_id,
        message=message,
        evidence_refs=evidence_refs,
        remediation=_REMEDIATION.get(code),
    )


@dataclass(frozen=True)
class DiagnosticSeverityOverrides:
    """Policy-declared severity raises. Compiled once per Policy and validated
    against the floor table so a Policy can never silently downgrade a hard code."""

    overrides: Mapping[DiagnosticCode, Severity]

    def __post_init__(self) -> None:
        for code, severity in self.overrides.items():
            floor = _FLOORS[code]
            if _SEVERITY_ORDER[severity] < _SEVERITY_ORDER[floor]:
                raise PolicyError(f"policy may not lower {code.value} below its floor {floor.value}")

    def resolve(self, code: DiagnosticCode) -> Severity:
        return self.overrides.get(code, _FLOORS[code])


def compile_severity_overrides(raw: Mapping[str, str]) -> DiagnosticSeverityOverrides:
    resolved: dict[DiagnosticCode, Severity] = {}
    for key, value in raw.items():
        try:
            code = DiagnosticCode(key)
        except ValueError as exc:
            raise PolicyError(f"unknown diagnostic code in severity overrides: {key}") from exc
        try:
            resolved[code] = Severity(value)
        except ValueError as exc:
            raise PolicyError(f"invalid severity for {key}: {value}") from exc
    return DiagnosticSeverityOverrides(overrides=resolved)
