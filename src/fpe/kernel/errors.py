from __future__ import annotations


class FpeError(Exception):
    """Base class for stable, user-visible engine failures."""

    code = "FPE_ERROR"


class ContractError(FpeError):
    code = "CONTRACT_ERROR"


class TemporalError(FpeError):
    code = "TEMPORAL_ERROR"


class PolicyError(FpeError):
    code = "POLICY_ERROR"


class DataBlocked(FpeError):
    code = "DATA_BLOCKED"


class ModelBlocked(FpeError):
    code = "MODEL_BLOCKED"


class Infeasible(FpeError):
    code = "INFEASIBLE"


class SolverFailure(FpeError):
    code = "SOLVER_FAILED"


class AuditFailure(FpeError):
    code = "AUDIT_FAILED"


class InfrastructureError(FpeError):
    code = "INFRASTRUCTURE_ERROR"


class NotImplementedMode(FpeError):
    code = "NOT_IMPLEMENTED_MODE"


class EvidenceInsufficient(FpeError):
    """Raised by a P6-and-beyond capability (multi-period control, fill
    probability models, intraday replanning) when no EvidenceRecord — or
    an insufficient one — was supplied. ADR-0002 section 6 and
    target-system.md section 12 (P6) gate these capabilities on evidence
    from stable Paper/production data that a capability itself cannot
    generate; this is a distinct error from ModelBlocked so that "missing
    approved evidence" is never confused with an ordinary input/capacity
    problem."""

    code = "EVIDENCE_INSUFFICIENT"
