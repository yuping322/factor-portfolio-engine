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

