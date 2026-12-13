"""Frozen public SPI surface for external adapters, providers, models, solvers, and stores."""

from fpe.spi.discovery import ENTRY_POINT_GROUPS, discover_plugins
from fpe.spi.protocols import (
    AuditResult,
    CanonicalProblem,
    DecisionInputs,
    DecisionModel,
    DecisionSolution,
    EmittedArtifacts,
    InputLocator,
    InputProvider,
    OutputAdapter,
    RunContext,
    RunStore,
    SolverBackend,
    ValidationResult,
)

__all__ = [
    "ENTRY_POINT_GROUPS",
    "AuditResult",
    "CanonicalProblem",
    "DecisionInputs",
    "DecisionModel",
    "DecisionSolution",
    "EmittedArtifacts",
    "InputLocator",
    "InputProvider",
    "OutputAdapter",
    "RunContext",
    "RunStore",
    "SolverBackend",
    "ValidationResult",
    "discover_plugins",
]
