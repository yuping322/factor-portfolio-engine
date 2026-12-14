from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from fpe.core.contracts import AuditResult, DecisionSolution, RunContext, ValidationResult
from fpe.core.decision_spi import DecisionInputs, DecisionModel
from fpe.core.provider_base import InputProvider


@dataclass(frozen=True)
class InputLocator:
    """Transport-agnostic input locator: supports local files, S3/OSS URIs,
    database queries, or in-memory payloads for high-speed backtesting."""

    name: str
    schema_id: str
    provider_id: str
    uri: str | None = None
    payload: Any = None
    sha256: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalProblem:
    """Solver-agnostic convex/mixed-integer optimization problem payload
    decoupling business Packs from CVXPY, CVXPY-DPP, Rust Clarabel, or MOSEK."""

    problem_id: str
    problem_type: str
    data: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EmittedArtifacts:
    """Result returned by an OutputAdapter when exporting a PortfolioRelease."""

    adapter_id: str
    artifact_paths: Mapping[str, Path] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class SolverBackend(Protocol):
    """Stable SPI for numerical solver backends (CVXPY / DPP / Rust Clarabel / MOSEK)."""

    backend_id: str
    supports_power_cone: bool
    supports_integer: bool

    def solve(self, problem: CanonicalProblem, config: Any) -> Any: ...


@runtime_checkable
class OutputAdapter(Protocol):
    """Stable SPI for downstream consumers (SAA / QMT / IBKR / reports)."""

    adapter_id: str
    supported_levels: frozenset[str]

    def emit(
        self,
        release: Mapping[str, Any],
        bundle_dir: Path,
        config: Mapping[str, Any],
    ) -> EmittedArtifacts: ...


@runtime_checkable
class RunStore(Protocol):
    """Stable SPI for atomic RunBundle persistence (local disk / S3 / OSS / PostgreSQL)."""

    store_id: str

    def publish_atomic(self, run_id: str, staging_dir: Path) -> str: ...

    def read_bundle(self, run_id: str) -> Mapping[str, Any]: ...


__all__ = [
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
]
