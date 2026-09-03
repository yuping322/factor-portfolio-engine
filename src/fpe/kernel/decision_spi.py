from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, TypeVar, runtime_checkable

from fpe.kernel.contracts import AuditResult, DecisionLevel, DecisionSolution, RunContext, ValidationResult
from fpe.kernel.errors import ContractError
from fpe.kernel.temporal import SnapshotHeader

T = TypeVar("T")


@dataclass(frozen=True)
class DecisionInputs:
    """Named, typed view over a run's loaded inputs.

    The kernel and application layer only ever see names and kinds declared
    by RunSpec; they never need to know a Pack's internal attribute names.
    Packs pull exactly the inputs they declared support for via ``require``/
    ``optional`` and get a clear ContractError, not an AttributeError, when
    something is missing or the wrong shape.
    """

    values: Mapping[str, Any]
    input_headers: Mapping[str, SnapshotHeader] = field(default_factory=dict)

    def require(self, name: str, kind: type[T]) -> T:
        if name not in self.values:
            raise ContractError(f"required input '{name}' was not provided")
        value = self.values[name]
        if not isinstance(value, kind):
            raise ContractError(f"input '{name}' must be {kind.__name__}, got {type(value).__name__}")
        return value

    def optional(self, name: str, kind: type[T]) -> T | None:
        if name not in self.values:
            return None
        return self.require(name, kind)

    def headers(self) -> Mapping[str, SnapshotHeader]:
        return self.input_headers


@runtime_checkable
class DecisionModel(Protocol):
    """Uniform SPI every decision-mode Pack implements.

    Three explicitly separated stages: ``validate_inputs`` is fast and
    model-specific (e.g. "can approved role floors even be met by declared
    capacity"); ``optimize`` produces a candidate solution; ``audit`` is the
    model's own self-check on that candidate. ``audit`` here is distinct
    from the kernel's independent post-solve auditor (kernel/audit or
    audit/constraints.py) which re-parses raw inputs from disk and is the
    actual publish gate — this method is a fast internal sanity check run
    inside the same process as the solver.
    """

    plugin_id: str
    plugin_version: str
    decision_level: DecisionLevel

    def validate_inputs(
        self, context: RunContext, inputs: DecisionInputs, policy: Any
    ) -> ValidationResult: ...

    def optimize(self, context: RunContext, inputs: DecisionInputs, policy: Any) -> DecisionSolution: ...

    def audit(self, solution: DecisionSolution, inputs: DecisionInputs, policy: Any) -> AuditResult: ...
