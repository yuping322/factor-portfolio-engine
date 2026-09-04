from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping

from fpe.kernel.errors import ContractError

_ALLOWED_APPROVAL_STATES = (
    "DRAFT",
    "RESEARCH_VALIDATED",
    "SHADOW",
    "PAPER",
    "ACTIVE",
    "SUSPENDED",
    "RETIRED",
)
_ALLOWED_CONDITION_OPERATORS = ("lt", "lte", "gt", "gte", "eq")
_ALLOWED_CONDITION_ACTIONS = ("REDUCE", "ZERO")


@dataclass(frozen=True)
class ApprovedBounds:
    """Hard ceilings SAA/governance approved for this strategy. FPE may
    compute a *lower* runtime strength (applicability, P2) but must never
    exceed these regardless of what any downstream computation suggests."""

    max_portfolio_weight: float | None = None
    max_gross_capacity_cny: float | None = None
    max_adv_fraction: float | None = None
    min_applicability: float = 0.0
    max_applicability: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_applicability <= self.max_applicability <= 1.0:
            raise ContractError("approved_bounds requires 0 <= min_applicability <= max_applicability <= 1")
        for name, value in (
            ("max_portfolio_weight", self.max_portfolio_weight),
            ("max_gross_capacity_cny", self.max_gross_capacity_cny),
            ("max_adv_fraction", self.max_adv_fraction),
        ):
            if value is not None and value < 0:
                raise ContractError(f"approved_bounds.{name} must be non-negative")

    def clamp_applicability(self, value: float) -> float:
        return min(max(value, self.min_applicability), self.max_applicability)


@dataclass(frozen=True)
class ThresholdCondition:
    """A degradation or kill condition: when ``metric`` compares to
    ``threshold`` via ``operator``, ``action`` fires. FPE evaluates these
    at runtime to *reduce* strength (REDUCE) or force it to zero (ZERO);
    it never uses a condition to *raise* approval_state or applicability."""

    metric: str
    operator: str
    threshold: float
    action: str

    def __post_init__(self) -> None:
        if self.operator not in _ALLOWED_CONDITION_OPERATORS:
            raise ContractError(f"unsupported condition operator: {self.operator}")
        if self.action not in _ALLOWED_CONDITION_ACTIONS:
            raise ContractError(f"unsupported condition action: {self.action}")

    def triggered(self, observed: float) -> bool:
        if self.operator == "lt":
            return observed < self.threshold
        if self.operator == "lte":
            return observed <= self.threshold
        if self.operator == "gt":
            return observed > self.threshold
        if self.operator == "gte":
            return observed >= self.threshold
        return observed == self.threshold


@dataclass(frozen=True)
class StrategyReleaseEntry:
    strategy_id: str
    strategy_version: str
    model_sha256: str
    approval_state: str
    approved_at: datetime
    approved_horizons: tuple[str, ...]
    qualified_functions: tuple[str, ...]
    implementation_form: str
    approved_bounds: ApprovedBounds
    degradation_conditions: tuple[ThresholdCondition, ...] = ()
    kill_conditions: tuple[ThresholdCondition, ...] = ()
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.approval_state not in _ALLOWED_APPROVAL_STATES:
            raise ContractError(f"unsupported approval_state: {self.approval_state}")
        if self.approved_at.tzinfo is None:
            raise ContractError("StrategyReleaseEntry.approved_at must include a timezone")

    @property
    def is_runnable(self) -> bool:
        """FPE may consume this strategy at all. ACTIVE and PAPER are
        runnable (PAPER at zero real capital, still usable for Shadow
        comparison); everything else is not — most importantly SUSPENDED
        and RETIRED, which FPE can never override back to runnable."""
        return self.approval_state in ("ACTIVE", "PAPER")


@dataclass(frozen=True)
class StrategyReleaseSet:
    schema_version: str
    source_id: str
    source_version: str
    known_at: datetime
    releases: Mapping[str, StrategyReleaseEntry] = field(default_factory=dict)

    def runnable_ids(self) -> tuple[str, ...]:
        return tuple(sorted(sid for sid, entry in self.releases.items() if entry.is_runnable))
