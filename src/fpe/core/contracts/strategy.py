from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping

from fpe.core.errors import ContractError
from fpe.core.numerics import require_finite_float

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
    max_gross_capacity: float | None = None
    base_currency: str = "CNY"
    max_adv_fraction: float | None = None
    min_applicability: float = 0.0
    max_applicability: float = 1.0

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.min_applicability)
            and math.isfinite(self.max_applicability)
            and 0.0 <= self.min_applicability <= self.max_applicability <= 1.0
        ):
            raise ContractError(
                "approved_bounds requires finite 0 <= min_applicability <= max_applicability <= 1"
            )
        for name, value in (
            ("max_portfolio_weight", self.max_portfolio_weight),
            ("max_gross_capacity_cny", self.max_gross_capacity_cny),
            ("max_gross_capacity", self.max_gross_capacity),
            ("max_adv_fraction", self.max_adv_fraction),
        ):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ContractError(f"approved_bounds.{name} must be finite and non-negative")

    def clamp_applicability(self, value: float) -> float:
        parsed = require_finite_float(value, field="ApprovedBounds.applicability")
        return min(max(parsed, self.min_applicability), self.max_applicability)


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
        if not math.isfinite(self.threshold):
            raise ContractError("ThresholdCondition.threshold must be finite")

    def triggered(self, observed: float) -> bool:
        value = require_finite_float(observed, field=f"ThresholdCondition({self.metric}).observed")
        if self.operator == "lt":
            return value < self.threshold
        if self.operator == "lte":
            return value <= self.threshold
        if self.operator == "gt":
            return value > self.threshold
        if self.operator == "gte":
            return value >= self.threshold
        return value == self.threshold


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
    expires_at: datetime | None = None
    approved_presets: tuple[str, ...] = ()
    weights_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.approval_state not in _ALLOWED_APPROVAL_STATES:
            raise ContractError(f"unsupported approval_state: {self.approval_state}")
        if self.approved_at.tzinfo is None:
            raise ContractError("StrategyReleaseEntry.approved_at must include a timezone")
        if self.expires_at is not None and self.expires_at.tzinfo is None:
            raise ContractError("StrategyReleaseEntry.expires_at must include a timezone")

    @property
    def is_runnable(self) -> bool:
        """FPE may consume this strategy at all. ACTIVE and PAPER are
        runnable (PAPER at zero real capital, still usable for Shadow
        comparison); everything else is not — most importantly SUSPENDED
        and RETIRED, which FPE can never override back to runnable."""
        return self.approval_state in ("ACTIVE", "PAPER")

    def is_expired_at(self, ref_time: datetime) -> bool:
        """Return True if upstream admission passport TTL has expired at ref_time."""
        return self.expires_at is not None and self.expires_at < ref_time


@dataclass(frozen=True)
class StrategyReleaseSet:
    schema_version: str
    source_id: str
    source_version: str
    known_at: datetime
    releases: Mapping[str, StrategyReleaseEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.known_at.tzinfo is None:
            raise ContractError("StrategyReleaseSet.known_at must include a timezone")

    def runnable_ids(self) -> tuple[str, ...]:
        return tuple(sorted(sid for sid, entry in self.releases.items() if entry.is_runnable))


@dataclass(frozen=True)
class StrategyContextEntry:
    """Point-in-time runtime applicability and realization degradation for one
    strategy in STRATEGY_BUDGET (Scheme A). Both signals can only reduce a
    strategy's effective budget cap; they never raise it above approved limits."""

    strategy_id: str
    regime_multiplier: float = 1.0
    degradation_score: float = 0.0
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.strategy_id:
            raise ContractError("StrategyContextEntry.strategy_id must be non-empty")
        for name, value in (
            ("regime_multiplier", self.regime_multiplier),
            ("degradation_score", self.degradation_score),
        ):
            if not (0.0 <= value <= 1.0):
                raise ContractError(f"StrategyContextEntry.{name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class StrategyRuntimeContext:
    """Immutable, point-in-time context snapshot feeding market-regime
    applicability and realized-performance degradation into STRATEGY_BUDGET."""

    schema_version: str
    source_id: str
    source_version: str
    as_of: datetime
    known_at: datetime
    valid_until: datetime | None = None
    regime_id: str | None = None
    regime_confidence: float | None = None
    strategies: Mapping[str, StrategyContextEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != "strategy_runtime_context/1.0":
            raise ContractError(
                f"unsupported strategy runtime context schema: {self.schema_version}; "
                "expected strategy_runtime_context/1.0"
            )
        if not self.source_id or not self.source_version:
            raise ContractError("StrategyRuntimeContext requires non-empty source_id and source_version")
        if self.as_of.tzinfo is None or self.known_at.tzinfo is None:
            raise ContractError("StrategyRuntimeContext.as_of and known_at must include a timezone")
        if self.valid_until is not None and self.valid_until.tzinfo is None:
            raise ContractError("StrategyRuntimeContext.valid_until must include a timezone")
        if self.regime_confidence is not None and not (0.0 <= self.regime_confidence <= 1.0):
            raise ContractError(
                f"StrategyRuntimeContext.regime_confidence must be in [0, 1], got {self.regime_confidence}"
            )
