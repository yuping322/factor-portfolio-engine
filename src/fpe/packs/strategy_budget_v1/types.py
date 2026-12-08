from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from fpe.kernel.contracts import Diagnostic, RunStatus


@dataclass(frozen=True)
class RoleEvidence:
    """Admission evidence in the short-alpha-admission (SAA) role_evidence
    contract. Specific to the current STRATEGY_BUDGET/SAA integration; P1
    introduces StrategyRelease as its governance-owned successor with a
    migration adapter (see implementation-plan.md W-P1-7)."""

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
    style_groups: tuple[str, ...] = ()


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
class ShortAlphaStrategyInputs:
    """Composite payload for the legacy short-alpha input: a StrategyDataset
    ready for optimization plus the SAA base_profile template the output
    adapter needs. The three backing files (PnL bundle, role_evidence,
    base_profile) are always loaded and validated together in 0.1.0's
    STRATEGY_BUDGET semantics, so they are exposed as one named RunSpec
    input rather than force-split into independent generic snapshots; P1's
    StrategyRelease/AlphaSnapshot providers supersede this. Defined here
    (not in the provider module) so the Pack depends only on its own types
    package, never on fpe.providers."""

    dataset: StrategyDataset
    base_profile: Mapping[str, Any]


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
    """Implements the kernel's DecisionSolution structural protocol.

    ``allocation`` values on each row are expected to already be quantized
    to the Policy's declared decision precision by the caller (the Pack's
    optimize()), since quantization is part of the published decision, not
    a display-layer concern applied later.
    """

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

    def authoritative_payload(self) -> dict[str, Any]:
        """Only what is hashed into decision_sha256: the target itself,
        never solver internals (iteration counts, messages, timings)."""
        return {
            "status": self.status.value,
            "allocations": [row.to_dict() for row in self.allocations],
            "cash_weight": self.cash_weight,
        }

    def diagnostic_payload(self) -> dict[str, Any]:
        return {
            "expected_daily_return": self.expected_daily_return,
            "expected_annual_return": self.expected_annual_return,
            "predicted_annual_volatility": self.predicted_annual_volatility,
            "predicted_daily_cvar": self.predicted_daily_cvar,
            "objective_value": self.objective_value,
            "solver_metadata": dict(self.solver_metadata),
            "audit": dict(self.audit),
            "diagnostics": [item.to_dict() for item in self.diagnostics],
        }

    def decision_payload(self) -> dict[str, Any]:
        return {**self.authoritative_payload(), **self.diagnostic_payload()}
