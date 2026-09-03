from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from fpe.kernel.contracts import Diagnostic, RunStatus


@dataclass(frozen=True)
class StockTargetRow:
    symbol: str
    target_weight: float
    current_weight: float
    delta_weight: float
    reason: str
    below_min_lot: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "target_weight": self.target_weight,
            "current_weight": self.current_weight,
            "delta_weight": self.delta_weight,
            "reason": self.reason,
            "below_min_lot": self.below_min_lot,
        }


@dataclass(frozen=True)
class CancelSuggestion:
    """A pending order that opposes the new target and should be cancelled
    rather than hedged with a new order in the opposite direction
    (implementation-plan.md W-P3-10)."""

    symbol: str
    side: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"symbol": self.symbol, "side": self.side, "reason": self.reason}


@dataclass(frozen=True)
class StockTargetSolution:
    status: RunStatus
    rows: tuple[StockTargetRow, ...]
    cancel_suggestions: tuple[CancelSuggestion, ...]
    cash_weight: float
    expected_alpha: float
    predicted_risk: float
    predicted_cost: float
    objective_value: float
    solver_metadata: Mapping[str, Any]
    audit: Mapping[str, Any]
    diagnostics: tuple[Diagnostic, ...] = field(default_factory=tuple)

    def authoritative_payload(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "rows": [row.to_dict() for row in self.rows],
            "cancel_suggestions": [c.to_dict() for c in self.cancel_suggestions],
            "cash_weight": self.cash_weight,
        }

    def diagnostic_payload(self) -> dict[str, Any]:
        return {
            "expected_alpha": self.expected_alpha,
            "predicted_risk": self.predicted_risk,
            "predicted_cost": self.predicted_cost,
            "objective_value": self.objective_value,
            "solver_metadata": dict(self.solver_metadata),
            "audit": dict(self.audit),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def decision_payload(self) -> dict[str, Any]:
        return {**self.authoritative_payload(), **self.diagnostic_payload()}
