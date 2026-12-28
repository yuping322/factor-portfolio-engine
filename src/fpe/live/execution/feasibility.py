from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from fpe.core.errors import ContractError

_ALLOWED_PROJECTION_OBJECTIVES = ("MINIMIZE_DEVIATION_FROM_TARGET",)


@dataclass(frozen=True)
class FeasibleTargetRow:
    """One symbol's entry in SAA's feasibility-constrained projection of an
    FPE target (ADR-0001 section 2): SAA may apply single-name, sector,
    gross, tradability, T+1 and lot-size constraints, but the projection's
    own objective must be exactly one of the allowed forms below — never a
    re-optimization carrying Alpha, expected return, or risk-adjusted-return
    views. That distinction is what keeps this a deterministic feasibility
    projection rather than a second STOCK_TARGET decision."""

    symbol: str
    feasible_weight: float
    reason_code: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.feasible_weight) or self.feasible_weight < 0.0:
            raise ContractError(
                f"FeasibleTargetRow.feasible_weight must be finite and non-negative for {self.symbol}"
            )


@dataclass(frozen=True)
class FeasibleTarget:
    portfolio_release_id: str
    projection_objective: str
    rows: Mapping[str, FeasibleTargetRow]

    def __post_init__(self) -> None:
        if self.projection_objective not in _ALLOWED_PROJECTION_OBJECTIVES:
            raise ContractError(
                f"unsupported feasibility projection objective: {self.projection_objective!r}. "
                f"Allowed: {_ALLOWED_PROJECTION_OBJECTIVES}. A different objective would mean SAA is "
                f"re-optimizing rather than projecting, which ADR-0001 section 2 forbids."
            )

    def weights(self) -> dict[str, float]:
        return {symbol: row.feasible_weight for symbol, row in self.rows.items()}
