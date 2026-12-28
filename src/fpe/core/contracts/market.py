from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from fpe.core.errors import ContractError


@dataclass(frozen=True)
class IndicatorEstimate:
    """A single market-state indicator value with its own uncertainty.
    target-system.md section 4.3 requires every indicator to carry
    uncertainty explicitly: when a driver cannot be identified confidently,
    the correct action is to shrink forecasts or reduce risk, not to force
    a point estimate as if it were certain."""

    value: float
    uncertainty: float
    sample_size: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ContractError("IndicatorEstimate.value must be finite")
        if not math.isfinite(self.uncertainty) or self.uncertainty < 0:
            raise ContractError("IndicatorEstimate.uncertainty must be finite and non-negative")
        if self.sample_size < 0:
            raise ContractError("IndicatorEstimate.sample_size must be non-negative")


@dataclass(frozen=True)
class MarketStateSnapshot:
    """The six continuous indicators target-system.md section 4.3 allows
    (deliberately not a large hand-authored regime taxonomy)."""

    as_of: datetime
    known_at: datetime
    trend_strength: IndicatorEstimate
    volatility: IndicatorEstimate
    liquidity: IndicatorEstimate
    correlation: IndicatorEstimate
    breadth: IndicatorEstimate
    crowding: IndicatorEstimate

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None or self.known_at.tzinfo is None:
            raise ContractError("MarketStateSnapshot.as_of and known_at must include a timezone")
