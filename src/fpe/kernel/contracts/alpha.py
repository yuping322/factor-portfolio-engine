from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Mapping

from fpe.kernel.errors import ContractError

# Sanity ceiling on a *cumulative* horizon return: if a raw expected_return
# exceeds this in magnitude, it is almost certainly a units bug (percent
# instead of fraction, or annualized instead of horizon-cumulative) rather
# than a real forecast. This is deliberately generous, not a risk limit.
_MAX_PLAUSIBLE_HORIZON_RETURN = 0.5


class Horizon(StrEnum):
    D1 = "1D"
    D5 = "5D"
    D20 = "20D"

    @property
    def trading_days(self) -> int:
        return {"1D": 1, "5D": 5, "20D": 20}[self.value]


@dataclass(frozen=True)
class AlphaRow:
    """One (strategy, symbol, horizon) prediction. ``expected_return`` is
    always the *cumulative* return over ``horizon``, in fraction units
    (0.01 == 1%), never annualized and never a raw/uncalibrated model
    score — see AlphaRow.raw_score for that.
    """

    strategy_id: str
    strategy_version: str
    model_sha256: str
    symbol: str
    horizon: Horizon
    expected_return: float
    forecast_std: float
    confidence: float
    decay_half_life_days: float
    max_position_weight: float
    max_adv_fraction: float
    as_of: datetime
    known_at: datetime
    valid_until: datetime | None = None
    raw_score: float | None = None
    horizon_trading_days: float | None = None
    extensions: Mapping[str, Any] = field(default_factory=dict)

    @property
    def effective_horizon_days(self) -> float:
        if self.horizon_trading_days is not None:
            return float(self.horizon_trading_days)
        return float(self.horizon.trading_days)

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None or self.known_at.tzinfo is None:
            raise ContractError("AlphaRow.as_of and known_at must include a timezone")
        if self.valid_until is not None and self.valid_until.tzinfo is None:
            raise ContractError("AlphaRow.valid_until must include a timezone")
        for fname, val in (
            ("expected_return", self.expected_return),
            ("forecast_std", self.forecast_std),
            ("confidence", self.confidence),
            ("decay_half_life_days", self.decay_half_life_days),
            ("max_position_weight", self.max_position_weight),
            ("max_adv_fraction", self.max_adv_fraction),
        ):
            if not math.isfinite(val):
                raise ContractError(f"AlphaRow.{fname} must be finite")
        if self.horizon_trading_days is not None and not math.isfinite(self.horizon_trading_days):
            raise ContractError("AlphaRow.horizon_trading_days must be finite")
        if abs(self.expected_return) > _MAX_PLAUSIBLE_HORIZON_RETURN:
            raise ContractError(
                f"implausible expected_return for {self.strategy_id}/{self.symbol}/{self.horizon.value}: "
                f"{self.expected_return} (check for a units bug: percent vs fraction, or annualized "
                f"vs horizon-cumulative)"
            )
        if self.forecast_std < 0:
            raise ContractError("AlphaRow.forecast_std must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("AlphaRow.confidence must be in [0, 1]")
        if self.decay_half_life_days <= 0:
            raise ContractError("AlphaRow.decay_half_life_days must be positive")
        if self.max_position_weight < 0 or self.max_adv_fraction < 0:
            raise ContractError("AlphaRow capacity fields must be non-negative")
        if self.horizon_trading_days is not None and self.horizon_trading_days <= 0:
            raise ContractError("AlphaRow.horizon_trading_days must be positive")
