from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from fpe.kernel.errors import ContractError


@dataclass(frozen=True)
class SymbolCostParams:
    spread_bps: float
    impact_coefficient: float
    daily_volatility: float
    adv_currency: float
    impact_exponent: float = 2.0
    borrow_rate_bps: float = 0.0
    min_commission: float = 0.0

    def __post_init__(self) -> None:
        if (
            self.spread_bps < 0
            or self.impact_coefficient < 0
            or self.daily_volatility < 0
            or self.borrow_rate_bps < 0
            or self.min_commission < 0
        ):
            raise ContractError("cost parameters must be non-negative")
        if self.adv_currency <= 0:
            raise ContractError("adv_currency must be positive")
        if self.impact_exponent < 1.0:
            raise ContractError("impact_exponent must be >= 1.0 for convexity")


@dataclass(frozen=True)
class CostModelSnapshot:
    """First-version explainable cost model (implementation-plan.md W-P3-3):
    commission + half-spread (linear in traded value), a sell-side tax, and
    a quadratic participation-based impact term applied per symbol."""

    as_of: datetime
    known_at: datetime
    commission_rate: float
    sell_tax_rate: float
    per_symbol: Mapping[str, SymbolCostParams] = field(default_factory=dict)
    default_params: SymbolCostParams | None = None
    buy_tax_rate: float = 0.0
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None or self.known_at.tzinfo is None:
            raise ContractError("CostModelSnapshot.as_of and known_at must include a timezone")
        if self.commission_rate < 0 or self.sell_tax_rate < 0 or self.buy_tax_rate < 0:
            raise ContractError("commission_rate and tax rates must be non-negative")

    def params_for(self, symbol: str) -> SymbolCostParams:
        params = self.per_symbol.get(symbol, self.default_params)
        if params is None:
            raise ContractError(f"no cost parameters for {symbol} and no default_params set")
        return params
