from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from fpe.kernel.errors import ContractError


@dataclass(frozen=True)
class SymbolRestriction:
    symbol: str
    no_buy: bool = False
    no_sell: bool = False
    halted: bool = False
    limit_up: bool = False
    limit_down: bool = False
    borrow_available_qty: float = 0.0
    short_allowed: bool = False
    borrow_rate_annual: float = 0.0
    lot_size: float = 1.0
    min_trade_notional: float = 0.0

    @property
    def buy_allowed(self) -> bool:
        return not (self.no_buy or self.halted or self.limit_up)

    @property
    def sell_allowed(self) -> bool:
        return not (self.no_sell or self.halted or self.limit_down)


@dataclass(frozen=True)
class TradingRestrictions:
    as_of: datetime
    known_at: datetime
    per_symbol: Mapping[str, SymbolRestriction] = field(default_factory=dict)
    max_gross: float = 1.0
    max_net: float = 1.0
    min_cash: float = 0.0
    max_turnover: float = 2.0
    max_participation_rate: float = 0.1
    min_net: float = 0.0
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None or self.known_at.tzinfo is None:
            raise ContractError("TradingRestrictions.as_of and known_at must include a timezone")
        for name, value in (
            ("max_gross", self.max_gross),
            ("max_net", self.max_net),
            ("min_cash", self.min_cash),
            ("max_turnover", self.max_turnover),
            ("max_participation_rate", self.max_participation_rate),
        ):
            if value < 0:
                raise ContractError(f"TradingRestrictions.{name} must be non-negative")

    def for_symbol(self, symbol: str) -> SymbolRestriction:
        return self.per_symbol.get(symbol, SymbolRestriction(symbol=symbol))
