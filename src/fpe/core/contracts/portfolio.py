from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from fpe.core.errors import ContractError


@dataclass(frozen=True)
class Holding:
    symbol: str
    quantity: float
    sellable_quantity: float
    price: float
    asset_class: str = "EQUITY"
    currency: str = "CNY"
    multiplier: float = 1.0
    allow_short: bool = False

    def __post_init__(self) -> None:
        for fname, val in (
            ("quantity", self.quantity),
            ("sellable_quantity", self.sellable_quantity),
            ("price", self.price),
            ("multiplier", self.multiplier),
        ):
            if not math.isfinite(val):
                raise ContractError(f"Holding.{fname} must be finite for {self.symbol}")
        if not self.allow_short and self.quantity < 0:
            raise ContractError(f"Holding.quantity must be non-negative for {self.symbol}")
        if self.quantity >= 0 and not 0.0 <= self.sellable_quantity <= self.quantity + 1e-9:
            raise ContractError(f"Holding.sellable_quantity out of range for {self.symbol}")
        if self.price <= 0:
            raise ContractError(f"Holding.price must be positive for {self.symbol}")
        if self.multiplier <= 0:
            raise ContractError(f"Holding.multiplier must be positive for {self.symbol}")


@dataclass(frozen=True)
class PendingOrder:
    symbol: str
    side: str
    remaining_quantity: float
    order_id: str | None = None
    reference_price: float | None = None

    def __post_init__(self) -> None:
        if self.side not in ("BUY", "SELL"):
            raise ContractError(f"PendingOrder.side must be BUY or SELL, got {self.side}")
        if not math.isfinite(self.remaining_quantity) or self.remaining_quantity <= 0:
            raise ContractError("PendingOrder.remaining_quantity must be finite and positive")
        if self.reference_price is not None and (
            not math.isfinite(self.reference_price) or self.reference_price <= 0
        ):
            raise ContractError("PendingOrder.reference_price must be finite and positive")

    @property
    def signed_quantity(self) -> float:
        return self.remaining_quantity if self.side == "BUY" else -self.remaining_quantity


@dataclass(frozen=True)
class PortfolioState:
    as_of: datetime
    known_at: datetime
    nav: float
    cash: float
    holdings: Mapping[str, Holding] = field(default_factory=dict)
    pending_orders: tuple[PendingOrder, ...] = ()
    mark_prices: Mapping[str, float] = field(default_factory=dict)
    account_id: str = "default"
    base_currency: str = "CNY"
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None or self.known_at.tzinfo is None:
            raise ContractError("PortfolioState.as_of and known_at must include a timezone")
        if not math.isfinite(self.nav) or self.nav <= 0:
            raise ContractError("PortfolioState.nav must be finite and positive")
        if not math.isfinite(self.cash):
            raise ContractError("PortfolioState.cash must be finite")
        for sym, px in self.mark_prices.items():
            if not math.isfinite(px) or px <= 0:
                raise ContractError(f"PortfolioState.mark_prices[{sym}] must be finite and positive")

    def _pending_net_quantity(self, symbol: str) -> float:
        return sum(order.signed_quantity for order in self.pending_orders if order.symbol == symbol)

    def actual_weight(self, symbol: str) -> float:
        """Weight from real, settled holdings only — excludes unfilled orders."""
        holding = self.holdings.get(symbol)
        if holding is None:
            return 0.0
        return holding.quantity * holding.price * holding.multiplier / self.nav

    def effective_weight(self, symbol: str) -> float:
        """actual_weight plus the net effect of unfilled pending orders.

        This — not actual_weight — is what "current position" must mean to
        an optimizer: an outstanding buy order that has not yet filled is
        already claiming that exposure, and treating it as absent would
        double the position once it fills (implementation-plan.md W-P3-1)."""
        holding = self.holdings.get(symbol)
        multiplier = holding.multiplier if holding is not None else 1.0
        price = holding.price if holding is not None else self.mark_prices.get(symbol)
        if price is None:
            priced_qty = 0.0
            priced_notional = 0.0
            for order in self.pending_orders:
                if order.symbol == symbol and order.reference_price is not None:
                    priced_qty += order.remaining_quantity
                    priced_notional += order.remaining_quantity * order.reference_price
            if priced_qty > 0.0:
                price = priced_notional / priced_qty
        quantity = holding.quantity if holding is not None else 0.0
        pending = self._pending_net_quantity(symbol)
        if price is None:
            if pending == 0.0:
                return 0.0
            raise ContractError(f"pending orders exist for {symbol} with no price to value them")
        if price <= 0:
            raise ContractError(f"valuation price must be positive for {symbol}")
        return (quantity + pending) * price * multiplier / self.nav

    def sellable_weight(self, symbol: str) -> float:
        holding = self.holdings.get(symbol)
        if holding is None:
            return 0.0
        return holding.sellable_quantity * holding.price * holding.multiplier / self.nav

    def frozen_weight(self, symbol: str) -> float:
        """The T+1/lockup-frozen portion: held but not currently sellable."""
        holding = self.holdings.get(symbol)
        if holding is None:
            return 0.0
        return (
            max(0.0, holding.quantity - holding.sellable_quantity)
            * holding.price
            * holding.multiplier
            / self.nav
        )

    def effective_sellable_weight(self, symbol: str) -> float:
        """Maximum additional weight reduction achievable from effective_weight
        without violating T+1 / lockup frozen shares.

        - Pending SELL orders consume existing sellable shares (reducing
          remaining sellable capacity).
        - Pending BUY orders can be cancelled to reduce effective_weight,
          without unlocking T+1-frozen shares.
        """
        holding = self.holdings.get(symbol)
        multiplier = holding.multiplier if holding is not None else 1.0
        frozen = self.frozen_weight(symbol)
        eff = self.effective_weight(symbol)
        if holding is None and eff > 0.0:
            return eff
        if holding is not None and multiplier != 1.0:
            return max(0.0, eff - frozen)
        return max(0.0, eff - frozen)
