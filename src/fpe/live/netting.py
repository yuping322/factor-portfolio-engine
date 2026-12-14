from __future__ import annotations

from typing import Mapping

from fpe.core.contracts import PortfolioState
from fpe.live.types import CancelSuggestion


def suggest_cancellations(
    portfolio_state: PortfolioState,
    target_deltas: Mapping[str, float],
    *,
    tolerance: float = 1e-9,
) -> tuple[CancelSuggestion, ...]:
    """A pending order whose direction opposes the newly computed target
    delta beyond numerical tolerance is flagged for cancellation rather than
    left to be offset by a fresh order in the opposite direction.
    """
    suggestions = []
    for order in portfolio_state.pending_orders:
        delta = target_deltas.get(order.symbol, 0.0)
        if order.side == "BUY" and delta < -tolerance:
            suggestions.append(
                CancelSuggestion(symbol=order.symbol, side="BUY", reason="PENDING_ORDER_OPPOSES_NEW_TARGET")
            )
        elif order.side == "SELL" and delta > tolerance:
            suggestions.append(
                CancelSuggestion(symbol=order.symbol, side="SELL", reason="PENDING_ORDER_OPPOSES_NEW_TARGET")
            )
    return tuple(suggestions)
