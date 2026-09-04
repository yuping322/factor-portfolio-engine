from __future__ import annotations

from typing import Mapping

from fpe.kernel.contracts import PortfolioState
from fpe.packs.stock_target_v1.types import CancelSuggestion


def suggest_cancellations(
    portfolio_state: PortfolioState, target_deltas: Mapping[str, float]
) -> tuple[CancelSuggestion, ...]:
    """A pending order whose direction opposes the newly computed target
    delta is flagged for cancellation rather than left to be offset by a
    fresh order in the opposite direction (implementation-plan.md W-P3-10):
    SAA decides whether to actually cancel; FPE only surfaces the conflict.
    """
    suggestions = []
    for order in portfolio_state.pending_orders:
        delta = target_deltas.get(order.symbol, 0.0)
        if order.side == "BUY" and delta < 0:
            suggestions.append(
                CancelSuggestion(symbol=order.symbol, side="BUY", reason="PENDING_ORDER_OPPOSES_NEW_TARGET")
            )
        elif order.side == "SELL" and delta > 0:
            suggestions.append(
                CancelSuggestion(symbol=order.symbol, side="SELL", reason="PENDING_ORDER_OPPOSES_NEW_TARGET")
            )
    return tuple(suggestions)
