from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from fpe.kernel.contracts.execution import ExecutionEvent, ExecutionEventType


@dataclass(frozen=True)
class SlippageObservation:
    """Positive slippage_bps always means unfavorable execution (paid more
    on a buy, received less on a sell) relative to the price known at
    decision time — the sign convention is cost-oriented, not
    direction-oriented, so callers never need to branch on side to
    interpret it."""

    symbol: str
    side: str
    decision_price: float
    fill_price: float
    slippage_bps: float


def compute_slippage(
    events: tuple[ExecutionEvent, ...], decision_prices: Mapping[str, float]
) -> tuple[SlippageObservation, ...]:
    observations = []
    for event in events:
        if event.event_type not in (ExecutionEventType.FILLED, ExecutionEventType.PARTIALLY_FILLED):
            continue
        decision_price = decision_prices.get(event.symbol)
        if decision_price is None:
            decision_price = event.arrival_price
        if (
            decision_price is None
            or not math.isfinite(decision_price)
            or decision_price <= 0
            or event.price is None
            or not math.isfinite(event.price)
        ):
            continue
        if event.side == "BUY":
            slippage_bps = (event.price - decision_price) / decision_price * 1e4
        else:
            slippage_bps = (decision_price - event.price) / decision_price * 1e4
        observations.append(
            SlippageObservation(
                symbol=event.symbol,
                side=event.side,
                decision_price=decision_price,
                fill_price=event.price,
                slippage_bps=slippage_bps,
            )
        )
    return tuple(observations)
