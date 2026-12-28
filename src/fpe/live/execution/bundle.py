from __future__ import annotations

from dataclasses import dataclass

from fpe.core.contracts.execution import ExecutionBundleRef, ExecutionEvent, ExecutionEventType


@dataclass(frozen=True)
class ExecutionBundle:
    """An immutable, append-only record of what happened to one Portfolio
    Release's suggested trades. Never written into the originating Run
    Bundle's directory (implementation-plan.md W-P4-1) — it references the
    Release by id and decision_sha256 only."""

    ref: ExecutionBundleRef
    events: tuple[ExecutionEvent, ...]

    def net_filled_quantity(self) -> dict[str, float]:
        """Replays FILLED/PARTIALLY_FILLED events into net signed quantity
        per symbol. This is the *filled* layer of the four-layer model."""
        positions: dict[str, float] = {}
        for event in self.events:
            if event.event_type not in (ExecutionEventType.FILLED, ExecutionEventType.PARTIALLY_FILLED):
                continue
            signed = event.quantity if event.side == "BUY" else -event.quantity
            positions[event.symbol] = positions.get(event.symbol, 0.0) + signed
        return positions

    def rejected_symbols(self) -> tuple[str, ...]:
        return tuple(sorted({e.symbol for e in self.events if e.event_type == ExecutionEventType.REJECTED}))

    def pending_symbols(self) -> tuple[str, ...]:
        """Symbols with an open (submitted/accepted, not yet terminal) order."""
        terminal = {
            ExecutionEventType.FILLED,
            ExecutionEventType.CANCELLED,
            ExecutionEventType.EXPIRED,
            ExecutionEventType.REJECTED,
        }
        latest: dict[tuple[str, str], ExecutionEventType] = {}
        for event in sorted(self.events, key=lambda e: e.timestamp):
            latest[(event.symbol, event.order_id)] = event.event_type
        return tuple(sorted({symbol for (symbol, _oid), state in latest.items() if state not in terminal}))
