from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from fpe.kernel.errors import ContractError

_ALLOWED_EVENT_TYPES = (
    "SUBMITTED",
    "ACCEPTED",
    "REJECTED",
    "PARTIALLY_FILLED",
    "FILLED",
    "CANCELLED",
    "EXPIRED",
)


class ExecutionEventType(StrEnum):
    SUBMITTED = "SUBMITTED"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


@dataclass(frozen=True)
class ExecutionEvent:
    """One entry in an append-only execution event stream
    (implementation-plan.md W-P4-2). State at any point in time is derived
    by replaying events, never stored as mutable state directly, so any
    position can be reconstructed and independently re-verified."""

    event_id: str
    order_id: str
    portfolio_release_id: str
    symbol: str
    side: str
    event_type: ExecutionEventType
    quantity: float
    price: float | None
    timestamp: datetime
    reason_code: str | None = None
    account_id: str = "default"
    arrival_price: float | None = None
    fees: float = 0.0
    currency: str = "CNY"

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ContractError("ExecutionEvent.timestamp must include a timezone")
        if self.side not in ("BUY", "SELL"):
            raise ContractError(f"ExecutionEvent.side must be BUY or SELL, got {self.side}")
        if self.quantity < 0:
            raise ContractError("ExecutionEvent.quantity must be non-negative")
        if self.event_type in (ExecutionEventType.FILLED, ExecutionEventType.PARTIALLY_FILLED):
            if self.price is None or self.price <= 0:
                raise ContractError(f"{self.event_type.value} events require a positive price")


@dataclass(frozen=True)
class ExecutionBundleRef:
    """A pointer from an ExecutionBundle back to the Portfolio Release it
    executes against, never the reverse — Run Bundles never reference
    execution outcomes, so replay is unaffected by what happened after
    publication (implementation-plan.md W-P4-1)."""

    bundle_id: str
    portfolio_release_id: str
    decision_sha256: str
    created_at: datetime

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            raise ContractError("ExecutionBundleRef.created_at must include a timezone")
