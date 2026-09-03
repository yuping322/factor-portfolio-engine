from __future__ import annotations

from fpe.kernel.hashing import sha256_json


def idempotency_key(portfolio_release_id: str, symbol: str, side: str) -> str:
    """A stable key SAA can use to deduplicate order submissions across
    runs that reference the *same* Portfolio Release (implementation-plan.md
    W-P4-5). Combined with a Release's own ``valid_until`` and
    PortfolioState.effective_weight() already accounting for unfilled
    pending orders (see kernel/contracts/portfolio.py), this is the third
    of three overlapping protections against re-submitting an order for a
    target that is already in flight or already expired.
    """
    if side not in ("BUY", "SELL"):
        raise ValueError(f"side must be BUY or SELL, got {side!r}")
    return sha256_json({"portfolio_release_id": portfolio_release_id, "symbol": symbol, "side": side})[:32]
