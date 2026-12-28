from __future__ import annotations

import math

from fpe.core.errors import ContractError


def apply_bounded_degradation(existing_degradation: float, computed_degradation: float) -> float:
    """Combines an auto-computed degradation signal with a human-declared degradation score.
    One-directional invariant: can only push effective degradation up, never lower it."""
    if not math.isfinite(existing_degradation) or not math.isfinite(computed_degradation):
        raise ContractError("degradation scores must be finite")
    return max(existing_degradation, min(computed_degradation, 1.0))
