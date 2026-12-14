from __future__ import annotations


def apply_bounded_degradation(existing_degradation: float, computed_degradation: float) -> float:
    """Combines an auto-computed degradation signal with a human-declared degradation score.
    One-directional invariant: can only push effective degradation up, never lower it."""
    return max(existing_degradation, min(computed_degradation, 1.0))
