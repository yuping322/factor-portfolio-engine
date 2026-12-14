from __future__ import annotations

from fpe.core.degradation import apply_bounded_degradation


def test_apply_bounded_degradation_only_raises_and_caps_at_one() -> None:
    assert apply_bounded_degradation(0.3, 0.1) == 0.3
    assert apply_bounded_degradation(0.3, 0.7) == 0.7
    assert apply_bounded_degradation(0.3, 1.5) == 1.0
