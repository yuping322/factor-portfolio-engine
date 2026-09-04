from __future__ import annotations

from fpe.monitoring.alpha_realization import AlphaRealizationSummary


def compute_degradation_from_realization(
    summary: AlphaRealizationSummary,
    *,
    ic_floor: float = 0.02,
    hit_rate_floor: float = 0.5,
) -> float:
    """Maps realized-performance evidence to a degradation score in [0, 1].
    A strategy performing at or above both floors contributes 0 (no
    degradation from this signal); one performing worse than either floor
    contributes proportionally more, capped at 1.0 (full degradation).

    This function computes a *candidate* degradation value only. Combining
    it with any already-declared degradation is apply_bounded_degradation's
    job, deliberately kept separate so the one-directional invariant (only
    ever raises degradation, never lowers it) has one place to be correct
    and one place to be tested (implementation-plan.md W-P5-3).
    """
    ic_penalty = max(0.0, (ic_floor - summary.information_coefficient) / ic_floor) if ic_floor > 0 else 0.0
    hit_penalty = (
        max(0.0, (hit_rate_floor - summary.hit_rate) / hit_rate_floor) if hit_rate_floor > 0 else 0.0
    )
    return min(1.0, max(ic_penalty, hit_penalty))


def apply_bounded_degradation(existing_degradation: float, computed_degradation: float) -> float:
    """The only function that combines an auto-computed degradation signal
    with whatever degradation a Policy or StrategyRelease already declares.
    Always max()'d: an automatic signal can push a strategy's effective
    degradation up, never pull it down below a human-declared value — see
    ADR-0002 section 5 ("自动降权只在批准范围内...模型核心参数仍通过离线新版本发布")."""
    return max(existing_degradation, min(computed_degradation, 1.0))
