from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Sequence

from fpe.core.contracts.alpha import AlphaRow
from fpe.core.errors import ContractError


class HorizonMergeMode(StrEnum):
    SELECT_NEAREST = "SELECT_NEAREST"
    INVERSE_VARIANCE_WEIGHTED = "INVERSE_VARIANCE_WEIGHTED"


@dataclass(frozen=True)
class HorizonAdjusted:
    expected_return: float
    variance: float
    confidence: float = 1.0


def _decay_rate(half_life_days: float) -> float:
    return math.log(2.0) / half_life_days


def rescale_to_horizon(row: AlphaRow, target_days: int) -> HorizonAdjusted:
    """Rescales one AlphaRow's cumulative return/variance from its own
    horizon to ``target_days``, assuming exponential Alpha decay with the
    row's declared half-life:

        a_H = a_T * (1 - exp(-lambda*H)) / (1 - exp(-lambda*T))
    """
    if target_days <= 0:
        raise ContractError("target_days must be positive")
    source_days = row.effective_horizon_days
    lam = _decay_rate(row.decay_half_life_days)
    if lam * max(target_days, source_days) < 1e-12:
        ratio = float(target_days) / float(source_days)
    else:
        numerator = -math.expm1(-lam * target_days)
        denominator = max(-math.expm1(-lam * source_days), 1e-12)
        ratio = numerator / denominator
    return HorizonAdjusted(
        expected_return=row.expected_return * ratio,
        variance=(row.forecast_std**2) * (ratio**2),
        confidence=row.confidence,
    )


def merge_horizons(
    rows: Sequence[AlphaRow],
    target_days: int,
    *,
    mode: HorizonMergeMode = HorizonMergeMode.SELECT_NEAREST,
) -> HorizonAdjusted:
    """Merges multiple horizon predictions for the same (strategy, symbol)
    pair into a single decision-horizon prediction, preserving the matching
    confidence."""
    if not rows:
        raise ContractError("merge_horizons requires at least one AlphaRow")
    if mode is HorizonMergeMode.SELECT_NEAREST:
        nearest = min(
            rows,
            key=lambda r: (
                abs(r.effective_horizon_days - target_days),
                r.effective_horizon_days,
                r.horizon.value,
            ),
        )
        return rescale_to_horizon(nearest, target_days)

    adjusted = [rescale_to_horizon(r, target_days) for r in rows]
    # Zero-variance forecasts have infinite precision and dominate noisy forecasts.
    exact = [a for a in adjusted if a.variance <= 0.0]
    if exact:
        mean_return = sum(a.expected_return for a in exact) / len(exact)
        mean_conf = sum(a.confidence for a in exact) / len(exact)
        return HorizonAdjusted(expected_return=mean_return, variance=0.0, confidence=mean_conf)
    min_var = min(a.variance for a in adjusted)
    weights = [min_var / a.variance for a in adjusted]
    total_weight = sum(weights)
    expected_return = sum(w * a.expected_return for w, a in zip(weights, adjusted)) / total_weight
    confidence = sum(w * a.confidence for w, a in zip(weights, adjusted)) / total_weight
    variance = min_var / total_weight
    return HorizonAdjusted(expected_return=expected_return, variance=variance, confidence=confidence)
