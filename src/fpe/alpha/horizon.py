from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Sequence

from fpe.kernel.contracts.alpha import AlphaRow
from fpe.kernel.errors import ContractError


class HorizonMergeMode(StrEnum):
    SELECT_NEAREST = "SELECT_NEAREST"
    INVERSE_VARIANCE_WEIGHTED = "INVERSE_VARIANCE_WEIGHTED"


@dataclass(frozen=True)
class HorizonAdjusted:
    expected_return: float
    variance: float


def _decay_rate(half_life_days: float) -> float:
    return math.log(2.0) / half_life_days


def rescale_to_horizon(row: AlphaRow, target_days: int) -> HorizonAdjusted:
    """Rescales one AlphaRow's cumulative return/variance from its own
    horizon to ``target_days``, assuming exponential Alpha decay with the
    row's declared half-life:

        a_H = a_T * (1 - exp(-lambda*H)) / (1 - exp(-lambda*T))

    This is a deliberately simple, documented approximation (target-system.md
    section 6.2, implementation-plan.md W-P1-4): it assumes decay is
    exponential and that the source and target horizons describe the same
    underlying signal. If a strategy's different-horizon predictions come
    from genuinely different models, callers should prefer
    HorizonMergeMode.SELECT_NEAREST over the inverse-variance-weighted
    combination in merge_horizons(), which implicitly assumes shared
    origin and independence.
    """
    if target_days <= 0:
        raise ContractError("target_days must be positive")
    source_days = row.horizon.trading_days
    lam = _decay_rate(row.decay_half_life_days)
    numerator = 1.0 - math.exp(-lam * target_days)
    denominator = max(1.0 - math.exp(-lam * source_days), 1e-12)
    ratio = numerator / denominator
    return HorizonAdjusted(
        expected_return=row.expected_return * ratio,
        variance=(row.forecast_std**2) * (ratio**2),
    )


def merge_horizons(
    rows: Sequence[AlphaRow],
    target_days: int,
    *,
    mode: HorizonMergeMode = HorizonMergeMode.SELECT_NEAREST,
) -> HorizonAdjusted:
    """Merges multiple horizon predictions for the *same* (strategy, symbol)
    pair into a single decision-horizon prediction. Callers are responsible
    for grouping rows by (strategy_id, symbol) before calling this — this
    function does not check that ``rows`` share a strategy or symbol.

    SELECT_NEAREST (the default) is the conservative choice: it simply picks
    whichever declared horizon is closest to the decision horizon and
    rescales only that one. INVERSE_VARIANCE_WEIGHTED additionally assumes
    the multiple horizons are independent estimates of the same signal,
    which understates combined uncertainty when they are not — see the
    docstring on rescale_to_horizon.
    """
    if not rows:
        raise ContractError("merge_horizons requires at least one AlphaRow")
    if mode is HorizonMergeMode.SELECT_NEAREST:
        nearest = min(rows, key=lambda r: abs(r.horizon.trading_days - target_days))
        return rescale_to_horizon(nearest, target_days)

    adjusted = [rescale_to_horizon(r, target_days) for r in rows]
    weights = [1.0 / a.variance if a.variance > 0 else 0.0 for a in adjusted]
    total_weight = sum(weights)
    if total_weight <= 0:
        # Every row had zero variance (perfectly certain forecasts, a
        # degenerate case) — fall back to a plain average.
        mean_return = sum(a.expected_return for a in adjusted) / len(adjusted)
        mean_variance = sum(a.variance for a in adjusted) / len(adjusted)
        return HorizonAdjusted(expected_return=mean_return, variance=mean_variance)
    expected_return = sum(w * a.expected_return for w, a in zip(weights, adjusted)) / total_weight
    variance = 1.0 / total_weight
    return HorizonAdjusted(expected_return=expected_return, variance=variance)
