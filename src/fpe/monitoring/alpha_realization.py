from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from fpe.kernel.errors import ContractError


@dataclass(frozen=True)
class RealizationPair:
    """One historical (predicted, realized) observation for a strategy at
    a point in time — the raw material P5's monitors consume. Produced
    offline by joining published composite_alpha history against later
    realized returns; this repo has no live feed of either, so nothing
    here fabricates one."""

    predicted_return: float
    realized_return: float


@dataclass(frozen=True)
class AlphaRealizationSummary:
    strategy_id: str
    sample_size: int
    information_coefficient: float
    hit_rate: float
    calibration_slope: float


def _pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denominator = math.sqrt(var_x * var_y)
    return covariance / denominator if denominator > 0 else 0.0


def summarize_alpha_realization(
    strategy_id: str, pairs: Sequence[RealizationPair]
) -> AlphaRealizationSummary:
    """Information coefficient (correlation of predicted vs realized
    return), hit rate (same-sign fraction), and calibration slope (OLS
    slope of realized on predicted — 1.0 means well-calibrated, less than
    1.0 means over-confident predictions). All three are read-only
    diagnostics; nothing here changes what any Pack does with them — see
    monitoring/degradation.py for how a summary becomes a bounded
    applicability adjustment."""
    if len(pairs) < 2:
        raise ContractError("at least two realization pairs are required to summarize alpha realization")
    predicted = [p.predicted_return for p in pairs]
    realized = [p.realized_return for p in pairs]
    ic = _pearson_correlation(predicted, realized)
    hits = sum(1 for p in pairs if (p.predicted_return >= 0) == (p.realized_return >= 0))
    hit_rate = hits / len(pairs)

    mean_x = sum(predicted) / len(predicted)
    mean_y = sum(realized) / len(realized)
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(predicted, realized))
    variance = sum((x - mean_x) ** 2 for x in predicted)
    slope = covariance / variance if variance > 1e-15 else 0.0

    return AlphaRealizationSummary(
        strategy_id=strategy_id,
        sample_size=len(pairs),
        information_coefficient=ic,
        hit_rate=hit_rate,
        calibration_slope=slope,
    )
