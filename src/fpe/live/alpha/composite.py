from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from fpe.core.contracts.alpha import AlphaRow
from fpe.core.errors import ContractError
from fpe.live.alpha.horizon import HorizonMergeMode, merge_horizons
from fpe.live.market_context.applicability import ApplicabilityResult


@dataclass(frozen=True)
class CompositeAlphaRow:
    """One symbol's synthesized prediction: composite_alpha[i] = sum_k
    applicability[k] * confidence[k,i] * calibrated_alpha[k,i]
    (target-system.md section 6.2, implementation-plan.md W-P3-5).
    ``contributions`` keeps the per-strategy breakdown for attribution."""

    symbol: str
    composite_return: float
    composite_variance: float
    contributions: Mapping[str, float]


def synthesize_composite_alpha(
    rows: Sequence[AlphaRow],
    applicability: Mapping[str, ApplicabilityResult],
    *,
    target_horizon_days: int,
    merge_mode: HorizonMergeMode = HorizonMergeMode.SELECT_NEAREST,
    correlation_inflation: float = 1.0,
) -> tuple[CompositeAlphaRow, ...]:
    """Combines every strategy's Alpha for each symbol into one composite
    prediction. A strategy with zero (or missing) applicability simply does
    not participate — it is excluded from that symbol's weighted sum
    entirely rather than counted as a zero-return vote, so its absence
    never dilutes other strategies' contributions (implementation-plan.md
    W-P1-3's "缺失不等于预测为零").

    ``correlation_inflation`` >= 1.0 inflates the naive independent-error
    variance sum to compensate for the optimistic assumption that different
    strategies' forecast errors are uncorrelated (W-P3-5); callers should
    raise it as measured crowding increases.
    """
    if not math.isfinite(correlation_inflation) or correlation_inflation < 1.0:
        raise ContractError(f"correlation_inflation must be finite and >= 1.0, got {correlation_inflation!r}")
    grouped: dict[tuple[str, str], list[AlphaRow]] = {}
    for row in rows:
        grouped.setdefault((row.strategy_id, row.symbol), []).append(row)

    per_symbol: dict[str, list[tuple[str, float, float, float]]] = {}
    for (strategy_id, symbol), group in grouped.items():
        result = applicability.get(strategy_id)
        if result is None or result.value <= 0.0:
            continue
        adjusted = merge_horizons(group, target_horizon_days, mode=merge_mode)
        confidence = adjusted.confidence
        weight = result.value * confidence
        if weight <= 0.0:
            continue
        per_symbol.setdefault(symbol, []).append(
            (strategy_id, weight, adjusted.expected_return, adjusted.variance)
        )

    composite_rows = []
    for symbol, items in per_symbol.items():
        total_weight = sum(item[1] for item in items)
        # Normalize when multiple strategies overlap (total_weight > 1.0) so composite
        # alpha stays on the same return scale as risk_model and cost_model, while
        # preserving shrinkage toward 0 when a single low-confidence signal has weight < 1.
        norm = max(total_weight, 1.0)
        contributions = {strategy_id: (weight / norm) * exp_ret for strategy_id, weight, exp_ret, _ in items}
        composite_return = sum(contributions.values())
        composite_variance = (
            sum(((weight / norm) ** 2) * var for _, weight, _, var in items) * correlation_inflation
        )
        composite_rows.append(
            CompositeAlphaRow(
                symbol=symbol,
                composite_return=composite_return,
                composite_variance=composite_variance,
                contributions=contributions,
            )
        )
    return tuple(sorted(composite_rows, key=lambda r: r.symbol))
