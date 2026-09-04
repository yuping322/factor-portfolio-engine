from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from fpe.alpha.horizon import HorizonMergeMode, merge_horizons
from fpe.kernel.contracts.alpha import AlphaRow
from fpe.packs.market_context_v1.applicability import ApplicabilityResult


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
    grouped: dict[tuple[str, str], list[AlphaRow]] = {}
    for row in rows:
        grouped.setdefault((row.strategy_id, row.symbol), []).append(row)

    per_symbol: dict[str, list[tuple[str, float, float]]] = {}
    for (strategy_id, symbol), group in grouped.items():
        result = applicability.get(strategy_id)
        if result is None or result.value <= 0.0:
            continue
        adjusted = merge_horizons(group, target_horizon_days, mode=merge_mode)
        confidence = max(g.confidence for g in group)
        weight = result.value * confidence
        per_symbol.setdefault(symbol, []).append(
            (strategy_id, weight * adjusted.expected_return, adjusted.variance * weight * weight)
        )

    composite_rows = []
    for symbol, contributions in per_symbol.items():
        composite_return = sum(c[1] for c in contributions)
        composite_variance = sum(c[2] for c in contributions) * correlation_inflation
        composite_rows.append(
            CompositeAlphaRow(
                symbol=symbol,
                composite_return=composite_return,
                composite_variance=composite_variance,
                contributions={c[0]: c[1] for c in contributions},
            )
        )
    return tuple(sorted(composite_rows, key=lambda r: r.symbol))
