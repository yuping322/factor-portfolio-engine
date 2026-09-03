from __future__ import annotations

from fpe.kernel.contracts.alpha import AlphaRow
from fpe.kernel.contracts.strategy import StrategyReleaseEntry


def effective_position_capacity(row: AlphaRow, release: StrategyReleaseEntry) -> float:
    """The tightest of every declared position-size limit: the Alpha
    provider's own capacity claim, and the StrategyRelease's approved
    ceiling. Never the max — a wider Alpha-provider claim can never
    override a governance-approved bound (implementation-plan.md W-P1-6)."""
    candidates = [row.max_position_weight]
    if release.approved_bounds.max_portfolio_weight is not None:
        candidates.append(release.approved_bounds.max_portfolio_weight)
    return min(candidates)


def effective_adv_fraction(row: AlphaRow, release: StrategyReleaseEntry) -> float:
    candidates = [row.max_adv_fraction]
    if release.approved_bounds.max_adv_fraction is not None:
        candidates.append(release.approved_bounds.max_adv_fraction)
    return min(candidates)
