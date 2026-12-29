from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from fpe.core.contracts.alpha import AlphaRow
from fpe.core.contracts.portfolio import PortfolioState
from fpe.core.contracts.strategy import StrategyReleaseEntry, StrategyReleaseSet
from fpe.core.errors import ContractError
from fpe.core.numerics import require_finite_float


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


@dataclass(frozen=True)
class GrossLimit:
    strategy_id: str
    indices: tuple[int, ...]
    max_weight: float


def strategy_gross_limits(
    rows: tuple[AlphaRow, ...],
    releases: StrategyReleaseSet,
    portfolio: PortfolioState,
    universe: tuple[str, ...],
) -> tuple[GrossLimit, ...]:
    """A net target has no strategy lots. Charge each shared name in full to
    every runnable strategy covering it, counting repeated horizons only once."""
    currency = portfolio.base_currency.strip().upper()
    by_symbol = {symbol: i for i, symbol in enumerate(universe)}
    members: dict[str, set[int]] = {}
    amounts: dict[str, float] = {}

    def include(sid: str, source: Mapping[str, Any]) -> None:
        for key, unit in (
            ("max_gross_capacity_cny", "CNY"),
            ("max_gross_capacity", str(source.get("base_currency", "CNY")).strip().upper()),
        ):
            if source.get(key) is None:
                continue
            amount = require_finite_float(source[key], field=f"{sid}.{key}")
            if amount < 0:
                raise ContractError(f"{sid}.{key} must be non-negative")
            if not currency or unit != currency:
                raise ContractError(f"{sid}.{key} currency {unit} does not match portfolio {currency}")
            amounts[sid] = min(amounts.get(sid, amount), amount)

    for row in rows:
        sid = row.strategy_id
        release = releases.releases.get(sid)
        if release is None or not release.is_runnable:
            continue
        if sid not in members:
            members[sid] = set()
            bounds = release.approved_bounds
            include(
                sid,
                {
                    "max_gross_capacity": bounds.max_gross_capacity,
                    "base_currency": bounds.base_currency,
                    "max_gross_capacity_cny": bounds.max_gross_capacity_cny,
                },
            )
        if row.symbol in by_symbol:
            members[sid].add(by_symbol[row.symbol])
        include(sid, row.extensions)
    return tuple(
        GrossLimit(sid, tuple(sorted(members[sid])), min(amounts[sid], portfolio.nav) / portfolio.nav)
        for sid in sorted(amounts)
        if members[sid]
    )
