from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fpe.alpha.composite import synthesize_composite_alpha
from fpe.kernel.contracts.alpha import AlphaRow, Horizon
from fpe.kernel.contracts.strategy import ApprovedBounds, StrategyReleaseEntry
from fpe.packs.market_context_v1.applicability import ApplicabilityFactors, compute_applicability


def _row(strategy_id: str, symbol: str, expected_return: float, confidence: float = 0.7) -> AlphaRow:
    return AlphaRow(
        strategy_id=strategy_id,
        strategy_version="v1",
        model_sha256="x",
        symbol=symbol,
        horizon=Horizon.D5,
        expected_return=expected_return,
        forecast_std=0.01,
        confidence=confidence,
        decay_half_life_days=5.0,
        max_position_weight=0.1,
        max_adv_fraction=0.1,
        as_of=datetime(2026, 9, 1, tzinfo=timezone.utc),
        known_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
    )


def _release(strategy_id: str, **overrides: Any) -> StrategyReleaseEntry:
    values: dict[str, Any] = dict(
        strategy_id=strategy_id,
        strategy_version="v1",
        model_sha256="x",
        approval_state="ACTIVE",
        approved_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        approved_horizons=("5D",),
        qualified_functions=("RETURN",),
        implementation_form="STANDALONE",
        approved_bounds=ApprovedBounds(),
    )
    values.update(overrides)
    return StrategyReleaseEntry(**values)


def _full_applicability(strategy_id: str):
    factors = ApplicabilityFactors(
        evidence_strength=1.0,
        regime_match=1.0,
        live_calibration=1.0,
        degradation=0.0,
        capacity_factor=1.0,
        model_uncertainty=0.0,
        evidence_sample_size=100,
    )
    return compute_applicability(_release(strategy_id), factors)


def test_single_strategy_composite_equals_scaled_alpha() -> None:
    rows = [_row("s1", "SYM", 0.02, confidence=0.8)]
    applicability = {"s1": _full_applicability("s1")}
    result = synthesize_composite_alpha(rows, applicability, target_horizon_days=5)
    assert len(result) == 1
    assert result[0].symbol == "SYM"
    # applicability(1.0) * confidence(0.8) * expected_return(0.02)
    assert abs(result[0].composite_return - 0.016) < 1e-9


def test_zero_applicability_strategy_does_not_dilute_others() -> None:
    rows = [_row("s1", "SYM", 0.02, confidence=0.8), _row("s2", "SYM", 0.10, confidence=0.9)]
    zero_release = _release("s2", approval_state="SUSPENDED")
    from fpe.packs.market_context_v1.applicability import compute_applicability as ca

    factors = ApplicabilityFactors(
        evidence_strength=1.0,
        regime_match=1.0,
        live_calibration=1.0,
        degradation=0.0,
        capacity_factor=1.0,
        model_uncertainty=0.0,
        evidence_sample_size=100,
    )
    applicability = {"s1": _full_applicability("s1"), "s2": ca(zero_release, factors)}
    result = synthesize_composite_alpha(rows, applicability, target_horizon_days=5)
    assert len(result) == 1
    # only s1 contributes; s2 (suspended -> applicability 0) is fully excluded, not counted as zero
    assert abs(result[0].composite_return - 0.016) < 1e-9
    assert set(result[0].contributions) == {"s1"}


def test_missing_applicability_entry_is_treated_as_excluded() -> None:
    rows = [_row("unknown_strategy", "SYM", 0.5)]
    result = synthesize_composite_alpha(rows, {}, target_horizon_days=5)
    assert result == ()


def test_multiple_strategies_sum_contributions_for_same_symbol() -> None:
    rows = [_row("s1", "SYM", 0.01), _row("s2", "SYM", 0.02)]
    applicability = {"s1": _full_applicability("s1"), "s2": _full_applicability("s2")}
    result = synthesize_composite_alpha(rows, applicability, target_horizon_days=5)
    assert len(result) == 1
    assert set(result[0].contributions) == {"s1", "s2"}
    assert result[0].composite_return == sum(result[0].contributions.values())


def test_correlation_inflation_scales_variance_only() -> None:
    rows = [_row("s1", "SYM", 0.01)]
    applicability = {"s1": _full_applicability("s1")}
    base = synthesize_composite_alpha(rows, applicability, target_horizon_days=5, correlation_inflation=1.0)
    inflated = synthesize_composite_alpha(
        rows, applicability, target_horizon_days=5, correlation_inflation=3.0
    )
    assert base[0].composite_return == inflated[0].composite_return
    assert inflated[0].composite_variance == base[0].composite_variance * 3.0
