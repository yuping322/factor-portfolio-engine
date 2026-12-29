from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from fpe.core.contracts.strategy import ApprovedBounds, StrategyReleaseEntry, ThresholdCondition
from fpe.core.errors import ContractError
from fpe.live.market_context.applicability import (
    ApplicabilityFactors,
    ApplicabilityLabel,
    compute_applicability,
)


def _release(**overrides: Any) -> StrategyReleaseEntry:
    values: dict[str, Any] = dict(
        strategy_id="a",
        strategy_version="v1",
        model_sha256="x",
        approval_state="ACTIVE",
        approved_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        approved_horizons=("5D",),
        qualified_functions=("RETURN",),
        implementation_form="STANDALONE",
        approved_bounds=ApprovedBounds(),
        kill_conditions=(),
        degradation_conditions=(),
    )
    values.update(overrides)
    return StrategyReleaseEntry(**values)


def _factors(**overrides: Any) -> ApplicabilityFactors:
    values: dict[str, Any] = dict(
        evidence_strength=1.0,
        regime_match=1.0,
        live_calibration=1.0,
        degradation=0.0,
        capacity_factor=1.0,
        model_uncertainty=0.0,
        evidence_sample_size=100,
    )
    values.update(overrides)
    return ApplicabilityFactors(**values)


def test_non_runnable_release_is_always_zero() -> None:
    result = compute_applicability(_release(approval_state="SUSPENDED"), _factors())
    assert result.label is ApplicabilityLabel.ZERO
    assert result.value == 0.0


def test_all_factors_at_one_is_full() -> None:
    result = compute_applicability(_release(), _factors())
    assert result.label is ApplicabilityLabel.FULL
    assert result.value == pytest.approx(1.0)


def test_any_factor_degradation_lowers_value_never_raises_it() -> None:
    baseline = compute_applicability(_release(), _factors()).value
    for kwargs in (
        {"evidence_strength": 0.5},
        {"regime_match": 0.5},
        {"live_calibration": 0.5},
        {"degradation": 0.5},
        {"capacity_factor": 0.5},
        {"model_uncertainty": 0.5},
    ):
        degraded = compute_applicability(_release(), _factors(**kwargs)).value
        assert degraded <= baseline


def test_insufficient_evidence_caps_below_full_regardless_of_factors() -> None:
    result = compute_applicability(_release(), _factors(evidence_sample_size=5))
    assert result.label is ApplicabilityLabel.INSUFFICIENT_EVIDENCE
    assert result.value < 1.0


def test_applicability_never_exceeds_approved_bounds() -> None:
    release = _release(approved_bounds=ApprovedBounds(max_applicability=0.4))
    result = compute_applicability(release, _factors())
    assert result.value <= 0.4


def test_applicability_never_below_approved_floor() -> None:
    release = _release(approved_bounds=ApprovedBounds(min_applicability=0.2))
    result = compute_applicability(release, _factors(evidence_strength=0.0))
    assert result.value >= 0.2


def test_kill_condition_forces_zero_and_reason_code() -> None:
    release = _release(
        kill_conditions=(ThresholdCondition(metric="drawdown", operator="lt", threshold=-0.1, action="ZERO"),)
    )
    result = compute_applicability(release, _factors(observed_metrics={"drawdown": -0.2}))
    assert result.label is ApplicabilityLabel.ZERO
    assert result.value == 0.0
    assert any(d.code == "STRATEGY_KILLED" for d in result.diagnostics)


def test_degradation_condition_reduces_and_reason_code() -> None:
    release = _release(
        degradation_conditions=(
            ThresholdCondition(metric="ir", operator="lt", threshold=0.0, action="REDUCE"),
        )
    )
    result = compute_applicability(release, _factors(observed_metrics={"ir": -0.5}))
    assert result.value < 1.0
    assert any(d.code == "STRATEGY_DEGRADED" for d in result.diagnostics)


def test_untriggered_conditions_do_not_affect_result() -> None:
    release = _release(
        kill_conditions=(ThresholdCondition(metric="drawdown", operator="lt", threshold=-0.5, action="ZERO"),)
    )
    result = compute_applicability(release, _factors(observed_metrics={"drawdown": -0.01}))
    assert result.label is ApplicabilityLabel.FULL


def test_out_of_range_factor_raises() -> None:
    with pytest.raises(ContractError):
        compute_applicability(_release(), _factors(evidence_strength=1.5))


@pytest.mark.parametrize("value", [-1, True, 1.5, float("nan"), "100"])
def test_malformed_evidence_counts_are_rejected(value: object) -> None:
    from fpe.core.errors import ContractError

    with pytest.raises(ContractError, match="evidence_sample_size"):
        compute_applicability(_release(), _factors(evidence_sample_size=value))
