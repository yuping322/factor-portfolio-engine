from __future__ import annotations

import pytest

from fpe.kernel.errors import ContractError
from fpe.monitoring.alpha_realization import RealizationPair, summarize_alpha_realization
from fpe.monitoring.auto_derisk import evaluate_derisk_trigger
from fpe.monitoring.degradation import apply_bounded_degradation, compute_degradation_from_realization
from fpe.monitoring.risk_deviation import summarize_risk_deviation


def test_alpha_realization_perfect_correlation() -> None:
    pairs = [RealizationPair(predicted_return=x, realized_return=2 * x) for x in [0.01, 0.02, -0.01, 0.03]]
    summary = summarize_alpha_realization("s1", pairs)
    assert summary.information_coefficient == pytest.approx(1.0, abs=1e-9)
    assert summary.hit_rate == 1.0
    assert summary.calibration_slope == pytest.approx(2.0, abs=1e-9)


def test_alpha_realization_requires_min_two_pairs() -> None:
    with pytest.raises(ContractError):
        summarize_alpha_realization("s1", [RealizationPair(predicted_return=0.01, realized_return=0.01)])


def test_alpha_realization_hit_rate_with_mixed_signs() -> None:
    pairs = [
        RealizationPair(predicted_return=0.01, realized_return=0.02),  # hit
        RealizationPair(predicted_return=0.01, realized_return=-0.01),  # miss
        RealizationPair(predicted_return=-0.02, realized_return=-0.01),  # hit
        RealizationPair(predicted_return=-0.01, realized_return=0.01),  # miss
    ]
    summary = summarize_alpha_realization("s1", pairs)
    assert summary.hit_rate == 0.5


def test_risk_deviation_bias_ratio_above_one_means_underestimated_risk() -> None:
    # predicted risk much smaller than realized volatility
    predicted = [0.01, 0.01, 0.01]
    realized_returns = [0.05, -0.06, 0.04, -0.05, 0.03]
    summary = summarize_risk_deviation(predicted, realized_returns)
    assert summary.bias_ratio > 1.0


def test_risk_deviation_requires_minimum_samples() -> None:
    with pytest.raises(ContractError):
        summarize_risk_deviation([0.01], [0.01])


def test_compute_degradation_from_realization_zero_when_above_floors() -> None:
    pairs = [RealizationPair(predicted_return=x, realized_return=x * 1.5) for x in [0.01, 0.02, 0.03, -0.01]]
    summary = summarize_alpha_realization("s1", pairs)
    degradation = compute_degradation_from_realization(summary, ic_floor=0.01, hit_rate_floor=0.5)
    assert degradation == 0.0


def test_compute_degradation_from_realization_positive_when_below_floors() -> None:
    # anti-correlated predictions: poor IC and poor hit rate
    pairs = [RealizationPair(predicted_return=x, realized_return=-x) for x in [0.01, 0.02, 0.03, 0.04]]
    summary = summarize_alpha_realization("s1", pairs)
    degradation = compute_degradation_from_realization(summary, ic_floor=0.5, hit_rate_floor=0.5)
    assert degradation > 0.0


def test_apply_bounded_degradation_only_ever_raises() -> None:
    assert apply_bounded_degradation(existing_degradation=0.3, computed_degradation=0.1) == 0.3
    assert apply_bounded_degradation(existing_degradation=0.3, computed_degradation=0.7) == 0.7
    assert apply_bounded_degradation(existing_degradation=0.0, computed_degradation=0.0) == 0.0


def test_apply_bounded_degradation_clamps_computed_above_one() -> None:
    assert apply_bounded_degradation(existing_degradation=0.0, computed_degradation=5.0) == 1.0


def test_evaluate_derisk_trigger_fires_on_any_threshold_breach() -> None:
    decision = evaluate_derisk_trigger(audit_failure_rate=0.2, replay_failure_rate=0.0, risk_bias_ratio=1.0)
    assert decision.triggered
    assert len(decision.reasons) == 1
    assert len(decision.diagnostics) == 1


def test_evaluate_derisk_trigger_does_not_fire_when_all_within_bounds() -> None:
    decision = evaluate_derisk_trigger(audit_failure_rate=0.0, replay_failure_rate=0.0, risk_bias_ratio=1.0)
    assert not decision.triggered
    assert decision.reasons == ()
    assert decision.diagnostics == ()


def test_evaluate_derisk_trigger_reports_multiple_reasons() -> None:
    decision = evaluate_derisk_trigger(audit_failure_rate=0.5, replay_failure_rate=0.5, risk_bias_ratio=3.0)
    assert decision.triggered
    assert len(decision.reasons) == 3
    assert len(decision.diagnostics) == 3
