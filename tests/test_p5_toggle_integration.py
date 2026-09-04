"""W-P5-4 integration test: the dynamic_feedback_enabled toggle must
actually gate whether monitoring/degradation.py's signals affect a real
optimize() call, using the same StockTargetModel and PreparedRun machinery
a live run goes through — not just the standalone unit tests in
test_p5_controlled_feedback.py."""

from __future__ import annotations

from dataclasses import replace

from test_stock_target_end_to_end import _build_scenario

from fpe.application.orchestrator import prepare
from fpe.kernel.decision_spi import DecisionInputs


def test_toggle_off_ignores_degradation_overrides(tmp_path) -> None:
    run_spec = _build_scenario(tmp_path, run_id="p5-toggle-off")
    prepared = prepare(run_spec)
    assert prepared.policy.extension.dynamic_feedback_enabled is False  # default

    baseline = prepared.model.optimize(prepared.spec.context, prepared.inputs, prepared.policy)

    inputs_with_overrides = DecisionInputs(
        values={**prepared.inputs.values, "degradation_overrides": {"mom_1": 1.0}},
        input_headers=prepared.inputs.input_headers,
    )
    still_off = prepared.model.optimize(prepared.spec.context, inputs_with_overrides, prepared.policy)

    assert baseline.authoritative_payload() == still_off.authoritative_payload()


def test_toggle_on_applies_degradation_override_and_reduces_allocation(tmp_path) -> None:
    run_spec = _build_scenario(tmp_path, run_id="p5-toggle-on")
    prepared = prepare(run_spec)
    baseline = prepared.model.optimize(prepared.spec.context, prepared.inputs, prepared.policy)
    baseline_total = sum(row.target_weight for row in baseline.rows)
    assert baseline_total > 0  # sanity: the baseline actually allocates something

    enabled_extension = replace(prepared.policy.extension, dynamic_feedback_enabled=True)
    enabled_policy = replace(prepared.policy, extension=enabled_extension)
    inputs_with_overrides = DecisionInputs(
        values={**prepared.inputs.values, "degradation_overrides": {"mom_1": 1.0}},
        input_headers=prepared.inputs.input_headers,
    )
    degraded = prepared.model.optimize(prepared.spec.context, inputs_with_overrides, enabled_policy)
    degraded_total = sum(row.target_weight for row in degraded.rows)

    # mom_1 is the only strategy in this scenario; a full degradation override
    # (1.0) zeroes its applicability, which zeroes composite Alpha entirely.
    assert degraded_total < baseline_total
    assert degraded_total < 1e-6


def test_toggle_on_without_overrides_matches_toggle_off(tmp_path) -> None:
    """Enabling the flag with no overrides supplied changes nothing — the
    flag alone does not manufacture degradation signals."""
    run_spec = _build_scenario(tmp_path, run_id="p5-toggle-on-empty")
    prepared = prepare(run_spec)
    baseline = prepared.model.optimize(prepared.spec.context, prepared.inputs, prepared.policy)

    enabled_extension = replace(prepared.policy.extension, dynamic_feedback_enabled=True)
    enabled_policy = replace(prepared.policy, extension=enabled_extension)
    result = prepared.model.optimize(prepared.spec.context, prepared.inputs, enabled_policy)

    assert baseline.authoritative_payload() == result.authoritative_payload()
