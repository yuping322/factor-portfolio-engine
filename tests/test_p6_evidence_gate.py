"""P6 is explicitly gated (ADR-0002 section 6, target-system.md section
12): multi-period control, fill probability modeling and intraday
replanning may only activate once stable Paper/production evidence
justifies them. This repository has none — every EvidenceRecord
constructed below is a synthetic test fixture built solely to exercise the
gate itself, never a claim that real evidence exists. These tests prove
two things: the gate correctly refuses activation with no/insufficient
evidence, and — using a fixture explicitly sufficient by the gate's own
numeric thresholds — that passing the gate leads to an honest
NotImplementedMode, not a silently working capability nobody asked for."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from fpe.kernel.contracts import EvidenceRecord
from fpe.kernel.decision_spi import DecisionInputs
from fpe.kernel.errors import EvidenceInsufficient, NotImplementedMode
from fpe.kernel.evidence_gate import require_sufficient_evidence
from fpe.packs import default_registry
from fpe.packs.multi_period_v1 import MultiPeriodStockTargetModel

T0 = datetime(2026, 6, 1, tzinfo=timezone.utc)


def _sufficient_evidence(capability_id: str, **overrides: Any) -> EvidenceRecord:
    values: dict[str, Any] = dict(
        capability_id=capability_id,
        evaluation_start=T0,
        evaluation_end=T0 + timedelta(days=90),
        sample_size=50,
        single_period_shortfall_summary=(
            "SYNTHETIC TEST FIXTURE — not real evidence. Constructed only to prove "
            "require_sufficient_evidence() accepts a record that meets its own thresholds."
        ),
        approved_by="test-fixture-not-a-real-approver",
        approved_at=T0 + timedelta(days=91),
        evidence_refs=("synthetic-fixture-ref-1",),
    )
    values.update(overrides)
    return EvidenceRecord(**values)


def test_evidence_record_requires_timezone_aware_datetimes() -> None:
    with pytest.raises(Exception):
        _sufficient_evidence("cap", evaluation_start=datetime(2026, 6, 1))


def test_evidence_record_rejects_end_before_start() -> None:
    with pytest.raises(Exception):
        _sufficient_evidence("cap", evaluation_end=T0 - timedelta(days=1))


def test_evidence_record_requires_approver() -> None:
    with pytest.raises(Exception):
        _sufficient_evidence("cap", approved_by="")


def test_evidence_record_requires_shortfall_summary() -> None:
    with pytest.raises(Exception):
        _sufficient_evidence("cap", single_period_shortfall_summary="")


def test_evidence_record_requires_evidence_refs() -> None:
    with pytest.raises(Exception):
        _sufficient_evidence("cap", evidence_refs=())


def test_is_sufficient_fails_short_evaluation_window() -> None:
    record = _sufficient_evidence("cap", evaluation_end=T0 + timedelta(days=10))
    assert not record.is_sufficient()


def test_is_sufficient_fails_small_sample() -> None:
    record = _sufficient_evidence("cap", sample_size=5)
    assert not record.is_sufficient()


def test_is_sufficient_passes_when_both_thresholds_met() -> None:
    record = _sufficient_evidence("cap")
    assert record.is_sufficient()


def test_require_sufficient_evidence_raises_when_absent() -> None:
    inputs = DecisionInputs(values={})
    with pytest.raises(EvidenceInsufficient):
        require_sufficient_evidence(inputs, "cap")


def test_require_sufficient_evidence_raises_on_capability_mismatch() -> None:
    inputs = DecisionInputs(values={"evidence_record": _sufficient_evidence("other-cap")})
    with pytest.raises(EvidenceInsufficient):
        require_sufficient_evidence(inputs, "cap")


def test_require_sufficient_evidence_raises_on_thin_evidence() -> None:
    inputs = DecisionInputs(values={"evidence_record": _sufficient_evidence("cap", sample_size=1)})
    with pytest.raises(EvidenceInsufficient):
        require_sufficient_evidence(inputs, "cap")


def test_require_sufficient_evidence_passes_with_sufficient_record() -> None:
    record = _sufficient_evidence("cap")
    inputs = DecisionInputs(values={"evidence_record": record})
    assert require_sufficient_evidence(inputs, "cap") is record


def test_multi_period_model_is_registered_but_inert_without_evidence() -> None:
    manifest, model = default_registry().resolve(
        MultiPeriodStockTargetModel.decision_level,
        MultiPeriodStockTargetModel.plugin_id,
        MultiPeriodStockTargetModel.plugin_version,
    )
    assert manifest.plugin_id == "fpe.decision.stock_target_multi_period"
    with pytest.raises(EvidenceInsufficient):
        model.validate_inputs(None, DecisionInputs(values={}), None)  # type: ignore[arg-type]
    with pytest.raises(EvidenceInsufficient):
        model.optimize(None, DecisionInputs(values={}), None)  # type: ignore[arg-type]


def test_multi_period_model_with_sufficient_evidence_is_honestly_not_implemented() -> None:
    manifest, model = default_registry().resolve(
        MultiPeriodStockTargetModel.decision_level,
        MultiPeriodStockTargetModel.plugin_id,
        MultiPeriodStockTargetModel.plugin_version,
    )
    inputs = DecisionInputs(
        values={"evidence_record": _sufficient_evidence(MultiPeriodStockTargetModel.plugin_id)}
    )
    # Gate passes -> reaches the (deliberately) unimplemented optimization logic,
    # never a silently-produced decision.
    with pytest.raises(NotImplementedMode):
        model.optimize(None, inputs, None)  # type: ignore[arg-type]


def test_fill_probability_and_intraday_replan_are_gated() -> None:
    from fpe.execution.fill_probability import estimate_fill_probability
    from fpe.execution.intraday_replan import should_replan_intraday

    with pytest.raises(EvidenceInsufficient):
        estimate_fill_probability(None, participation_rate=0.1)
    with pytest.raises(EvidenceInsufficient):
        should_replan_intraday(None, elapsed_fraction_of_horizon=0.5)

    sufficient_fill = _sufficient_evidence("fpe.execution.fill_probability_model")
    with pytest.raises(NotImplementedMode):
        estimate_fill_probability(sufficient_fill, participation_rate=0.1)

    sufficient_replan = _sufficient_evidence("fpe.execution.intraday_replanning")
    with pytest.raises(NotImplementedMode):
        should_replan_intraday(sufficient_replan, elapsed_fraction_of_horizon=0.5)
