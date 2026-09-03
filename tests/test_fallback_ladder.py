"""W-X-3: the Policy-declared fallback ladder executor.

Uses a fake DecisionModel rather than coercing the real SLSQP solver into
failing on cue — what matters here is the orchestrator's stage-walking
logic (try PRIMARY, catch a solver-class failure, apply the next stage's
tightening overrides, hand off to a closed-form fallback, stop at the first
stage that also passes audit), not any particular numerical optimizer
behavior. The real StrategyBudgetModel is exercised end-to-end by
test_engine_end_to_end.py, which never declares a ladder and so always
takes the single-PRIMARY-stage path unchanged from 0.1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

from fpe.application.orchestrator import PreparedRun, _solve_with_fallback_ladder
from fpe.application.run_spec import ComponentSelection, RunSpec
from fpe.kernel.contracts import DecisionLevel, FileReference, RunContext, RunStatus
from fpe.kernel.decision_spi import DecisionInputs
from fpe.kernel.errors import PolicyError, SolverFailure
from fpe.kernel.policy import CompiledPolicy, compile_policy


def _context() -> RunContext:
    return RunContext(
        run_id="ladder-test",
        decision_at=datetime(2026, 9, 3, 15, 0, tzinfo=timezone.utc),
        known_at_cutoff=datetime(2026, 9, 3, 9, 30, tzinfo=timezone.utc),
        decision_level=DecisionLevel.STRATEGY_BUDGET,
        policy_sha256="a" * 64,
        seed=1,
        publish_root=Path("/tmp/ladder-test-runs"),
    )


def _spec(context: RunContext) -> RunSpec:
    return RunSpec(
        source_path=Path("/tmp/ladder-test-run-spec.yaml"),
        context=context,
        valid_from=context.decision_at.date(),
        policy=FileReference(Path("/tmp/ladder-test-policy.yaml")),
        inputs={},
        decision_component=ComponentSelection(plugin_id="fake", plugin_version="0.0.0"),
    )


def _policy_with_ladder(stages: list[dict]) -> CompiledPolicy:
    raw = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": "STRATEGY_BUDGET",
        "constraints": {"min_cash": 0.2, "max_total_allocation": 0.8, "default_max_strategy_weight": 0.45},
        "common": {"fallback_ladder": stages},
    }
    return compile_policy(raw)


@dataclass(frozen=True)
class _FakeSolution:
    status: RunStatus
    diagnostics: tuple = ()

    def authoritative_payload(self) -> dict:
        return {"status": self.status.value, "allocations": []}

    def diagnostic_payload(self) -> dict:
        return {}

    def decision_payload(self) -> dict:
        return {"status": self.status.value, "allocations": []}


class _FlakyThenCashModel:
    decision_level = DecisionLevel.STRATEGY_BUDGET

    def __init__(self) -> None:
        self.calls: list[str] = []

    def apply_stage_overrides(self, policy, overrides):
        return policy.extension

    def optimize(self, context, inputs, policy):
        self.calls.append("PRIMARY")
        raise SolverFailure("synthetic PRIMARY failure")

    def fallback_solution(self, context, inputs, policy, stage):
        self.calls.append(stage.objective)
        if stage.objective == "CASH":
            return _FakeSolution(status=RunStatus.OPTIMAL)
        raise SolverFailure(f"fake model has no fallback for {stage.objective}")


class _AlwaysFailsModel:
    decision_level = DecisionLevel.STRATEGY_BUDGET

    def apply_stage_overrides(self, policy, overrides):
        return policy.extension

    def optimize(self, context, inputs, policy):
        raise SolverFailure("PRIMARY always fails")

    def fallback_solution(self, context, inputs, policy, stage):
        raise SolverFailure(f"{stage.objective} always fails too")


def test_ladder_falls_through_to_cash_stage_after_primary_fails() -> None:
    context = _context()
    policy = _policy_with_ladder(
        [
            {"stage": "PRIMARY", "status_on_success": "OPTIMAL"},
            {"stage": "SAFE_CASH", "objective": "CASH", "status_on_success": "CASH_FALLBACK"},
        ]
    )
    model = _FlakyThenCashModel()
    prepared = PreparedRun(
        spec=_spec(context),
        policy=policy,
        inputs=DecisionInputs(values={}),
        loaded={},
        component={},
        model=model,
    )
    solution, diagnostics, independent_result = _solve_with_fallback_ladder(prepared)

    assert model.calls == ["PRIMARY", "CASH"]
    assert solution.status is RunStatus.CASH_FALLBACK
    assert independent_result is None  # no strategy_returns input in this synthetic spec
    codes = [d.code for d in diagnostics]
    assert codes.count("FALLBACK_STAGE_ENTERED") == 2  # one for the PRIMARY failure, one for entering CASH


def test_ladder_raises_when_every_stage_fails() -> None:
    context = _context()
    policy = _policy_with_ladder(
        [
            {"stage": "PRIMARY", "status_on_success": "OPTIMAL"},
            {"stage": "SAFE_CASH", "objective": "CASH", "status_on_success": "CASH_FALLBACK"},
        ]
    )
    prepared = PreparedRun(
        spec=_spec(context),
        policy=policy,
        inputs=DecisionInputs(values={}),
        loaded={},
        component={},
        model=_AlwaysFailsModel(),
    )
    with pytest.raises(SolverFailure):
        _solve_with_fallback_ladder(prepared)


def test_ladder_without_declared_stages_is_a_single_primary_stage() -> None:
    policy = _policy_with_ladder([])
    assert len(policy.fallback_ladder) == 1
    assert policy.fallback_ladder[0].stage == "PRIMARY"
    assert policy.fallback_ladder[0].status_on_success is RunStatus.OPTIMAL


@pytest.mark.parametrize(
    "key,loosening_value",
    [
        ("risk_aversion_multiplier", 0.5),
        ("weight_change_penalty_multiplier", 0.9),
        ("max_turnover_multiplier", 1.5),
        ("max_total_allocation_multiplier", 1.2),
        ("derisk_factor", 1.5),
    ],
)
def test_fallback_ladder_rejects_loosening_overrides(key: str, loosening_value: float) -> None:
    with pytest.raises(PolicyError, match="tighten"):
        _policy_with_ladder(
            [
                {"stage": "PRIMARY", "status_on_success": "OPTIMAL"},
                {
                    "stage": "TIGHTEN",
                    "status_on_success": "SOFT_RELAXED",
                    "overrides": {key: loosening_value},
                },
            ]
        )


def test_fallback_ladder_rejects_unknown_override_key() -> None:
    with pytest.raises(PolicyError, match="unsupported fallback override key"):
        _policy_with_ladder(
            [
                {"stage": "PRIMARY", "status_on_success": "OPTIMAL"},
                {"stage": "X", "overrides": {"totally_made_up_knob": 2.0}},
            ]
        )


def test_fallback_ladder_rejects_non_primary_first_stage() -> None:
    with pytest.raises(PolicyError, match="PRIMARY"):
        _policy_with_ladder([{"stage": "NOT_PRIMARY"}])
