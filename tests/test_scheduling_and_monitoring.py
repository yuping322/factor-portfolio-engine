from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from fpe.kernel.errors import ContractError
from fpe.monitoring.metrics import (
    RunOutcomeSummary,
    audit_failure_rate,
    replay_failure_rate,
    solve_success_rate,
    status_distribution,
)
from fpe.scheduling.trigger import TriggerDefinition, render_firing


def test_trigger_definition_rejects_unknown_schedule_kind() -> None:
    with pytest.raises(ContractError):
        TriggerDefinition(
            trigger_id="t1", schedule_kind="WEEKLY", run_spec_template="run_spec.yaml", run_id_prefix="p"
        )


def test_trigger_definition_rejects_negative_lag() -> None:
    with pytest.raises(ContractError):
        TriggerDefinition(
            trigger_id="t1",
            schedule_kind="DAILY",
            run_spec_template="run_spec.yaml",
            run_id_prefix="p",
            known_at_cutoff_lag=timedelta(hours=-1),
        )


def test_render_firing_applies_lag_and_stable_run_id() -> None:
    trigger = TriggerDefinition(
        trigger_id="t1",
        schedule_kind="DAILY",
        run_spec_template="policy.yaml",
        run_id_prefix="daily",
        known_at_cutoff_lag=timedelta(hours=1),
    )
    decision_at = datetime(2026, 9, 3, 18, 0, tzinfo=timezone.utc)
    firing = render_firing(trigger, decision_at)
    assert firing.known_at_cutoff == decision_at - timedelta(hours=1)
    assert firing.run_id == "daily-20260903T180000"

    again = render_firing(trigger, decision_at)
    assert again.run_id == firing.run_id  # deterministic given the same firing time


def test_render_firing_requires_timezone() -> None:
    trigger = TriggerDefinition(
        trigger_id="t1", schedule_kind="DAILY", run_spec_template="policy.yaml", run_id_prefix="daily"
    )
    with pytest.raises(ContractError):
        render_firing(trigger, datetime(2026, 9, 3, 18, 0))


def test_solve_success_rate() -> None:
    runs = [
        RunOutcomeSummary(run_id="1", status="OPTIMAL"),
        RunOutcomeSummary(run_id="2", status="NO_DECISION"),
        RunOutcomeSummary(run_id="3", status="CASH_FALLBACK"),
    ]
    assert solve_success_rate(runs) == pytest.approx(2 / 3)


def test_solve_success_rate_empty_is_perfect() -> None:
    assert solve_success_rate([]) == 1.0


def test_audit_failure_rate() -> None:
    runs = [
        RunOutcomeSummary(run_id="1", status="OPTIMAL"),
        RunOutcomeSummary(run_id="2", status="AUDIT_FAILED"),
    ]
    assert audit_failure_rate(runs) == pytest.approx(0.5)


def test_replay_failure_rate_only_counts_checked_runs() -> None:
    runs = [
        RunOutcomeSummary(run_id="1", status="OPTIMAL", replay_checked=True, replay_matched=True),
        RunOutcomeSummary(run_id="2", status="OPTIMAL", replay_checked=True, replay_matched=False),
        RunOutcomeSummary(run_id="3", status="OPTIMAL", replay_checked=False),
    ]
    assert replay_failure_rate(runs) == pytest.approx(0.5)


def test_replay_failure_rate_no_checked_runs_is_zero_not_undefined() -> None:
    runs = [RunOutcomeSummary(run_id="1", status="OPTIMAL", replay_checked=False)]
    assert replay_failure_rate(runs) == 0.0


def test_status_distribution() -> None:
    runs = [
        RunOutcomeSummary(run_id="1", status="OPTIMAL"),
        RunOutcomeSummary(run_id="2", status="OPTIMAL"),
        RunOutcomeSummary(run_id="3", status="CASH_FALLBACK"),
    ]
    assert status_distribution(runs) == {"OPTIMAL": 2, "CASH_FALLBACK": 1}
