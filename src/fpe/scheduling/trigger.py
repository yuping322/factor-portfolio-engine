from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from fpe.kernel.errors import ContractError

_ALLOWED_SCHEDULE_KINDS = ("DAILY", "HOURLY", "EVENT")


@dataclass(frozen=True)
class TriggerDefinition:
    """One scheduled (or event-driven) production rule for a decision run.
    ``run_spec_template`` is a path to a RunSpec whose ``run_id``,
    ``decision_at`` and ``known_at_cutoff`` this trigger overrides at fire
    time — everything else in the template (policy, inputs, component
    selection) is used as declared.
    """

    trigger_id: str
    schedule_kind: str
    run_spec_template: str
    run_id_prefix: str
    known_at_cutoff_lag: timedelta = timedelta(0)

    def __post_init__(self) -> None:
        if self.schedule_kind not in _ALLOWED_SCHEDULE_KINDS:
            raise ContractError(f"unsupported schedule_kind: {self.schedule_kind}")
        if not self.trigger_id or not self.run_id_prefix:
            raise ContractError("trigger_id and run_id_prefix are required")
        if self.known_at_cutoff_lag < timedelta(0):
            raise ContractError("known_at_cutoff_lag must not be negative")


@dataclass(frozen=True)
class TriggerFiring:
    trigger_id: str
    run_id: str
    decision_at: datetime
    known_at_cutoff: datetime
    run_spec_template: str


def render_firing(trigger: TriggerDefinition, decision_at: datetime) -> TriggerFiring:
    """Pure function: given a trigger and the wall-clock time it fired,
    produces the run_id/decision_at/known_at_cutoff triple a Worker uses to
    override the RunSpec template. Deterministic and independently testable
    without a real scheduler daemon."""
    if decision_at.tzinfo is None:
        raise ContractError("decision_at must include a timezone")
    known_at_cutoff = decision_at - trigger.known_at_cutoff_lag
    run_id = f"{trigger.run_id_prefix}-{decision_at.strftime('%Y%m%dT%H%M%S')}"
    return TriggerFiring(
        trigger_id=trigger.trigger_id,
        run_id=run_id,
        decision_at=decision_at,
        known_at_cutoff=known_at_cutoff,
        run_spec_template=trigger.run_spec_template,
    )
