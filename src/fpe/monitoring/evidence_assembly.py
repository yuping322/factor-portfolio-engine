"""Turns accumulated run history into an EvidenceRecord (batch 9, point
4: before there is real Paper/production history to feed the P6 gate,
simulate the *pipeline* — history in, EvidenceRecord out, gate checked —
end to end, so the gate's logic is proven correct against something
other than a hand-typed fixture).

This module does not itself run anything: it is a pure aggregation step.
tests/test_p6_evidence_simulation.py drives a simulated multi-day Shadow
run through the real STOCK_TARGET engine, accumulates one
``DailyRunRecord`` per day, and calls ``assemble_evidence_record`` on the
result — the same function a real Worker's monitoring job would call
against real accumulated runs once they exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

from fpe.kernel.contracts import EvidenceRecord
from fpe.kernel.errors import ContractError
from fpe.monitoring.metrics import RunOutcomeSummary, audit_failure_rate, solve_success_rate


@dataclass(frozen=True)
class DailyRunRecord:
    """One Shadow/Paper day's outcome — the smallest unit evidence
    assembly needs, deliberately independent of whatever produced it (a
    real Worker, or today, a local simulation loop)."""

    run_id: str
    decision_at: datetime
    outcome: RunOutcomeSummary


def assemble_evidence_record(
    *,
    capability_id: str,
    history: Sequence[DailyRunRecord],
    single_period_shortfall_summary: str,
    approved_by: str,
    approved_at: datetime,
    evidence_refs: Sequence[str],
    min_solve_success_rate: float = 0.9,
    max_audit_failure_rate: float = 0.0,
) -> EvidenceRecord:
    """``evaluation_start``/``evaluation_end``/``sample_size`` are derived
    from ``history`` — never passed in — so an EvidenceRecord this
    function produces cannot claim a longer window or larger sample than
    the runs actually behind it.

    A long, mostly-failed history is not evidence a capability works, so
    this also enforces a quality floor over the *raw* run outcomes
    (``min_solve_success_rate``, ``max_audit_failure_rate``) before
    EvidenceRecord.is_sufficient()'s window/sample-size gate ever sees
    the record. That gate only knows span and count; catching "the runs
    themselves were bad" has to happen here, at assembly time, or not at
    all.
    """
    if not history:
        raise ContractError("cannot assemble an EvidenceRecord from empty history")
    ordered = sorted(history, key=lambda record: record.decision_at)
    outcomes = [record.outcome for record in ordered]

    success_rate = solve_success_rate(outcomes)
    if success_rate < min_solve_success_rate:
        raise ContractError(
            f"history's solve_success_rate ({success_rate:.2f}) is below the evidence quality "
            f"floor ({min_solve_success_rate}) — a run of mostly-failed decisions is not evidence "
            "the capability works, however long the window is"
        )
    failure_rate = audit_failure_rate(outcomes)
    if failure_rate > max_audit_failure_rate:
        raise ContractError(
            f"history's audit_failure_rate ({failure_rate:.2f}) exceeds the evidence quality "
            f"ceiling ({max_audit_failure_rate})"
        )

    return EvidenceRecord(
        capability_id=capability_id,
        evaluation_start=ordered[0].decision_at,
        evaluation_end=ordered[-1].decision_at,
        sample_size=len(ordered),
        single_period_shortfall_summary=single_period_shortfall_summary,
        approved_by=approved_by,
        approved_at=approved_at,
        evidence_refs=tuple(evidence_refs),
    )
