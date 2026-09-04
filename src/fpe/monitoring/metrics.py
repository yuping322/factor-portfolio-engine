from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RunOutcomeSummary:
    """One run's outcome, in the shape monitoring/metrics.py needs — a
    thin projection of a Run Bundle's manifest.json plus whether replay
    was later checked and whether it matched."""

    run_id: str
    status: str
    replay_checked: bool = False
    replay_matched: bool = True


def solve_success_rate(runs: Sequence[RunOutcomeSummary]) -> float:
    """Fraction of runs that reached a decision-bearing status rather than
    NO_DECISION or an unhandled failure. Runs are expected to already be
    filtered to a time window by the caller."""
    if not runs:
        return 1.0
    decision_statuses = {
        "OPTIMAL",
        "OPTIMAL_INACCURATE",
        "SOFT_RELAXED",
        "ANCHOR_FALLBACK",
        "CASH_FALLBACK",
    }
    succeeded = sum(1 for run in runs if run.status in decision_statuses)
    return succeeded / len(runs)


def audit_failure_rate(runs: Sequence[RunOutcomeSummary]) -> float:
    if not runs:
        return 0.0
    failed = sum(1 for run in runs if run.status == "AUDIT_FAILED")
    return failed / len(runs)


def replay_failure_rate(runs: Sequence[RunOutcomeSummary]) -> float:
    """Only counts runs that were actually replay-checked; an un-checked
    run contributes to neither the numerator nor denominator, since
    "never checked" and "checked and passed" are not the same claim."""
    checked = [run for run in runs if run.replay_checked]
    if not checked:
        return 0.0
    failed = sum(1 for run in checked if not run.replay_matched)
    return failed / len(checked)


def status_distribution(runs: Sequence[RunOutcomeSummary]) -> Mapping[str, int]:
    counts: dict[str, int] = {}
    for run in runs:
        counts[run.status] = counts.get(run.status, 0) + 1
    return counts
