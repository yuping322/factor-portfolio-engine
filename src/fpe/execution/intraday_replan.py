from __future__ import annotations

from fpe.kernel.contracts import EvidenceRecord
from fpe.kernel.errors import EvidenceInsufficient, NotImplementedMode

_CAPABILITY_ID = "fpe.execution.intraday_replanning"


def should_replan_intraday(evidence: EvidenceRecord | None, *, elapsed_fraction_of_horizon: float) -> bool:
    """P6 scaffold (implementation-plan.md W-P6-3): deciding whether an
    in-flight decision horizon should be re-planned before its scheduled
    next run, rather than always waiting for the next scheduled/event
    trigger. Gated identically to the other P6 scaffolds: this repository
    has no Paper/production evidence that single nearline decisions are
    insufficient, so this always raises rather than guessing.
    """
    if evidence is None or evidence.capability_id != _CAPABILITY_ID or not evidence.is_sufficient():
        raise EvidenceInsufficient(
            f"{_CAPABILITY_ID} requires a sufficient EvidenceRecord naming this capability; none was supplied"
        )
    raise NotImplementedMode(
        f"{_CAPABILITY_ID}: the evidence gate passed, but intraday replanning is not implemented"
    )
