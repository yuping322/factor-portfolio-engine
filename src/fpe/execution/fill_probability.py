from __future__ import annotations

from fpe.kernel.contracts import EvidenceRecord
from fpe.kernel.errors import EvidenceInsufficient, NotImplementedMode

_CAPABILITY_ID = "fpe.execution.fill_probability_model"


def estimate_fill_probability(evidence: EvidenceRecord | None, *, participation_rate: float) -> float:
    """P6 scaffold (implementation-plan.md W-P6-2): estimating the
    probability a given order size fills within a horizon, as opposed to
    assuming everything within the participation cap fills with certainty.
    Gated the same way as packs/multi_period_v1: no real fill-rate history
    exists in this repository to fit such a model against, so this raises
    rather than returning a number nobody can justify.
    """
    if evidence is None or evidence.capability_id != _CAPABILITY_ID or not evidence.is_sufficient():
        raise EvidenceInsufficient(
            f"{_CAPABILITY_ID} requires a sufficient EvidenceRecord naming this capability; none was supplied"
        )
    raise NotImplementedMode(
        f"{_CAPABILITY_ID}: the evidence gate passed, but fill probability modeling is not implemented"
    )
