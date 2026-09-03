from __future__ import annotations

from fpe.kernel.contracts import EvidenceRecord
from fpe.kernel.decision_spi import DecisionInputs
from fpe.kernel.errors import EvidenceInsufficient


def require_sufficient_evidence(inputs: DecisionInputs, capability_id: str) -> EvidenceRecord:
    """The one function every P6-and-beyond capability must call before
    doing anything else. Raises EvidenceInsufficient — never silently
    degrades, never proceeds with a "best effort" partial evidence base —
    unless a caller-supplied EvidenceRecord names this exact capability
    and meets its minimum evaluation window and sample size
    (ADR-0002 section 6, target-system.md section 12's P6 gate).
    """
    record = inputs.optional("evidence_record", EvidenceRecord)
    if record is None:
        raise EvidenceInsufficient(f"{capability_id} requires an 'evidence_record' input; none was supplied")
    if record.capability_id != capability_id:
        raise EvidenceInsufficient(
            f"evidence_record.capability_id {record.capability_id!r} does not match "
            f"the requesting capability {capability_id!r}"
        )
    if not record.is_sufficient():
        raise EvidenceInsufficient(
            f"evidence_record for {capability_id} does not meet the minimum evaluation "
            f"window/sample size gate (evaluated {record.evaluation_start.isoformat()} to "
            f"{record.evaluation_end.isoformat()}, sample_size={record.sample_size})"
        )
    return record
