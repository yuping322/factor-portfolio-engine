from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from fpe.kernel.errors import ContractError

# Deliberately conservative and, in the spirit of the gate itself, not
# tunable by the very capability whose activation they gate: a Pack behind
# an evidence gate imports these floors but never lowers them at runtime.
MIN_EVALUATION_DAYS = 60
MIN_SAMPLE_SIZE = 20


@dataclass(frozen=True)
class EvidenceRecord:
    """A structured claim that a P6-and-beyond capability (multi-period
    control, fill probability modeling, intraday replanning) has been
    justified by stable out-of-sample Paper or production evidence
    (ADR-0002 section 6, target-system.md section 12's P6 gate).

    This repository has no live Paper-trading or execution history to
    produce a real one from — every EvidenceRecord used in this codebase's
    own tests is a synthetic fixture explicitly constructed to test the
    *gate*, never asserted to represent real evidence. Constructing an
    instance is not itself a claim that the evidence is real; that claim
    is made by whoever sets ``approved_by`` to an actual governance
    identity and points ``evidence_refs`` at actual reviewed artifacts.
    """

    capability_id: str
    evaluation_start: datetime
    evaluation_end: datetime
    sample_size: int
    single_period_shortfall_summary: str
    approved_by: str
    approved_at: datetime
    evidence_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        for field_name, value in (
            ("evaluation_start", self.evaluation_start),
            ("evaluation_end", self.evaluation_end),
            ("approved_at", self.approved_at),
        ):
            if value.tzinfo is None:
                raise ContractError(f"EvidenceRecord.{field_name} must include a timezone")
        if self.evaluation_end <= self.evaluation_start:
            raise ContractError("EvidenceRecord.evaluation_end must be after evaluation_start")
        if self.sample_size < 0:
            raise ContractError("EvidenceRecord.sample_size must be non-negative")
        if not self.approved_by:
            raise ContractError("EvidenceRecord.approved_by is required")
        if not self.single_period_shortfall_summary:
            raise ContractError(
                "EvidenceRecord.single_period_shortfall_summary is required: the record must state "
                "*what* single-period near-line decisions failed to capture, not just that a review "
                "happened"
            )
        if not self.evidence_refs:
            raise ContractError("EvidenceRecord.evidence_refs must point at reviewed source artifacts")

    def is_sufficient(
        self,
        *,
        min_evaluation_days: int = MIN_EVALUATION_DAYS,
        min_sample_size: int = MIN_SAMPLE_SIZE,
    ) -> bool:
        span = self.evaluation_end - self.evaluation_start
        return span >= timedelta(days=min_evaluation_days) and self.sample_size >= min_sample_size
