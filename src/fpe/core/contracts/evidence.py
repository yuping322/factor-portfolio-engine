from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from fpe.core.errors import ContractError

MIN_EVALUATION_DAYS = 60
MIN_SAMPLE_SIZE = 20


@dataclass(frozen=True)
class EvidenceRecord:
    """Structured claim that a P6+ capability is justified by OOS evidence."""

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
            raise ContractError("EvidenceRecord.single_period_shortfall_summary is required")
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
