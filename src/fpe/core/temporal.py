from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from fpe.core.contracts import Diagnostic, RunContext, Severity
from fpe.core.errors import ContractError, DataBlocked, TemporalError


@dataclass(frozen=True)
class SnapshotHeader:
    """Common time and provenance head required on every input snapshot.

    ``as_of`` is the market time the data describes; ``known_at`` is when the
    system actually obtained it. Any ``known_at`` after the run's
    ``known_at_cutoff`` must fail closed, never be silently dropped.
    """

    schema_version: str
    source_id: str
    source_version: str
    as_of: datetime
    known_at: datetime
    valid_until: datetime | None
    sha256: str

    def __post_init__(self) -> None:
        for field_name, value in (("as_of", self.as_of), ("known_at", self.known_at)):
            if value.tzinfo is None:
                raise TemporalError(f"SnapshotHeader.{field_name} must include a timezone")
        if self.valid_until is not None and self.valid_until.tzinfo is None:
            raise TemporalError("SnapshotHeader.valid_until must include a timezone")
        if not self.schema_version:
            raise ContractError("SnapshotHeader.schema_version is required")
        if not self.source_id or not self.source_version:
            raise ContractError("SnapshotHeader.source_id and source_version are required")
        if not self.sha256:
            raise ContractError("SnapshotHeader.sha256 is required")


def assert_admissible(
    header: SnapshotHeader,
    context: RunContext,
    *,
    component_id: str,
    stale_severity: Severity = Severity.BLOCK,
) -> tuple[Diagnostic, ...]:
    """Validate a snapshot header against a run's temporal boundaries.

    Future data (``known_at`` after cutoff, or ``as_of`` after decision time)
    is always a hard failure. A snapshot past its declared ``valid_until`` is
    a diagnostic whose severity a Policy may raise but never lower below
    ``stale_severity``'s floor of WARNING.
    """
    if header.known_at > context.known_at_cutoff:
        raise DataBlocked(
            f"{component_id}: known_at {header.known_at.isoformat()} is after "
            f"known_at_cutoff {context.known_at_cutoff.isoformat()}"
        )
    if header.as_of > context.decision_at:
        raise DataBlocked(
            f"{component_id}: as_of {header.as_of.isoformat()} is after "
            f"decision_at {context.decision_at.isoformat()}"
        )
    diagnostics: list[Diagnostic] = []
    if header.valid_until is not None and header.valid_until < context.decision_at:
        severity = stale_severity if stale_severity is Severity.BLOCK else Severity.WARNING
        diagnostics.append(
            Diagnostic(
                code="STALE_INPUT",
                severity=severity,
                component_id=component_id,
                message=(
                    f"{component_id}: valid_until {header.valid_until.isoformat()} is before "
                    f"decision_at {context.decision_at.isoformat()}"
                ),
                evidence_refs=(header.source_id,),
                remediation="Refresh the snapshot or widen the Policy staleness grace window explicitly.",
            )
        )
    return tuple(diagnostics)


def assert_row_known_at_admissible(
    max_known_at: datetime,
    header_known_at: datetime,
    context: RunContext,
    *,
    component_id: str,
) -> None:
    """Row-level known_at must never exceed the file-level header's declared bound."""
    if max_known_at.tzinfo is None or header_known_at.tzinfo is None:
        raise TemporalError(f"{component_id}: row and header known_at timestamps must include a timezone")
    if max_known_at > header_known_at:
        raise ContractError(
            f"{component_id}: a row's known_at {max_known_at.isoformat()} exceeds the "
            f"snapshot header's known_at {header_known_at.isoformat()}"
        )
    if max_known_at > context.known_at_cutoff:
        raise DataBlocked(
            f"{component_id}: a row's known_at {max_known_at.isoformat()} is after "
            f"known_at_cutoff {context.known_at_cutoff.isoformat()}"
        )


def parse_datetime(value: object, field: str) -> datetime:
    text = str(value or "")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        result = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ContractError(f"{field} must be an ISO-8601 datetime") from exc
    if result.tzinfo is None:
        raise ContractError(f"{field} must include a timezone")
    return result
