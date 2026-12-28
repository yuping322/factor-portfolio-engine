from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

from fpe.core.contracts import Diagnostic, RunContext, Severity
from fpe.core.errors import ContractError, DataBlocked, TemporalError
from fpe.core.numerics import is_bool_like


def is_tz_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _is_nat_like(value: Any) -> bool:
    if value is None:
        return True
    return type(value).__name__ == "NaTType" or str(value) == "NaT"


def parse_iso_datetime(
    value: Any,
    *,
    field: str,
    error_cls: type[Exception] = TemporalError,
) -> datetime:
    """Parse a timezone-aware ISO-8601 datetime (or datetime/Timestamp object)."""
    if is_bool_like(value) or _is_nat_like(value):
        raise error_cls(f"{field} must be a timezone-aware ISO-8601 datetime, got {value!r}")
    if isinstance(value, datetime):
        to_pydatetime = getattr(value, "to_pydatetime", None)
        if callable(to_pydatetime):
            converted = to_pydatetime()
            if not isinstance(converted, datetime):
                raise error_cls(f"{field} must be a timezone-aware ISO-8601 datetime, got {converted!r}")
            dt = converted
        else:
            dt = value
    elif isinstance(value, date):
        raise error_cls(f"{field} must include a time and timezone, got date {value!r}")
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise error_cls(f"{field} must be a non-empty ISO-8601 datetime")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise error_cls(f"{field} is not a valid ISO-8601 datetime: {value!r}") from exc
    else:
        raise error_cls(f"{field} must be a timezone-aware ISO-8601 datetime, got {type(value).__name__}")
    if not is_tz_aware(dt):
        raise error_cls(f"{field} must include a timezone: {value!r}")
    return dt


def parse_datetime(value: object, field: str) -> datetime:
    """Parse a timezone-aware ISO-8601 datetime, raising ContractError on invalid input."""
    return parse_iso_datetime(value, field=field, error_cls=ContractError)


def parse_timestamp_utc(
    value: Any,
    *,
    field: str,
    error_cls: type[Exception] = TemporalError,
) -> datetime:
    """Parse a timezone-aware datetime/Timestamp/ISO string and normalize it to UTC."""
    return parse_iso_datetime(value, field=field, error_cls=error_cls).astimezone(timezone.utc)


def parse_iso_date(
    value: Any,
    *,
    field: str,
    error_cls: type[Exception] = TemporalError,
) -> date:
    """Parse a calendar date (YYYY-MM-DD or datetime.date, rejecting datetime/bool)."""
    if is_bool_like(value) or value is None or _is_nat_like(value):
        raise error_cls(f"{field} must be a valid ISO date, got {value!r}")
    if isinstance(value, datetime):
        raise error_cls(f"{field} must be a calendar date (YYYY-MM-DD), not datetime: {value!r}")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return date.fromisoformat(text)
        except ValueError as exc:
            raise error_cls(f"{field} is not a valid ISO date (YYYY-MM-DD): {value!r}") from exc
    raise error_cls(f"{field} must be a valid ISO date, got {type(value).__name__}")


def parse_trade_date_series(values: Any, *, field: str, error_cls: type[Exception] = DataBlocked) -> Any:
    """Parse a pandas Series of calendar trade dates strictly (rejects numeric/bool/NaT/invalid dates)."""
    import numbers

    import pandas as pd

    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        raise error_cls(f"{field} must contain date values, not numeric/boolean dtype {series.dtype}")
    if series.dtype == object:
        for item in series:
            if is_bool_like(item) or isinstance(item, numbers.Number):
                raise error_cls(f"{field} contains numeric/boolean value {item!r} instead of a date")
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        raise error_cls(f"{field} contains invalid dates")
    return parsed


def parse_utc_timestamp_series(
    values: Any, *, field: str, error_cls: type[Exception] = DataBlocked
) -> list[datetime]:
    """Parse every row in a sequence/Series to a timezone-aware UTC datetime (fail-closed on naive/NaT)."""
    return [parse_timestamp_utc(item, field=field, error_cls=error_cls) for item in values]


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
            if not is_tz_aware(value):
                raise TemporalError(f"SnapshotHeader.{field_name} must include a timezone")
        if self.valid_until is not None and not is_tz_aware(self.valid_until):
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
    if not is_tz_aware(max_known_at) or not is_tz_aware(header_known_at):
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
