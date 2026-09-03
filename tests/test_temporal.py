from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from fpe.kernel.contracts import DecisionLevel, RunContext, Severity
from fpe.kernel.errors import DataBlocked, TemporalError
from fpe.kernel.temporal import SnapshotHeader, assert_admissible, assert_row_known_at_admissible


def _context(**overrides) -> RunContext:
    values = {
        "run_id": "t1",
        "decision_at": datetime(2026, 9, 3, 15, 0, tzinfo=timezone.utc),
        "known_at_cutoff": datetime(2026, 9, 3, 9, 30, tzinfo=timezone.utc),
        "decision_level": DecisionLevel.STRATEGY_BUDGET,
        "policy_sha256": "a" * 64,
        "seed": 1,
        "publish_root": None,
    }
    values.update(overrides)
    import pathlib

    values["publish_root"] = values["publish_root"] or pathlib.Path("/tmp/runs")
    return RunContext(**values)


def _header(**overrides) -> SnapshotHeader:
    values = {
        "schema_version": "alpha_snapshot/1.0",
        "source_id": "src",
        "source_version": "1.0.0",
        "as_of": datetime(2026, 9, 3, 9, 0, tzinfo=timezone.utc),
        "known_at": datetime(2026, 9, 3, 9, 15, tzinfo=timezone.utc),
        "valid_until": datetime(2026, 9, 10, tzinfo=timezone.utc),
        "sha256": "b" * 64,
    }
    values.update(overrides)
    return SnapshotHeader(**values)


def test_snapshot_header_requires_timezone() -> None:
    with pytest.raises(TemporalError):
        _header(as_of=datetime(2026, 9, 3, 9, 0))


def test_future_known_at_is_blocked() -> None:
    header = _header(known_at=datetime(2026, 9, 3, 10, 0, tzinfo=timezone.utc))
    with pytest.raises(DataBlocked):
        assert_admissible(header, _context(), component_id="test")


def test_future_as_of_is_blocked() -> None:
    header = _header(as_of=datetime(2026, 9, 3, 16, 0, tzinfo=timezone.utc))
    with pytest.raises(DataBlocked):
        assert_admissible(header, _context(), component_id="test")


def test_stale_valid_until_produces_block_diagnostic_by_default() -> None:
    header = _header(valid_until=datetime(2026, 9, 3, 8, 0, tzinfo=timezone.utc))
    diagnostics = assert_admissible(header, _context(), component_id="test")
    assert len(diagnostics) == 1
    assert diagnostics[0].code == "STALE_INPUT"
    assert diagnostics[0].severity is Severity.BLOCK


def test_fresh_header_has_no_diagnostics() -> None:
    assert assert_admissible(_header(), _context(), component_id="test") == ()


def test_row_known_at_cannot_exceed_header() -> None:
    header = _header()
    with pytest.raises(Exception):
        assert_row_known_at_admissible(
            header.known_at + timedelta(minutes=1), header.known_at, _context(), component_id="test"
        )


def test_row_known_at_within_header_bound_passes() -> None:
    header = _header()
    # Should not raise: a row's known_at at or before the header's is fine.
    assert_row_known_at_admissible(header.known_at, header.known_at, _context(), component_id="test")
    assert_row_known_at_admissible(
        header.known_at - timedelta(minutes=1), header.known_at, _context(), component_id="test"
    )


def test_row_known_at_within_header_but_after_cutoff_is_blocked() -> None:
    # A revised/re-dated header could technically claim a known_at within its own
    # declared bound while still being later than the run's own cutoff; this must
    # still fail closed rather than only checking the header-internal relationship.
    context = _context()
    late_known_at = context.known_at_cutoff + timedelta(hours=1)
    with pytest.raises(DataBlocked):
        assert_row_known_at_admissible(late_known_at, late_known_at, context, component_id="test")


def test_stale_severity_param_can_be_set_to_warning() -> None:
    header = _header(valid_until=datetime(2026, 9, 3, 8, 0, tzinfo=timezone.utc))
    diagnostics = assert_admissible(header, _context(), component_id="test", stale_severity=Severity.WARNING)
    assert len(diagnostics) == 1
    assert diagnostics[0].severity is Severity.WARNING
