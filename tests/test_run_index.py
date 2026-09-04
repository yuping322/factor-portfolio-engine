from __future__ import annotations

from pathlib import Path

import pytest

from fpe.kernel.errors import ContractError, InfrastructureError
from fpe.storage.run_index import RunIndex, RunIndexRecord


def _record(**overrides) -> RunIndexRecord:
    values = dict(
        run_id="run1",
        decision_level="STOCK_TARGET",
        status="OPTIMAL",
        decision_sha256="a" * 64,
        policy_sha256="b" * 64,
        decision_at="2026-09-03T18:00:00+08:00",
        known_at_cutoff="2026-09-03T17:00:00+08:00",
        valid_from="2026-09-04",
        bundle_uri="file:///runs/run1",
        created_at="2026-09-03T18:00:01+08:00",
    )
    values.update(overrides)
    return RunIndexRecord(**values)


def test_record_run_and_duplicate_rejected(tmp_path: Path) -> None:
    index = RunIndex(tmp_path / "index.sqlite")
    index.record_run(_record())
    with pytest.raises(InfrastructureError, match="already indexed"):
        index.record_run(_record())


def test_release_starts_pending_regardless_of_caller(tmp_path: Path) -> None:
    index = RunIndex(tmp_path / "index.sqlite")
    index.record_run(_record())
    index.record_release(portfolio_release_id="pr1", run_id="run1", valid_until=None)
    release = index.get_release("pr1")
    assert release is not None
    assert release["approval_state"] == "PENDING"


def test_approve_release_transitions_from_pending(tmp_path: Path) -> None:
    index = RunIndex(tmp_path / "index.sqlite")
    index.record_run(_record())
    index.record_release(portfolio_release_id="pr1", run_id="run1", valid_until=None)
    index.approve_release("pr1", approved_by="governance-service", approved_at="2026-09-03T19:00:00+08:00")
    release = index.get_release("pr1")
    assert release is not None
    assert release["approval_state"] == "APPROVED"
    assert release["approved_by"] == "governance-service"


def test_cannot_approve_already_approved_release(tmp_path: Path) -> None:
    index = RunIndex(tmp_path / "index.sqlite")
    index.record_run(_record())
    index.record_release(portfolio_release_id="pr1", run_id="run1", valid_until=None)
    index.approve_release("pr1", approved_by="governance-service", approved_at="2026-09-03T19:00:00+08:00")
    with pytest.raises(InfrastructureError, match="not found or not in PENDING"):
        index.approve_release("pr1", approved_by="someone-else", approved_at="2026-09-03T20:00:00+08:00")


def test_approve_release_requires_approver_identity(tmp_path: Path) -> None:
    index = RunIndex(tmp_path / "index.sqlite")
    index.record_run(_record())
    index.record_release(portfolio_release_id="pr1", run_id="run1", valid_until=None)
    with pytest.raises(ContractError):
        index.approve_release("pr1", approved_by="", approved_at="2026-09-03T19:00:00+08:00")


def test_record_execution_bundle_requires_existing_release(tmp_path: Path) -> None:
    index = RunIndex(tmp_path / "index.sqlite")
    index.record_run(_record())
    index.record_release(portfolio_release_id="pr1", run_id="run1", valid_until=None)
    index.record_execution_bundle(
        bundle_id="eb1",
        portfolio_release_id="pr1",
        bundle_uri="file:///exec/eb1",
        created_at="2026-09-04T09:00:00+08:00",
    )
    with pytest.raises(InfrastructureError):
        index.record_execution_bundle(
            bundle_id="eb1",
            portfolio_release_id="pr1",
            bundle_uri="file:///exec/eb1-dup",
            created_at="2026-09-04T09:01:00+08:00",
        )
