from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fpe.kernel.errors import ContractError, InfrastructureError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    decision_level TEXT NOT NULL,
    status TEXT NOT NULL,
    decision_sha256 TEXT NOT NULL,
    policy_sha256 TEXT NOT NULL,
    decision_at TEXT NOT NULL,
    known_at_cutoff TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    bundle_uri TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS releases (
    portfolio_release_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    valid_until TEXT,
    approval_state TEXT NOT NULL,
    approved_by TEXT,
    approved_at TEXT,
    superseded_by TEXT
);
CREATE TABLE IF NOT EXISTS execution_bundles (
    bundle_id TEXT PRIMARY KEY,
    portfolio_release_id TEXT NOT NULL REFERENCES releases(portfolio_release_id),
    bundle_uri TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class RunIndexRecord:
    run_id: str
    decision_level: str
    status: str
    decision_sha256: str
    policy_sha256: str
    decision_at: str
    known_at_cutoff: str
    valid_from: str
    bundle_uri: str
    created_at: str


class RunIndex:
    """The run/release index (implementation-plan.md W-O-4): a local SQLite
    file, its path given by config. The schema and the approval state
    machine it enforces are the actual deliverable, not the choice of
    database — record_release() can only ever write PENDING, and
    approve_release() is the sole path to APPROVED. This file has no
    function that lets a Release write itself into APPROVED
    (implementation-plan.md's technical rendering of ADR-0001 section 6:
    "the optimizer never approves its own output"). That guarantee holds
    regardless of what sits behind these three methods; pointing them at
    PostgreSQL later (for concurrent multi-writer access, or to add a
    database-role grant on top of the API-level restriction as defense in
    depth) is a config change, not a redesign — do it when there is a
    real deployment that needs it, not speculatively.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = str(path)
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def record_run(self, record: RunIndexRecord) -> None:
        with closing(self._connect()) as conn:
            try:
                conn.execute(
                    "INSERT INTO runs (run_id, decision_level, status, decision_sha256, policy_sha256, "
                    "decision_at, known_at_cutoff, valid_from, bundle_uri, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        record.run_id,
                        record.decision_level,
                        record.status,
                        record.decision_sha256,
                        record.policy_sha256,
                        record.decision_at,
                        record.known_at_cutoff,
                        record.valid_from,
                        record.bundle_uri,
                        record.created_at,
                    ),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise InfrastructureError(f"run {record.run_id} already indexed") from exc

    def record_release(self, *, portfolio_release_id: str, run_id: str, valid_until: str | None) -> None:
        """Always inserts with approval_state=PENDING. There is no
        parameter here that can set any other state — see class docstring."""
        with closing(self._connect()) as conn:
            try:
                conn.execute(
                    "INSERT INTO releases (portfolio_release_id, run_id, valid_until, approval_state) "
                    "VALUES (?, ?, ?, 'PENDING')",
                    (portfolio_release_id, run_id, valid_until),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise InfrastructureError(f"release {portfolio_release_id} already indexed") from exc

    def approve_release(self, portfolio_release_id: str, *, approved_by: str, approved_at: str) -> None:
        if not approved_by:
            raise ContractError("approve_release requires a non-empty approved_by")
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "UPDATE releases SET approval_state = 'APPROVED', approved_by = ?, approved_at = ? "
                "WHERE portfolio_release_id = ? AND approval_state = 'PENDING'",
                (approved_by, approved_at, portfolio_release_id),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise InfrastructureError(f"release {portfolio_release_id} not found or not in PENDING state")

    def reject_release(self, portfolio_release_id: str) -> None:
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "UPDATE releases SET approval_state = 'REJECTED' "
                "WHERE portfolio_release_id = ? AND approval_state = 'PENDING'",
                (portfolio_release_id,),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise InfrastructureError(f"release {portfolio_release_id} not found or not in PENDING state")

    def get_release(self, portfolio_release_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM releases WHERE portfolio_release_id = ?", (portfolio_release_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def record_execution_bundle(
        self, *, bundle_id: str, portfolio_release_id: str, bundle_uri: str, created_at: str
    ) -> None:
        with closing(self._connect()) as conn:
            try:
                conn.execute(
                    "INSERT INTO execution_bundles (bundle_id, portfolio_release_id, bundle_uri, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (bundle_id, portfolio_release_id, bundle_uri, created_at),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise InfrastructureError(f"execution bundle {bundle_id} already indexed") from exc
