from __future__ import annotations

from pathlib import Path
from typing import Any

from fpe.core.errors import ContractError, InfrastructureError
from fpe.core.hashing import sha256_file
from fpe.core.json_io import loads_strict_json
from fpe.core.orchestrator import optimize


def replay(run_id: str, publish_root: str | Path) -> dict[str, Any]:
    run_path = Path(publish_root).expanduser().resolve() / run_id
    manifest_path = run_path / "manifest.json"
    resolved_spec_path = run_path / "request" / "resolved_run_spec.yaml"
    if not manifest_path.is_file() or not resolved_spec_path.is_file():
        raise InfrastructureError(f"run is missing manifest or resolved RunSpec: {run_path}")
    manifest = loads_strict_json(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ContractError("run manifest artifacts must be a mapping")
    tampered = []
    for relative, expected_hash in sorted(artifacts.items()):
        artifact = run_path / str(relative)
        if not artifact.is_file() or sha256_file(artifact) != str(expected_hash):
            tampered.append(str(relative))
    if tampered:
        raise ContractError(f"run artifact integrity check failed: {tampered}")
    expected = str(manifest.get("decision_sha256", ""))
    replayed = optimize(resolved_spec_path, publish=False)
    matched = bool(expected) and replayed.decision_sha256 == expected
    if not matched:
        raise ContractError(
            f"replay mismatch for {run_id}: expected {expected}, got {replayed.decision_sha256}"
        )
    return {
        "schema_version": "replay_result/1.0",
        "status": "MATCH",
        "run_id": run_id,
        "decision_sha256": replayed.decision_sha256,
        "manifest_sha256": sha256_file(manifest_path),
    }
