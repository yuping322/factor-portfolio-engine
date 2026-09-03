"""W-P0-9: prove the P0 kernel refactor did not change 0.1.0's economic
behavior.

``tests/fixtures/migration_0_1_0_bundle`` is a real Run Bundle produced by
the pre-P0-refactor code (commit 58c1046, the last commit before this
kernel restructuring began) against the demo scenario in
scripts/create_demo_inputs.py. It is frozen and committed, not regenerated,
so this test is anchored to actual pre-refactor output rather than to
whatever the current code happens to produce.

Two independent checks:

1. File-level integrity: every artifact hash recorded in the frozen
   manifest.json still matches its file's content. This is unaffected by
   anything in this refactor and mostly guards against the fixture itself
   being corrupted.
2. Economic equivalence: replaying the frozen bundle's *inputs* (not its
   stale resolved_run_spec.yaml, whose absolute paths point at the
   generation-time location and are not meaningful after the fixture was
   relocated into tests/fixtures/) through the *new* code reproduces the
   same allocations, status and cash_weight as the frozen release.

This deliberately does NOT assert decision_sha256 equality between the old
and new runs. W-X-6/W-P0-1 intentionally narrowed what decision_sha256
covers (the quantized target only, not solver metadata), so the hash's
computation changed on purpose; asserting literal equality would be
asserting the wrong invariant. What must not change is the economic
result — see docs/architecture/implementation-plan.md W-P0-9.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import yaml

from fpe import PortfolioEngine

FIXTURE = Path(__file__).parent / "fixtures" / "migration_0_1_0_bundle"


def test_frozen_bundle_artifact_hashes_are_still_valid() -> None:
    manifest = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
    artifacts = manifest["artifacts"]
    assert len(artifacts) > 0
    for relative, expected in artifacts.items():
        path = FIXTURE / relative
        assert path.is_file(), f"missing frozen artifact: {relative}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"frozen artifact tampered or corrupted: {relative}"


def test_new_code_reproduces_0_1_0_economic_result(tmp_path: Path) -> None:
    # Copy the frozen bundle's *snapshotted inputs* into a fresh tmp_path and
    # point a brand-new run_spec/1.0 at them, sidestepping the stale absolute
    # paths baked into the fixture's own resolved_run_spec.yaml.
    shutil.copytree(FIXTURE / "input" / "short_alpha_run_bundle", tmp_path / "saa_run")
    shutil.copy2(FIXTURE / "input" / "role_evidence.yaml", tmp_path / "role_evidence.yaml")
    shutil.copy2(FIXTURE / "input" / "base_profile.yaml", tmp_path / "base_profile.yaml")
    shutil.copy2(FIXTURE / "input" / "policy.yaml", tmp_path / "policy.yaml")

    original_run_spec = yaml.safe_load((FIXTURE / "request" / "run_spec.yaml").read_text(encoding="utf-8"))
    assert original_run_spec["schema_version"] == "run_spec/1.0"
    run_spec = dict(original_run_spec)
    run_spec["run_id"] = "migration_check"
    run_spec["publish_root"] = "runs"
    (tmp_path / "run_spec.yaml").write_text(yaml.safe_dump(run_spec, sort_keys=False), encoding="utf-8")

    frozen_release = json.loads((FIXTURE / "output" / "portfolio_release.json").read_text(encoding="utf-8"))

    result = PortfolioEngine().optimize(tmp_path / "run_spec.yaml")

    # Tolerance, not exact equality: W-X-6 added decision-weight quantization
    # (kernel/hashing.quantize_float), so the new code correctly collapses
    # 0.1.0's raw floating-point noise (e.g. cash_weight == 0.19999999999999996)
    # into a clean published value (0.2). That is the intended behavior change;
    # asserting bit-exact equality here would be asserting the wrong invariant.
    tolerance = 1e-6
    assert result.status == frozen_release["status"]
    assert abs(result.portfolio_release["cash_weight"] - frozen_release["cash_weight"]) < tolerance

    frozen_by_id = {row["strategy_id"]: row for row in frozen_release["allocations"]}
    new_by_id = {row["strategy_id"]: row for row in result.portfolio_release["allocations"]}
    assert set(new_by_id) == set(frozen_by_id)
    for strategy_id, frozen_row in frozen_by_id.items():
        new_row = new_by_id[strategy_id]
        assert new_row["selected"] == frozen_row["selected"]
        assert new_row["reason"] == frozen_row["reason"]
        assert abs(new_row["allocation"] - frozen_row["allocation"]) < tolerance, (
            f"{strategy_id}: allocation drifted from 0.1.0 baseline "
            f"({frozen_row['allocation']} -> {new_row['allocation']})"
        )
