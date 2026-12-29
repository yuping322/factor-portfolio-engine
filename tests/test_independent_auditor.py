"""W-X-4: the independent constraint auditor re-parses raw input files and
must catch a violation even when it did not come from the Pack's own solve
path — e.g. a tampered or hand-authored allocation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from fpe.core.policy import compile_strategy_budget_policy
from fpe.paper.audit import independent_audit_strategy_budget


def _write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


@pytest.fixture()
def bundle(tmp_path: Path) -> Path:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "runtime_specs.json").write_text(
        json.dumps(
            {
                "schema_version": "runtime_specs/1.0",
                "specs": {
                    "alpha_a": {
                        "strategy_version": "v1",
                        "family_id": "family_a",
                        "max_portfolio_weight": 0.3,
                    },
                    "hedge_b": {"strategy_version": "v1", "family_id": None, "max_portfolio_weight": 0.5},
                },
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def _role_evidence_path(tmp_path: Path) -> Path:
    path = tmp_path / "role_evidence.yaml"
    _write_yaml(
        path,
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": "2026-09-02T00:00:00+00:00",
            "strategies": [
                {
                    "strategy_id": sid,
                    "qualified_functions": [function],
                    "intended_functions": [function],
                    "limits": {"max_role_budget": 0.25} if sid == "alpha_a" else {},
                    "logic_status": "PASS",
                    "empirical_status": "PASS",
                    "implementation_form": "STANDALONE",
                    "eligibility_state": "ELIGIBLE",
                    "evidence_id": sid,
                }
                for sid, function in (("alpha_a", "RETURN"), ("hedge_b", "PROTECTION"))
            ],
        },
    )
    return path


def _policy(**constraint_overrides):
    raw = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": "STRATEGY_BUDGET",
        "constraints": {
            "min_cash": 0.2,
            "max_total_allocation": 0.8,
            "default_max_strategy_weight": 0.45,
            **constraint_overrides,
        },
    }
    return compile_strategy_budget_policy(raw)


def test_independent_auditor_passes_a_conforming_allocation(bundle: Path) -> None:
    role_path = _role_evidence_path(bundle)
    allocations = (
        {"strategy_id": "alpha_a", "version": "v1", "allocation": 0.2, "selected": True},
        {"strategy_id": "hedge_b", "version": "v1", "allocation": 0.3, "selected": True},
    )
    result = independent_audit_strategy_budget(
        allocations=allocations,
        bundle_dir=bundle / "bundle",
        role_evidence_path=role_path,
        policy=_policy(),
        tolerance=1e-7,
    )
    assert result.passed
    assert result.detail["total_allocation"] == pytest.approx(0.5)


def test_independent_auditor_catches_role_limit_exceeded_even_without_a_solver_run(bundle: Path) -> None:
    role_path = _role_evidence_path(bundle)
    # alpha_a's role limit (max_role_budget) is 0.25; this allocation was never
    # produced by _solve_candidate/_audit at all — it simulates a tampered or
    # hand-authored release the independent auditor must catch on its own.
    allocations = ({"strategy_id": "alpha_a", "version": "v1", "allocation": 0.29, "selected": True},)
    result = independent_audit_strategy_budget(
        allocations=allocations,
        bundle_dir=bundle / "bundle",
        role_evidence_path=role_path,
        policy=_policy(),
        tolerance=1e-7,
    )
    assert not result.passed
    assert any("STRATEGY_CAP_EXCEEDED" in v for v in result.violations)


def test_independent_auditor_catches_total_allocation_exceeded(bundle: Path) -> None:
    role_path = _role_evidence_path(bundle)
    # Each allocation individually respects its own strategy cap (0.2 < 0.25,
    # 0.4 < 0.45); only the *sum* breaches a (tightened, for this test)
    # max_total_allocation of 0.5.
    allocations = (
        {"strategy_id": "alpha_a", "version": "v1", "allocation": 0.2, "selected": True},
        {"strategy_id": "hedge_b", "version": "v1", "allocation": 0.4, "selected": True},
    )
    result = independent_audit_strategy_budget(
        allocations=allocations,
        bundle_dir=bundle / "bundle",
        role_evidence_path=role_path,
        policy=_policy(min_cash=0.5, max_total_allocation=0.5),
        tolerance=1e-7,
    )
    assert not result.passed
    assert "TOTAL_ALLOCATION_EXCEEDED" in result.violations


def test_independent_auditor_catches_negative_weight(bundle: Path) -> None:
    role_path = _role_evidence_path(bundle)
    allocations = ({"strategy_id": "alpha_a", "version": "v1", "allocation": -0.01, "selected": True},)
    result = independent_audit_strategy_budget(
        allocations=allocations,
        bundle_dir=bundle / "bundle",
        role_evidence_path=role_path,
        policy=_policy(),
        tolerance=1e-7,
    )
    assert not result.passed
    assert any("NEGATIVE_WEIGHT" in v for v in result.violations)


def test_independent_auditor_module_does_not_import_pack_or_provider_internals() -> None:
    lines = Path("src/fpe/paper/audit.py").read_text(encoding="utf-8").splitlines()
    import_lines = [line for line in lines if line.startswith(("import ", "from "))]
    forbidden = ("fpe.paper.model", "fpe.paper.provider")
    for line in import_lines:
        assert not any(name in line for name in forbidden), f"forbidden import: {line}"
        assert "load_strategy_dataset" not in line
        assert "StrategyDataset" not in line
