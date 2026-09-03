from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from fpe.kernel.contracts.strategy import ApprovedBounds, StrategyReleaseEntry, ThresholdCondition
from fpe.kernel.errors import ContractError
from fpe.providers.strategy.role_evidence_adapter import promote_role_evidence_to_strategy_release
from fpe.providers.strategy.strategy_release import load_strategy_release_set


def _entry(**overrides: Any) -> StrategyReleaseEntry:
    values: dict[str, Any] = dict(
        strategy_id="a",
        strategy_version="v1",
        model_sha256="x" * 8,
        approval_state="ACTIVE",
        approved_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        approved_horizons=("5D",),
        qualified_functions=("RETURN",),
        implementation_form="STANDALONE",
        approved_bounds=ApprovedBounds(max_portfolio_weight=0.2),
    )
    values.update(overrides)
    return StrategyReleaseEntry(**values)


def test_unknown_approval_state_is_rejected() -> None:
    with pytest.raises(ContractError):
        _entry(approval_state="NOT_A_REAL_STATE")


def test_is_runnable_only_for_active_and_paper() -> None:
    assert _entry(approval_state="ACTIVE").is_runnable
    assert _entry(approval_state="PAPER").is_runnable
    assert not _entry(approval_state="SUSPENDED").is_runnable
    assert not _entry(approval_state="RETIRED").is_runnable
    assert not _entry(approval_state="DRAFT").is_runnable


def test_approved_bounds_rejects_inverted_applicability_range() -> None:
    with pytest.raises(ContractError):
        ApprovedBounds(min_applicability=0.8, max_applicability=0.2)


def test_approved_bounds_clamp_applicability() -> None:
    bounds = ApprovedBounds(min_applicability=0.1, max_applicability=0.6)
    assert bounds.clamp_applicability(0.9) == 0.6
    assert bounds.clamp_applicability(0.0) == 0.1
    assert bounds.clamp_applicability(0.3) == 0.3


def test_threshold_condition_triggered_directions() -> None:
    lt = ThresholdCondition(metric="m", operator="lt", threshold=0.0, action="ZERO")
    assert lt.triggered(-0.1)
    assert not lt.triggered(0.1)
    gte = ThresholdCondition(metric="m", operator="gte", threshold=1.0, action="REDUCE")
    assert gte.triggered(1.0)
    assert not gte.triggered(0.99)


def test_load_strategy_release_set(tmp_path: Path) -> None:
    path = tmp_path / "release.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "strategy_release/1.0",
                "source_id": "saa.governance",
                "source_version": "1.0",
                "known_at": "2026-09-01T00:00:00+00:00",
                "releases": [
                    {
                        "strategy_id": "alpha_a",
                        "strategy_version": "v3",
                        "model_sha256": "abc",
                        "approval_state": "ACTIVE",
                        "approved_at": "2026-08-20T00:00:00+00:00",
                        "approved_horizons": ["1D", "5D"],
                        "qualified_functions": ["RETURN"],
                        "implementation_form": "STANDALONE",
                        "approved_bounds": {"max_portfolio_weight": 0.1},
                        "kill_conditions": [
                            {
                                "metric": "rolling_20d_drawdown",
                                "operator": "lt",
                                "threshold": -0.15,
                                "action": "ZERO",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    release_set = load_strategy_release_set(path)
    assert release_set.runnable_ids() == ("alpha_a",)
    entry = release_set.releases["alpha_a"]
    assert entry.approved_bounds.max_portfolio_weight == 0.1
    assert len(entry.kill_conditions) == 1


def test_load_strategy_release_set_rejects_wrong_schema(tmp_path: Path) -> None:
    path = tmp_path / "release.yaml"
    path.write_text(yaml.safe_dump({"schema_version": "strategy_release/9.9"}), encoding="utf-8")
    with pytest.raises(ContractError):
        load_strategy_release_set(path)


def test_role_evidence_migration_adapter(tmp_path: Path) -> None:
    role_path = tmp_path / "role_evidence.yaml"
    role_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "role_evidence_set/1.0",
                "known_at": "2026-09-02T00:00:00+00:00",
                "strategies": [
                    {
                        "strategy_id": "alpha_a",
                        "eligibility_state": "ELIGIBLE",
                        "logic_status": "PASS",
                        "empirical_status": "PASS",
                        "qualified_functions": ["RETURN"],
                        "implementation_form": "STANDALONE",
                        "limits": {"max_role_budget": 0.3},
                    },
                    {
                        "strategy_id": "hedge_b",
                        "eligibility_state": "INELIGIBLE",
                        "logic_status": "NOT_TESTED",
                        "empirical_status": "NOT_TESTED",
                        "qualified_functions": [],
                        "implementation_form": "STANDALONE",
                        "limits": {},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    specs_path = tmp_path / "runtime_specs.json"
    specs_path.write_text(
        json.dumps(
            {
                "schema_version": "runtime_specs/1.0",
                "specs": {
                    "alpha_a": {"strategy_version": "v1", "card_sha256": "card-a"},
                    "hedge_b": {"strategy_version": "v1", "card_sha256": "card-b"},
                },
            }
        ),
        encoding="utf-8",
    )
    release_set = promote_role_evidence_to_strategy_release(role_path, specs_path)
    assert release_set.releases["alpha_a"].approval_state == "ACTIVE"
    assert release_set.releases["alpha_a"].approved_bounds.max_portfolio_weight == 0.3
    assert release_set.releases["hedge_b"].approval_state == "SUSPENDED"
    assert release_set.runnable_ids() == ("alpha_a",)
