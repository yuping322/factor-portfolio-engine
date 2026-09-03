from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fpe import PortfolioEngine
from fpe.cli import main
from fpe.kernel.errors import ContractError, DataBlocked


def _write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _fixture(tmp_path: Path, *, run_id: str = "e2e") -> Path:
    bundle = tmp_path / "saa_run"
    bundle.mkdir()
    dates = pd.date_range("2026-07-01", periods=40, freq="B")
    rng = np.random.default_rng(7)
    rows = []
    definitions = {
        "alpha_a": ("v1", 0.0012, "family_a"),
        "alpha_a_v2": ("v2", 0.0006, "family_a"),
        "hedge_b": ("v1", 0.0005, "family_b"),
    }
    for sid, (version, drift, _) in definitions.items():
        noise = rng.normal(0.0, 0.00045, len(dates))
        if sid == "hedge_b":
            noise = -0.35 * rng.normal(0.0, 0.00045, len(dates)) + noise
        for trade_date, value in zip(dates, drift + noise, strict=True):
            rows.append(
                {
                    "strategy_id": sid,
                    "strategy_version": version,
                    "scenario_id": "next_vwap_15bp_2pct",
                    "trade_date": trade_date,
                    "known_at": pd.Timestamp("2026-09-02T17:00:00Z"),
                    "net_return": value,
                }
            )
    pd.DataFrame(rows).to_parquet(bundle / "standalone_strategy_daily_pnl.parquet", index=False)
    specs = {
        sid: {
            "strategy_version": version,
            "family_id": family,
            "max_portfolio_weight": 0.45,
            "card_sha256": f"card-{sid}",
        }
        for sid, (version, _, family) in definitions.items()
    }
    (bundle / "runtime_specs.json").write_text(
        json.dumps({"schema_version": "runtime_specs/1.0", "specs": specs}), encoding="utf-8"
    )
    (bundle / "manifest.json").write_text(
        json.dumps({"schema_version": "short_alpha_run_manifest/1.0"}), encoding="utf-8"
    )

    base_profile = {
        "schema_version": "admission_config/1.1",
        "mode": "paper_daily",
        "data": {"provider": "local_tushare", "root": "data", "strict": True},
        "run": {"run_id": "base", "start": "2021-01-01", "end": "2026-08-31"},
        "strategies": [
            {
                "strategy_id": sid,
                "version": version,
                "allocation": 0.0,
                "run_state": "SHADOW",
                "family_id": family,
            }
            for sid, (version, _, family) in definitions.items()
        ],
        "periods": {
            "research": ["2021-01-01", "2022-12-31"],
            "validation": ["2023-01-01", "2024-06-30"],
            "lockbox": ["2024-07-01", "2026-08-31"],
        },
        "evaluation": {"sleeve_mode": "portfolio", "benchmark": "csi1000"},
        "execution": {
            "default_entry": "next_vwap",
            "scenarios": ["next_vwap"],
            "one_way_costs": [0.0015],
            "primary_scenario": "next_vwap_15bp_2pct",
            "participation_rate": 0.02,
            "min_amount_cny": 20000000,
            "max_open_gap": 0.07,
        },
        "portfolio": {"capital_base_cny": 10000000},
        "outputs": {"root": "runs", "fingerprint_inputs": True},
    }
    _write_yaml(tmp_path / "base_profile.yaml", base_profile)
    _write_yaml(
        tmp_path / "roles.yaml",
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": "2026-09-02T17:00:00+00:00",
            "strategies": [
                {
                    "strategy_id": sid,
                    "eligibility_state": "ELIGIBLE",
                    "intended_functions": functions,
                    "qualified_functions": functions,
                    "implementation_form": "STANDALONE",
                    "return_sources": ["independent_oos"],
                    "evidence_id": f"evidence-{sid}",
                    "logic_status": "PASS",
                    "empirical_status": "PASS",
                    "limits": {"max_role_budget": 0.45},
                }
                for sid, functions in {
                    "alpha_a": ["RETURN"],
                    "alpha_a_v2": ["RETURN"],
                    "hedge_b": ["PROTECTION", "DIVERSIFICATION"],
                }.items()
            ],
        },
    )
    _write_yaml(
        tmp_path / "policy.yaml",
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "return_column": "net_return",
            "scenario_id": "next_vwap_15bp_2pct",
            "objective": {
                "risk_aversion": 1.0,
                "tail_aversion": 0.0,
                "weight_change_penalty": 0.0,
                "uncertainty_penalty": 0.0,
                "covariance_shrinkage": 0.25,
                "cvar_alpha": 0.95,
            },
            "constraints": {
                "min_cash": 0.2,
                "max_total_allocation": 0.8,
                "default_max_strategy_weight": 0.45,
                "role_min_allocations": {"PROTECTION": 0.1},
                "role_max_allocations": {"RETURN": 0.45, "PROTECTION": 0.35},
            },
            "family_selection": {"max_combinations": 10, "max_versions_per_family": 3},
            "solver": {"method": "SLSQP", "max_iterations": 1000, "tolerance": 1e-10},
        },
    )
    _write_yaml(
        tmp_path / "run_spec.yaml",
        {
            "schema_version": "run_spec/1.0",
            "run_id": run_id,
            "decision_at": "2026-09-03T18:00:00+08:00",
            "known_at_cutoff": "2026-09-03T17:00:00+08:00",
            "valid_from": "2026-09-04",
            "decision_level": "STRATEGY_BUDGET",
            "seed": 77,
            "publish_root": "runs",
            "policy": "policy.yaml",
            "inputs": {
                "short_alpha_run_bundle": "saa_run",
                "role_evidence": "roles.yaml",
                "base_profile": "base_profile.yaml",
            },
            "components": {
                "decision_model": {
                    "plugin_id": "fpe.decision.strategy_budget",
                    "plugin_version": "1.0.0",
                }
            },
        },
    )
    return tmp_path / "run_spec.yaml"


def test_validate_optimize_publish_and_replay(tmp_path: Path) -> None:
    run_spec = _fixture(tmp_path)
    engine = PortfolioEngine()
    validation = engine.validate(run_spec)
    assert validation["status"] == "VALID"
    assert validation["strategy_count"] == 3
    assert validation["observation_count"] == 40

    result = engine.optimize(run_spec)
    assert result.status == "OPTIMAL"
    assert result.run_path == tmp_path / "runs" / "e2e"
    assert result.run_path is not None  # narrows Path | None for the type checker
    assert result.portfolio_release["cash_weight"] >= 0.2 - 1e-7
    allocations = result.portfolio_release["allocations"]
    family_a = [row for row in allocations if row["family_id"] == "family_a" and row["selected"]]
    assert len(family_a) <= 1
    assert sum(row["allocation"] for row in allocations) <= 0.8 + 1e-7
    assert next(row["allocation"] for row in allocations if row["strategy_id"] == "hedge_b") >= 0.1 - 1e-7

    manifest = json.loads((result.run_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["decision_sha256"] == result.decision_sha256
    assert "adapters/short_alpha_profile.yaml" in manifest["artifacts"]
    assert "input/short_alpha_run_bundle/manifest.json" in manifest["artifacts"]
    profile = yaml.safe_load(
        (result.run_path / "adapters" / "short_alpha_profile.yaml").read_text(encoding="utf-8")
    )
    assert profile["schema_version"] == "admission_config/1.1"
    assert profile["optimizer_provenance"]["decision_level"] == "STRATEGY_BUDGET"
    assert engine.replay("e2e", tmp_path / "runs")["status"] == "MATCH"


def test_replay_uses_snapshot_and_detects_tampering(tmp_path: Path) -> None:
    run_spec = _fixture(tmp_path)
    engine = PortfolioEngine()
    engine.optimize(run_spec)
    roles = yaml.safe_load((tmp_path / "roles.yaml").read_text(encoding="utf-8"))
    roles["strategies"][0]["limits"]["max_role_budget"] = 0.1
    _write_yaml(tmp_path / "roles.yaml", roles)
    assert engine.replay("e2e", tmp_path / "runs")["status"] == "MATCH"

    snapshotted = tmp_path / "runs" / "e2e" / "input" / "role_evidence.yaml"
    snapshotted.write_text(snapshotted.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="integrity check failed"):
        engine.replay("e2e", tmp_path / "runs")


def test_mismatched_run_spec_and_policy_decision_level_fails_closed(tmp_path: Path) -> None:
    # As of batch 5, STOCK_TARGET is implemented (see test_stock_target_end_to_end.py
    # for a real run); a RunSpec cannot simply declare a different decision_level
    # than its policy file and expect it to be silently reconciled.
    run_spec = _fixture(tmp_path)
    raw = yaml.safe_load(run_spec.read_text(encoding="utf-8"))
    raw["decision_level"] = "STOCK_TARGET"
    _write_yaml(run_spec, raw)
    with pytest.raises(ContractError, match="decision_level"):
        PortfolioEngine().validate(run_spec)


def test_cli_validate_and_optimize(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_spec = _fixture(tmp_path, run_id="cli-e2e")
    assert main(["validate", "--run-spec", str(run_spec)]) == 0
    assert '"status": "VALID"' in capsys.readouterr().out
    assert main(["optimize", "--run-spec", str(run_spec)]) == 0
    output = capsys.readouterr().out
    assert '"status": "OPTIMAL"' in output
    assert str(tmp_path / "runs" / "cli-e2e") in output


def test_self_declared_role_without_dual_evidence_is_not_eligible(tmp_path: Path) -> None:
    run_spec = _fixture(tmp_path)
    path = tmp_path / "roles.yaml"
    roles = yaml.safe_load(path.read_text(encoding="utf-8"))
    for row in roles["strategies"]:
        row["logic_status"] = "NOT_TESTED"
    _write_yaml(path, roles)
    with pytest.raises(DataBlocked, match="no ELIGIBLE STANDALONE strategy"):
        PortfolioEngine().validate(run_spec)


def test_future_role_evidence_is_blocked(tmp_path: Path) -> None:
    run_spec = _fixture(tmp_path)
    path = tmp_path / "roles.yaml"
    roles = yaml.safe_load(path.read_text(encoding="utf-8"))
    roles["known_at"] = "2026-09-04T00:00:00+08:00"
    _write_yaml(path, roles)
    with pytest.raises(DataBlocked, match="cutoff"):
        PortfolioEngine().validate(run_spec)
