from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fpe import PortfolioEngine
from fpe.core.errors import ContractError, DataBlocked, PolicyError
from fpe.core.policy import compile_policy
from fpe.paper.audit import independent_audit_strategy_budget


def _write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _build_scheme_a_workspace(
    tmp_path: Path,
    *,
    policy_overrides: dict | None = None,
    runtime_context: dict | None = None,
    include_context_in_spec: bool = True,
    style_groups_map: dict[str, list[str]] | None = None,
    run_id: str = "scheme_a",
) -> Path:
    bundle = tmp_path / "saa_run"
    bundle.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2026-07-01", periods=45, freq="B")
    rng = np.random.default_rng(19)
    definitions = {
        "micro_a": ("v1", 0.0020, "fam_a"),
        "micro_b": ("v1", 0.0018, "fam_b"),
        "core_c": ("v1", 0.0012, "fam_c"),
    }
    rows = []
    for sid, (version, drift, _) in definitions.items():
        noise = rng.normal(0.0, 0.0004, len(dates))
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
            "max_portfolio_weight": 0.30,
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
                "allocation": 0.20,
                "run_state": "PAPER",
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

    groups_map = (
        style_groups_map
        if style_groups_map is not None
        else {
            "micro_a": ["MICRO_CAP", "HIGH_VOL"],
            "micro_b": ["MICRO_CAP"],
            "core_c": ["LOW_VOL"],
        }
    )
    _write_yaml(
        tmp_path / "roles.yaml",
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": "2026-09-02T17:00:00Z",
            "strategies": [
                {
                    "strategy_id": sid,
                    "eligibility_state": "ELIGIBLE",
                    "intended_functions": ["RETURN"],
                    "qualified_functions": ["RETURN"],
                    "implementation_form": "STANDALONE",
                    "evidence_id": f"ev-{sid}",
                    "logic_status": "PASS",
                    "empirical_status": "PASS",
                    "style_groups": groups_map.get(sid, []),
                }
                for sid in definitions
            ],
        },
    )

    policy: dict = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": "STRATEGY_BUDGET",
        "objective": {
            "risk_aversion": 4.0,
            "tail_aversion": 0.5,
            "weight_change_penalty": 0.0,
            "uncertainty_penalty": 0.5,
            "covariance_shrinkage": 0.25,
            "cvar_alpha": 0.95,
        },
        "constraints": {
            "min_cash": 0.20,
            "max_total_allocation": 0.80,
            "default_max_strategy_weight": 0.30,
        },
    }
    if policy_overrides:
        for key, value in policy_overrides.items():
            if key == "constraints" and isinstance(value, dict):
                policy["constraints"].update(value)
            else:
                policy[key] = value
    _write_yaml(tmp_path / "policy.yaml", policy)

    inputs_list: list[dict] = [
        {
            "name": "strategy_returns",
            "kind": "STRATEGY_RETURNS_BUNDLE",
            "provider": "fpe.providers.strategy.short_alpha_bundle",
            "paths": {
                "bundle": "saa_run",
                "role_evidence": "roles.yaml",
                "base_profile": "base_profile.yaml",
            },
        }
    ]
    if runtime_context is not None:
        _write_yaml(tmp_path / "runtime_context.yaml", runtime_context)
        if include_context_in_spec:
            inputs_list.append(
                {
                    "name": "strategy_runtime_context",
                    "kind": "STRATEGY_RUNTIME_CONTEXT",
                    "provider": "fpe.providers.strategy.runtime_context",
                    "path": "runtime_context.yaml",
                }
            )

    run_spec = {
        "schema_version": "run_spec/2.0",
        "run_id": run_id,
        "decision_at": "2026-09-03T08:00:00Z",
        "known_at_cutoff": "2026-09-03T08:00:00Z",
        "valid_from": "2026-09-03",
        "decision_level": "STRATEGY_BUDGET",
        "seed": 42,
        "publish_root": "runs",
        "policy": "policy.yaml",
        "inputs": inputs_list,
    }
    spec_path = tmp_path / "run_spec.yaml"
    _write_yaml(spec_path, run_spec)
    return spec_path


def test_policy_hash_unchanged_when_scheme_a_defaults_are_used() -> None:
    base_raw = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": "STRATEGY_BUDGET",
        "constraints": {"min_cash": 0.2, "max_total_allocation": 0.8},
    }
    explicit_false = {
        **base_raw,
        "regime_scaling_enabled": False,
        "dynamic_feedback_enabled": False,
        "constraints": {**base_raw["constraints"], "style_group_max_allocations": {}},
    }
    enabled = {
        **base_raw,
        "regime_scaling_enabled": True,
        "constraints": {**base_raw["constraints"], "style_group_max_allocations": {"MICRO_CAP": 0.25}},
    }
    assert compile_policy(base_raw).sha256 == compile_policy(explicit_false).sha256
    assert compile_policy(enabled).sha256 != compile_policy(base_raw).sha256

    with pytest.raises(PolicyError):
        compile_policy(
            {
                **base_raw,
                "constraints": {**base_raw["constraints"], "style_group_max_allocations": {"MICRO_CAP": 1.5}},
            }
        )


def test_regime_scaling_and_degradation_reduce_and_kill_with_replay(tmp_path: Path) -> None:
    context = {
        "schema_version": "strategy_runtime_context/1.0",
        "source_id": "short_alpha_admission",
        "source_version": "1.0.0",
        "as_of": "2026-09-02T15:00:00+08:00",
        "known_at": "2026-09-02T17:00:00+08:00",
        "valid_until": "2026-09-04T15:00:00+08:00",
        "market_regime": {"regime_id": "RECESSION", "confidence": 0.82},
        "strategies": [
            {
                "strategy_id": "micro_a",
                "regime_multiplier": 0.50,
                "degradation_score": 0.20,  # effective_cap = 0.30 * 0.50 * 0.80 = 0.12
                "reason_codes": ["REGIME_REDUCED", "LIVE_IC_DROP"],
            },
            {
                "strategy_id": "micro_b",
                "regime_multiplier": 0.0,  # REGIME_DISABLED
                "degradation_score": 0.0,
                "reason_codes": ["REGIME_FORBIDDEN"],
            },
            {
                "strategy_id": "core_c",
                "regime_multiplier": 1.0,
                "degradation_score": 1.0,  # DEGRADATION_KILLED
                "reason_codes": ["KILL_CONDITION_TRIGGERED"],
            },
        ],
    }
    spec_path = _build_scheme_a_workspace(
        tmp_path,
        policy_overrides={"regime_scaling_enabled": True, "dynamic_feedback_enabled": True},
        runtime_context=context,
        run_id="scheme_a_regime_deg",
    )
    engine = PortfolioEngine()
    result = engine.optimize(spec_path)
    assert result.status == "OPTIMAL"

    by_id = {row["strategy_id"]: row for row in result.portfolio_release["allocations"]}
    assert by_id["micro_a"]["allocation"] <= 0.12 + 1e-6
    assert by_id["micro_a"]["selected"] is True
    assert by_id["micro_b"]["allocation"] == 0.0
    assert by_id["micro_b"]["reason"] == "REGIME_DISABLED"
    assert by_id["core_c"]["allocation"] == 0.0
    assert by_id["core_c"]["reason"] == "DEGRADATION_KILLED"
    assert result.portfolio_release["cash_weight"] >= 0.88 - 1e-6

    codes = {d["code"] for d in result.portfolio_release["diagnostics"]}
    assert {"STRATEGY_DEGRADED", "APPLICABILITY_ZERO", "STRATEGY_KILLED"}.issubset(codes)

    assert result.run_path is not None
    assert (result.run_path / "input" / "strategy_runtime_context.yaml").is_file()
    replay_result = engine.replay("scheme_a_regime_deg", tmp_path / "runs")
    assert replay_result["status"] == "MATCH"
    assert replay_result["decision_sha256"] == result.decision_sha256


def test_switches_off_ignores_runtime_context(tmp_path: Path) -> None:
    context = {
        "schema_version": "strategy_runtime_context/1.0",
        "source_id": "short_alpha_admission",
        "source_version": "1.0.0",
        "as_of": "2026-09-02T15:00:00+08:00",
        "known_at": "2026-09-02T17:00:00+08:00",
        "strategies": [
            {"strategy_id": "micro_a", "regime_multiplier": 0.0, "degradation_score": 1.0},
            {"strategy_id": "micro_b", "regime_multiplier": 0.0, "degradation_score": 1.0},
            {"strategy_id": "core_c", "regime_multiplier": 0.0, "degradation_score": 1.0},
        ],
    }
    spec_path = _build_scheme_a_workspace(
        tmp_path,
        policy_overrides={"regime_scaling_enabled": False, "dynamic_feedback_enabled": False},
        runtime_context=context,
        run_id="switches_off",
    )
    result = PortfolioEngine().optimize(spec_path)
    total = sum(row["allocation"] for row in result.portfolio_release["allocations"])
    assert total > 0.5


def test_missing_context_or_missing_strategy_fails_closed(tmp_path: Path) -> None:
    # Case 1: switch enabled, no runtime context in RunSpec -> DataBlocked
    spec_missing_ctx = _build_scheme_a_workspace(
        tmp_path / "missing_ctx",
        policy_overrides={"regime_scaling_enabled": True},
        runtime_context=None,
        include_context_in_spec=False,
    )
    with pytest.raises(DataBlocked, match="requires a strategy_runtime_context"):
        PortfolioEngine().optimize(spec_missing_ctx)

    # Case 2: switch enabled, context missing one eligible strategy -> DataBlocked
    partial_ctx = {
        "schema_version": "strategy_runtime_context/1.0",
        "source_id": "short_alpha_admission",
        "source_version": "1.0.0",
        "as_of": "2026-09-02T15:00:00+08:00",
        "known_at": "2026-09-02T17:00:00+08:00",
        "strategies": [
            {"strategy_id": "micro_a", "regime_multiplier": 0.8},
            {"strategy_id": "micro_b", "regime_multiplier": 0.8},
        ],
    }
    spec_missing_sid = _build_scheme_a_workspace(
        tmp_path / "missing_sid",
        policy_overrides={"regime_scaling_enabled": True},
        runtime_context=partial_ctx,
    )
    with pytest.raises(DataBlocked, match="missing strategy_id: core_c"):
        PortfolioEngine().optimize(spec_missing_sid)

    # Case 3: future known_at -> fails closed
    future_ctx = {
        "schema_version": "strategy_runtime_context/1.0",
        "source_id": "short_alpha_admission",
        "source_version": "1.0.0",
        "as_of": "2026-09-02T15:00:00+08:00",
        "known_at": "2026-09-03T09:00:00Z",  # > known_at_cutoff 08:00:00Z
        "strategies": [
            {"strategy_id": "micro_a", "regime_multiplier": 1.0},
            {"strategy_id": "micro_b", "regime_multiplier": 1.0},
            {"strategy_id": "core_c", "regime_multiplier": 1.0},
        ],
    }
    spec_future = _build_scheme_a_workspace(
        tmp_path / "future_ctx",
        policy_overrides={"regime_scaling_enabled": True},
        runtime_context=future_ctx,
    )
    with pytest.raises(DataBlocked):
        PortfolioEngine().optimize(spec_future)

    # Case 4: out-of-bounds multiplier -> ContractError
    bad_ctx = {
        "schema_version": "strategy_runtime_context/1.0",
        "source_id": "short_alpha_admission",
        "source_version": "1.0.0",
        "as_of": "2026-09-02T15:00:00+08:00",
        "known_at": "2026-09-02T17:00:00+08:00",
        "strategies": [
            {"strategy_id": "micro_a", "regime_multiplier": 1.25},
        ],
    }
    spec_bad = _build_scheme_a_workspace(
        tmp_path / "bad_ctx",
        policy_overrides={"regime_scaling_enabled": True},
        runtime_context=bad_ctx,
    )
    with pytest.raises(ContractError, match="regime_multiplier"):
        PortfolioEngine().optimize(spec_bad)


def test_style_group_max_allocations_enforced_and_independently_audited(tmp_path: Path) -> None:
    spec_path = _build_scheme_a_workspace(
        tmp_path,
        policy_overrides={
            "constraints": {
                "style_group_max_allocations": {"MICRO_CAP": 0.25},
            }
        },
        run_id="style_group_cap",
    )
    engine = PortfolioEngine()
    result = engine.optimize(spec_path)
    by_id = {row["strategy_id"]: row["allocation"] for row in result.portfolio_release["allocations"]}
    micro_sum = by_id["micro_a"] + by_id["micro_b"]
    assert micro_sum <= 0.25 + 1e-6
    assert by_id["core_c"] > 0.0
    assert result.portfolio_release["audit"]["style_group_allocations"]["MICRO_CAP"] <= 0.25 + 1e-6

    # Independent auditor catches tampering that violates style group cap
    compiled = compile_policy(yaml.safe_load((tmp_path / "policy.yaml").read_text(encoding="utf-8")))
    tampered = (
        {"strategy_id": "micro_a", "allocation": 0.20},
        {"strategy_id": "micro_b", "allocation": 0.20},
        {"strategy_id": "core_c", "allocation": 0.20},
    )
    audit = independent_audit_strategy_budget(
        allocations=tampered,
        bundle_dir=tmp_path / "saa_run",
        role_evidence_path=tmp_path / "roles.yaml",
        policy=compiled.extension,
        tolerance=1e-5,
    )
    assert not audit.passed
    assert "STYLE_GROUP_CAP_EXCEEDED:MICRO_CAP" in audit.violations


def test_independent_auditor_catches_effective_cap_breach(tmp_path: Path) -> None:
    context = {
        "schema_version": "strategy_runtime_context/1.0",
        "source_id": "short_alpha_admission",
        "source_version": "1.0.0",
        "as_of": "2026-09-02T15:00:00+08:00",
        "known_at": "2026-09-02T17:00:00+08:00",
        "strategies": [
            {"strategy_id": "micro_a", "regime_multiplier": 0.5, "degradation_score": 0.0},
            {"strategy_id": "micro_b", "regime_multiplier": 1.0, "degradation_score": 0.0},
            {"strategy_id": "core_c", "regime_multiplier": 1.0, "degradation_score": 0.0},
        ],
    }
    _build_scheme_a_workspace(
        tmp_path,
        policy_overrides={"regime_scaling_enabled": True},
        runtime_context=context,
    )
    compiled = compile_policy(yaml.safe_load((tmp_path / "policy.yaml").read_text(encoding="utf-8")))
    # micro_a base cap is 0.30, regime_multiplier 0.5 -> effective cap 0.15; 0.20 must fail audit
    audit = independent_audit_strategy_budget(
        allocations=(
            {"strategy_id": "micro_a", "allocation": 0.20},
            {"strategy_id": "micro_b", "allocation": 0.10},
            {"strategy_id": "core_c", "allocation": 0.10},
        ),
        bundle_dir=tmp_path / "saa_run",
        role_evidence_path=tmp_path / "roles.yaml",
        policy=compiled.extension,
        tolerance=1e-5,
        runtime_context_path=tmp_path / "runtime_context.yaml",
    )
    assert not audit.passed
    assert "STRATEGY_CAP_EXCEEDED:micro_a" in audit.violations


def test_disabled_family_member_does_not_crowd_out_active_sibling(tmp_path: Path) -> None:
    """Regression: when max_versions_per_family=1 and the highest-return member
    of a family is disabled by regime/degradation, the active sibling must still
    be selected instead of being truncated away."""
    bundle = tmp_path / "saa_run"
    bundle.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2026-07-01", periods=45, freq="B")
    rng = np.random.default_rng(31)
    rows = []
    # micro_v1 has higher historical drift than micro_v2, both in fam_micro
    for sid, version, drift in (("micro_v1", "v1", 0.0030), ("micro_v2", "v2", 0.0015)):
        noise = rng.normal(0.0, 0.0004, len(dates))
        for dt, val in zip(dates, drift + noise, strict=True):
            rows.append(
                {
                    "strategy_id": sid,
                    "strategy_version": version,
                    "scenario_id": "next_vwap_15bp_2pct",
                    "trade_date": dt,
                    "known_at": pd.Timestamp("2026-09-02T17:00:00Z"),
                    "net_return": val,
                }
            )
    pd.DataFrame(rows).to_parquet(bundle / "standalone_strategy_daily_pnl.parquet", index=False)
    (bundle / "runtime_specs.json").write_text(
        json.dumps(
            {
                "schema_version": "runtime_specs/1.0",
                "specs": {
                    "micro_v1": {
                        "strategy_version": "v1",
                        "family_id": "fam_micro",
                        "max_portfolio_weight": 0.4,
                        "card_sha256": "c1",
                    },
                    "micro_v2": {
                        "strategy_version": "v2",
                        "family_id": "fam_micro",
                        "max_portfolio_weight": 0.4,
                        "card_sha256": "c2",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (bundle / "manifest.json").write_text(json.dumps({"schema_version": "short_alpha_run_manifest/1.0"}))
    _write_yaml(
        tmp_path / "base_profile.yaml",
        {
            "schema_version": "admission_config/1.1",
            "mode": "paper_daily",
            "data": {"provider": "local_tushare", "root": "data", "strict": True},
            "run": {"run_id": "base", "start": "2021-01-01", "end": "2026-08-31"},
            "strategies": [
                {"strategy_id": "micro_v1", "version": "v1", "allocation": 0.2, "run_state": "PAPER"},
                {"strategy_id": "micro_v2", "version": "v2", "allocation": 0.0, "run_state": "PAPER"},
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
        },
    )
    _write_yaml(
        tmp_path / "roles.yaml",
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": "2026-09-02T17:00:00Z",
            "strategies": [
                {
                    "strategy_id": sid,
                    "eligibility_state": "ELIGIBLE",
                    "intended_functions": ["RETURN"],
                    "qualified_functions": ["RETURN"],
                    "implementation_form": "STANDALONE",
                    "evidence_id": f"ev-{sid}",
                    "logic_status": "PASS",
                    "empirical_status": "PASS",
                }
                for sid in ("micro_v1", "micro_v2")
            ],
        },
    )
    _write_yaml(
        tmp_path / "policy.yaml",
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "regime_scaling_enabled": True,
            "family_selection": {"max_versions_per_family": 1},
            "constraints": {"min_cash": 0.2, "max_total_allocation": 0.8, "default_max_strategy_weight": 0.4},
        },
    )
    _write_yaml(
        tmp_path / "ctx.yaml",
        {
            "schema_version": "strategy_runtime_context/1.0",
            "source_id": "short_alpha_admission",
            "source_version": "1.0.0",
            "as_of": "2026-09-02T15:00:00+08:00",
            "known_at": "2026-09-02T17:00:00+08:00",
            "strategies": [
                {"strategy_id": "micro_v1", "regime_multiplier": 0.0},
                {"strategy_id": "micro_v2", "regime_multiplier": 1.0},
            ],
        },
    )
    spec_path = tmp_path / "run_spec.yaml"
    _write_yaml(
        spec_path,
        {
            "schema_version": "run_spec/2.0",
            "run_id": "family_sibling",
            "decision_at": "2026-09-03T08:00:00Z",
            "known_at_cutoff": "2026-09-03T08:00:00Z",
            "valid_from": "2026-09-03",
            "decision_level": "STRATEGY_BUDGET",
            "seed": 42,
            "publish_root": "runs",
            "policy": "policy.yaml",
            "inputs": [
                {
                    "name": "strategy_returns",
                    "kind": "STRATEGY_RETURNS_BUNDLE",
                    "provider": "fpe.providers.strategy.short_alpha_bundle",
                    "paths": {
                        "bundle": "saa_run",
                        "role_evidence": "roles.yaml",
                        "base_profile": "base_profile.yaml",
                    },
                },
                {
                    "name": "strategy_runtime_context",
                    "kind": "STRATEGY_RUNTIME_CONTEXT",
                    "provider": "fpe.providers.strategy.runtime_context",
                    "path": "ctx.yaml",
                },
            ],
        },
    )
    result = PortfolioEngine().optimize(spec_path)
    by_id = {row["strategy_id"]: row for row in result.portfolio_release["allocations"]}
    assert by_id["micro_v1"]["allocation"] == 0.0
    assert by_id["micro_v1"]["reason"] == "REGIME_DISABLED"
    assert by_id["micro_v2"]["selected"] is True
    assert by_id["micro_v2"]["allocation"] > 0.1


def test_bool_and_null_values_rejected_cleanly(tmp_path: Path) -> None:
    for bad_val in (None, True, "bad"):
        with pytest.raises(PolicyError):
            compile_policy(
                {
                    "schema_version": "portfolio_policy/1.0",
                    "decision_level": "STRATEGY_BUDGET",
                    "constraints": {
                        "min_cash": 0.2,
                        "max_total_allocation": 0.8,
                        "style_group_max_allocations": {"MICRO_CAP": bad_val},
                    },
                }
            )

    for bad_mult in (None, True):
        spec_path = _build_scheme_a_workspace(
            tmp_path / f"bad_{bad_mult}",
            policy_overrides={"regime_scaling_enabled": True},
            runtime_context={
                "schema_version": "strategy_runtime_context/1.0",
                "source_id": "short_alpha_admission",
                "source_version": "1.0.0",
                "as_of": "2026-09-02T15:00:00+08:00",
                "known_at": "2026-09-02T17:00:00+08:00",
                "strategies": [{"strategy_id": "micro_a", "regime_multiplier": bad_mult}],
            },
        )
        with pytest.raises(ContractError):
            PortfolioEngine().optimize(spec_path)
