from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1] / "examples" / "demo"


def write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def main() -> None:
    bundle = ROOT / "saa_run"
    bundle.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2026-07-01", periods=40, freq="B")
    rng = np.random.default_rng(7)
    definitions = {
        "alpha_a": ("v1", 0.0012, "family_a"),
        "alpha_a_v2": ("v2", 0.0006, "family_a"),
        "hedge_b": ("v1", 0.0005, "family_b"),
    }
    rows = []
    for strategy_id, (version, drift, _) in definitions.items():
        returns = drift + rng.normal(0.0, 0.00045, len(dates))
        for trade_date, net_return in zip(dates, returns, strict=True):
            rows.append(
                {
                    "strategy_id": strategy_id,
                    "strategy_version": version,
                    "scenario_id": "next_vwap_15bp_2pct",
                    "trade_date": trade_date,
                    "known_at": pd.Timestamp("2026-09-02T17:00:00Z"),
                    "net_return": net_return,
                }
            )
    pd.DataFrame(rows).to_parquet(bundle / "standalone_strategy_daily_pnl.parquet", index=False)
    specs = {
        strategy_id: {
            "strategy_version": version,
            "family_id": family,
            "max_portfolio_weight": 0.45,
            "card_sha256": f"demo-card-{strategy_id}",
        }
        for strategy_id, (version, _, family) in definitions.items()
    }
    (bundle / "runtime_specs.json").write_text(
        json.dumps({"schema_version": "runtime_specs/1.0", "specs": specs}, indent=2),
        encoding="utf-8",
    )
    (bundle / "manifest.json").write_text(
        json.dumps({"schema_version": "short_alpha_run_manifest/1.0"}, indent=2),
        encoding="utf-8",
    )

    write_yaml(
        ROOT / "role_evidence.yaml",
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": "2026-09-02T17:00:00+00:00",
            "strategies": [
                {
                    "strategy_id": strategy_id,
                    "eligibility_state": "ELIGIBLE",
                    "intended_functions": functions,
                    "qualified_functions": functions,
                    "implementation_form": "STANDALONE",
                    "logic_status": "PASS",
                    "empirical_status": "PASS",
                    "return_sources": ["independent_oos"],
                    "evidence_id": f"demo-evidence-{strategy_id}",
                    "limits": {"max_role_budget": 0.45},
                }
                for strategy_id, functions in {
                    "alpha_a": ["RETURN"],
                    "alpha_a_v2": ["RETURN"],
                    "hedge_b": ["PROTECTION", "DIVERSIFICATION"],
                }.items()
            ],
        },
    )
    write_yaml(
        ROOT / "base_profile.yaml",
        {
            "schema_version": "admission_config/1.1",
            "mode": "paper_daily",
            "data": {
                "provider": os.environ.get("SAA_DATA_PROVIDER", "qdata"),
                "root": "data",
                "strict": True,
            },
            "run": {"run_id": "demo_base", "start": "2021-01-01", "end": "2026-08-31"},
            "strategies": [
                {
                    "strategy_id": strategy_id,
                    "version": version,
                    "allocation": 0.0,
                    "run_state": "SHADOW",
                    "family_id": family,
                }
                for strategy_id, (version, _, family) in definitions.items()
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
    write_yaml(
        ROOT / "policy.yaml",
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
    write_yaml(
        ROOT / "run_spec.yaml",
        {
            "schema_version": "run_spec/1.0",
            "run_id": "demo_strategy_budget",
            "decision_at": "2026-09-03T18:00:00+08:00",
            "known_at_cutoff": "2026-09-03T17:00:00+08:00",
            "valid_from": "2026-09-04",
            "decision_level": "STRATEGY_BUDGET",
            "seed": 77,
            "publish_root": "runs",
            "policy": "policy.yaml",
            "inputs": {
                "short_alpha_run_bundle": "saa_run",
                "role_evidence": "role_evidence.yaml",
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
    print(ROOT / "run_spec.yaml")


if __name__ == "__main__":
    main()
