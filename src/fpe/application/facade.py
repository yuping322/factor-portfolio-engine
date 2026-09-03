from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy

from fpe.adapters.short_alpha import build_short_alpha_profile, load_strategy_dataset
from fpe.adapters.yaml_io import load_yaml_mapping, write_yaml
from fpe.application.spec import RunSpec, load_run_spec
from fpe.kernel.artifacts import LocalRunStore
from fpe.kernel.contracts import DecisionLevel, StrategyBudgetSolution
from fpe.kernel.errors import ContractError, InfrastructureError, NotImplementedMode
from fpe.kernel.hashing import sha256_file, sha256_json
from fpe.kernel.policy import StrategyBudgetPolicy, compile_strategy_budget_policy
from fpe.kernel.registry import CapabilityManifest, CapabilityRegistry
from fpe.packs.strategy_budget_v1 import StrategyBudgetModel


@dataclass(frozen=True)
class RunResult:
    run_id: str
    status: str
    decision_sha256: str
    portfolio_release: dict[str, Any]
    profile: dict[str, Any]
    decision_candidate: dict[str, Any]
    run_path: Path | None = None


def _registry() -> CapabilityRegistry:
    registry = CapabilityRegistry()
    registry.register(
        CapabilityManifest(
            plugin_id=StrategyBudgetModel.plugin_id,
            plugin_version=StrategyBudgetModel.plugin_version,
            spi_version="1.0",
            capability="DECISION_MODEL",
            deterministic=True,
        ),
        StrategyBudgetModel,
    )
    registry.freeze()
    return registry


def _context_payload(spec: RunSpec) -> dict[str, Any]:
    context = spec.context
    return {
        "run_id": context.run_id,
        "decision_at": context.decision_at.isoformat(),
        "known_at_cutoff": context.known_at_cutoff.isoformat(),
        "valid_from": spec.valid_from.isoformat(),
        "decision_level": context.decision_level.value,
        "policy_sha256": context.policy_sha256,
        "seed": context.seed,
    }


class PortfolioEngine:
    """Stable facade. Adapters and Business Packs remain replaceable behind this API."""

    def validate(self, run_spec: str | Path) -> dict[str, Any]:
        spec, policy, dataset, _, component = self._prepare(Path(run_spec))
        return {
            "schema_version": "validation_result/1.0",
            "status": "VALID",
            "run_id": spec.context.run_id,
            "decision_level": spec.context.decision_level.value,
            "policy_sha256": policy.sha256,
            "component": component,
            "strategy_count": len(dataset.strategy_ids),
            "observation_count": len(dataset.dates),
            "trained_through": dataset.dates[-1],
            "source_hashes": dict(dataset.source_hashes),
        }

    def optimize(self, run_spec: str | Path, *, publish: bool = True) -> RunResult:
        spec, policy, dataset, base_profile, component = self._prepare(Path(run_spec))
        _, model = _registry().resolve(
            spec.decision_component.plugin_id,
            spec.decision_component.plugin_version,
        )
        solution: StrategyBudgetSolution = model.optimize(dataset, policy)
        decision_core = {
            "schema_version": "portfolio_decision_core/1.0",
            "context": _context_payload(spec),
            "component": component,
            "source_hashes": dict(dataset.source_hashes),
            "scenario_id": dataset.scenario_id,
            "trained_through": dataset.dates[-1],
            "solution": solution.decision_payload(),
        }
        decision_sha256 = sha256_json(decision_core)
        release_id = f"pr-{decision_sha256[:20]}"
        receipt = {
            "schema_version": "optimizer_receipt/1.0",
            "run_id": spec.context.run_id,
            "portfolio_release_id": release_id,
            "decision_sha256": decision_sha256,
            "policy_sha256": policy.sha256,
            "source_hashes": dict(dataset.source_hashes),
            "component": component,
            "seed": spec.context.seed,
        }
        receipt_sha256 = sha256_json(receipt)
        release = {
            "schema_version": "portfolio_release/1.0",
            "portfolio_release_id": release_id,
            "run_id": spec.context.run_id,
            "status": solution.status.value,
            "created_at": spec.context.decision_at.isoformat(),
            "valid_from": spec.valid_from.isoformat(),
            "decision_level": spec.context.decision_level.value,
            "trained_through": dataset.dates[-1],
            "scenario_id": dataset.scenario_id,
            "policy_sha256": policy.sha256,
            "decision_sha256": decision_sha256,
            "optimizer_receipt_sha256": receipt_sha256,
            **solution.decision_payload(),
        }
        profile = build_short_alpha_profile(
            base_profile,
            solution.allocations,
            spec.context,
            release_id,
            receipt_sha256,
        )
        candidate = self._decision_candidate(spec, release, profile)
        result = RunResult(
            run_id=spec.context.run_id,
            status=solution.status.value,
            decision_sha256=decision_sha256,
            portfolio_release=release,
            profile=profile,
            decision_candidate=candidate,
        )
        return self._publish(spec, policy, result, receipt, component) if publish else result

    def replay(self, run_id: str, publish_root: str | Path) -> dict[str, Any]:
        run_path = Path(publish_root).expanduser().resolve() / run_id
        manifest_path = run_path / "manifest.json"
        resolved_spec_path = run_path / "request" / "resolved_run_spec.yaml"
        if not manifest_path.is_file() or not resolved_spec_path.is_file():
            raise InfrastructureError(f"run is missing manifest or resolved RunSpec: {run_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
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
        replayed = self.optimize(resolved_spec_path, publish=False)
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

    def _prepare(
        self,
        path: Path,
    ) -> tuple[RunSpec, StrategyBudgetPolicy, Any, dict[str, Any], dict[str, Any]]:
        spec = load_run_spec(path)
        if spec.context.decision_level is DecisionLevel.STOCK_TARGET:
            raise NotImplementedMode(
                "STOCK_TARGET is contract-reserved but not implemented in release 0.1.0"
            )
        policy = compile_strategy_budget_policy(load_yaml_mapping(spec.policy.path))
        if policy.decision_level is not spec.context.decision_level:
            raise ContractError("RunSpec and policy decision_level do not match")
        if policy.sha256 != spec.context.policy_sha256:
            raise ContractError("compiled policy hash does not match the source policy hash")
        manifest, _ = _registry().resolve(
            spec.decision_component.plugin_id,
            spec.decision_component.plugin_version,
        )
        dataset, base_profile = load_strategy_dataset(
            spec.short_alpha_run_bundle,
            spec.role_evidence.path,
            spec.base_profile.path,
            policy,
            known_at_cutoff=spec.context.known_at_cutoff,
        )
        component = {
            "plugin_id": manifest.plugin_id,
            "plugin_version": manifest.plugin_version,
            "spi_version": manifest.spi_version,
            "deterministic": manifest.deterministic,
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
            },
        }
        return spec, policy, dataset, base_profile, component

    @staticmethod
    def _decision_candidate(
        spec: RunSpec,
        release: dict[str, Any],
        profile: dict[str, Any],
    ) -> dict[str, Any]:
        decisions = {
            row["strategy_id"]: {
                "state": "ACTIVE" if row["selected"] else "SHADOW",
                "allocation": row["allocation"],
                "reason": row["reason"],
            }
            for row in release["allocations"]
        }
        return {
            "schema_version": "formal_promotion_decisions_candidate/1.0",
            "status": "REQUIRES_HUMAN_APPROVAL",
            "broker_live_eligible": False,
            "run_id": spec.context.run_id,
            "portfolio_release_id": release["portfolio_release_id"],
            "profile_schema_version": profile.get("schema_version"),
            "max_total_active_allocation": sum(
                float(row["allocation"]) for row in release["allocations"] if row["selected"]
            ),
            "decisions": decisions,
        }

    @staticmethod
    def _publish(
        spec: RunSpec,
        policy: StrategyBudgetPolicy,
        result: RunResult,
        receipt: dict[str, Any],
        component: dict[str, Any],
    ) -> RunResult:
        writer = LocalRunStore(spec.context.publish_root).start(spec.context.run_id)
        try:
            writer.copy_file(spec.source_path, "request/run_spec.yaml")
            writer.copy_file(spec.policy.path, "input/policy.yaml")
            writer.copy_file(spec.role_evidence.path, "input/role_evidence.yaml")
            writer.copy_file(spec.base_profile.path, "input/base_profile.yaml")
            bundle_target = "input/short_alpha_run_bundle"
            for name in (
                "standalone_strategy_daily_pnl.parquet",
                "runtime_specs.json",
                "manifest.json",
            ):
                source = spec.short_alpha_run_bundle / name
                if source.is_file():
                    writer.copy_file(source, f"{bundle_target}/{name}")
            resolved = spec.resolved_document()
            final_input = writer.final / "input"
            resolved["policy"] = {
                "path": str(final_input / "policy.yaml"),
                "sha256": sha256_file(spec.policy.path),
            }
            resolved["inputs"] = {
                "short_alpha_run_bundle": str(final_input / "short_alpha_run_bundle"),
                "role_evidence": {
                    "path": str(final_input / "role_evidence.yaml"),
                    "sha256": sha256_file(spec.role_evidence.path),
                },
                "base_profile": {
                    "path": str(final_input / "base_profile.yaml"),
                    "sha256": sha256_file(spec.base_profile.path),
                },
            }
            write_yaml(writer.staging / "request/resolved_run_spec.yaml", resolved)
            writer.write_json("request/compiled_policy.json", policy.raw)
            writer.write_json("input/source_hashes.json", receipt["source_hashes"])
            writer.write_json("output/portfolio_release.json", result.portfolio_release)
            writer.write_json("output/optimizer_receipt.json", receipt)
            writer.write_json("solver/solver_metadata.json", result.portfolio_release["solver_metadata"])
            writer.write_json("solver/post_solve_audit.json", result.portfolio_release["audit"])
            write_yaml(writer.staging / "adapters/short_alpha_profile.yaml", result.profile)
            write_yaml(
                writer.staging / "adapters/formal_promotion_decision_candidate.yaml",
                result.decision_candidate,
            )
            final = writer.publish(
                {
                    "schema_version": "fpe_run_manifest/1.0",
                    "run_id": spec.context.run_id,
                    "status": result.status,
                    "decision_sha256": result.decision_sha256,
                    "policy_sha256": policy.sha256,
                    "component_lock": [component],
                }
            )
        except Exception:
            writer.abort()
            raise
        return RunResult(
            run_id=result.run_id,
            status=result.status,
            decision_sha256=result.decision_sha256,
            portfolio_release=result.portfolio_release,
            profile=result.profile,
            decision_candidate=result.decision_candidate,
            run_path=final,
        )
