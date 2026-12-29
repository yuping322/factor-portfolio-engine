from __future__ import annotations

import platform
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy

import fpe.registry  # noqa: F401  (registers paper/live models and providers)
from fpe.core import provider_base as providers_base
from fpe.core.artifacts import LocalRunStore
from fpe.core.contracts import AuditResult, DecisionLevel, DecisionSolution, Diagnostic, Severity
from fpe.core.decision_spi import DecisionInputs
from fpe.core.diagnostics import DiagnosticCode, make_diagnostic
from fpe.core.errors import (
    AuditFailure,
    ContractError,
    DataBlocked,
    Infeasible,
    ModelBlocked,
    SolverFailure,
)
from fpe.core.hashing import sha256_file, sha256_json
from fpe.core.policy import CompiledPolicy, compile_policy
from fpe.core.run_spec import RunSpec, load_run_spec
from fpe.core.temporal import SnapshotHeader, assert_admissible
from fpe.core.yaml_io import load_yaml_mapping, write_yaml
from fpe.live.audit import independent_audit_stock_target
from fpe.paper.adapter import build_decision_candidate, build_short_alpha_profile
from fpe.paper.audit import independent_audit_strategy_budget
from fpe.paper.data_quality import audit_strategy_dataset_quality
from fpe.paper.types import ShortAlphaStrategyInputs
from fpe.registry import default_registry

_FALLBACK_CATCHABLE = (SolverFailure, ModelBlocked, Infeasible, AuditFailure, DataBlocked)


@dataclass(frozen=True)
class RunResult:
    run_id: str
    status: str
    decision_sha256: str
    portfolio_release: dict[str, Any]
    profile: dict[str, Any]
    decision_candidate: dict[str, Any]
    run_path: Path | None = None


@dataclass(frozen=True)
class PreparedRun:
    spec: RunSpec
    policy: CompiledPolicy
    inputs: DecisionInputs
    loaded: dict[str, Any]
    component: dict[str, Any]
    model: Any
    temporal_diagnostics: tuple[Diagnostic, ...] = ()
    data_quality: AuditResult | None = None


def _runtime_versions() -> dict[str, Any]:
    """Everything that can change a numeric result and therefore belongs
    in component_lock (implementation-plan.md W-O-2): the interpreter, the
    numeric stack, and — when installed, which it always is in this
    project — the convex solver stack STOCK_TARGET depends on. Recorded
    for every run regardless of decision_level so a STRATEGY_BUDGET run's
    manifest also pins what versions were *available*, not just used."""
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }
    try:
        import clarabel
        import cvxpy
        import osqp

        versions["cvxpy"] = getattr(cvxpy, "__version__", "unknown")
        versions["osqp"] = getattr(osqp, "__version__", "unknown")
        versions["clarabel"] = getattr(clarabel, "__version__", "unknown")
    except ImportError:
        pass
    return versions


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


def prepare(run_spec_path: Path) -> PreparedRun:
    spec = load_run_spec(run_spec_path)
    policy = compile_policy(load_yaml_mapping(spec.policy.path))
    if policy.decision_level is not spec.context.decision_level:
        raise ContractError("RunSpec and policy decision_level do not match")
    if policy.sha256 != spec.context.policy_sha256:
        raise ContractError("compiled policy hash does not match the source policy hash")

    manifest, model = default_registry().resolve(
        spec.context.decision_level,
        spec.decision_component.plugin_id,
        spec.decision_component.plugin_version,
    )

    loaded: dict[str, Any] = {}
    input_headers: dict[str, SnapshotHeader] = {}
    temporal_diagnostics: list[Diagnostic] = []
    for name, ref in spec.inputs.items():
        provider = providers_base.resolve_provider(ref.provider_id)
        header = provider.header(ref, spec.context, policy.extension)
        admissibility_diags = assert_admissible(
            header,
            spec.context,
            component_id=name,
            stale_severity=policy.staleness.default_severity,
        )
        temporal_diagnostics.extend(admissibility_diags)
        blocking_temporal = next((d for d in admissibility_diags if d.severity is Severity.BLOCK), None)
        if blocking_temporal is not None:
            raise DataBlocked(blocking_temporal.message)
        input_headers[name] = header
        loaded[name] = provider.load(ref, spec.context, policy.extension)

    inputs = DecisionInputs(values=loaded, input_headers=input_headers)

    validation = model.validate_inputs(spec.context, inputs, policy)
    if not validation.ok:
        blocking = next((d for d in validation.diagnostics if d.severity.value == "BLOCK"), None)
        raise ContractError(blocking.message if blocking else "input validation failed")

    data_quality: AuditResult | None = None
    strategy_inputs = loaded.get("strategy_returns")
    if isinstance(strategy_inputs, ShortAlphaStrategyInputs):
        data_quality = audit_strategy_dataset_quality(
            strategy_inputs.dataset, overrides=policy.diagnostic_severity_overrides
        )
        if not data_quality.passed:
            raise ContractError(f"data quality audit failed: {data_quality.violations}")

    component = {
        "plugin_id": manifest.plugin_id,
        "plugin_version": manifest.plugin_version,
        "spi_version": manifest.spi_version,
        "deterministic": manifest.deterministic,
        "runtime": _runtime_versions(),
    }
    return PreparedRun(
        spec=spec,
        policy=policy,
        inputs=inputs,
        loaded=loaded,
        component=component,
        model=model,
        temporal_diagnostics=tuple(temporal_diagnostics),
        data_quality=data_quality,
    )


def _run_independent_audit(
    prepared: PreparedRun,
    solution: DecisionSolution,
    *,
    stage_policy: CompiledPolicy | None = None,
) -> AuditResult | None:
    """The actual publish gate (W-X-4/W-P3-8), distinct from the Pack's own
    DecisionModel.audit(). Dispatches by decision_level; a Pack with no
    independent auditor wired here simply gets no independent gate (only
    its own self-audit applies)."""
    active_policy = stage_policy if stage_policy is not None else prepared.policy
    if prepared.spec.context.decision_level is DecisionLevel.STRATEGY_BUDGET:
        ref = prepared.spec.inputs.get("strategy_returns")
        if ref is None or not isinstance(prepared.loaded.get("strategy_returns"), ShortAlphaStrategyInputs):
            return None
        context_ref = prepared.spec.inputs.get("strategy_runtime_context")
        if context_ref is None:
            context_ref = next(
                (
                    candidate
                    for candidate in prepared.spec.inputs.values()
                    if candidate.kind is providers_base.InputKind.STRATEGY_RUNTIME_CONTEXT
                ),
                None,
            )
        allocations = solution.decision_payload()["allocations"]
        return independent_audit_strategy_budget(
            allocations=tuple(allocations),
            bundle_dir=ref.paths["bundle"],
            role_evidence_path=ref.paths["role_evidence"],
            policy=active_policy.extension,
            tolerance=active_policy.audit_tolerance.absolute,
            runtime_context_path=(context_ref.primary_path if context_ref is not None else None),
        )
    if prepared.spec.context.decision_level is DecisionLevel.STOCK_TARGET:
        portfolio_ref = prepared.spec.inputs.get("portfolio_state")
        restrictions_ref = prepared.spec.inputs.get("restrictions")
        if portfolio_ref is None or restrictions_ref is None:
            return None
        rows = solution.decision_payload().get("rows")
        if rows is None:
            return None
        risk_ref = prepared.spec.inputs.get("risk_model")
        cost_ref = prepared.spec.inputs.get("cost_model")
        return independent_audit_stock_target(
            release_path=prepared.spec.inputs["strategy_release"].primary_path,
            alpha_path=prepared.spec.inputs["alpha"].primary_path,
            decision_at=prepared.spec.context.decision_at,
            known_at_cutoff=prepared.spec.context.known_at_cutoff,
            rows=tuple(rows),
            portfolio_state_path=portfolio_ref.primary_path,
            restrictions_path=restrictions_ref.primary_path,
            policy=active_policy.extension,
            tolerance=active_policy.audit_tolerance.absolute,
            risk_model_path=(risk_ref.primary_path if risk_ref is not None else None),
            cost_model_path=(cost_ref.primary_path if cost_ref is not None else None),
        )
    return None


def _solve_with_fallback_ladder(
    prepared: PreparedRun,
) -> tuple[DecisionSolution, tuple[Diagnostic, ...], AuditResult | None]:
    """Executes the Policy-declared fallback ladder (W-X-3): the first stage
    whose solution passes both the Pack's own audit (raised as AuditFailure
    from inside optimize()/fallback_solution()) and the independent auditor
    wins. A Policy with no declared ladder compiles to a single PRIMARY
    stage, so this reduces to "solve once, fail closed" — 0.1.0's original
    behavior — when no ladder is configured.
    """
    diagnostics: list[Diagnostic] = []
    last_error = "no fallback stages configured"
    for stage in prepared.policy.fallback_ladder:
        stage_extension = prepared.model.apply_stage_overrides(prepared.policy, stage.overrides)
        stage_policy = replace(prepared.policy, extension=stage_extension)
        try:
            if stage.objective == "PRIMARY":
                solution = prepared.model.optimize(prepared.spec.context, prepared.inputs, stage_policy)
            else:
                solution = prepared.model.fallback_solution(
                    prepared.spec.context, prepared.inputs, stage_policy, stage
                )
        except _FALLBACK_CATCHABLE as exc:
            last_error = str(exc)
            diagnostics.append(
                make_diagnostic(
                    DiagnosticCode.FALLBACK_STAGE_ENTERED,
                    component_id="orchestrator",
                    message=f"stage {stage.stage} failed: {exc}",
                    overrides=prepared.policy.diagnostic_severity_overrides,
                )
            )
            continue

        independent_result = _run_independent_audit(prepared, solution, stage_policy=stage_policy)
        if independent_result is not None and not independent_result.passed:
            last_error = f"independent audit failed: {independent_result.violations}"
            diagnostics.append(
                make_diagnostic(
                    DiagnosticCode.FALLBACK_STAGE_ENTERED,
                    component_id="orchestrator",
                    message=f"stage {stage.stage} failed independent audit: {independent_result.violations}",
                    overrides=prepared.policy.diagnostic_severity_overrides,
                )
            )
            continue

        solution = replace(solution, status=stage.status_on_success)
        if stage.stage != "PRIMARY":
            diagnostics.append(
                make_diagnostic(
                    DiagnosticCode.FALLBACK_STAGE_ENTERED,
                    component_id="orchestrator",
                    message=f"entered fallback stage {stage.stage} (objective={stage.objective})",
                    overrides=prepared.policy.diagnostic_severity_overrides,
                )
            )
        return solution, tuple(diagnostics), independent_result
    raise SolverFailure(f"all fallback stages exhausted; last error: {last_error}")


def validate(run_spec_path: Path) -> dict[str, Any]:
    prepared = prepare(run_spec_path)
    result: dict[str, Any] = {
        "schema_version": "validation_result/1.0",
        "status": "VALID",
        "run_id": prepared.spec.context.run_id,
        "decision_level": prepared.spec.context.decision_level.value,
        "policy_sha256": prepared.policy.sha256,
        "component": prepared.component,
        "input_summary": {
            name: {"kind": ref.kind.value, "provider": ref.provider_id}
            for name, ref in prepared.spec.inputs.items()
        },
    }
    strategy_inputs = prepared.loaded.get("strategy_returns")
    if isinstance(strategy_inputs, ShortAlphaStrategyInputs):
        dataset = strategy_inputs.dataset
        result.update(
            {
                "strategy_count": len(dataset.strategy_ids),
                "observation_count": len(dataset.dates),
                "trained_through": dataset.dates[-1],
                "source_hashes": dict(dataset.source_hashes),
            }
        )
    return result


def optimize(run_spec_path: Path, *, publish: bool = True) -> RunResult:
    prepared = prepare(run_spec_path)
    solution, ladder_diagnostics, independent_result = _solve_with_fallback_ladder(prepared)
    if ladder_diagnostics:
        merged_diagnostics = tuple(solution.diagnostics) + ladder_diagnostics
        solution = replace(solution, diagnostics=merged_diagnostics)  # type: ignore[type-var]

    input_hashes = {name: header.sha256 for name, header in prepared.inputs.headers().items()}
    decision_core = {
        "schema_version": "portfolio_decision_core/2.0",
        "context": _context_payload(prepared.spec),
        "component": prepared.component,
        "input_hashes": input_hashes,
        "solution": solution.authoritative_payload(),
    }
    decision_sha256 = sha256_json(decision_core)
    release_id = f"pr-{decision_sha256[:20]}"
    receipt = {
        "schema_version": "optimizer_receipt/1.0",
        "run_id": prepared.spec.context.run_id,
        "portfolio_release_id": release_id,
        "decision_sha256": decision_sha256,
        "policy_sha256": prepared.policy.sha256,
        "input_hashes": input_hashes,
        "component": prepared.component,
        "seed": prepared.spec.context.seed,
    }
    receipt_sha256 = sha256_json(receipt)
    release: dict[str, Any] = {
        "schema_version": "portfolio_release/1.0",
        "portfolio_release_id": release_id,
        "run_id": prepared.spec.context.run_id,
        "status": solution.status.value,
        "created_at": prepared.spec.context.decision_at.isoformat(),
        "valid_from": prepared.spec.valid_from.isoformat(),
        "decision_level": prepared.spec.context.decision_level.value,
        "policy_sha256": prepared.policy.sha256,
        "decision_sha256": decision_sha256,
        "optimizer_receipt_sha256": receipt_sha256,
        **solution.decision_payload(),
    }

    # SAA legacy profile/decision-candidate output: specific to the STRATEGY_BUDGET
    # short-alpha integration (ADR-0001). STOCK_TARGET's output adapter (P3) will not
    # produce this shape; a real OutputAdapter registry, mirroring InputProvider, is
    # natural to extract once a second concrete output adapter exists (YAGNI for now).
    strategy_inputs = prepared.loaded.get("strategy_returns")
    if isinstance(strategy_inputs, ShortAlphaStrategyInputs):
        release["scenario_id"] = strategy_inputs.dataset.scenario_id
        release["trained_through"] = strategy_inputs.dataset.dates[-1]
        profile = build_short_alpha_profile(
            strategy_inputs.base_profile,
            solution.allocations,  # type: ignore[attr-defined]
            prepared.spec.context,
            release_id,
            receipt_sha256,
        )
        candidate = build_decision_candidate(prepared.spec.context.run_id, release, profile)
    else:
        profile = {}
        candidate = {
            "schema_version": "formal_promotion_decisions_candidate/1.0",
            "status": "REQUIRES_HUMAN_APPROVAL",
            "broker_live_eligible": False,
            "run_id": prepared.spec.context.run_id,
            "portfolio_release_id": release_id,
        }

    result = RunResult(
        run_id=prepared.spec.context.run_id,
        status=solution.status.value,
        decision_sha256=decision_sha256,
        portfolio_release=release,
        profile=profile,
        decision_candidate=candidate,
    )
    return _publish(prepared, result, receipt, independent_result=independent_result) if publish else result


def _publish(
    prepared: PreparedRun,
    result: RunResult,
    receipt: dict[str, Any],
    *,
    independent_result: AuditResult | None = None,
) -> RunResult:
    spec = prepared.spec
    writer = LocalRunStore(spec.context.publish_root).start(spec.context.run_id)
    try:
        writer.copy_file(spec.source_path, "request/run_spec.yaml")
        writer.copy_file(spec.policy.path, "input/policy.yaml")

        resolved_paths: dict[str, dict[str, str]] = {}
        for name, ref in spec.inputs.items():
            provider = providers_base.resolve_provider(ref.provider_id)
            for source, relative in provider.snapshot_plan(ref).items():
                writer.copy_file(source, relative)
            resolved_paths[name] = dict(provider.resolved_input_paths(ref))

        resolved = spec.resolved_document()
        final = writer.final
        resolved["policy"] = {
            "path": str(final / "input" / "policy.yaml"),
            "sha256": sha256_file(spec.policy.path),
        }
        for entry in resolved["inputs"]:
            name = entry["name"]
            entry["paths"] = {key: str(final / rel) for key, rel in resolved_paths[name].items()}
        write_yaml(writer.staging / "request/resolved_run_spec.yaml", resolved)
        writer.write_json("request/compiled_policy.json", prepared.policy.raw)
        writer.write_json("output/portfolio_release.json", result.portfolio_release)
        writer.write_json("output/optimizer_receipt.json", receipt)
        writer.write_json("solver/solver_metadata.json", result.portfolio_release.get("solver_metadata", {}))
        writer.write_json("solver/post_solve_audit.json", result.portfolio_release.get("audit", {}))
        writer.write_json(
            "audit/temporal_audit.json",
            {
                "schema_version": "temporal_audit/1.0",
                "diagnostics": [d.to_dict() for d in prepared.temporal_diagnostics],
            },
        )
        writer.write_json(
            "audit/data_quality.json",
            prepared.data_quality.to_dict() if prepared.data_quality is not None else {"status": "SKIPPED"},
        )
        writer.write_json(
            "audit/constraint_audit.json",
            independent_result.to_dict() if independent_result is not None else {"status": "SKIPPED"},
        )
        if result.profile:
            write_yaml(writer.staging / "adapters/short_alpha_profile.yaml", result.profile)
        write_yaml(
            writer.staging / "adapters/formal_promotion_decision_candidate.yaml",
            result.decision_candidate,
        )
        final_path = writer.publish(
            {
                "schema_version": "fpe_run_manifest/1.0",
                "run_id": spec.context.run_id,
                "status": result.status,
                "decision_sha256": result.decision_sha256,
                "policy_sha256": prepared.policy.sha256,
                "component_lock": [prepared.component],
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
        run_path=final_path,
    )
