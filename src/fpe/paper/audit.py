from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import AuditResult
from fpe.core.json_io import loads_strict_json
from fpe.core.policy import StrategyBudgetPolicy
from fpe.core.yaml_io import load_yaml_mapping


def _parse_optional_unit_bound(value: Any) -> tuple[bool, float | None]:
    if value is None:
        return True, None
    if isinstance(value, bool):
        return False, None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        return False, None
    return True, parsed


def independent_audit_strategy_budget(
    *,
    allocations: tuple[Mapping[str, Any], ...],
    bundle_dir: Path,
    role_evidence_path: Path,
    policy: StrategyBudgetPolicy,
    tolerance: float,
    runtime_context_path: Path | None = None,
) -> AuditResult:
    """Re-derives every STRATEGY_BUDGET hard constraint independently from
    raw input files (runtime_specs.json, role_evidence.yaml, and optional
    strategy_runtime_context.yaml) and re-checks the *published* allocations
    against them.

    Deliberately does not import fpe.packs.strategy_budget_v1.model or
    fpe.providers.strategy.short_alpha_bundle, and does not accept a
    StrategyDataset — only the raw files and the already-compiled Policy.
    """
    specs_raw = loads_strict_json((bundle_dir / "runtime_specs.json").read_text(encoding="utf-8"))
    specs: Mapping[str, Any] = specs_raw.get("specs") or {}
    role_raw = load_yaml_mapping(role_evidence_path)
    roles: dict[str, Mapping[str, Any]] = {
        str(item["strategy_id"]): item for item in role_raw.get("strategies", []) if isinstance(item, Mapping)
    }

    needs_context = policy.regime_scaling_enabled or policy.dynamic_feedback_enabled
    context_entries: dict[str, Mapping[str, Any]] = {}
    violations: list[str] = []
    if len(roles) != len(role_raw.get("strategies", [])):
        violations.append("INVALID_OR_DUPLICATE_ROLE_EVIDENCE")
    if needs_context:
        if runtime_context_path is None:
            violations.append("MISSING_RUNTIME_CONTEXT")
        else:
            ctx_raw = load_yaml_mapping(runtime_context_path)
            for item in ctx_raw.get("strategies", []):
                if isinstance(item, Mapping) and item.get("strategy_id"):
                    context_entries[str(item["strategy_id"])] = item

    role_allocations: dict[str, float] = {}
    style_group_allocations: dict[str, float] = {}
    family_positive: dict[str, int] = {}
    total = 0.0
    seen_sids: set[str] = set()

    for row in allocations:
        sid = str(row["strategy_id"])
        if sid in seen_sids:
            violations.append(f"DUPLICATE_STRATEGY:{sid}")
        seen_sids.add(sid)
        weight = float(row["allocation"])
        if not math.isfinite(weight):
            violations.append(f"NON_FINITE_WEIGHT:{sid}")
            continue
        total += weight
        if weight < -tolerance:
            violations.append(f"NEGATIVE_WEIGHT:{sid}")

        spec = specs.get(sid, {})
        role = roles.get(sid, {})
        if weight > 0:
            if sid not in specs:
                violations.append(f"UNKNOWN_STRATEGY:{sid}")
            version = spec.get("strategy_version")
            if not isinstance(version, str) or not version.strip() or row.get("version") != version:
                violations.append(f"STRATEGY_VERSION_MISMATCH:{sid}")
            evidence = role.get("evidence_id")
            if not isinstance(evidence, str) or not evidence.strip():
                violations.append(f"MISSING_EVIDENCE_ID:{sid}")
            qualified = role.get("qualified_functions")
            intended = role.get("intended_functions")
            if (
                role_raw.get("schema_version") != "role_evidence_set/1.0"
                or role.get("eligibility_state") != "ELIGIBLE"
                or role.get("logic_status") != "PASS"
                or role.get("empirical_status") != "PASS"
                or role.get("implementation_form") != "STANDALONE"
                or not isinstance(qualified, list)
                or not qualified
                or not isinstance(intended, list)
                or any(fn not in ("RETURN", "PROTECTION", "DIVERSIFICATION", "EXECUTION") for fn in intended)
                or any(fn not in intended for fn in qualified)
            ):
                violations.append(f"INELIGIBLE_STRATEGY:{sid}")
        card_ok, card_cap_val = _parse_optional_unit_bound(spec.get("max_portfolio_weight"))
        role_limits = role.get("limits") or {}
        if not isinstance(role_limits, Mapping):
            role_ok, role_cap_val = False, None
        else:
            role_ok, role_cap_val = _parse_optional_unit_bound(role_limits.get("max_role_budget"))
        cap_valid = card_ok and role_ok
        if not cap_valid:
            violations.append(f"INVALID_STRATEGY_CAP:{sid}")
            cap = 0.0
        else:
            cap = card_cap_val if card_cap_val is not None else policy.default_max_strategy_weight
            cap = min(cap, policy.default_max_strategy_weight)
            if role_cap_val is not None:
                cap = min(cap, role_cap_val)

        if needs_context and runtime_context_path is not None:
            ctx_entry = context_entries.get(sid)
            if ctx_entry is None:
                violations.append(f"MISSING_RUNTIME_CONTEXT_STRATEGY:{sid}")
            else:
                raw_regime = ctx_entry["regime_multiplier"] if "regime_multiplier" in ctx_entry else 1.0
                raw_deg = ctx_entry["degradation_score"] if "degradation_score" in ctx_entry else 0.0
                if (
                    policy.regime_scaling_enabled and (isinstance(raw_regime, bool) or raw_regime is None)
                ) or (policy.dynamic_feedback_enabled and (isinstance(raw_deg, bool) or raw_deg is None)):
                    violations.append(f"INVALID_RUNTIME_CONTEXT_BOUNDS:{sid}")
                else:
                    try:
                        regime_mult = float(raw_regime) if policy.regime_scaling_enabled else 1.0
                        deg_score = float(raw_deg) if policy.dynamic_feedback_enabled else 0.0
                    except (TypeError, ValueError):
                        violations.append(f"INVALID_RUNTIME_CONTEXT_BOUNDS:{sid}")
                    else:
                        if not (0.0 <= regime_mult <= 1.0) or not (0.0 <= deg_score <= 1.0):
                            violations.append(f"INVALID_RUNTIME_CONTEXT_BOUNDS:{sid}")
                        else:
                            cap = cap * regime_mult * (1.0 - deg_score)

        if cap_valid and weight > cap + tolerance:
            violations.append(f"STRATEGY_CAP_EXCEEDED:{sid}")

        for function_name in role.get("qualified_functions") or ():
            role_allocations[str(function_name)] = role_allocations.get(str(function_name), 0.0) + weight

        for group_name in role.get("style_groups") or ():
            style_group_allocations[str(group_name)] = (
                style_group_allocations.get(str(group_name), 0.0) + weight
            )

        family = spec.get("family_id")
        if family and weight > policy.selection_epsilon:
            family_positive[str(family)] = family_positive.get(str(family), 0) + 1

    if total > policy.max_total_allocation + tolerance:
        violations.append("TOTAL_ALLOCATION_EXCEEDED")
    for role_name, cap in policy.role_max_allocations.items():
        if role_allocations.get(role_name, 0.0) > cap + tolerance:
            violations.append(f"ROLE_CAP_EXCEEDED:{role_name}")
    for role_name, floor in policy.role_min_allocations.items():
        if role_allocations.get(role_name, 0.0) < floor - tolerance:
            violations.append(f"ROLE_FLOOR_NOT_MET:{role_name}")
    for group_name, cap in policy.style_group_max_allocations.items():
        if style_group_allocations.get(group_name, 0.0) > cap + tolerance:
            violations.append(f"STYLE_GROUP_CAP_EXCEEDED:{group_name}")
    if any(count > 1 for count in family_positive.values()):
        violations.append("FAMILY_EXCLUSIVITY_VIOLATED")

    if policy.max_strategy_annual_vol_budget is not None and total > policy.selection_epsilon:
        pnl_path = bundle_dir / "standalone_strategy_daily_pnl.parquet"
        if pnl_path.is_file():
            try:
                import numpy as np
                import pandas as pd

                frame: Any = pd.read_parquet(pnl_path)
                if policy.scenario_id is not None and "scenario_id" in frame.columns:
                    frame = frame[frame["scenario_id"].astype(str) == str(policy.scenario_id)]
                for row in allocations:
                    sid = str(row["strategy_id"])
                    weight = float(row["allocation"])
                    if not math.isfinite(weight) or weight <= policy.selection_epsilon:
                        continue
                    raw_col = frame.loc[frame["strategy_id"].astype(str) == sid, policy.return_column]
                    vals = np.asarray(pd.to_numeric(raw_col, errors="coerce"), dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size >= 2:
                        daily_var = float(np.var(vals, ddof=1))
                        ann_vol = math.sqrt(max(daily_var, 0.0) * float(policy.annualization))
                        if weight * ann_vol > policy.max_strategy_annual_vol_budget + max(tolerance, 1e-5):
                            violations.append(f"VOL_BUDGET_EXCEEDED:{sid}")
            except (OSError, ValueError, TypeError, KeyError):
                violations.append("VOL_BUDGET_AUDIT_ERROR")

    detail: dict[str, Any] = {
        "schema_version": "constraint_audit/1.0",
        "total_allocation": total,
        "role_allocations": role_allocations,
        "family_positive_counts": family_positive,
        "tolerance": tolerance,
    }
    if policy.style_group_max_allocations or style_group_allocations:
        detail["style_group_allocations"] = style_group_allocations
        detail["style_group_max_allocations"] = dict(policy.style_group_max_allocations)

    return AuditResult(
        status="PASS" if not violations else "AUDIT_FAILED",
        violations=tuple(violations),
        detail=detail,
    )
