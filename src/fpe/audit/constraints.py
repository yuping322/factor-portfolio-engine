from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from fpe.adapters.yaml_io import load_yaml_mapping
from fpe.kernel.contracts import AuditResult
from fpe.kernel.policy import StrategyBudgetPolicy


def independent_audit_strategy_budget(
    *,
    allocations: tuple[Mapping[str, Any], ...],
    bundle_dir: Path,
    role_evidence_path: Path,
    policy: StrategyBudgetPolicy,
    tolerance: float,
) -> AuditResult:
    """Re-derives every STRATEGY_BUDGET hard constraint independently from
    raw input files (runtime_specs.json, role_evidence.yaml) and re-checks
    the *published* allocations against them.

    Deliberately does not import fpe.packs.strategy_budget_v1.model or
    fpe.providers.strategy.short_alpha_bundle, and does not accept a
    StrategyDataset — only the two raw files and the already-compiled
    Policy. A bug shared between the solver's own audit and this one would
    have to be a bug in this file itself, not a bug the two functions
    happen to share by construction.
    """
    specs_raw = json.loads((bundle_dir / "runtime_specs.json").read_text(encoding="utf-8"))
    specs: Mapping[str, Any] = specs_raw.get("specs") or {}
    role_raw = load_yaml_mapping(role_evidence_path)
    roles: dict[str, Mapping[str, Any]] = {
        str(item["strategy_id"]): item for item in role_raw.get("strategies", []) if isinstance(item, Mapping)
    }

    violations: list[str] = []
    role_allocations: dict[str, float] = {}
    family_positive: dict[str, int] = {}
    total = 0.0

    for row in allocations:
        sid = str(row["strategy_id"])
        weight = float(row["allocation"])
        total += weight
        if weight < -tolerance:
            violations.append(f"NEGATIVE_WEIGHT:{sid}")

        spec = specs.get(sid, {})
        role = roles.get(sid, {})
        card_cap = spec.get("max_portfolio_weight")
        cap = float(card_cap) if card_cap is not None else policy.default_max_strategy_weight
        cap = min(cap, policy.default_max_strategy_weight)
        role_cap = (role.get("limits") or {}).get("max_role_budget")
        if role_cap is not None:
            cap = min(cap, float(role_cap))
        if weight > cap + tolerance:
            violations.append(f"STRATEGY_CAP_EXCEEDED:{sid}")

        for function_name in role.get("qualified_functions") or ():
            role_allocations[str(function_name)] = role_allocations.get(str(function_name), 0.0) + weight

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
    if any(count > 1 for count in family_positive.values()):
        violations.append("FAMILY_EXCLUSIVITY_VIOLATED")

    return AuditResult(
        status="PASS" if not violations else "AUDIT_FAILED",
        violations=tuple(violations),
        detail={
            "schema_version": "constraint_audit/1.0",
            "total_allocation": total,
            "role_allocations": role_allocations,
            "family_positive_counts": family_positive,
            "tolerance": tolerance,
        },
    )
