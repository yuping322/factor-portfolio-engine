# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportArgumentType=false
from __future__ import annotations

import json
from typing import Any, Mapping

from fpe.kernel.contracts import RunContext
from fpe.kernel.errors import ContractError
from fpe.packs.strategy_budget_v1.types import AllocationRow

# pandas' dynamic column/index API is intentionally validated at runtime here.

_NON_RUNNABLE_STATES = {"DATA_BLOCKED", "ERROR_BLOCKED", "REJECTED", "SUPERSEDED", "ARCHIVED"}


def build_short_alpha_profile(
    base_profile: Mapping[str, Any],
    allocations: tuple[AllocationRow, ...],
    context: RunContext,
    portfolio_release_id: str,
    optimizer_receipt_sha256: str,
) -> dict[str, Any]:
    raw = json.loads(json.dumps(base_profile))
    rows = raw.get("strategies")
    if not isinstance(rows, list):
        raise ContractError("base profile must contain strategies")
    allocation_map = {row.strategy_id: row for row in allocations}
    seen: set[str] = set()
    for item in rows:
        sid = str(item.get("strategy_id", ""))
        state = str(item.get("run_state", "ACTIVE")).upper()
        if sid in allocation_map:
            result = allocation_map[sid]
            item["version"] = result.version
            item["allocation"] = float(result.allocation)
            item["run_state"] = "ACTIVE" if result.selected else "SHADOW"
            item["enabled"] = True
            if result.family_id is not None:
                item["family_id"] = result.family_id
            seen.add(sid)
        elif state not in _NON_RUNNABLE_STATES:
            item["allocation"] = 0.0
            item["run_state"] = "SHADOW"
    missing = sorted(set(allocation_map) - seen)
    if missing:
        raise ContractError(f"optimized strategies are missing from base profile: {missing}")
    active_sum = sum(float(item.get("allocation", 0.0)) for item in rows if item.get("run_state") == "ACTIVE")
    if active_sum > 1.000001:
        raise ContractError(f"generated active allocation exceeds one: {active_sum}")
    run = dict(raw.get("run") or {})
    run["run_id"] = context.run_id
    raw["run"] = run
    raw["optimizer_provenance"] = {
        "portfolio_release_id": portfolio_release_id,
        "optimizer_receipt_sha256": optimizer_receipt_sha256,
        "decision_level": context.decision_level.value,
        "policy_sha256": context.policy_sha256,
    }
    return raw


def build_decision_candidate(
    run_id: str, release: Mapping[str, Any], profile: Mapping[str, Any]
) -> dict[str, Any]:
    """Non-authoritative promotion-decision candidate for SAA/Paper governance.
    The optimizer never approves its own output (ADR-0001 section 6): this is
    always REQUIRES_HUMAN_APPROVAL and broker_live_eligible is always False."""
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
        "run_id": run_id,
        "portfolio_release_id": release["portfolio_release_id"],
        "profile_schema_version": profile.get("schema_version"),
        "max_total_active_allocation": sum(
            float(row["allocation"]) for row in release["allocations"] if row["selected"]
        ),
        "decisions": decisions,
    }
