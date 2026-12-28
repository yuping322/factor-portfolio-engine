# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportArgumentType=false
from __future__ import annotations

import math
from typing import Any, Mapping

from fpe.core.contracts import RunContext
from fpe.core.errors import ContractError
from fpe.core.json_io import dumps_strict_json, loads_strict_json
from fpe.paper.types import AllocationRow

# pandas' dynamic column/index API is intentionally validated at runtime here.

_NON_RUNNABLE_STATES = {"DATA_BLOCKED", "ERROR_BLOCKED", "REJECTED", "SUPERSEDED", "ARCHIVED"}


def build_short_alpha_profile(
    base_profile: Mapping[str, Any],
    allocations: tuple[AllocationRow, ...],
    context: RunContext,
    portfolio_release_id: str,
    optimizer_receipt_sha256: str,
) -> dict[str, Any]:
    try:
        raw = loads_strict_json(dumps_strict_json(base_profile))
    except (TypeError, ValueError) as exc:
        raise ContractError(f"base profile must be strict JSON-serializable without NaN/Inf: {exc}") from exc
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
            alloc_val = float(result.allocation)
            if not math.isfinite(alloc_val) or alloc_val < 0.0:
                raise ContractError(f"invalid allocation for {sid}: {result.allocation!r}")
            item["allocation"] = alloc_val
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
    if not math.isfinite(active_sum) or active_sum > 1.000001:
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
