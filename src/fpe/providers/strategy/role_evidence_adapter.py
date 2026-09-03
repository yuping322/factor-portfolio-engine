from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from fpe.adapters.yaml_io import load_yaml_mapping
from fpe.kernel.contracts.strategy import ApprovedBounds, StrategyReleaseEntry, StrategyReleaseSet
from fpe.kernel.errors import ContractError


def promote_role_evidence_to_strategy_release(
    role_evidence_path: Path, runtime_specs_path: Path
) -> StrategyReleaseSet:
    """One-time/transitional migration path (W-P1-7): lifts the existing
    role_evidence.yaml + runtime_specs.json shape (STRATEGY_BUDGET/SAA,
    0.1.x) into a minimal but valid StrategyReleaseSet.

    This is intentionally NOT wired into the live STRATEGY_BUDGET
    optimize() path — ADR-0002 keeps that mode on its existing 0.1.x
    contracts as a frozen compatibility/benchmark mode. It exists so the
    migration to StrategyRelease-based governance (needed once STOCK_TARGET
    lands in P3) has a demonstrated, tested mapping rather than an
    undefined one, and so an operator adopting StrategyRelease early can
    bootstrap it from data they already have.

    Mapping rules, deliberately conservative:
    - eligibility_state == ELIGIBLE and logic_status == empirical_status
      == PASS maps to approval_state ACTIVE; anything else maps to
      SUSPENDED (never ACTIVE) — role_evidence's binary eligibility has no
      concept of the intermediate states (SHADOW, PAPER, ...), so this
      adapter cannot invent evidence for them.
    - limits.max_role_budget becomes approved_bounds.max_portfolio_weight.
    - No degradation_conditions or kill_conditions are populated:
      role_evidence carries no such data, and it would be dishonest to
      fabricate thresholds this adapter cannot justify.
    """
    role_raw = load_yaml_mapping(role_evidence_path)
    if role_raw.get("schema_version") != "role_evidence_set/1.0":
        raise ContractError("role evidence must use role_evidence_set/1.0")
    known_at_raw = role_raw.get("known_at")
    if not known_at_raw:
        raise ContractError("role evidence requires a timezone-aware known_at")
    known_at = datetime.fromisoformat(str(known_at_raw).replace("Z", "+00:00"))

    specs_raw = json.loads(runtime_specs_path.read_text(encoding="utf-8"))
    specs: Mapping[str, Any] = specs_raw.get("specs") or {}

    entries: dict[str, StrategyReleaseEntry] = {}
    for item in role_raw.get("strategies", []):
        if not isinstance(item, Mapping):
            raise ContractError("each role evidence row must be a mapping")
        sid = str(item.get("strategy_id", ""))
        if not sid:
            continue
        eligible = (
            str(item.get("eligibility_state")) == "ELIGIBLE"
            and str(item.get("logic_status")) == "PASS"
            and str(item.get("empirical_status")) == "PASS"
        )
        spec = specs.get(sid, {})
        limits = dict(item.get("limits") or {})
        entries[sid] = StrategyReleaseEntry(
            strategy_id=sid,
            strategy_version=str(spec.get("strategy_version", "")),
            model_sha256=str(spec.get("card_sha256", "")),
            approval_state="ACTIVE" if eligible else "SUSPENDED",
            approved_at=known_at,
            approved_horizons=(),
            qualified_functions=tuple(str(f) for f in item.get("qualified_functions", [])),
            implementation_form=str(item.get("implementation_form", "")),
            approved_bounds=ApprovedBounds(
                max_portfolio_weight=(
                    float(limits["max_role_budget"]) if limits.get("max_role_budget") is not None else None
                ),
            ),
        )
    return StrategyReleaseSet(
        schema_version="strategy_release/1.0",
        source_id="migrated:role_evidence_set",
        source_version="1.0",
        known_at=known_at,
        releases=entries,
    )
