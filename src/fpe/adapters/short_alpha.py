# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportArgumentType=false
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fpe.adapters.yaml_io import load_yaml_mapping
from fpe.kernel.contracts import (
    AllocationRow,
    RoleEvidence,
    RunContext,
    StrategyDataset,
    StrategyMetadata,
)
from fpe.kernel.errors import ContractError, DataBlocked
from fpe.kernel.hashing import sha256_file
from fpe.kernel.policy import StrategyBudgetPolicy

# pandas' dynamic column/index API is intentionally validated at runtime here.

_NON_RUNNABLE_STATES = {"DATA_BLOCKED", "ERROR_BLOCKED", "REJECTED", "SUPERSEDED", "ARCHIVED"}


def _load_role_evidence(path: Path, known_at_cutoff: datetime) -> dict[str, RoleEvidence]:
    raw = load_yaml_mapping(path)
    if raw.get("schema_version") != "role_evidence_set/1.0":
        raise ContractError("role evidence must use role_evidence_set/1.0")
    known_at_raw = raw.get("known_at")
    if not known_at_raw:
        raise ContractError("role evidence requires a timezone-aware known_at")
    try:
        known_at = datetime.fromisoformat(str(known_at_raw).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ContractError("role evidence known_at must be an ISO-8601 datetime") from exc
    if known_at.tzinfo is None:
        raise ContractError("role evidence known_at must include a timezone")
    if known_at > known_at_cutoff:
        raise DataBlocked(
            f"role evidence was not known by cutoff: {known_at.isoformat()} > {known_at_cutoff.isoformat()}"
        )
    rows = raw.get("strategies")
    if not isinstance(rows, list):
        raise ContractError("role evidence strategies must be a list")
    result: dict[str, RoleEvidence] = {}
    allowed_functions = {"RETURN", "PROTECTION", "DIVERSIFICATION", "EXECUTION"}
    for item in rows:
        if not isinstance(item, Mapping):
            raise ContractError("each role evidence row must be a mapping")
        sid = str(item.get("strategy_id", ""))
        if not sid or sid in result:
            raise ContractError(f"invalid or duplicate strategy_id in role evidence: {sid}")
        intended = tuple(str(value) for value in item.get("intended_functions", []))
        qualified = tuple(str(value) for value in item.get("qualified_functions", []))
        invalid = sorted((set(intended) | set(qualified)) - allowed_functions)
        if invalid:
            raise ContractError(f"unsupported economic functions for {sid}: {invalid}")
        if not set(qualified).issubset(set(intended)):
            raise ContractError(f"qualified functions must be a subset of intended functions for {sid}")
        form = str(item.get("implementation_form", ""))
        if form not in {"STANDALONE", "OVERLAY", "TIMING"}:
            raise ContractError(f"unsupported implementation_form for {sid}: {form}")
        evidence_id = str(item.get("evidence_id", ""))
        if not evidence_id:
            raise ContractError(f"role evidence_id is required for {sid}")
        logic_status = str(item.get("logic_status", "NOT_TESTED"))
        empirical_status = str(item.get("empirical_status", "NOT_TESTED"))
        if logic_status not in {"PASS", "FAIL", "NOT_TESTED"}:
            raise ContractError(f"invalid logic_status for {sid}: {logic_status}")
        if empirical_status not in {"PASS", "FAIL", "NOT_TESTED"}:
            raise ContractError(f"invalid empirical_status for {sid}: {empirical_status}")
        result[sid] = RoleEvidence(
            strategy_id=sid,
            eligibility_state=str(item.get("eligibility_state", "INELIGIBLE")),
            intended_functions=intended,
            qualified_functions=qualified,
            implementation_form=form,
            return_sources=tuple(str(value) for value in item.get("return_sources", [])),
            evidence_id=evidence_id,
            logic_status=logic_status,
            empirical_status=empirical_status,
            base_strategy_id=(str(item["base_strategy_id"]) if item.get("base_strategy_id") else None),
            limits={str(k): float(v) for k, v in dict(item.get("limits") or {}).items()},
        )
    return result


def _base_profile_index(raw: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    strategies = raw.get("strategies")
    if not isinstance(strategies, list):
        raise ContractError("base profile must contain a strategies list")
    index: dict[str, Mapping[str, Any]] = {}
    for item in strategies:
        if not isinstance(item, Mapping) or not item.get("strategy_id"):
            raise ContractError("base profile strategy rows require strategy_id")
        sid = str(item["strategy_id"])
        if sid in index:
            raise ContractError(f"duplicate strategy in base profile: {sid}")
        index[sid] = item
    return index


def load_strategy_dataset(
    bundle: Path,
    role_evidence_path: Path,
    base_profile_path: Path,
    policy: StrategyBudgetPolicy,
    *,
    known_at_cutoff: datetime,
) -> tuple[StrategyDataset, dict[str, Any]]:
    pnl_path = bundle / "standalone_strategy_daily_pnl.parquet"
    specs_path = bundle / "runtime_specs.json"
    if not pnl_path.exists() or not specs_path.exists():
        raise DataBlocked(
            "short-alpha RunBundle requires standalone_strategy_daily_pnl.parquet and runtime_specs.json"
        )
    frame = pd.read_parquet(pnl_path)
    required = {"strategy_id", "strategy_version", "scenario_id", "trade_date", policy.return_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DataBlocked(f"standalone PnL is missing columns: {missing}")
    scenarios = sorted(str(value) for value in frame["scenario_id"].dropna().unique())
    if policy.scenario_id is None:
        if len(scenarios) != 1:
            raise DataBlocked(f"policy.scenario_id is required when RunBundle has scenarios: {scenarios}")
        scenario_id = scenarios[0]
    else:
        scenario_id = policy.scenario_id
        if scenario_id not in scenarios:
            raise DataBlocked(f"scenario_id not found in RunBundle: {scenario_id}")
    frame = frame[frame["scenario_id"].astype(str).eq(scenario_id)].copy()
    frame["strategy_id"] = frame["strategy_id"].astype(str)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame[policy.return_column] = pd.to_numeric(frame[policy.return_column], errors="coerce")
    if frame["trade_date"].isna().any() or frame[policy.return_column].isna().any():
        raise DataBlocked("standalone PnL contains invalid dates or returns")
    if bool((frame["trade_date"].dt.date > known_at_cutoff.date()).any()):
        raise DataBlocked("standalone PnL contains trade dates after known_at_cutoff")
    if "known_at" in frame.columns:
        known_at = pd.to_datetime(frame["known_at"], errors="coerce", utc=True)
        if known_at.isna().any():
            raise DataBlocked("standalone PnL contains invalid known_at values")
        cutoff = pd.Timestamp(known_at_cutoff).tz_convert("UTC")
        if bool((known_at > cutoff).any()):
            raise DataBlocked("standalone PnL contains observations not known by known_at_cutoff")
    if frame.duplicated(["strategy_id", "trade_date"]).any():
        raise DataBlocked("standalone PnL has duplicate strategy/date rows")

    specs_raw = json.loads(specs_path.read_text(encoding="utf-8"))
    if specs_raw.get("schema_version") != "runtime_specs/1.0":
        raise ContractError("runtime_specs.json must use runtime_specs/1.0")
    specs = specs_raw.get("specs") or {}
    if not isinstance(specs, Mapping):
        raise ContractError("runtime_specs specs must be a mapping")
    roles = _load_role_evidence(role_evidence_path, known_at_cutoff)
    base_raw = load_yaml_mapping(base_profile_path)
    base_index = _base_profile_index(base_raw)

    eligible_ids = sorted(sid for sid, role in roles.items() if role.is_eligible_standalone)
    if not eligible_ids:
        raise DataBlocked("role evidence contains no ELIGIBLE STANDALONE strategy")
    missing_pnl = sorted(set(eligible_ids) - set(frame["strategy_id"]))
    missing_specs = sorted(set(eligible_ids) - set(specs))
    missing_profile = sorted(set(eligible_ids) - set(base_index))
    if missing_pnl or missing_specs or missing_profile:
        raise DataBlocked(
            f"eligible strategy inputs incomplete: pnl={missing_pnl}, specs={missing_specs}, profile={missing_profile}"
        )

    selected = frame[frame["strategy_id"].isin(eligible_ids)].copy()
    counts = selected.groupby("strategy_id")["trade_date"].nunique()
    all_dates = tuple(sorted(selected["trade_date"].dt.strftime("%Y-%m-%d").unique()))
    incomplete = sorted(counts[counts.ne(len(all_dates))].index.astype(str))
    if incomplete:
        raise DataBlocked(f"eligible strategies do not cover the full trading calendar: {incomplete}")
    pivot = selected.pivot(index="trade_date", columns="strategy_id", values=policy.return_column)
    pivot = pivot.reindex(columns=eligible_ids).sort_index()
    if pivot.isna().any().any():
        raise DataBlocked("eligible strategy return matrix contains missing observations")

    metadata: dict[str, StrategyMetadata] = {}
    for sid in eligible_ids:
        spec = specs[sid]
        version_values = (
            selected.loc[selected["strategy_id"].eq(sid), "strategy_version"].astype(str).unique()
        )
        if len(version_values) != 1:
            raise DataBlocked(f"strategy has multiple versions in one RunBundle: {sid}")
        version = str(spec.get("strategy_version") or version_values[0])
        if version != str(version_values[0]):
            raise ContractError(
                f"runtime spec and PnL strategy_version mismatch for {sid}: {version} != {version_values[0]}"
            )
        profile_row = base_index[sid]
        profile_version = profile_row.get("version")
        if profile_version is not None and str(profile_version) != version:
            raise ContractError(f"base profile version mismatch for {sid}: {profile_version} != {version}")
        card_cap = spec.get("max_portfolio_weight")
        cap = float(card_cap) if card_cap is not None else policy.default_max_strategy_weight
        cap = min(cap, policy.default_max_strategy_weight)
        role_cap = roles[sid].limits.get("max_role_budget")
        if role_cap is not None:
            cap = min(cap, role_cap)
        if cap < 0 or cap > 1:
            raise ContractError(f"invalid strategy cap for {sid}: {cap}")
        current_weight = float(profile_row.get("allocation", 0.0))
        metadata[sid] = StrategyMetadata(
            strategy_id=sid,
            version=version,
            family_id=(str(spec["family_id"]) if spec.get("family_id") else None),
            max_weight=cap,
            card_sha256=str(spec.get("card_sha256", "")),
            current_weight=current_weight,
            role=roles[sid],
        )

    hashes = {
        "standalone_strategy_daily_pnl.parquet": sha256_file(pnl_path),
        "runtime_specs.json": sha256_file(specs_path),
        "role_evidence": sha256_file(role_evidence_path),
        "base_profile": sha256_file(base_profile_path),
    }
    manifest_path = bundle / "manifest.json"
    if manifest_path.exists():
        hashes["source_manifest.json"] = sha256_file(manifest_path)
    dataset = StrategyDataset(
        strategy_ids=tuple(eligible_ids),
        dates=tuple(pivot.index.strftime("%Y-%m-%d")),
        returns=np.asarray(pivot.to_numpy(dtype=float), dtype=float),
        metadata=metadata,
        source_hashes=hashes,
        scenario_id=scenario_id,
    )
    return dataset, base_raw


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
