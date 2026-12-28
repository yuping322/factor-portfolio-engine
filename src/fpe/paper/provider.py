# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportArgumentType=false
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fpe.core.contracts import RunContext
from fpe.core.errors import ContractError, DataBlocked
from fpe.core.hashing import sha256_file, sha256_json
from fpe.core.json_io import loads_strict_json
from fpe.core.policy import StrategyBudgetPolicy
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import SnapshotHeader
from fpe.core.yaml_io import load_yaml_mapping
from fpe.paper.types import (
    RoleEvidence,
    ShortAlphaStrategyInputs,
    StrategyDataset,
    StrategyMetadata,
)

# pandas' dynamic column/index API is intentionally validated at runtime here.


def _parse_role_limits(raw_limits: Any, sid: str) -> dict[str, float]:
    if raw_limits is None:
        return {}
    if not isinstance(raw_limits, Mapping):
        raise ContractError(f"role evidence limits must be a mapping for {sid}")
    parsed: dict[str, float] = {}
    for k, v in raw_limits.items():
        if isinstance(v, bool) or v is None:
            raise ContractError(f"invalid role limit {k!r} for {sid}: {v!r}")
        num = float(v)
        if not math.isfinite(num) or num < 0.0:
            raise ContractError(f"role limit {k!r} must be finite and non-negative for {sid}: {num}")
        parsed[str(k)] = num
    return parsed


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
        raw_style_groups = item.get("style_groups")
        if raw_style_groups is None:
            style_groups: tuple[str, ...] = ()
        elif isinstance(raw_style_groups, list):
            parsed_groups = tuple(str(value).strip() for value in raw_style_groups)
            if any(not group for group in parsed_groups):
                raise ContractError(f"style_groups contains empty label for {sid}")
            style_groups = parsed_groups
        else:
            raise ContractError(f"style_groups must be a list for {sid}")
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
            limits=_parse_role_limits(item.get("limits"), sid),
            style_groups=style_groups,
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
    if not np.isfinite(frame[policy.return_column].to_numpy(dtype=float)).all():
        raise DataBlocked("standalone PnL contains non-finite returns (Inf/-Inf)")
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

    specs_raw = loads_strict_json(specs_path.read_text(encoding="utf-8"))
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
        if card_cap is not None:
            if isinstance(card_cap, bool):
                raise ContractError(f"invalid strategy cap for {sid}: {card_cap!r}")
            raw_card_cap = float(card_cap)
            if not math.isfinite(raw_card_cap) or not (0.0 <= raw_card_cap <= 1.0):
                raise ContractError(f"invalid strategy cap for {sid}: {raw_card_cap}")
            cap = min(raw_card_cap, policy.default_max_strategy_weight)
        else:
            cap = policy.default_max_strategy_weight
        role_cap = roles[sid].limits.get("max_role_budget")
        if role_cap is not None:
            if not math.isfinite(role_cap) or not (0.0 <= role_cap <= 1.0):
                raise ContractError(f"invalid max_role_budget for {sid}: {role_cap}")
            cap = min(cap, role_cap)
        raw_current = profile_row.get("allocation", 0.0)
        if isinstance(raw_current, bool) or raw_current is None:
            raise ContractError(f"invalid base profile allocation for {sid}: {raw_current!r}")
        current_weight = float(raw_current)
        if not math.isfinite(current_weight) or not (0.0 <= current_weight <= 1.0):
            raise ContractError(f"invalid base profile allocation for {sid}: {current_weight}")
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


class ShortAlphaStrategyInputsProvider:
    provider_id = "fpe.providers.strategy.short_alpha_bundle"
    provider_version = "1.0.0"
    kind = InputKind.STRATEGY_RETURNS_BUNDLE

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        role_evidence_path = ref.paths["role_evidence"]
        raw = load_yaml_mapping(role_evidence_path)
        known_at_raw = raw.get("known_at")
        if not known_at_raw:
            raise ContractError("role evidence requires a timezone-aware known_at")
        try:
            known_at = datetime.fromisoformat(str(known_at_raw).replace("Z", "+00:00"))
        except ValueError as exc:
            raise ContractError("role evidence known_at must be an ISO-8601 datetime") from exc
        if known_at.tzinfo is None:
            raise ContractError("role evidence known_at must include a timezone")
        # Combined hash over every file backing this named input (not just
        # role_evidence), keyed by a stable logical name (never an absolute
        # path) so the same content hashes identically whether read from the
        # original source location or a replayed run's published snapshot.
        combined = {key: sha256_file(path) for key, path in sorted(self._logical_files(ref).items())}
        return SnapshotHeader(
            schema_version="short_alpha_strategy_returns_bundle/1.0",
            source_id="short_alpha.strategy_returns_bundle",
            source_version="1.0",
            as_of=known_at,
            known_at=known_at,
            valid_until=None,
            sha256=sha256_json(combined),
        )

    def load(
        self, ref: InputRef, context: RunContext, policy: StrategyBudgetPolicy
    ) -> ShortAlphaStrategyInputs:
        dataset, base_profile = load_strategy_dataset(
            ref.paths["bundle"],
            ref.paths["role_evidence"],
            ref.paths["base_profile"],
            policy,
            known_at_cutoff=context.known_at_cutoff,
        )
        return ShortAlphaStrategyInputs(dataset=dataset, base_profile=base_profile)

    @staticmethod
    def _logical_files(ref: InputRef) -> dict[str, Path]:
        """Every file backing this input, keyed by a stable logical name
        independent of where the file physically lives (original source
        tree vs. a published Run Bundle's snapshot)."""
        files: dict[str, Path] = {
            "role_evidence": ref.paths["role_evidence"],
            "base_profile": ref.paths["base_profile"],
        }
        bundle_dir = ref.paths["bundle"]
        for name in (
            "standalone_strategy_daily_pnl.parquet",
            "runtime_specs.json",
            "manifest.json",
        ):
            candidate = bundle_dir / name
            if candidate.is_file():
                files[f"bundle/{name}"] = candidate
        return files

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        # Reproduces the exact 0.1.0 Run Bundle layout for this legacy input,
        # which existing replay fixtures and tests pin to by path.
        destinations = {
            "role_evidence": "input/role_evidence.yaml",
            "base_profile": "input/base_profile.yaml",
        }
        plan: dict[Path, str] = {}
        for key, path in self._logical_files(ref).items():
            if key in destinations:
                plan[path] = destinations[key]
            else:
                filename = key.split("/", 1)[1]
                plan[path] = f"input/short_alpha_run_bundle/{filename}"
        return plan

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {
            "role_evidence": "input/role_evidence.yaml",
            "base_profile": "input/base_profile.yaml",
            "bundle": "input/short_alpha_run_bundle",
        }
