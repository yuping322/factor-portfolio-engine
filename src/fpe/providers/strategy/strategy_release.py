from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from fpe.adapters.yaml_io import load_yaml_mapping
from fpe.kernel.contracts import RunContext
from fpe.kernel.contracts.strategy import (
    ApprovedBounds,
    StrategyReleaseEntry,
    StrategyReleaseSet,
    ThresholdCondition,
)
from fpe.kernel.errors import ContractError
from fpe.kernel.hashing import sha256_file
from fpe.kernel.temporal import SnapshotHeader
from fpe.providers.base import InputKind, InputRef


def _parse_datetime(value: Any, field_name: str) -> datetime:
    text = str(value or "").replace("Z", "+00:00")
    try:
        result = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ContractError(f"{field_name} must be an ISO-8601 datetime") from exc
    if result.tzinfo is None:
        raise ContractError(f"{field_name} must include a timezone")
    return result


def _parse_conditions(raw: Any, field_name: str) -> tuple[ThresholdCondition, ...]:
    items = raw if isinstance(raw, list) else []
    conditions = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ContractError(f"{field_name} entries must be mappings")
        conditions.append(
            ThresholdCondition(
                metric=str(item["metric"]),
                operator=str(item["operator"]),
                threshold=float(item["threshold"]),
                action=str(item["action"]),
            )
        )
    return tuple(conditions)


def load_strategy_release_set(path: Path) -> StrategyReleaseSet:
    raw = load_yaml_mapping(path)
    if raw.get("schema_version") not in ("strategy_release/1.0", "strategy_release/2.0"):
        raise ContractError("strategy release must use strategy_release/1.0 or strategy_release/2.0")
    known_at = _parse_datetime(raw.get("known_at"), "strategy_release.known_at")
    entries: dict[str, StrategyReleaseEntry] = {}
    for item in raw.get("releases") or []:
        if not isinstance(item, Mapping):
            raise ContractError("strategy release entries must be mappings")
        sid = str(item.get("strategy_id", ""))
        if not sid or sid in entries:
            raise ContractError(f"invalid or duplicate strategy_id in strategy release: {sid}")
        bounds_raw = dict(item.get("approved_bounds") or {})
        entries[sid] = StrategyReleaseEntry(
            strategy_id=sid,
            strategy_version=str(item.get("strategy_version", "")),
            model_sha256=str(item.get("model_sha256", "")),
            approval_state=str(item.get("approval_state", "SUSPENDED")),
            approved_at=_parse_datetime(item.get("approved_at"), f"releases[{sid}].approved_at"),
            approved_horizons=tuple(str(h) for h in item.get("approved_horizons", [])),
            qualified_functions=tuple(str(f) for f in item.get("qualified_functions", [])),
            implementation_form=str(item.get("implementation_form", "")),
            approved_bounds=ApprovedBounds(
                max_portfolio_weight=(
                    float(bounds_raw["max_portfolio_weight"])
                    if bounds_raw.get("max_portfolio_weight") is not None
                    else None
                ),
                max_gross_capacity_cny=(
                    float(bounds_raw["max_gross_capacity_cny"])
                    if bounds_raw.get("max_gross_capacity_cny") is not None
                    else None
                ),
                max_gross_capacity=(
                    float(bounds_raw["max_gross_capacity"])
                    if bounds_raw.get("max_gross_capacity") is not None
                    else None
                ),
                base_currency=str(bounds_raw.get("base_currency", "CNY")),
                max_adv_fraction=(
                    float(bounds_raw["max_adv_fraction"])
                    if bounds_raw.get("max_adv_fraction") is not None
                    else None
                ),
                min_applicability=float(bounds_raw.get("min_applicability", 0.0)),
                max_applicability=float(bounds_raw.get("max_applicability", 1.0)),
            ),
            degradation_conditions=_parse_conditions(
                item.get("degradation_conditions"), f"releases[{sid}].degradation_conditions"
            ),
            kill_conditions=_parse_conditions(
                item.get("kill_conditions"), f"releases[{sid}].kill_conditions"
            ),
            evidence_refs=tuple(str(e) for e in item.get("evidence_refs", [])),
        )
    return StrategyReleaseSet(
        schema_version=str(raw.get("schema_version")),
        source_id=str(raw.get("source_id", "")),
        source_version=str(raw.get("source_version", "")),
        known_at=known_at,
        releases=entries,
    )


class StrategyReleaseProvider:
    provider_id = "fpe.providers.strategy.strategy_release"
    provider_version = "1.0.0"
    kind = InputKind.STRATEGY_RELEASE

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        path = ref.primary_path
        raw = load_yaml_mapping(path)
        schema_version = raw.get("schema_version")
        if schema_version not in ("strategy_release/1.0", "strategy_release/2.0"):
            raise ContractError("strategy release must use strategy_release/1.0 or strategy_release/2.0")
        known_at = _parse_datetime(raw.get("known_at"), "strategy_release.known_at")
        return SnapshotHeader(
            schema_version=str(schema_version),
            source_id=str(raw.get("source_id", f"strategy_release:{ref.name}")),
            source_version=str(raw.get("source_version", "1.0")),
            as_of=known_at,
            known_at=known_at,
            valid_until=None,
            sha256=sha256_file(path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> StrategyReleaseSet:
        return load_strategy_release_set(ref.primary_path)

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: f"input/strategy_releases/{ref.name}.yaml"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": f"input/strategy_releases/{ref.name}.yaml"}
