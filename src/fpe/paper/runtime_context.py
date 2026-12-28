from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import RunContext, StrategyContextEntry, StrategyRuntimeContext
from fpe.core.errors import ContractError, DataBlocked
from fpe.core.hashing import sha256_file
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import SnapshotHeader
from fpe.core.yaml_io import load_yaml_mapping


def _parse_iso_datetime(value: Any, field: str) -> datetime:
    if not value:
        raise ContractError(f"strategy runtime context requires a timezone-aware {field}")
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ContractError(f"strategy runtime context {field} must be an ISO-8601 datetime") from exc
    if parsed.tzinfo is None:
        raise ContractError(f"strategy runtime context {field} must include a timezone")
    return parsed


def _parse_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ContractError(f"strategy runtime context {field} must be a finite number, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(
            f"strategy runtime context {field} must be a finite number, got {value!r}"
        ) from exc
    if not math.isfinite(parsed):
        raise ContractError(f"strategy runtime context {field} must be a finite number, got {value!r}")
    return parsed


def load_strategy_runtime_context(path: Path) -> StrategyRuntimeContext:
    raw = load_yaml_mapping(path)
    schema_version = str(raw.get("schema_version", ""))
    if schema_version != "strategy_runtime_context/1.0":
        raise ContractError(
            f"strategy runtime context must use strategy_runtime_context/1.0, got {schema_version!r}"
        )
    source_id = str(raw.get("source_id", "")).strip()
    source_version = str(raw.get("source_version", "")).strip()
    as_of = _parse_iso_datetime(raw.get("as_of"), "as_of")
    known_at = _parse_iso_datetime(raw.get("known_at"), "known_at")
    valid_until_raw = raw.get("valid_until")
    valid_until = _parse_iso_datetime(valid_until_raw, "valid_until") if valid_until_raw is not None else None

    market_regime = raw.get("market_regime") or {}
    if not isinstance(market_regime, Mapping):
        raise ContractError("strategy runtime context market_regime must be a mapping")
    regime_id = str(market_regime["regime_id"]) if market_regime.get("regime_id") is not None else None
    regime_confidence = (
        _parse_float(market_regime["confidence"], "market_regime.confidence")
        if market_regime.get("confidence") is not None
        else None
    )

    rows = raw.get("strategies")
    if not isinstance(rows, list):
        raise ContractError("strategy runtime context strategies must be a list")

    entries: dict[str, StrategyContextEntry] = {}
    for item in rows:
        if not isinstance(item, Mapping):
            raise ContractError("each strategy runtime context row must be a mapping")
        sid = str(item.get("strategy_id", "")).strip()
        if not sid or sid in entries:
            raise ContractError(f"invalid or duplicate strategy_id in strategy runtime context: {sid!r}")
        raw_reasons = item.get("reason_codes", [])
        if raw_reasons is None:
            raw_reasons = []
        if not isinstance(raw_reasons, list):
            raise ContractError(f"reason_codes must be a list for {sid}")
        reasons = tuple(str(code) for code in raw_reasons if str(code))
        raw_regime = item["regime_multiplier"] if "regime_multiplier" in item else 1.0
        raw_deg = item["degradation_score"] if "degradation_score" in item else 0.0
        entries[sid] = StrategyContextEntry(
            strategy_id=sid,
            regime_multiplier=_parse_float(raw_regime, f"{sid}.regime_multiplier"),
            degradation_score=_parse_float(raw_deg, f"{sid}.degradation_score"),
            reason_codes=reasons,
        )

    return StrategyRuntimeContext(
        schema_version=schema_version,
        source_id=source_id,
        source_version=source_version,
        as_of=as_of,
        known_at=known_at,
        valid_until=valid_until,
        regime_id=regime_id,
        regime_confidence=regime_confidence,
        strategies=entries,
    )


class StrategyRuntimeContextProvider:
    provider_id = "fpe.providers.strategy.runtime_context"
    provider_version = "1.0.0"
    kind = InputKind.STRATEGY_RUNTIME_CONTEXT

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        parsed = load_strategy_runtime_context(ref.primary_path)
        return SnapshotHeader(
            schema_version=parsed.schema_version,
            source_id=parsed.source_id,
            source_version=parsed.source_version,
            as_of=parsed.as_of,
            known_at=parsed.known_at,
            valid_until=parsed.valid_until,
            sha256=sha256_file(ref.primary_path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> StrategyRuntimeContext:
        parsed = load_strategy_runtime_context(ref.primary_path)
        if parsed.known_at > context.known_at_cutoff:
            raise DataBlocked(
                f"strategy runtime context was not known by cutoff: "
                f"{parsed.known_at.isoformat()} > {context.known_at_cutoff.isoformat()}"
            )
        return parsed

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: "input/strategy_runtime_context.yaml"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": "input/strategy_runtime_context.yaml"}
