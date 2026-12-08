"""Fail-closed reader for SAA's ``strategy_runtime_context/1.0`` snapshots.

Consumes immutable runtime context exported by
``short_alpha_admission.contracts.fpe_context.export_strategy_runtime_context``
and converts per-strategy ``regime_multiplier`` and ``degradation_score`` into
strictly bounded ``[0.0, 1.0]`` cap-tightening multipliers (FPE can only tighten
approved Strategy Card bounds, never raise them — ADR-0001 / ADR-0002).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml

from fpe.kernel.errors import ContractError

SCHEMA_RUNTIME_CONTEXT = "strategy_runtime_context/1.0"


@dataclass(frozen=True)
class StrategyRuntimeAdjustment:
    strategy_id: str
    regime_multiplier: float
    degradation_score: float
    effective_multiplier: float
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class StrategyRuntimeContext:
    schema_version: str
    source_id: str
    source_version: str
    as_of: datetime
    known_at: datetime
    valid_until: datetime | None
    regime_id: str | None
    regime_confidence: float | None
    strategies: Mapping[str, StrategyRuntimeAdjustment]

    def effective_multiplier(self, strategy_id: str, default: float = 1.0) -> float:
        adj = self.strategies.get(strategy_id)
        return adj.effective_multiplier if adj is not None else float(default)


def _parse_tz_iso(value: Any, field: str) -> datetime:
    text = str(value or "").strip()
    if not text:
        raise ContractError(f"runtime_context {field} must be a non-empty ISO-8601 timestamp")
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ContractError(f"runtime_context invalid {field}: {value!r}") from exc
    if dt.tzinfo is None:
        raise ContractError(f"runtime_context {field} must include timezone: {value!r}")
    return dt


def _unit_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ContractError(f"runtime_context {field} must be numeric in [0, 1], got {value!r}")
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ContractError(f"runtime_context {field} must be in [0, 1], got {val}")
    return val


def load_strategy_runtime_context(
    source: Path | Mapping[str, Any],
    *,
    as_of: datetime | str | None = None,
) -> StrategyRuntimeContext:
    """Load and validate a ``strategy_runtime_context/1.0`` payload."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
        raw = yaml.safe_load(text)
    else:
        raw = dict(source)
    if not isinstance(raw, Mapping):
        raise ContractError("runtime_context payload must be a mapping")
    schema = str(raw.get("schema_version") or "")
    if schema != SCHEMA_RUNTIME_CONTEXT:
        raise ContractError(f"unsupported runtime_context schema_version: {schema!r}")

    ctx_as_of = _parse_tz_iso(raw.get("as_of"), "as_of")
    ctx_known_at = _parse_tz_iso(raw.get("known_at"), "known_at")
    valid_until_raw = raw.get("valid_until")
    ctx_valid_until = _parse_tz_iso(valid_until_raw, "valid_until") if valid_until_raw is not None else None

    if as_of is not None:
        check_dt = _parse_tz_iso(as_of, "check_as_of") if isinstance(as_of, str) else as_of
        if ctx_known_at > check_dt:
            raise ContractError(
                f"runtime_context lookahead violation: known_at {ctx_known_at.isoformat()} > as_of {check_dt.isoformat()}"
            )
        if ctx_valid_until is not None and check_dt > ctx_valid_until:
            raise ContractError(
                f"runtime_context expired: as_of {check_dt.isoformat()} > valid_until {ctx_valid_until.isoformat()}"
            )

    regime_raw = raw.get("market_regime") or {}
    regime_id = str(regime_raw.get("regime_id")).strip() if regime_raw.get("regime_id") else None
    regime_conf = (
        _unit_float(regime_raw["confidence"], "market_regime.confidence")
        if regime_raw.get("confidence") is not None
        else None
    )

    rows = raw.get("strategies")
    if not isinstance(rows, list) or not rows:
        raise ContractError("runtime_context must contain a non-empty strategies list")

    adjustments: dict[str, StrategyRuntimeAdjustment] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ContractError("runtime_context strategy entry must be a mapping")
        sid = str(row.get("strategy_id") or "").strip()
        if not sid or sid in adjustments:
            raise ContractError(f"missing or duplicate strategy_id in runtime_context: {sid!r}")
        reg_m = _unit_float(row.get("regime_multiplier", 1.0), f"{sid}.regime_multiplier")
        deg = _unit_float(row.get("degradation_score", 0.0), f"{sid}.degradation_score")
        # Strictly monotone cap-tightening: degradation_score=1.0 kills budget to 0.0
        eff = max(0.0, min(1.0, reg_m * (1.0 - deg)))
        reasons = tuple(str(r).strip() for r in (row.get("reason_codes") or ()) if str(r).strip())
        adjustments[sid] = StrategyRuntimeAdjustment(
            strategy_id=sid,
            regime_multiplier=reg_m,
            degradation_score=deg,
            effective_multiplier=round(eff, 6),
            reason_codes=reasons,
        )

    return StrategyRuntimeContext(
        schema_version=schema,
        source_id=str(raw.get("source_id") or "short_alpha_admission"),
        source_version=str(raw.get("source_version") or "1.0.0"),
        as_of=ctx_as_of,
        known_at=ctx_known_at,
        valid_until=ctx_valid_until,
        regime_id=regime_id,
        regime_confidence=regime_conf,
        strategies=adjustments,
    )
