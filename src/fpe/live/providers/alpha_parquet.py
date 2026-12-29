# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportArgumentType=false
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from fpe.core.contracts import RunContext
from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.errors import ContractError, DataBlocked
from fpe.core.hashing import sha256_file
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import SnapshotHeader, parse_iso_datetime, parse_utc_timestamp_series

_REQUIRED_COLUMNS = {
    "strategy_id",
    "strategy_version",
    "model_sha256",
    "symbol",
    "horizon",
    "expected_return",
    "forecast_std",
    "confidence",
    "decay_half_life_days",
    "max_position_weight",
    "max_adv_fraction",
    "as_of",
    "known_at",
}


def load_alpha_rows(path: Path, *, known_at_cutoff: datetime) -> tuple[AlphaRow, ...]:
    """Reference AlphaSnapshot loader: one long Parquet table, one row per
    (strategy, symbol, horizon). See kernel/contracts/alpha.py for field
    semantics and implementation-plan.md W-P1-2 for the schema."""
    if not path.is_file():
        raise DataBlocked(f"alpha snapshot file not found: {path}")
    frame = pd.read_parquet(path)
    missing = sorted(_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise DataBlocked(f"alpha snapshot is missing columns: {missing}")

    rows: list[AlphaRow] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for record in frame.to_dict(orient="records"):
        if pd.isna(record["as_of"]) or pd.isna(record["known_at"]):
            raise DataBlocked("alpha snapshot contains missing as_of or known_at timestamps")
        as_of = parse_iso_datetime(record["as_of"], field="alpha.as_of", error_cls=DataBlocked)
        known_at = parse_iso_datetime(record["known_at"], field="alpha.known_at", error_cls=DataBlocked)
        valid_until_raw = record.get("valid_until")
        valid_until = (
            parse_iso_datetime(valid_until_raw, field="alpha.valid_until", error_cls=DataBlocked)
            if valid_until_raw is not None and pd.notna(valid_until_raw)
            else None
        )
        try:
            horizon = Horizon(str(record["horizon"]))
        except ValueError as exc:
            raise ContractError(f"unsupported horizon: {record['horizon']!r}") from exc
        raw_score_value = record.get("raw_score")
        raw_score = (
            float(raw_score_value) if raw_score_value is not None and pd.notna(raw_score_value) else None
        )
        htd_value = record.get("horizon_trading_days")
        horizon_trading_days = float(htd_value) if htd_value is not None and pd.notna(htd_value) else None
        extensions: dict[str, Any] = {}
        for ext_key in ("preset", "weights_sha256"):
            ext_val = record.get(ext_key)
            if ext_val is not None and pd.notna(ext_val):
                extensions[ext_key] = str(ext_val)
        # Keep numeric types so the capacity parser can reject boolean bounds.
        for key in ("max_gross_capacity_cny", "max_gross_capacity", "base_currency"):
            if key in record and pd.notna(record[key]):
                extensions[key] = record[key]
        row = AlphaRow(
            strategy_id=str(record["strategy_id"]),
            strategy_version=str(record["strategy_version"]),
            model_sha256=str(record["model_sha256"]),
            symbol=str(record["symbol"]),
            horizon=horizon,
            expected_return=float(record["expected_return"]),
            forecast_std=float(record["forecast_std"]),
            confidence=float(record["confidence"]),
            decay_half_life_days=float(record["decay_half_life_days"]),
            max_position_weight=float(record["max_position_weight"]),
            max_adv_fraction=float(record["max_adv_fraction"]),
            as_of=as_of,
            known_at=known_at,
            valid_until=valid_until,
            raw_score=raw_score,
            horizon_trading_days=horizon_trading_days,
            extensions=extensions,
        )
        if row.known_at > known_at_cutoff:
            raise DataBlocked(
                f"alpha row known_at {row.known_at.isoformat()} for {row.strategy_id}/{row.symbol} "
                f"is after known_at_cutoff {known_at_cutoff.isoformat()}"
            )
        row_key = (row.strategy_id, row.symbol, row.horizon.value)
        if row_key in seen_keys:
            raise ContractError(f"duplicate alpha row for (strategy_id, symbol, horizon)={row_key}")
        seen_keys.add(row_key)
        rows.append(row)
    if not rows:
        raise DataBlocked("alpha snapshot contains no rows")
    return tuple(rows)


class AlphaSnapshotProvider:
    provider_id = "fpe.providers.alpha.parquet_long"
    provider_version = "1.0.0"
    kind = InputKind.ALPHA_SNAPSHOT

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        path = ref.primary_path
        if not path.is_file():
            raise DataBlocked(f"alpha snapshot file not found: {path}")
        # Column-pruned read: cheaper than a full load, though not free —
        # a production AlphaSnapshot would carry a small separate manifest
        # with pre-declared bounds instead of requiring any Parquet scan.
        try:
            bounds = pd.read_parquet(path, columns=["as_of", "known_at"])
        except (KeyError, ValueError, OSError) as exc:
            raise DataBlocked(
                f"alpha snapshot missing required timestamp columns (as_of, known_at): {exc}"
            ) from exc
        if bounds.empty:
            raise DataBlocked("alpha snapshot contains no rows")
        parsed_as_of = parse_utc_timestamp_series(bounds["as_of"], field="alpha.as_of", error_cls=DataBlocked)
        parsed_known_at = parse_utc_timestamp_series(
            bounds["known_at"], field="alpha.known_at", error_cls=DataBlocked
        )
        max_as_of = max(parsed_as_of)
        max_known_at = max(parsed_known_at)
        return SnapshotHeader(
            schema_version="alpha_snapshot/1.0",
            source_id=f"alpha_snapshot:{ref.name}",
            source_version="1.0",
            as_of=max_as_of,
            known_at=max_known_at,
            valid_until=None,
            sha256=sha256_file(path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> tuple[AlphaRow, ...]:
        return load_alpha_rows(ref.primary_path, known_at_cutoff=context.known_at_cutoff)

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: f"input/alpha_snapshots/{ref.name}.parquet"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": f"input/alpha_snapshots/{ref.name}.parquet"}
