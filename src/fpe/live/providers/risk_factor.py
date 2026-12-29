from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import RiskModelSnapshot, RunContext
from fpe.core.errors import ContractError
from fpe.core.hashing import sha256_file
from fpe.core.json_io import loads_strict_json
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import SnapshotHeader
from fpe.core.temporal import parse_datetime as _parse_datetime


def load_risk_model(path: Path) -> RiskModelSnapshot:
    raw = loads_strict_json(path.read_text(encoding="utf-8"))
    if raw.get("schema_version") not in ("risk_model/1.0", "risk_model/2.0"):
        raise ContractError("risk model must use risk_model/1.0 or risk_model/2.0")
    for required_key in ("symbols", "factor_names", "exposures", "factor_covariance", "specific_variance"):
        if required_key not in raw:
            raise ContractError(f"risk model missing required field: {required_key}")
    return RiskModelSnapshot(
        as_of=_parse_datetime(raw.get("as_of"), "risk_model.as_of"),
        known_at=_parse_datetime(raw.get("known_at"), "risk_model.known_at"),
        symbols=tuple(raw["symbols"]),
        factor_names=tuple(raw["factor_names"]),
        exposures=raw["exposures"],
        factor_covariance=raw["factor_covariance"],
        specific_variance=raw["specific_variance"],
        covered_symbols=tuple(raw.get("covered_symbols", raw["symbols"])),
        factor_categories=tuple(str(c) for c in raw.get("factor_categories") or ()),
        extensions=dict(raw.get("extensions") or {}),
    )


class RiskModelProvider:
    provider_id = "fpe.providers.risk.factor_model"
    provider_version = "1.0.0"
    kind = InputKind.RISK_MODEL

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        path = ref.primary_path
        raw = loads_strict_json(path.read_text(encoding="utf-8"))
        schema_version = raw.get("schema_version")
        if schema_version not in ("risk_model/1.0", "risk_model/2.0"):
            raise ContractError("risk model must use risk_model/1.0 or risk_model/2.0")
        return SnapshotHeader(
            schema_version=str(schema_version),
            source_id=f"risk_model:{ref.name}",
            source_version="1.0",
            as_of=_parse_datetime(raw.get("as_of"), "risk_model.as_of"),
            known_at=_parse_datetime(raw.get("known_at"), "risk_model.known_at"),
            valid_until=(
                _parse_datetime(raw["valid_until"], "risk_model.valid_until")
                if raw.get("valid_until") is not None
                else None
            ),
            sha256=sha256_file(path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> RiskModelSnapshot:
        return load_risk_model(ref.primary_path)

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: "input/risk_model.json"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": "input/risk_model.json"}
