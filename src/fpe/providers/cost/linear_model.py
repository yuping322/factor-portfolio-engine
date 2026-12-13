from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from fpe.adapters.yaml_io import load_yaml_mapping
from fpe.kernel.contracts import CostModelSnapshot, RunContext, SymbolCostParams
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


def _params(item: Mapping[str, Any]) -> SymbolCostParams:
    return SymbolCostParams(
        spread_bps=float(item["spread_bps"]),
        impact_coefficient=float(item["impact_coefficient"]),
        daily_volatility=float(item["daily_volatility"]),
        adv_currency=float(item["adv_currency"]),
        impact_exponent=float(item.get("impact_exponent", 2.0)),
        borrow_rate_bps=float(item.get("borrow_rate_bps", 0.0)),
        min_commission=float(item.get("min_commission", 0.0)),
    )


def load_cost_model(path: Path) -> CostModelSnapshot:
    raw = load_yaml_mapping(path)
    if raw.get("schema_version") not in ("cost_model/1.0", "cost_model/2.0"):
        raise ContractError("cost model must use cost_model/1.0 or cost_model/2.0")
    per_symbol = {str(item["symbol"]): _params(item) for item in raw.get("per_symbol") or []}
    default_raw = raw.get("default_params")
    return CostModelSnapshot(
        as_of=_parse_datetime(raw.get("as_of"), "cost_model.as_of"),
        known_at=_parse_datetime(raw.get("known_at"), "cost_model.known_at"),
        commission_rate=float(raw.get("commission_rate", 0.0)),
        sell_tax_rate=float(raw.get("sell_tax_rate", 0.0)),
        per_symbol=per_symbol,
        default_params=_params(default_raw) if default_raw is not None else None,
        buy_tax_rate=float(raw.get("buy_tax_rate", 0.0)),
        extensions=dict(raw.get("extensions") or {}),
    )


class CostModelProvider:
    provider_id = "fpe.providers.cost.linear_model"
    provider_version = "1.0.0"
    kind = InputKind.COST_MODEL

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        path = ref.primary_path
        raw = load_yaml_mapping(path)
        schema_version = raw.get("schema_version")
        if schema_version not in ("cost_model/1.0", "cost_model/2.0"):
            raise ContractError("cost model must use cost_model/1.0 or cost_model/2.0")
        return SnapshotHeader(
            schema_version=str(schema_version),
            source_id=f"cost_model:{ref.name}",
            source_version="1.0",
            as_of=_parse_datetime(raw.get("as_of"), "cost_model.as_of"),
            known_at=_parse_datetime(raw.get("known_at"), "cost_model.known_at"),
            valid_until=None,
            sha256=sha256_file(path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> CostModelSnapshot:
        return load_cost_model(ref.primary_path)

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: "input/cost_model.yaml"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": "input/cost_model.yaml"}
