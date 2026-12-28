from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import CostModelSnapshot, RunContext, SymbolCostParams
from fpe.core.errors import ContractError
from fpe.core.hashing import sha256_file
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import SnapshotHeader
from fpe.core.temporal import parse_datetime as _parse_datetime
from fpe.core.yaml_io import load_yaml_mapping


def _as_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ContractError(f"{field_name} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{field_name} must be a number") from exc


def _params(item: Any, ctx: str) -> SymbolCostParams:
    if not isinstance(item, Mapping):
        raise ContractError(f"{ctx} must be a mapping")
    for req_key in ("spread_bps", "impact_coefficient", "daily_volatility", "adv_currency"):
        if req_key not in item:
            raise ContractError(f"{ctx} missing required field '{req_key}'")
    return SymbolCostParams(
        spread_bps=_as_float(item["spread_bps"], f"{ctx}.spread_bps"),
        impact_coefficient=_as_float(item["impact_coefficient"], f"{ctx}.impact_coefficient"),
        daily_volatility=_as_float(item["daily_volatility"], f"{ctx}.daily_volatility"),
        adv_currency=_as_float(item["adv_currency"], f"{ctx}.adv_currency"),
        impact_exponent=_as_float(item.get("impact_exponent", 2.0), f"{ctx}.impact_exponent"),
        borrow_rate_bps=_as_float(item.get("borrow_rate_bps", 0.0), f"{ctx}.borrow_rate_bps"),
        min_commission=_as_float(item.get("min_commission", 0.0), f"{ctx}.min_commission"),
    )


def load_cost_model(path: Path) -> CostModelSnapshot:
    raw = load_yaml_mapping(path)
    if raw.get("schema_version") not in ("cost_model/1.0", "cost_model/2.0"):
        raise ContractError("cost model must use cost_model/1.0 or cost_model/2.0")
    raw_per_symbol = raw.get("per_symbol") or []
    if not isinstance(raw_per_symbol, list):
        raise ContractError("cost_model.per_symbol must be a list")
    per_symbol: dict[str, SymbolCostParams] = {}
    for item in raw_per_symbol:
        if not isinstance(item, Mapping) or "symbol" not in item:
            raise ContractError("each per_symbol cost entry must be a mapping with 'symbol'")
        symbol = str(item["symbol"])
        if symbol in per_symbol:
            raise ContractError(f"duplicate symbol in cost model: {symbol}")
        per_symbol[symbol] = _params(item, f"cost_model.per_symbol[{symbol}]")
    default_raw = raw.get("default_params")
    raw_ext = raw.get("extensions") or {}
    if not isinstance(raw_ext, Mapping):
        raise ContractError("cost_model.extensions must be a mapping")
    return CostModelSnapshot(
        as_of=_parse_datetime(raw.get("as_of"), "cost_model.as_of"),
        known_at=_parse_datetime(raw.get("known_at"), "cost_model.known_at"),
        commission_rate=_as_float(raw.get("commission_rate", 0.0), "cost_model.commission_rate"),
        sell_tax_rate=_as_float(raw.get("sell_tax_rate", 0.0), "cost_model.sell_tax_rate"),
        per_symbol=per_symbol,
        default_params=_params(default_raw, "cost_model.default_params") if default_raw is not None else None,
        buy_tax_rate=_as_float(raw.get("buy_tax_rate", 0.0), "cost_model.buy_tax_rate"),
        extensions=dict(raw_ext),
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
