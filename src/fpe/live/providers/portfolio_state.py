from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import Holding, PendingOrder, PortfolioState, RunContext
from fpe.core.errors import ContractError
from fpe.core.hashing import sha256_file
from fpe.core.numerics import require_strict_bool
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import SnapshotHeader
from fpe.core.temporal import parse_datetime as _parse_datetime
from fpe.core.yaml_io import load_yaml_mapping
from fpe.core.yaml_io import parse_number as _as_float


def _require_float(mapping: Mapping[str, Any], key: str, ctx: str) -> float:
    if key not in mapping:
        raise ContractError(f"{ctx} missing required field '{key}'")
    return _as_float(mapping[key], f"{ctx}.{key}")


def load_portfolio_state(path: Path) -> PortfolioState:
    raw = load_yaml_mapping(path)
    if raw.get("schema_version") not in ("portfolio_state/1.0", "portfolio_state/2.0"):
        raise ContractError("portfolio state must use portfolio_state/1.0 or portfolio_state/2.0")
    raw_holdings = raw.get("holdings") or []
    if not isinstance(raw_holdings, list):
        raise ContractError("portfolio_state.holdings must be a list")
    holdings = {}
    for item in raw_holdings:
        if not isinstance(item, Mapping):
            raise ContractError("each holding must be a mapping")
        if "symbol" not in item:
            raise ContractError("each holding must specify 'symbol'")
        symbol = str(item["symbol"])
        if symbol in holdings:
            raise ContractError(f"duplicate symbol in portfolio holdings: {symbol}")
        qty = _require_float(item, "quantity", f"holding[{symbol}]")
        sell_qty = (
            _as_float(item["sellable_quantity"], f"holding[{symbol}].sellable_quantity")
            if "sellable_quantity" in item
            else qty
        )
        price = _require_float(item, "price", f"holding[{symbol}]")
        holdings[symbol] = Holding(
            symbol=symbol,
            quantity=qty,
            sellable_quantity=sell_qty,
            price=price,
            asset_class=str(item.get("asset_class", "EQUITY")),
            currency=str(item.get("currency", "CNY")),
            multiplier=_as_float(item.get("multiplier", 1.0), f"holding[{symbol}].multiplier"),
            allow_short=require_strict_bool(
                item.get("allow_short", False), field=f"holdings[{symbol}].allow_short"
            ),
        )
    raw_pending = raw.get("pending_orders") or []
    if not isinstance(raw_pending, list):
        raise ContractError("portfolio_state.pending_orders must be a list")
    pending_list = []
    for idx, o in enumerate(raw_pending):
        if not isinstance(o, Mapping):
            raise ContractError(f"pending_orders[{idx}] must be a mapping")
        for req_key in ("symbol", "side", "remaining_quantity"):
            if req_key not in o:
                raise ContractError(f"pending_orders[{idx}] missing required field '{req_key}'")
        pending_list.append(
            PendingOrder(
                symbol=str(o["symbol"]),
                side=str(o["side"]),
                remaining_quantity=_as_float(
                    o["remaining_quantity"], f"pending_orders[{idx}].remaining_quantity"
                ),
                order_id=str(o["order_id"]) if o.get("order_id") is not None else None,
                reference_price=(
                    _as_float(o["reference_price"], f"pending_orders[{idx}].reference_price")
                    if o.get("reference_price") is not None
                    else None
                ),
            )
        )
    raw_marks = raw.get("mark_prices") or {}
    if not isinstance(raw_marks, Mapping):
        raise ContractError("portfolio_state.mark_prices must be a mapping")
    mark_prices = {str(k): _as_float(v, f"mark_prices[{k}]") for k, v in raw_marks.items()}
    raw_ext = raw.get("extensions") or {}
    if not isinstance(raw_ext, Mapping):
        raise ContractError("portfolio_state.extensions must be a mapping")
    return PortfolioState(
        as_of=_parse_datetime(raw.get("as_of"), "portfolio_state.as_of"),
        known_at=_parse_datetime(raw.get("known_at"), "portfolio_state.known_at"),
        nav=_require_float(raw, "nav", "portfolio_state"),
        cash=_require_float(raw, "cash", "portfolio_state"),
        holdings=holdings,
        pending_orders=tuple(pending_list),
        mark_prices=mark_prices,
        account_id=str(raw.get("account_id", "default")),
        base_currency=str(raw.get("base_currency", "CNY")),
        extensions=dict(raw_ext),
    )


class PortfolioStateProvider:
    provider_id = "fpe.providers.portfolio.state"
    provider_version = "1.0.0"
    kind = InputKind.PORTFOLIO_STATE

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        path = ref.primary_path
        raw = load_yaml_mapping(path)
        schema_version = raw.get("schema_version")
        if schema_version not in ("portfolio_state/1.0", "portfolio_state/2.0"):
            raise ContractError("portfolio state must use portfolio_state/1.0 or portfolio_state/2.0")
        as_of = _parse_datetime(raw.get("as_of"), "portfolio_state.as_of")
        known_at = _parse_datetime(raw.get("known_at"), "portfolio_state.known_at")
        return SnapshotHeader(
            schema_version=str(schema_version),
            source_id=f"portfolio_state:{ref.name}",
            source_version="1.0",
            as_of=as_of,
            known_at=known_at,
            valid_until=(
                _parse_datetime(raw["valid_until"], "portfolio_state.valid_until")
                if raw.get("valid_until") is not None
                else None
            ),
            sha256=sha256_file(path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> PortfolioState:
        return load_portfolio_state(ref.primary_path)

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: "input/portfolio_state.yaml"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": "input/portfolio_state.yaml"}
