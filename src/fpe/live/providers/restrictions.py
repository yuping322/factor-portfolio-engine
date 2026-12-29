from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import RunContext, SymbolRestriction, TradingRestrictions
from fpe.core.errors import ContractError
from fpe.core.hashing import sha256_file
from fpe.core.numerics import require_strict_bool
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import SnapshotHeader
from fpe.core.temporal import parse_datetime as _parse_datetime
from fpe.core.yaml_io import load_yaml_mapping
from fpe.core.yaml_io import parse_number as _as_float


def load_trading_restrictions(path: Path) -> TradingRestrictions:
    raw = load_yaml_mapping(path)
    if raw.get("schema_version") not in ("trading_restrictions/1.0", "trading_restrictions/2.0"):
        raise ContractError(
            "trading restrictions must use trading_restrictions/1.0 or trading_restrictions/2.0"
        )
    raw_per_symbol = raw.get("per_symbol") or []
    if not isinstance(raw_per_symbol, list):
        raise ContractError("trading_restrictions.per_symbol must be a list")
    per_symbol = {}
    for item in raw_per_symbol:
        if not isinstance(item, Mapping) or "symbol" not in item:
            raise ContractError("each per_symbol restriction must be a mapping with 'symbol'")
        symbol = str(item["symbol"])
        if symbol in per_symbol:
            raise ContractError(f"duplicate symbol in trading restrictions: {symbol}")
        per_symbol[symbol] = SymbolRestriction(
            symbol=symbol,
            no_buy=require_strict_bool(item.get("no_buy", False), field=f"restrictions[{symbol}].no_buy"),
            no_sell=require_strict_bool(item.get("no_sell", False), field=f"restrictions[{symbol}].no_sell"),
            halted=require_strict_bool(item.get("halted", False), field=f"restrictions[{symbol}].halted"),
            limit_up=require_strict_bool(
                item.get("limit_up", False), field=f"restrictions[{symbol}].limit_up"
            ),
            limit_down=require_strict_bool(
                item.get("limit_down", False), field=f"restrictions[{symbol}].limit_down"
            ),
            borrow_available_qty=_as_float(
                item.get("borrow_available_qty", 0.0), f"per_symbol[{symbol}].borrow_available_qty"
            ),
            short_allowed=require_strict_bool(
                item.get("short_allowed", False), field=f"restrictions[{symbol}].short_allowed"
            ),
            borrow_rate_annual=_as_float(
                item.get("borrow_rate_annual", 0.0), f"per_symbol[{symbol}].borrow_rate_annual"
            ),
            lot_size=_as_float(item.get("lot_size", 1.0), f"per_symbol[{symbol}].lot_size"),
            min_trade_notional=_as_float(
                item.get("min_trade_notional", 0.0), f"per_symbol[{symbol}].min_trade_notional"
            ),
        )
    account = raw.get("account") or {}
    if not isinstance(account, Mapping):
        raise ContractError("trading_restrictions.account must be a mapping")
    raw_ext = raw.get("extensions") or {}
    if not isinstance(raw_ext, Mapping):
        raise ContractError("trading_restrictions.extensions must be a mapping")
    return TradingRestrictions(
        as_of=_parse_datetime(raw.get("as_of"), "trading_restrictions.as_of"),
        known_at=_parse_datetime(raw.get("known_at"), "trading_restrictions.known_at"),
        per_symbol=per_symbol,
        max_gross=_as_float(account.get("max_gross", 1.0), "account.max_gross"),
        max_net=_as_float(account.get("max_net", 1.0), "account.max_net"),
        min_cash=_as_float(account.get("min_cash", 0.0), "account.min_cash"),
        max_turnover=_as_float(account.get("max_turnover", 2.0), "account.max_turnover"),
        max_participation_rate=_as_float(
            account.get("max_participation_rate", 0.1), "account.max_participation_rate"
        ),
        min_net=_as_float(account.get("min_net", 0.0), "account.min_net"),
        extensions=dict(raw_ext),
    )


class TradingRestrictionsProvider:
    provider_id = "fpe.providers.restrictions.loader"
    provider_version = "1.0.0"
    kind = InputKind.TRADING_RESTRICTIONS

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        path = ref.primary_path
        raw = load_yaml_mapping(path)
        schema_version = raw.get("schema_version")
        if schema_version not in ("trading_restrictions/1.0", "trading_restrictions/2.0"):
            raise ContractError(
                "trading restrictions must use trading_restrictions/1.0 or trading_restrictions/2.0"
            )
        return SnapshotHeader(
            schema_version=str(schema_version),
            source_id=f"trading_restrictions:{ref.name}",
            source_version="1.0",
            as_of=_parse_datetime(raw.get("as_of"), "trading_restrictions.as_of"),
            known_at=_parse_datetime(raw.get("known_at"), "trading_restrictions.known_at"),
            valid_until=(
                _parse_datetime(raw["valid_until"], "trading_restrictions.valid_until")
                if raw.get("valid_until") is not None
                else None
            ),
            sha256=sha256_file(path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> TradingRestrictions:
        return load_trading_restrictions(ref.primary_path)

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: "input/restrictions.yaml"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": "input/restrictions.yaml"}
