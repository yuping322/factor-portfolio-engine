from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import RunContext, SymbolRestriction, TradingRestrictions
from fpe.core.errors import ContractError
from fpe.core.hashing import sha256_file
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import SnapshotHeader
from fpe.core.yaml_io import load_yaml_mapping


def _parse_datetime(value: Any, field_name: str) -> datetime:
    text = str(value or "").replace("Z", "+00:00")
    try:
        result = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ContractError(f"{field_name} must be an ISO-8601 datetime") from exc
    if result.tzinfo is None:
        raise ContractError(f"{field_name} must include a timezone")
    return result


def load_trading_restrictions(path: Path) -> TradingRestrictions:
    raw = load_yaml_mapping(path)
    if raw.get("schema_version") not in ("trading_restrictions/1.0", "trading_restrictions/2.0"):
        raise ContractError(
            "trading restrictions must use trading_restrictions/1.0 or trading_restrictions/2.0"
        )
    per_symbol = {}
    for item in raw.get("per_symbol") or []:
        symbol = str(item["symbol"])
        per_symbol[symbol] = SymbolRestriction(
            symbol=symbol,
            no_buy=bool(item.get("no_buy", False)),
            no_sell=bool(item.get("no_sell", False)),
            halted=bool(item.get("halted", False)),
            limit_up=bool(item.get("limit_up", False)),
            limit_down=bool(item.get("limit_down", False)),
            borrow_available_qty=float(item.get("borrow_available_qty", 0.0)),
            short_allowed=bool(item.get("short_allowed", False)),
            borrow_rate_annual=float(item.get("borrow_rate_annual", 0.0)),
            lot_size=float(item.get("lot_size", 1.0)),
            min_trade_notional=float(item.get("min_trade_notional", 0.0)),
        )
    account = raw.get("account") or {}
    return TradingRestrictions(
        as_of=_parse_datetime(raw.get("as_of"), "trading_restrictions.as_of"),
        known_at=_parse_datetime(raw.get("known_at"), "trading_restrictions.known_at"),
        per_symbol=per_symbol,
        max_gross=float(account.get("max_gross", 1.0)),
        max_net=float(account.get("max_net", 1.0)),
        min_cash=float(account.get("min_cash", 0.0)),
        max_turnover=float(account.get("max_turnover", 2.0)),
        max_participation_rate=float(account.get("max_participation_rate", 0.1)),
        min_net=float(account.get("min_net", 0.0)),
        extensions=dict(raw.get("extensions") or {}),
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
            valid_until=None,
            sha256=sha256_file(path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> TradingRestrictions:
        return load_trading_restrictions(ref.primary_path)

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: "input/restrictions.yaml"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": "input/restrictions.yaml"}
