from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from fpe.adapters.yaml_io import load_yaml_mapping
from fpe.kernel.contracts import Holding, PendingOrder, PortfolioState, RunContext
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


def load_portfolio_state(path: Path) -> PortfolioState:
    raw = load_yaml_mapping(path)
    if raw.get("schema_version") != "portfolio_state/1.0":
        raise ContractError("portfolio state must use portfolio_state/1.0")
    holdings = {}
    for item in raw.get("holdings") or []:
        if not isinstance(item, Mapping):
            raise ContractError("each holding must be a mapping")
        symbol = str(item["symbol"])
        holdings[symbol] = Holding(
            symbol=symbol,
            quantity=float(item["quantity"]),
            sellable_quantity=float(item.get("sellable_quantity", item["quantity"])),
            price=float(item["price"]),
        )
    pending = tuple(
        PendingOrder(
            symbol=str(o["symbol"]), side=str(o["side"]), remaining_quantity=float(o["remaining_quantity"])
        )
        for o in raw.get("pending_orders") or []
    )
    return PortfolioState(
        as_of=_parse_datetime(raw.get("as_of"), "portfolio_state.as_of"),
        known_at=_parse_datetime(raw.get("known_at"), "portfolio_state.known_at"),
        nav=float(raw["nav"]),
        cash=float(raw["cash"]),
        holdings=holdings,
        pending_orders=pending,
    )


class PortfolioStateProvider:
    provider_id = "fpe.providers.portfolio.state"
    provider_version = "1.0.0"
    kind = InputKind.PORTFOLIO_STATE

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        path = ref.primary_path
        raw = load_yaml_mapping(path)
        as_of = _parse_datetime(raw.get("as_of"), "portfolio_state.as_of")
        known_at = _parse_datetime(raw.get("known_at"), "portfolio_state.known_at")
        return SnapshotHeader(
            schema_version="portfolio_state/1.0",
            source_id=f"portfolio_state:{ref.name}",
            source_version="1.0",
            as_of=as_of,
            known_at=known_at,
            valid_until=None,
            sha256=sha256_file(path),
        )

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> PortfolioState:
        return load_portfolio_state(ref.primary_path)

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        return {ref.primary_path: "input/portfolio_state.yaml"}

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        return {"primary": "input/portfolio_state.yaml"}
