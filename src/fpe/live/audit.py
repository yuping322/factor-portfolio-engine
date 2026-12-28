from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import AuditResult
from fpe.core.policy import StockTargetPolicy
from fpe.core.yaml_io import load_yaml_mapping


def _independent_effective_weights(
    portfolio_raw: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    nav = float(portfolio_raw["nav"])
    holdings: Mapping[str, Any] = {str(h["symbol"]): h for h in portfolio_raw.get("holdings") or []}
    mark_prices: dict[str, float] = {
        str(k): float(v) for k, v in (portfolio_raw.get("mark_prices") or {}).items()
    }
    pending_net: dict[str, float] = {}
    order_ref_prices: dict[str, float] = {}
    for order in portfolio_raw.get("pending_orders") or []:
        sym = str(order["symbol"])
        qty = float(order["remaining_quantity"])
        signed = qty if str(order["side"]) == "BUY" else -qty
        pending_net[sym] = pending_net.get(sym, 0.0) + signed
        if sym not in order_ref_prices and order.get("reference_price") is not None:
            order_ref_prices[sym] = float(order["reference_price"])

    effective: dict[str, float] = {}
    sellable: dict[str, float] = {}
    for sym in set(holdings) | set(pending_net):
        holding = holdings.get(sym)
        if holding is not None:
            price = float(holding["price"])
            qty = float(holding["quantity"])
            sell_qty = float(holding.get("sellable_quantity", qty))
            mult = float(holding.get("multiplier", 1.0))
        else:
            price = mark_prices.get(sym, order_ref_prices.get(sym, 0.0))
            qty = 0.0
            sell_qty = 0.0
            mult = 1.0
        pnet = pending_net.get(sym, 0.0)
        if price > 0.0:
            effective[sym] = (qty + pnet) * price * mult / nav
            sellable[sym] = max(0.0, sell_qty + pnet) * price * mult / nav
    return effective, sellable


def independent_audit_stock_target(
    *,
    rows: tuple[Mapping[str, Any], ...],
    portfolio_state_path: Path,
    restrictions_path: Path,
    policy: StockTargetPolicy,
    tolerance: float,
) -> AuditResult:
    """Re-derives STOCK_TARGET's hard constraints independently from raw
    input files (portfolio_state.yaml, restrictions.yaml) and re-checks the
    published rows against them without trusting Pack internals."""
    portfolio_raw = load_yaml_mapping(portfolio_state_path)
    effective_weights, sellable_weights = _independent_effective_weights(portfolio_raw)

    restrictions_raw = load_yaml_mapping(restrictions_path)
    per_symbol: Mapping[str, Any] = {str(r["symbol"]): r for r in restrictions_raw.get("per_symbol") or []}
    account = restrictions_raw.get("account") or {}
    max_gross = float(account.get("max_gross", 1.0))
    max_net = float(account.get("max_net", 1.0))
    restrictions_min_cash = float(account.get("min_cash", 0.0))
    max_turnover = float(account.get("max_turnover", 2.0))

    violations: list[str] = []
    total = 0.0
    turnover_total = 0.0

    for row in rows:
        symbol = str(row["symbol"])
        weight = float(row["target_weight"])
        reported_current = float(row["current_weight"])
        if not math.isfinite(weight):
            violations.append(f"NON_FINITE_WEIGHT:{symbol}")
            continue
        if not math.isfinite(reported_current):
            violations.append(f"CURRENT_WEIGHT_MISMATCH:{symbol}")
            continue
        current = effective_weights.get(symbol, 0.0)
        if abs(reported_current - current) > tolerance:
            violations.append(f"CURRENT_WEIGHT_MISMATCH:{symbol}")

        total += weight
        turnover_total += abs(weight - current)

        if weight < -tolerance:
            violations.append(f"NEGATIVE_WEIGHT:{symbol}")
        if weight > policy.default_max_position_weight + tolerance:
            violations.append(f"POSITION_CAP_EXCEEDED:{symbol}")

        sellable_weight = sellable_weights.get(symbol, 0.0)
        sell_amount = max(current - weight, 0.0)
        if sell_amount > sellable_weight + tolerance:
            violations.append(f"OVERSOLD_BEYOND_SELLABLE:{symbol}")

        restriction = per_symbol.get(symbol, {})
        buy_allowed = not (
            bool(restriction.get("no_buy"))
            or bool(restriction.get("halted"))
            or bool(restriction.get("limit_up"))
        )
        sell_allowed = not (
            bool(restriction.get("no_sell"))
            or bool(restriction.get("halted"))
            or bool(restriction.get("limit_down"))
        )
        buy_amount = max(weight - current, 0.0)
        if not buy_allowed and buy_amount > tolerance:
            violations.append(f"BUY_NOT_ALLOWED:{symbol}")
        if not sell_allowed and sell_amount > tolerance:
            violations.append(f"SELL_NOT_ALLOWED:{symbol}")

    max_total_allocation = max(
        0.0,
        min(1.0 - policy.min_cash, 1.0 - restrictions_min_cash, max_gross, max_net),
    )
    if total > max_total_allocation + tolerance:
        violations.append("TOTAL_ALLOCATION_EXCEEDED")
    if turnover_total > max_turnover + tolerance:
        violations.append("TURNOVER_EXCEEDED")

    return AuditResult(
        status="PASS" if not violations else "AUDIT_FAILED",
        violations=tuple(violations),
        detail={
            "schema_version": "constraint_audit_stock_target/1.0",
            "total_allocation": total,
            "total_turnover": turnover_total,
            "tolerance": tolerance,
        },
    )
