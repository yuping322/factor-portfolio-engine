from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import AuditResult
from fpe.core.policy import StockTargetPolicy
from fpe.core.yaml_io import load_yaml_mapping


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _independent_effective_weights(
    portfolio_raw: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    if "nav" not in portfolio_raw:
        raise ValueError("portfolio_state missing nav")
    nav = _finite_float(portfolio_raw["nav"], "nav")
    if nav <= 0.0:
        raise ValueError("portfolio_state nav must be positive")
    raw_holdings = portfolio_raw.get("holdings") or []
    if not isinstance(raw_holdings, list):
        raise ValueError("portfolio_state holdings must be a list")
    holdings: dict[str, Mapping[str, Any]] = {}
    for h in raw_holdings:
        if not isinstance(h, Mapping) or "symbol" not in h:
            raise ValueError("each holding must be a mapping with symbol")
        sym = str(h["symbol"])
        if sym in holdings:
            raise ValueError(f"duplicate holding symbol: {sym}")
        holdings[sym] = h
    raw_marks = portfolio_raw.get("mark_prices") or {}
    if not isinstance(raw_marks, Mapping):
        raise ValueError("portfolio_state mark_prices must be a mapping")
    mark_prices: dict[str, float] = {
        str(k): _finite_float(v, f"mark_prices[{k}]") for k, v in raw_marks.items()
    }
    raw_orders = portfolio_raw.get("pending_orders") or []
    if not isinstance(raw_orders, list):
        raise ValueError("portfolio_state pending_orders must be a list")
    pending_net: dict[str, float] = {}
    order_ref_notional: dict[str, float] = {}
    order_ref_qty: dict[str, float] = {}
    for order in raw_orders:
        if not isinstance(order, Mapping) or not {"symbol", "side", "remaining_quantity"} <= set(order):
            raise ValueError("pending_order missing required fields")
        sym = str(order["symbol"])
        qty = _finite_float(order["remaining_quantity"], f"pending_order[{sym}].remaining_quantity")
        side = str(order["side"])
        if side not in ("BUY", "SELL"):
            raise ValueError(f"pending_order[{sym}].side must be BUY or SELL")
        signed = qty if side == "BUY" else -qty
        pending_net[sym] = pending_net.get(sym, 0.0) + signed
        if order.get("reference_price") is not None:
            ref_p = _finite_float(order["reference_price"], f"pending_order[{sym}].reference_price")
            order_ref_qty[sym] = order_ref_qty.get(sym, 0.0) + qty
            order_ref_notional[sym] = order_ref_notional.get(sym, 0.0) + qty * ref_p
    order_ref_prices = {sym: order_ref_notional[sym] / qty for sym, qty in order_ref_qty.items() if qty > 0.0}

    effective: dict[str, float] = {}
    sellable: dict[str, float] = {}
    for sym in sorted(set(holdings) | set(pending_net)):
        holding = holdings.get(sym)
        if holding is not None:
            if "price" not in holding or "quantity" not in holding:
                raise ValueError(f"holding[{sym}] missing price or quantity")
            price = _finite_float(holding["price"], f"holding[{sym}].price")
            qty = _finite_float(holding["quantity"], f"holding[{sym}].quantity")
            sell_qty = _finite_float(
                holding.get("sellable_quantity", qty), f"holding[{sym}].sellable_quantity"
            )
            mult = _finite_float(holding.get("multiplier", 1.0), f"holding[{sym}].multiplier")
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
    try:
        effective_weights, sellable_weights = _independent_effective_weights(portfolio_raw)
    except (TypeError, ValueError, KeyError) as exc:
        return AuditResult(
            status="AUDIT_FAILED",
            violations=("INVALID_PORTFOLIO_STATE",),
            detail={
                "schema_version": "constraint_audit_stock_target/1.0",
                "error": str(exc),
                "tolerance": tolerance,
            },
        )

    restrictions_raw = load_yaml_mapping(restrictions_path)
    raw_per_symbol = restrictions_raw.get("per_symbol") or []
    account = restrictions_raw.get("account") or {}
    violations: list[str] = []
    if not isinstance(raw_per_symbol, list) or not isinstance(account, Mapping):
        return AuditResult(
            status="AUDIT_FAILED",
            violations=("INVALID_RESTRICTIONS_BOUNDS",),
            detail={
                "schema_version": "constraint_audit_stock_target/1.0",
                "tolerance": tolerance,
            },
        )
    per_symbol: dict[str, Any] = {}
    for r in raw_per_symbol:
        if not isinstance(r, Mapping) or "symbol" not in r:
            violations.append("INVALID_RESTRICTIONS_BOUNDS")
            break
        per_symbol[str(r["symbol"])] = r
    try:
        max_gross = _finite_float(account.get("max_gross", 1.0), "account.max_gross")
        max_net = _finite_float(account.get("max_net", 1.0), "account.max_net")
        restrictions_min_cash = _finite_float(account.get("min_cash", 0.0), "account.min_cash")
        max_turnover = _finite_float(account.get("max_turnover", 2.0), "account.max_turnover")
        bounds_valid = True
    except (TypeError, ValueError):
        max_gross = 1.0
        max_net = 1.0
        restrictions_min_cash = 0.0
        max_turnover = 2.0
        bounds_valid = False
        violations.append("INVALID_RESTRICTIONS_BOUNDS")

    total = 0.0
    turnover_total = 0.0
    seen_symbols: set[str] = set()

    for row in rows:
        symbol = str(row["symbol"])
        if symbol in seen_symbols:
            violations.append(f"DUPLICATE_SYMBOL:{symbol}")
        seen_symbols.add(symbol)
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

    for held_sym, eff_w in sorted(effective_weights.items()):
        if abs(eff_w) > tolerance and held_sym not in seen_symbols:
            violations.append(f"MISSING_HELD_SYMBOL:{held_sym}")

    if bounds_valid:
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
