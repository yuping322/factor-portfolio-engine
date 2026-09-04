from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from fpe.adapters.yaml_io import load_yaml_mapping
from fpe.kernel.contracts import AuditResult
from fpe.kernel.policy import StockTargetPolicy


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
    *published* rows against them (implementation-plan.md W-P3-8). Does not
    import packs.stock_target_v1.model, solver.py, or any provider — only
    the two raw files and the already-compiled Policy, same discipline as
    audit/constraints.py's STRATEGY_BUDGET auditor.
    """
    portfolio_raw = load_yaml_mapping(portfolio_state_path)
    nav = float(portfolio_raw["nav"])
    holdings: Mapping[str, Any] = {str(h["symbol"]): h for h in portfolio_raw.get("holdings") or []}

    restrictions_raw = load_yaml_mapping(restrictions_path)
    per_symbol: Mapping[str, Any] = {str(r["symbol"]): r for r in restrictions_raw.get("per_symbol") or []}
    account = restrictions_raw.get("account") or {}
    max_gross = float(account.get("max_gross", 1.0))
    max_turnover = float(account.get("max_turnover", 2.0))

    violations: list[str] = []
    total = 0.0
    turnover_total = 0.0

    for row in rows:
        symbol = str(row["symbol"])
        weight = float(row["target_weight"])
        current = float(row["current_weight"])
        total += weight
        turnover_total += abs(weight - current)

        if weight < -tolerance:
            violations.append(f"NEGATIVE_WEIGHT:{symbol}")
        if weight > policy.default_max_position_weight + tolerance:
            violations.append(f"POSITION_CAP_EXCEEDED:{symbol}")

        holding = holdings.get(symbol)
        if holding is not None:
            price = float(holding["price"])
            sellable_qty = float(holding.get("sellable_quantity", holding["quantity"]))
            sellable_weight = sellable_qty * price / nav
        else:
            sellable_weight = 0.0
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

    max_total_allocation = min(1.0 - policy.min_cash, max_gross)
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
