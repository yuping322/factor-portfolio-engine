from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fpe.core.contracts import AuditResult
from fpe.core.errors import ContractError
from fpe.core.json_io import loads_strict_json
from fpe.core.numerics import require_strict_bool
from fpe.core.policy import StockTargetPolicy
from fpe.core.temporal import parse_datetime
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
) -> tuple[float, dict[str, float], dict[str, float]]:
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
    return nav, effective, sellable


def _independent_cost_adv(cost_model_path: Path) -> tuple[dict[str, float], float | None]:
    raw = load_yaml_mapping(cost_model_path)
    raw_per_symbol = raw.get("per_symbol") or []
    if not isinstance(raw_per_symbol, list):
        raise ValueError("cost_model.per_symbol must be a list")
    per_symbol_adv: dict[str, float] = {}
    for item in raw_per_symbol:
        if not isinstance(item, Mapping) or "symbol" not in item or "adv_currency" not in item:
            raise ValueError("cost_model.per_symbol entry missing symbol or adv_currency")
        adv = _finite_float(item["adv_currency"], f"cost_model[{item['symbol']}].adv_currency")
        if adv <= 0.0:
            raise ValueError(f"cost_model[{item['symbol']}].adv_currency must be positive")
        per_symbol_adv[str(item["symbol"])] = adv
    default_adv: float | None = None
    default_raw = raw.get("default_params")
    if default_raw is not None:
        if not isinstance(default_raw, Mapping) or "adv_currency" not in default_raw:
            raise ValueError("cost_model.default_params missing adv_currency")
        default_adv = _finite_float(default_raw["adv_currency"], "cost_model.default_params.adv_currency")
        if default_adv <= 0.0:
            raise ValueError("cost_model.default_params.adv_currency must be positive")
    return per_symbol_adv, default_adv


def _audit_risk_envelope(
    *,
    risk_model_path: Path,
    weights_by_symbol: Mapping[str, float],
    policy: StockTargetPolicy,
    tolerance: float,
    violations: list[str],
) -> None:
    if (
        policy.max_sector_weight is None
        and policy.max_sector_deviation is None
        and policy.style_exposure_limit is None
    ):
        return
    try:
        raw = loads_strict_json(risk_model_path.read_text(encoding="utf-8"))
        symbols = tuple(str(s) for s in raw["symbols"])
        exposures = np.asarray(raw["exposures"], dtype=float)
        factor_names = tuple(str(f) for f in raw.get("factor_names") or ())
        factor_categories = tuple(str(c) for c in raw.get("factor_categories") or ())
        extensions = raw.get("extensions") or {}
        if not isinstance(extensions, Mapping):
            raise ValueError("risk_model.extensions must be a mapping")
    except (OSError, KeyError, TypeError, ValueError):
        violations.append("INVALID_RISK_MODEL")
        return

    weights = np.asarray([weights_by_symbol.get(sym, 0.0) for sym in symbols], dtype=float)
    sector_matrix = extensions.get("sector_matrix")
    sector_names = extensions.get("sector_names")
    style_matrix = extensions.get("style_matrix")
    style_names = extensions.get("style_names")
    benchmark_weights = extensions.get("benchmark_weights")

    if len(factor_categories) == len(factor_names):
        if sector_matrix is None:
            sec_cols = [
                idx for idx, cat in enumerate(factor_categories) if cat.lower() in ("sector", "industry")
            ]
            if sec_cols:
                sector_matrix = exposures[:, sec_cols].T
                sector_names = tuple(factor_names[idx] for idx in sec_cols)
        if style_matrix is None:
            sty_cols = [idx for idx, cat in enumerate(factor_categories) if cat.lower() == "style"]
            if sty_cols:
                style_matrix = exposures[:, sty_cols]
                style_names = tuple(factor_names[idx] for idx in sty_cols)

    needs_sector = policy.max_sector_weight is not None or policy.max_sector_deviation is not None
    if not symbols or len(set(symbols)) != len(symbols) or set(weights_by_symbol) - set(symbols):
        violations.append("INVALID_RISK_MODEL")
        return
    if needs_sector and sector_matrix is None:
        violations.append("MISSING_SECTOR_MATRIX")
    if policy.style_exposure_limit is not None and style_matrix is None:
        violations.append("MISSING_STYLE_MATRIX")
    if policy.max_sector_deviation is not None or benchmark_weights is not None:
        benchmark = np.asarray(benchmark_weights, dtype=float)
        if benchmark.shape != (len(symbols),) or not np.isfinite(benchmark).all():
            violations.append("INVALID_RISK_MODEL")
            return

    if sector_matrix is not None:
        sec_mat = np.asarray(sector_matrix, dtype=float)
        if (
            sec_mat.ndim == 2
            and sec_mat.shape[1] == len(symbols)
            and np.isfinite(sec_mat).all()
            and (not needs_sector or (np.all(sec_mat >= 0) and np.all(np.any(sec_mat > 0, axis=0))))
            and (sector_names is None or len(sector_names) == sec_mat.shape[0])
        ):
            sec_names = (
                tuple(sector_names)
                if sector_names is not None
                else tuple(f"sector_{i}" for i in range(sec_mat.shape[0]))
            )
            if policy.max_sector_weight is not None:
                sec_weights = sec_mat @ weights
                for idx in np.where(sec_weights > policy.max_sector_weight + tolerance)[0]:
                    violations.append(f"SECTOR_CAP_EXCEEDED:{sec_names[int(idx)]}")
            if policy.max_sector_deviation is not None and benchmark_weights is not None:
                bench = np.asarray(benchmark_weights, dtype=float)
                if bench.shape == (len(symbols),) and np.isfinite(bench).all():
                    sec_dev = np.abs(sec_mat @ (weights - bench))
                    for idx in np.where(sec_dev > policy.max_sector_deviation + tolerance)[0]:
                        violations.append(f"SECTOR_DEV_EXCEEDED:{sec_names[int(idx)]}")
        else:
            violations.append("INVALID_RISK_MODEL")

    if style_matrix is not None and policy.style_exposure_limit is not None:
        sty_mat = np.asarray(style_matrix, dtype=float)
        if (
            sty_mat.ndim == 2
            and sty_mat.shape[0] == len(symbols)
            and sty_mat.shape[1] > 0
            and np.isfinite(sty_mat).all()
            and (style_names is None or len(style_names) == sty_mat.shape[1])
        ):
            sty_names = (
                tuple(style_names)
                if style_names is not None
                else tuple(f"style_{i}" for i in range(sty_mat.shape[1]))
            )
            if benchmark_weights is not None:
                bench = np.asarray(benchmark_weights, dtype=float)
                style_exp = (
                    sty_mat.T @ (weights - bench) if bench.shape == (len(symbols),) else sty_mat.T @ weights
                )
            else:
                style_exp = sty_mat.T @ weights
            for idx in np.where(np.abs(style_exp) > policy.style_exposure_limit + tolerance)[0]:
                violations.append(f"STYLE_EXPOSURE_EXCEEDED:{sty_names[int(idx)]}")
        else:
            violations.append("INVALID_RISK_MODEL")


def _audit_approvals(
    release_path: Path,
    alpha_path: Path,
    decision_at: datetime,
    known_at_cutoff: datetime,
    nav: float,
    currency: str,
    weights: Mapping[str, float],
    violations: list[str],
) -> dict[str, Any]:
    """Read the raw passport and Alpha again. Never trust solver memberships or caps."""
    raw = load_yaml_mapping(release_path)
    known = parse_datetime(raw.get("known_at"), "strategy_release.known_at")
    if known > min(known_at_cutoff, decision_at):
        violations.append("FUTURE_STRATEGY_RELEASE")
    groups: dict[str, set[str]] = {}
    caps: dict[str, tuple[float, str]] = {}

    def collect(sid: str, source: str, fields: Mapping[str, Any]) -> None:
        for key in ("max_gross_capacity", "max_gross_capacity_cny"):
            value = fields.get(key)
            if value is None:
                continue
            amount = _finite_float(value, key)
            unit = "CNY" if key.endswith("_cny") else str(fields.get("base_currency", "CNY")).strip().upper()
            if amount < 0 or not currency or unit != currency:
                raise ValueError(f"invalid capacity or currency for {sid}")
            candidate = (amount, f"{source}.{key}")
            caps[sid] = min(caps.get(sid, candidate), candidate)

    frame = pd.read_parquet(alpha_path)
    used = set(frame["strategy_id"].astype(str))
    if not used or "symbol" not in frame:
        raise ValueError("missing approval coverage data")
    for item in raw["releases"]:
        sid = str(item["strategy_id"])
        if sid not in used or item["approval_state"] not in ("ACTIVE", "PAPER"):
            continue
        if sid in groups:
            raise ValueError(f"duplicate release: {sid}")
        groups[sid] = set()
        if parse_datetime(item["approved_at"], "approved_at") > min(known, known_at_cutoff, decision_at):
            violations.append(f"FUTURE_APPROVAL:{sid}")
        if (
            item.get("expires_at") is not None
            and parse_datetime(item["expires_at"], "expires_at") < decision_at
        ):
            violations.append(f"EXPIRED_APPROVAL:{sid}")
        collect(sid, "release", item.get("approved_bounds") or {})
    columns = ["strategy_id", "symbol"] + [
        k for k in ("max_gross_capacity", "max_gross_capacity_cny", "base_currency") if k in frame
    ]
    for row in frame.filter(items=columns).to_dict(orient="records"):
        sid = str(row["strategy_id"])
        if sid in groups:
            groups[sid].add(str(row["symbol"]))
            collect(sid, "alpha", {str(k): v for k, v in row.items() if pd.notna(v)})
    report = {}
    for sid, (amount, source) in sorted(caps.items()):
        gross = math.fsum(abs(weights.get(symbol, 0.0)) for symbol in sorted(groups[sid])) * nav
        if gross > amount and not math.isclose(gross, amount, rel_tol=1e-12):
            violations.append(f"GROSS_CAPACITY_EXCEEDED:{sid}")
        report[sid] = {"limit": amount, "gross": gross, "currency": currency, "source": source}
    return report


def independent_audit_stock_target(
    *,
    rows: tuple[Mapping[str, Any], ...],
    portfolio_state_path: Path,
    restrictions_path: Path,
    policy: StockTargetPolicy,
    tolerance: float,
    risk_model_path: Path | None = None,
    cost_model_path: Path | None = None,
    release_path: Path | None = None,
    alpha_path: Path | None = None,
    decision_at: datetime | None = None,
    known_at_cutoff: datetime | None = None,
) -> AuditResult:
    """Re-derives STOCK_TARGET's hard constraints independently from raw
    input files (portfolio_state.yaml, restrictions.yaml, and optional
    risk_model.json / cost_model.yaml) and re-checks the published rows
    against them without trusting Pack internals."""
    portfolio_raw = load_yaml_mapping(portfolio_state_path)
    try:
        nav, effective_weights, sellable_weights = _independent_effective_weights(portfolio_raw)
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
        max_participation_rate = _finite_float(
            account.get("max_participation_rate", 0.1), "account.max_participation_rate"
        )
        bounds_valid = True
    except (TypeError, ValueError):
        max_gross = 1.0
        max_net = 1.0
        restrictions_min_cash = 0.0
        max_turnover = 2.0
        max_participation_rate = 0.1
        bounds_valid = False
        violations.append("INVALID_RESTRICTIONS_BOUNDS")

    per_symbol_adv: dict[str, float] | None = None
    default_adv: float | None = None
    if cost_model_path is not None:
        try:
            per_symbol_adv, default_adv = _independent_cost_adv(cost_model_path)
        except (OSError, TypeError, ValueError, KeyError):
            violations.append("INVALID_COST_MODEL")

    total = 0.0
    turnover_total = 0.0
    seen_symbols: set[str] = set()
    weights_by_symbol: dict[str, float] = {}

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
        weights_by_symbol[symbol] = weight
        current = effective_weights.get(symbol, 0.0)
        if abs(reported_current - current) > tolerance:
            violations.append(f"CURRENT_WEIGHT_MISMATCH:{symbol}")

        total += weight
        sym_turnover = abs(weight - current)
        turnover_total += sym_turnover

        if weight < -tolerance:
            violations.append(f"NEGATIVE_WEIGHT:{symbol}")
        if weight > policy.default_max_position_weight + tolerance:
            violations.append(f"POSITION_CAP_EXCEEDED:{symbol}")

        sellable_weight = sellable_weights.get(symbol, 0.0)
        sell_amount = max(current - weight, 0.0)
        if sell_amount > sellable_weight + tolerance:
            violations.append(f"OVERSOLD_BEYOND_SELLABLE:{symbol}")

        restriction = per_symbol.get(symbol, {})
        try:
            no_buy = require_strict_bool(
                restriction.get("no_buy", False), field=f"restrictions[{symbol}].no_buy"
            )
            no_sell = require_strict_bool(
                restriction.get("no_sell", False), field=f"restrictions[{symbol}].no_sell"
            )
            halted = require_strict_bool(
                restriction.get("halted", False), field=f"restrictions[{symbol}].halted"
            )
            limit_up = require_strict_bool(
                restriction.get("limit_up", False), field=f"restrictions[{symbol}].limit_up"
            )
            limit_down = require_strict_bool(
                restriction.get("limit_down", False), field=f"restrictions[{symbol}].limit_down"
            )
        except (ContractError, ValueError, TypeError, KeyError):
            violations.append(f"INVALID_RESTRICTIONS_BOUNDS:{symbol}")
            continue

        buy_allowed = not (no_buy or halted or limit_up)
        sell_allowed = not (no_sell or halted or limit_down)
        if per_symbol_adv is not None and bounds_valid:
            adv = per_symbol_adv.get(symbol, default_adv)
            if adv is None:
                buy_allowed = False
                sell_allowed = False
                part_cap = 0.0
            else:
                part_cap = max_participation_rate * max(adv, 1.0) / nav
            if sym_turnover > part_cap + tolerance:
                violations.append(f"PARTICIPATION_CAP_EXCEEDED:{symbol}")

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

    capacity_report: dict[str, Any] = {}
    if release_path is not None or alpha_path is not None:
        if release_path is None or alpha_path is None or decision_at is None or known_at_cutoff is None:
            violations.append("MISSING_APPROVAL_INPUT")
        else:
            try:
                capacity_report = _audit_approvals(
                    release_path,
                    alpha_path,
                    decision_at,
                    known_at_cutoff,
                    nav,
                    str(portfolio_raw.get("base_currency", "CNY")).strip().upper(),
                    weights_by_symbol,
                    violations,
                )
            except (OSError, KeyError, TypeError, ValueError, OverflowError, ContractError, AttributeError):
                violations.append("INVALID_APPROVAL_INPUT")

    if risk_model_path is not None:
        try:
            _audit_risk_envelope(
                risk_model_path=risk_model_path,
                weights_by_symbol=weights_by_symbol,
                policy=policy,
                tolerance=tolerance,
                violations=violations,
            )
        except (TypeError, ValueError, IndexError, OverflowError):
            violations.append("INVALID_RISK_MODEL")
    elif any(
        x is not None
        for x in (policy.max_sector_weight, policy.max_sector_deviation, policy.style_exposure_limit)
    ):
        violations.append("MISSING_RISK_MODEL")

    return AuditResult(
        status="PASS" if not violations else "AUDIT_FAILED",
        violations=tuple(violations),
        detail={
            "schema_version": "constraint_audit_stock_target/1.0",
            "total_allocation": total,
            "total_turnover": turnover_total,
            **({"strategy_gross_capacity": capacity_report} if capacity_report else {}),
            "tolerance": tolerance,
        },
    )
