from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping

import numpy as np
from quant_core.risk.covariance import project_psd

from fpe.core.contracts import (
    AuditResult,
    CostModelSnapshot,
    DecisionLevel,
    Diagnostic,
    PortfolioState,
    RiskModelSnapshot,
    RunContext,
    RunStatus,
    Severity,
    StrategyReleaseSet,
    TradingRestrictions,
    ValidationResult,
)
from fpe.core.contracts.alpha import AlphaRow
from fpe.core.decision_spi import DecisionInputs
from fpe.core.degradation import apply_bounded_degradation
from fpe.core.diagnostics import DiagnosticCode, make_diagnostic
from fpe.core.errors import AuditFailure, ContractError, ModelBlocked, SolverFailure
from fpe.core.hashing import quantize_float
from fpe.core.policy import CompiledPolicy, FallbackStage, StockTargetPolicy
from fpe.live.alpha.capacity import (
    GrossLimit,
    effective_adv_fraction,
    effective_position_capacity,
    strategy_gross_limits,
)
from fpe.live.alpha.composite import CompositeAlphaRow, synthesize_composite_alpha
from fpe.live.alpha.horizon import HorizonMergeMode
from fpe.live.market_context.applicability import (
    ApplicabilityFactors,
    ApplicabilityResult,
    compute_applicability,
)
from fpe.live.netting import suggest_cancellations
from fpe.live.solver import StockTargetProblemData, require_risk_inputs, solve_stock_target
from fpe.live.types import StockTargetRow, StockTargetSolution

_COMPONENT_ID = "fpe.decision.stock_target"
_MIN_RISK_MODEL_COVERAGE_FOR_WARNING = 0.95
_MIN_RISK_MODEL_COVERAGE_FOR_BLOCK = 0.5


def _default_applicability_factors(alpha_rows: list[AlphaRow]) -> ApplicabilityFactors:
    """Neutral multipliers are not evidence. Without a measured sample the
    normal insufficient-evidence policy applies. Per-row confidence is
    applied once, by the alpha compositor.
    """
    has_signals = bool(alpha_rows)
    return ApplicabilityFactors(
        evidence_strength=1.0,
        regime_match=1.0,
        live_calibration=1.0 if has_signals else 0.0,
        degradation=0.0,
        capacity_factor=1.0,
        model_uncertainty=0.0,
        evidence_sample_size=0,
    )


def _compute_applicability_map(
    release_set: StrategyReleaseSet,
    alpha_rows: tuple[AlphaRow, ...],
    *,
    dynamic_feedback_enabled: bool = False,
    degradation_overrides: Mapping[str, float] | None = None,
) -> dict[str, ApplicabilityResult]:
    """``degradation_overrides`` is P5's monitoring signal (W-P5-1..3):
    per-strategy degradation scores computed offline from realized
    performance (monitoring/degradation.py). It is only ever consulted
    when ``dynamic_feedback_enabled`` is True — the Policy-declared toggle
    (W-P5-4) — and only ever raises a strategy's effective degradation via
    apply_bounded_degradation(), never lowers it. With the flag off
    (the default) or no overrides supplied, this reduces exactly to P3's
    static behavior."""
    rows_by_strategy: dict[str, list[AlphaRow]] = {}
    for row in alpha_rows:
        rows_by_strategy.setdefault(row.strategy_id, []).append(row)
    overrides = degradation_overrides or {}
    results: dict[str, ApplicabilityResult] = {}
    for strategy_id, release in release_set.releases.items():
        factors = _default_applicability_factors(rows_by_strategy.get(strategy_id, []))
        if dynamic_feedback_enabled and strategy_id in overrides:
            factors = replace(
                factors, degradation=apply_bounded_degradation(factors.degradation, overrides[strategy_id])
            )
        results[strategy_id] = compute_applicability(release, factors)
    return results


def _applicability_diagnostics(
    results: Mapping[str, ApplicabilityResult],
) -> tuple[Diagnostic, ...]:
    return tuple(d for sid in sorted(results) for d in results[sid].diagnostics)


def _alpha_symbol_limits(
    alpha_rows: tuple[AlphaRow, ...],
    applicability: Mapping[str, ApplicabilityResult],
    release_set: StrategyReleaseSet | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Extracts the tightest per-symbol max_position_weight and max_adv_fraction
    declared by active (applicable) AlphaRows, bounded by each strategy's
    governance-approved bounds in StrategyReleaseSet (W-P1-6)."""
    pos_caps: dict[str, float] = {}
    adv_caps: dict[str, float] = {}
    releases = release_set.releases if release_set is not None else {}
    for row in alpha_rows:
        app = applicability.get(row.strategy_id)
        if app is None or app.value <= 0.0:
            continue
        release = releases.get(row.strategy_id)
        if release is not None:
            pos_cap = effective_position_capacity(row, release)
            adv_cap = effective_adv_fraction(row, release)
        else:
            pos_cap = row.max_position_weight
            adv_cap = row.max_adv_fraction
        if pos_cap is not None:
            prev = pos_caps.get(row.symbol)
            pos_caps[row.symbol] = pos_cap if prev is None else min(prev, pos_cap)
        if adv_cap is not None:
            prev_adv = adv_caps.get(row.symbol)
            adv_caps[row.symbol] = adv_cap if prev_adv is None else min(prev_adv, adv_cap)
    return pos_caps, adv_caps


def _compute_predicted_cost(weights: np.ndarray, data: StockTargetProblemData) -> float:
    turnover = np.abs(weights - data.current)
    buys = np.clip(weights - data.current, 0.0, None)
    sells = np.clip(data.current - weights, 0.0, None)
    impact_exp = np.asarray(data.impact_exponent, dtype=float)
    return float(
        data.linear_cost @ turnover
        + data.sell_tax * sells.sum()
        + data.buy_tax * buys.sum()
        + data.quad_cost @ np.power(turnover, impact_exp)
    )


def _build_problem_data(
    *,
    universe: tuple[str, ...],
    composite_rows: Mapping[str, CompositeAlphaRow],
    portfolio_state: PortfolioState,
    risk_model: RiskModelSnapshot,
    cost_model: CostModelSnapshot,
    restrictions: TradingRestrictions,
    policy: StockTargetPolicy,
    alpha_position_caps: Mapping[str, float] | None = None,
    alpha_adv_fractions: Mapping[str, float] | None = None,
    gross_limits: tuple[GrossLimit, ...] = (),
) -> StockTargetProblemData:
    n = len(universe)
    alpha = np.zeros(n)
    composite_variance = np.zeros(n)
    current = np.zeros(n)
    sellable = np.zeros(n)
    caps = np.full(n, policy.default_max_position_weight)
    buy_allowed = np.ones(n, dtype=bool)
    sell_allowed = np.ones(n, dtype=bool)
    participation_cap = np.zeros(n)
    linear_cost = np.zeros(n)
    quad_cost = np.zeros(n)
    impact_exponents = np.full(n, 2.0, dtype=float)
    sell_tax = cost_model.sell_tax_rate
    buy_tax = cost_model.buy_tax_rate
    pos_caps = alpha_position_caps or {}
    adv_caps = alpha_adv_fractions or {}

    for i, symbol in enumerate(universe):
        row = composite_rows.get(symbol)
        if row is not None:
            alpha[i] = row.composite_return
            composite_variance[i] = row.composite_variance
        if symbol in pos_caps:
            caps[i] = min(caps[i], float(pos_caps[symbol]))
        current[i] = portfolio_state.effective_weight(symbol)
        sellable[i] = portfolio_state.effective_sellable_weight(symbol)
        restriction = restrictions.for_symbol(symbol)
        buy_allowed[i] = restriction.buy_allowed
        sell_allowed[i] = restriction.sell_allowed
        cost_params = cost_model.per_symbol.get(symbol, cost_model.default_params)
        if cost_params is not None:
            linear_cost[i] = cost_model.commission_rate + cost_params.spread_bps / 1e4
            adv = max(cost_params.adv_currency, 1.0)
            exp_val = float(cost_params.impact_exponent)
            impact_exponents[i] = exp_val
            if abs(exp_val - 2.0) <= 1e-12:
                quad_cost[i] = (
                    cost_params.impact_coefficient * cost_params.daily_volatility * portfolio_state.nav / adv
                )
            else:
                quad_cost[i] = (
                    cost_params.impact_coefficient
                    * cost_params.daily_volatility
                    * ((portfolio_state.nav / adv) ** (exp_val - 1.0))
                )
            effective_adv_rate = restrictions.max_participation_rate
            if symbol in adv_caps:
                effective_adv_rate = min(effective_adv_rate, float(adv_caps[symbol]))
            participation_cap[i] = effective_adv_rate * adv / portfolio_state.nav
        else:
            # No cost data for this symbol: block new trading, only allow holding.
            buy_allowed[i] = False
            sell_allowed[i] = False
            participation_cap[i] = 0.0

    max_total_allocation = max(
        0.0,
        min(
            1.0 - policy.min_cash,
            1.0 - restrictions.min_cash,
            restrictions.max_gross,
            restrictions.max_net,
        ),
    )
    exposures_arr = np.asarray(risk_model.exposures, dtype=float)
    sector_matrix = risk_model.extensions.get("sector_matrix")
    sector_names = risk_model.extensions.get("sector_names")
    style_matrix = risk_model.extensions.get("style_matrix")
    style_names = risk_model.extensions.get("style_names")
    benchmark_weights = risk_model.extensions.get("benchmark_weights")

    if len(risk_model.factor_categories) == len(risk_model.factor_names):
        if sector_matrix is None:
            sec_cols = [
                idx
                for idx, cat in enumerate(risk_model.factor_categories)
                if str(cat).lower() in ("sector", "industry")
            ]
            if sec_cols:
                sector_matrix = exposures_arr[:, sec_cols].T
                sector_names = tuple(risk_model.factor_names[idx] for idx in sec_cols)
        if style_matrix is None:
            sty_cols = [
                idx for idx, cat in enumerate(risk_model.factor_categories) if str(cat).lower() == "style"
            ]
            if sty_cols:
                style_matrix = exposures_arr[:, sty_cols]
                style_names = tuple(risk_model.factor_names[idx] for idx in sty_cols)

    return StockTargetProblemData(
        symbols=universe,
        alpha=alpha,
        composite_variance=composite_variance,
        current=current,
        sellable=sellable,
        caps=caps,
        buy_allowed=buy_allowed,
        sell_allowed=sell_allowed,
        participation_cap=participation_cap,
        exposures=exposures_arr,
        factor_covariance=np.asarray(risk_model.factor_covariance, dtype=float),
        specific_variance=np.asarray(risk_model.specific_variance, dtype=float),
        linear_cost=linear_cost,
        sell_tax=sell_tax,
        buy_tax=buy_tax,
        quad_cost=quad_cost,
        impact_exponent=(
            2.0 if np.allclose(impact_exponents, 2.0, atol=1e-12, rtol=0.0) else impact_exponents
        ),
        max_total_allocation=max_total_allocation,
        gross_limits=gross_limits,
        max_turnover=restrictions.max_turnover,
        sector_matrix=sector_matrix,
        sector_names=sector_names,
        max_sector_weight=policy.max_sector_weight,
        max_sector_dev=policy.max_sector_deviation,
        style_matrix=style_matrix,
        style_names=style_names,
        style_limit=policy.style_exposure_limit,
        benchmark_weights=benchmark_weights,
    )


def _self_audit(
    weights: np.ndarray,
    data: StockTargetProblemData,
    *,
    tolerance: float,
) -> dict[str, object]:
    try:
        require_risk_inputs(data)
    except (SolverFailure, ValueError, TypeError) as exc:
        raise AuditFailure("INVALID_RISK_MODEL") from exc
    violations: list[str] = []
    if not np.isfinite(weights).all():
        violations.append("NON_FINITE_WEIGHT")
    if float(weights.min(initial=0.0)) < -tolerance:
        violations.append("NEGATIVE_WEIGHT")
    total = float(weights.sum())
    if total > data.max_total_allocation + tolerance:
        violations.append("TOTAL_ALLOCATION_EXCEEDED")
    for limit in data.gross_limits:
        gross = math.fsum(abs(float(weights[i])) for i in limit.indices)
        if gross > limit.max_weight and not math.isclose(gross, limit.max_weight, rel_tol=1e-12):
            violations.append(f"GROSS_CAPACITY_EXCEEDED:{limit.strategy_id}")
    over_cap = np.where(weights > data.caps + tolerance)[0]
    for index in over_cap:
        violations.append(f"POSITION_CAP_EXCEEDED:{data.symbols[index]}")
    turnover = np.abs(weights - data.current)
    if float(turnover.sum()) > data.max_turnover + tolerance:
        violations.append("TURNOVER_EXCEEDED")
    over_participation = np.where(turnover > data.participation_cap + tolerance)[0]
    for index in over_participation:
        violations.append(f"PARTICIPATION_CAP_EXCEEDED:{data.symbols[index]}")
    sells = np.clip(data.current - weights, 0.0, None)
    over_sellable = np.where(sells > data.sellable + tolerance)[0]
    for index in over_sellable:
        violations.append(f"OVERSOLD_BEYOND_SELLABLE:{data.symbols[index]}")
    buys = np.clip(weights - data.current, 0.0, None)
    blocked_buys = np.where((~data.buy_allowed) & (buys > tolerance))[0]
    for index in blocked_buys:
        violations.append(f"BUY_NOT_ALLOWED:{data.symbols[index]}")
    blocked_sells = np.where((~data.sell_allowed) & (sells > tolerance))[0]
    for index in blocked_sells:
        violations.append(f"SELL_NOT_ALLOWED:{data.symbols[index]}")

    audit_extra: dict[str, object] = {}
    if data.sector_matrix is not None:
        sector_matrix = np.asarray(data.sector_matrix, dtype=float)
        sector_weights = sector_matrix @ weights
        names = data.sector_names or tuple(f"sector_{i}" for i in range(sector_matrix.shape[0]))
        if sector_weights.size:
            audit_extra["max_sector_weight_realized"] = float(np.max(sector_weights))
        if data.max_sector_weight is not None:
            sector_caps = np.broadcast_to(
                np.asarray(data.max_sector_weight, dtype=float), sector_weights.shape
            )
            for idx in np.where(sector_weights > sector_caps + tolerance)[0]:
                violations.append(f"SECTOR_CAP_EXCEEDED:{names[int(idx)]}")
        if data.max_sector_dev is not None and data.benchmark_weights is not None:
            sector_dev = np.abs(sector_matrix @ (weights - np.asarray(data.benchmark_weights, dtype=float)))
            if sector_dev.size:
                audit_extra["max_sector_deviation_realized"] = float(np.max(sector_dev))
            dev_caps = np.broadcast_to(np.asarray(data.max_sector_dev, dtype=float), sector_dev.shape)
            for idx in np.where(sector_dev > dev_caps + tolerance)[0]:
                violations.append(f"SECTOR_DEV_EXCEEDED:{names[int(idx)]}")

    if data.style_matrix is not None and data.style_limit is not None:
        style_matrix = np.asarray(data.style_matrix, dtype=float)
        style_names = data.style_names or tuple(f"style_{i}" for i in range(style_matrix.shape[1]))
        if data.benchmark_weights is not None:
            style_exp = style_matrix.T @ (weights - np.asarray(data.benchmark_weights, dtype=float))
            effective_limits = np.broadcast_to(np.asarray(data.style_limit, dtype=float), style_exp.shape)
        elif data.style_normalize_by_invested:
            style_exp = style_matrix.T @ weights
            effective_limits = (
                np.broadcast_to(np.asarray(data.style_limit, dtype=float), style_exp.shape) * total
            )
        else:
            style_exp = style_matrix.T @ weights
            effective_limits = np.broadcast_to(np.asarray(data.style_limit, dtype=float), style_exp.shape)
        if style_exp.size:
            audit_extra["max_style_exposure_realized"] = float(np.max(np.abs(style_exp)))
        for idx in np.where(np.abs(style_exp) > effective_limits + tolerance)[0]:
            violations.append(f"STYLE_EXPOSURE_EXCEEDED:{style_names[int(idx)]}")

    if violations:
        raise AuditFailure(",".join(violations))
    return {
        "schema_version": "post_solve_audit/1.0",
        "status": "PASS",
        "total_allocation": total,
        "total_turnover": float(turnover.sum()),
        **audit_extra,
    }


def _quantize_floor(value: float, precision: float) -> float:
    q = quantize_float(value, precision)
    if q > value + 1e-15:
        q = quantize_float(q - precision, precision)
    return max(0.0, q)


def _quantize_ceil(value: float, precision: float) -> float:
    q = quantize_float(value, precision)
    if q < value - 1e-15:
        q = quantize_float(q + precision, precision)
    return max(0.0, q)


class StockTargetModel:
    plugin_id = "fpe.decision.stock_target"
    plugin_version = "1.0.0"
    decision_level = DecisionLevel.STOCK_TARGET

    def _load(self, inputs: DecisionInputs):
        release_set = inputs.require("strategy_release", StrategyReleaseSet)
        alpha_rows = inputs.require("alpha", tuple)
        portfolio_state = inputs.require("portfolio_state", PortfolioState)
        risk_model = inputs.require("risk_model", RiskModelSnapshot)
        cost_model = inputs.require("cost_model", CostModelSnapshot)
        restrictions = inputs.require("restrictions", TradingRestrictions)
        return release_set, alpha_rows, portfolio_state, risk_model, cost_model, restrictions

    def validate_inputs(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> ValidationResult:
        release_set, alpha_rows, portfolio_state, risk_model, _, _ = self._load(inputs)
        diagnostics: list[Diagnostic] = []
        for row in alpha_rows:
            release = release_set.releases.get(row.strategy_id)
            if release is None or not release.is_runnable:
                continue
            if release.approved_at > min(release_set.known_at, context.known_at_cutoff, context.decision_at):
                return ValidationResult(
                    ok=False,
                    diagnostics=(
                        make_diagnostic(
                            DiagnosticCode.STALE_INPUT,
                            component_id=_COMPONENT_ID,
                            message=f"strategy {row.strategy_id} approved_at {release.approved_at.isoformat()} is after release knowledge or decision cutoff",
                            severity=Severity.BLOCK,
                        ),
                    ),
                )
            if release.is_expired_at(context.decision_at) and release.expires_at is not None:
                return ValidationResult(
                    ok=False,
                    diagnostics=(
                        make_diagnostic(
                            DiagnosticCode.STALE_INPUT,
                            component_id=_COMPONENT_ID,
                            message=(
                                f"strategy release for {row.strategy_id} expired at "
                                f"{release.expires_at.isoformat()} (decision_at={context.decision_at.isoformat()})"
                            ),
                            severity=Severity.BLOCK,
                        ),
                    ),
                )
            if row.strategy_version != release.strategy_version:
                return ValidationResult(
                    ok=False,
                    diagnostics=(
                        make_diagnostic(
                            DiagnosticCode.DATA_QUALITY_BLOCKED,
                            component_id=_COMPONENT_ID,
                            message=(
                                f"alpha row for {row.strategy_id} has version {row.strategy_version!r}, "
                                f"expected approved {release.strategy_version!r}"
                            ),
                            severity=Severity.BLOCK,
                        ),
                    ),
                )
            if row.model_sha256 != release.model_sha256:
                return ValidationResult(
                    ok=False,
                    diagnostics=(
                        make_diagnostic(
                            DiagnosticCode.DATA_QUALITY_BLOCKED,
                            component_id=_COMPONENT_ID,
                            message=(
                                f"alpha row for {row.strategy_id} has model_sha256 {row.model_sha256!r}, "
                                f"expected approved {release.model_sha256!r}"
                            ),
                            severity=Severity.BLOCK,
                        ),
                    ),
                )
            if row.horizon.value not in release.approved_horizons:
                return ValidationResult(
                    ok=False,
                    diagnostics=(
                        make_diagnostic(
                            DiagnosticCode.DATA_QUALITY_BLOCKED,
                            component_id=_COMPONENT_ID,
                            message=(
                                f"alpha row for {row.strategy_id} uses unapproved horizon "
                                f"{row.horizon.value!r} (approved: {release.approved_horizons})"
                            ),
                            severity=Severity.BLOCK,
                        ),
                    ),
                )
            if release.approved_presets and row.extensions.get("preset") is not None:
                preset = str(row.extensions["preset"])
                if preset not in release.approved_presets:
                    return ValidationResult(
                        ok=False,
                        diagnostics=(
                            make_diagnostic(
                                DiagnosticCode.DATA_QUALITY_BLOCKED,
                                component_id=_COMPONENT_ID,
                                message=(
                                    f"alpha row for {row.strategy_id} uses unapproved preset "
                                    f"{preset!r} (approved: {release.approved_presets})"
                                ),
                                severity=Severity.BLOCK,
                            ),
                        ),
                    )
            if release.weights_sha256 is not None and row.extensions.get("weights_sha256") is not None:
                weights_sha = str(row.extensions["weights_sha256"])
                if weights_sha != release.weights_sha256:
                    return ValidationResult(
                        ok=False,
                        diagnostics=(
                            make_diagnostic(
                                DiagnosticCode.DATA_QUALITY_BLOCKED,
                                component_id=_COMPONENT_ID,
                                message=(
                                    f"alpha row for {row.strategy_id} has weights_sha256 {weights_sha!r}, "
                                    f"expected approved {release.weights_sha256!r}"
                                ),
                                severity=Severity.BLOCK,
                            ),
                        ),
                    )
            if row.valid_until is not None and row.valid_until < context.decision_at:
                return ValidationResult(
                    ok=False,
                    diagnostics=(
                        make_diagnostic(
                            DiagnosticCode.STALE_INPUT,
                            component_id=_COMPONENT_ID,
                            message=(
                                f"alpha row for {row.strategy_id}/{row.symbol} expired at "
                                f"{row.valid_until.isoformat()} before decision_at "
                                f"{context.decision_at.isoformat()}"
                            ),
                            severity=Severity.BLOCK,
                        ),
                    ),
                )
        try:
            strategy_gross_limits(alpha_rows, release_set, portfolio_state, risk_model.symbols)
        except ContractError as exc:
            return ValidationResult(
                ok=False,
                diagnostics=(
                    make_diagnostic(
                        DiagnosticCode.DATA_QUALITY_BLOCKED,
                        component_id=_COMPONENT_ID,
                        message=str(exc),
                        severity=Severity.BLOCK,
                    ),
                ),
            )
        held_symbols = set(portfolio_state.holdings) | {o.symbol for o in portfolio_state.pending_orders}
        universe = set(risk_model.symbols)
        uncovered = sorted(held_symbols - universe)
        if uncovered:
            return ValidationResult(
                ok=False,
                diagnostics=(
                    make_diagnostic(
                        DiagnosticCode.RISK_MODEL_COVERAGE_LOW,
                        component_id=_COMPONENT_ID,
                        message=f"risk model does not cover currently held symbols: {uncovered}",
                        severity=Severity.BLOCK,
                    ),
                ),
            )
        if risk_model.coverage_ratio < _MIN_RISK_MODEL_COVERAGE_FOR_BLOCK:
            return ValidationResult(
                ok=False,
                diagnostics=(
                    make_diagnostic(
                        DiagnosticCode.RISK_MODEL_COVERAGE_LOW,
                        component_id=_COMPONENT_ID,
                        message=f"risk model coverage {risk_model.coverage_ratio:.2f} below minimum",
                        severity=Severity.BLOCK,
                    ),
                ),
            )
        if risk_model.coverage_ratio < _MIN_RISK_MODEL_COVERAGE_FOR_WARNING:
            diagnostics.append(
                make_diagnostic(
                    DiagnosticCode.RISK_MODEL_COVERAGE_LOW,
                    component_id=_COMPONENT_ID,
                    message=f"risk model coverage {risk_model.coverage_ratio:.2f} is reduced",
                    overrides=policy.diagnostic_severity_overrides,
                )
            )
        return ValidationResult(ok=True, diagnostics=tuple(diagnostics))

    def optimize(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> StockTargetSolution:
        release_set, alpha_rows, portfolio_state, risk_model, cost_model, restrictions = self._load(inputs)
        stock_policy: StockTargetPolicy = policy.extension
        applicability = _compute_applicability_map(
            release_set,
            alpha_rows,
            dynamic_feedback_enabled=stock_policy.dynamic_feedback_enabled,
            degradation_overrides=inputs.optional("degradation_overrides", dict),
        )
        merge_mode = HorizonMergeMode(stock_policy.horizon_merge_mode)
        composite = synthesize_composite_alpha(
            alpha_rows,
            applicability,
            target_horizon_days=stock_policy.decision_horizon_days,
            merge_mode=merge_mode,
            correlation_inflation=stock_policy.correlation_inflation,
        )
        universe = risk_model.symbols
        composite_by_symbol = {row.symbol: row for row in composite if row.symbol in universe}
        dropped = sorted(row.symbol for row in composite if row.symbol not in universe)

        alpha_pos_caps, alpha_adv_caps = _alpha_symbol_limits(alpha_rows, applicability, release_set)
        data = _build_problem_data(
            universe=universe,
            composite_rows=composite_by_symbol,
            portfolio_state=portfolio_state,
            risk_model=risk_model,
            cost_model=cost_model,
            restrictions=restrictions,
            policy=stock_policy,
            alpha_position_caps=alpha_pos_caps,
            alpha_adv_fractions=alpha_adv_caps,
            gross_limits=strategy_gross_limits(alpha_rows, release_set, portfolio_state, universe),
        )
        outcome = solve_stock_target(data, stock_policy)

        precision = policy.decision_precision.weight
        tol = policy.audit_tolerance.absolute
        raw_weights = np.asarray(outcome.weights, dtype=float).copy()
        weights = np.zeros(len(universe), dtype=float)
        min_bounds = np.zeros(len(universe), dtype=float)
        max_bounds = np.zeros(len(universe), dtype=float)
        for i in range(len(universe)):
            w = float(raw_weights[i])
            cur = float(data.current[i])
            cap = float(data.caps[i])
            part = float(data.participation_cap[i])
            if -tol <= w < 0.0:
                w = 0.0
            if not data.buy_allowed[i] and 0.0 < w - cur <= tol:
                w = cur
            if not data.sell_allowed[i] and 0.0 < cur - w <= tol:
                w = cur
            if 0.0 < w - cap <= tol:
                w = cap
            min_sellable_w = max(0.0, cur - float(data.sellable[i]))
            if 0.0 < min_sellable_w - w <= tol:
                w = min_sellable_w
            min_part_w = max(0.0, cur - part)
            if 0.0 < min_part_w - w <= tol:
                w = min_part_w
            max_part_w = cur + part
            if 0.0 < w - max_part_w <= tol:
                w = max_part_w

            min_w = cur if not data.sell_allowed[i] else max(0.0, min_sellable_w, min_part_w)
            max_w = cur if not data.buy_allowed[i] else min(cap, max_part_w)
            min_bounds[i] = min_w
            max_bounds[i] = max_w

            if abs(w - cur) <= 1e-15 and (not data.buy_allowed[i] or not data.sell_allowed[i]):
                q = quantize_float(cur, precision)
                if (not data.buy_allowed[i] and q > cur + tol) or (
                    not data.sell_allowed[i] and q < cur - tol
                ):
                    q = cur
                weights[i] = q
            else:
                q = quantize_float(w, precision)
                if w <= max_w + 1e-15 and q > max_w + 1e-15:
                    q_down = _quantize_floor(max_w, precision)
                    if q_down >= min_w - 1e-15:
                        q = q_down
                if w >= min_w - 1e-15 and q < min_w - 1e-15:
                    q_up = _quantize_ceil(min_w, precision)
                    if q_up <= max_w + 1e-15:
                        q = q_up
                weights[i] = q

        step = precision
        excess = float(weights.sum()) - data.max_total_allocation
        # Only absorb pure quantization rounding drift (<= n * step); genuine violations still fail audit.
        if 0.0 < excess <= len(universe) * step:
            # Pass 1: trim buys (weights > current) first — reduces turnover instead of increasing it.
            buy_indices = [
                int(idx) for idx in np.argsort(-weights) if weights[idx] > data.current[idx] + 1e-15
            ]
            for idx in buy_indices:
                if excess <= 1e-15:
                    break
                cur = float(data.current[idx])
                floor_w = max(cur, float(min_bounds[idx]))
                avail = float(weights[idx]) - floor_w
                if avail >= step - 1e-15:
                    steps_to_trim = min(
                        int(math.floor((avail + 1e-15) / step)), int(math.ceil((excess - 1e-15) / step))
                    )
                    if steps_to_trim > 0:
                        weights[idx] = quantize_float(float(weights[idx]) - steps_to_trim * step, precision)
                        excess = float(weights.sum()) - data.max_total_allocation
            # Pass 2: if still above max_total_allocation, trim held positions within remaining turnover budget.
            if excess > 1e-15:
                rem_turnover = max(0.0, data.max_turnover - float(np.abs(weights - data.current).sum()))
                for idx in np.argsort(-weights):
                    if excess <= 1e-15 or rem_turnover < step - 1e-15:
                        break
                    avail = min(float(weights[idx]) - float(min_bounds[idx]), rem_turnover)
                    if avail >= step - 1e-15:
                        steps_to_trim = min(
                            int(math.floor((avail + 1e-15) / step)), int(math.ceil((excess - 1e-15) / step))
                        )
                        if steps_to_trim > 0:
                            trim_amt = steps_to_trim * step
                            weights[idx] = quantize_float(float(weights[idx]) - trim_amt, precision)
                            rem_turnover = max(
                                0.0, data.max_turnover - float(np.abs(weights - data.current).sum())
                            )
                            excess = float(weights.sum()) - data.max_total_allocation
        # Absorb pure quantization drift on sector caps (<= n_sector_members * step).
        if data.sector_matrix is not None and data.max_sector_weight is not None:
            sec_mat = np.asarray(data.sector_matrix, dtype=float)
            sec_caps = np.broadcast_to(np.asarray(data.max_sector_weight, dtype=float), (sec_mat.shape[0],))
            for s_idx in range(sec_mat.shape[0]):
                members = np.where(sec_mat[s_idx] > 1e-12)[0]
                if not members.size:
                    continue
                sec_excess = float(sec_mat[s_idx] @ weights) - float(sec_caps[s_idx])
                if 0.0 < sec_excess <= len(members) * step:
                    # Prefer trimming buys in this sector first, then held positions within turnover budget.
                    buy_members = sorted(
                        (int(i) for i in members if weights[i] > data.current[i] + 1e-15),
                        key=lambda i: (-float(weights[i]), i),
                    )
                    for idx in buy_members:
                        if sec_excess <= 1e-15:
                            break
                        floor_w = max(float(data.current[idx]), float(min_bounds[idx]))
                        avail = float(weights[idx]) - floor_w
                        coeff = float(sec_mat[s_idx, idx])
                        if avail >= step - 1e-15 and coeff > 1e-12:
                            steps_to_trim = min(
                                int(math.floor((avail + 1e-15) / step)),
                                int(math.ceil((sec_excess / coeff - 1e-15) / step)),
                            )
                            if steps_to_trim > 0:
                                weights[idx] = quantize_float(
                                    float(weights[idx]) - steps_to_trim * step, precision
                                )
                                sec_excess = float(sec_mat[s_idx] @ weights) - float(sec_caps[s_idx])
                    if sec_excess > 1e-15:
                        rem_turnover = max(
                            0.0, data.max_turnover - float(np.abs(weights - data.current).sum())
                        )
                        held_members = sorted(
                            (int(i) for i in members),
                            key=lambda i: (-float(weights[i]), i),
                        )
                        for idx in held_members:
                            if sec_excess <= 1e-15 or rem_turnover < step - 1e-15:
                                break
                            avail = min(float(weights[idx]) - float(min_bounds[idx]), rem_turnover)
                            coeff = float(sec_mat[s_idx, idx])
                            if avail >= step - 1e-15 and coeff > 1e-12:
                                steps_to_trim = min(
                                    int(math.floor((avail + 1e-15) / step)),
                                    int(math.ceil((sec_excess / coeff - 1e-15) / step)),
                                )
                                if steps_to_trim > 0:
                                    weights[idx] = quantize_float(
                                        float(weights[idx]) - steps_to_trim * step, precision
                                    )
                                    rem_turnover = max(
                                        0.0,
                                        data.max_turnover - float(np.abs(weights - data.current).sum()),
                                    )
                                    sec_excess = float(sec_mat[s_idx] @ weights) - float(sec_caps[s_idx])
        # Absorb pure quantization drift on max_turnover (<= n * step) by nudging trades toward current.
        turnover_excess = float(np.abs(weights - data.current).sum()) - data.max_turnover
        if 0.0 < turnover_excess <= len(universe) * step:
            buy_indices = [
                int(idx) for idx in np.argsort(-weights) if weights[idx] > data.current[idx] + 1e-15
            ]
            for idx in buy_indices:
                if turnover_excess <= 1e-15:
                    break
                floor_w = max(float(data.current[idx]), float(min_bounds[idx]))
                avail = float(weights[idx]) - floor_w
                if avail >= step - 1e-15:
                    steps_to_trim = min(
                        int(math.floor((avail + 1e-15) / step)),
                        int(math.ceil((turnover_excess - 1e-15) / step)),
                    )
                    if steps_to_trim > 0:
                        weights[idx] = quantize_float(float(weights[idx]) - steps_to_trim * step, precision)
                        turnover_excess = float(np.abs(weights - data.current).sum()) - data.max_turnover
            if turnover_excess > 1e-15:
                sell_indices = [
                    int(idx)
                    for idx in np.argsort(-(data.current - weights))
                    if weights[idx] < data.current[idx] - 1e-15
                ]
                sec_mat_t = (
                    np.asarray(data.sector_matrix, dtype=float)
                    if data.sector_matrix is not None and data.max_sector_weight is not None
                    else None
                )
                sec_caps_t = (
                    np.broadcast_to(np.asarray(data.max_sector_weight, dtype=float), (sec_mat_t.shape[0],))
                    if sec_mat_t is not None
                    else None
                )
                for idx in sell_indices:
                    if turnover_excess <= 1e-15:
                        break
                    total_room = max(0.0, data.max_total_allocation - float(weights.sum()))
                    ceil_w = min(float(data.current[idx]), float(max_bounds[idx]))
                    avail = min(ceil_w - float(weights[idx]), total_room)
                    if sec_mat_t is not None and sec_caps_t is not None:
                        for s_idx in range(sec_mat_t.shape[0]):
                            coeff = float(sec_mat_t[s_idx, idx])
                            if coeff > 1e-12:
                                sec_room = max(
                                    0.0,
                                    (float(sec_caps_t[s_idx]) - float(sec_mat_t[s_idx] @ weights)) / coeff,
                                )
                                avail = min(avail, sec_room)
                    if avail >= step - 1e-15:
                        steps_to_add = min(
                            int(math.floor((avail + 1e-15) / step)),
                            int(math.ceil((turnover_excess - 1e-15) / step)),
                        )
                        if steps_to_add > 0:
                            weights[idx] = quantize_float(
                                float(weights[idx]) + steps_to_add * step, precision
                            )
                            turnover_excess = float(np.abs(weights - data.current).sum()) - data.max_turnover
        # Unlike a weight tolerance, even one extra step can exceed a small
        # currency mandate. Trim only numerical drift, never relax a sell lock.
        for limit in data.gross_limits:
            indices = list(limit.indices)
            excess = float(weights[indices].sum()) - limit.max_weight
            if not 0 < excess <= tol + len(indices) * step:
                continue
            for i in sorted(indices, key=lambda i: (weights[i] <= data.current[i], -weights[i], i)):
                if excess <= 0:
                    break
                floor = _quantize_ceil(float(min_bounds[i]), step)
                desired = _quantize_floor(max(0.0, float(weights[i]) - excess), step)
                weights[i] = min(weights[i], max(floor, desired))
                excess = float(weights[indices].sum()) - limit.max_weight
        audit = _self_audit(weights, data, tolerance=tol)

        rows = []
        target_deltas: dict[str, float] = {}
        for i, symbol in enumerate(universe):
            delta = weights[i] - data.current[i]
            target_deltas[symbol] = delta
            reason = "SOLVED"
            if symbol not in composite_by_symbol:
                reason = "NO_ALPHA_HOLD_OR_TRIM"
            rows.append(
                StockTargetRow(
                    symbol=symbol,
                    target_weight=float(weights[i]),
                    current_weight=float(data.current[i]),
                    delta_weight=float(delta),
                    reason=reason,
                )
            )
        cancel_suggestions = suggest_cancellations(portfolio_state, target_deltas)

        expected_alpha = float(data.alpha @ weights)
        n_factors = data.exposures.shape[1] if data.exposures.ndim == 2 else 0
        if n_factors > 0:
            factor_cov = project_psd(np.asarray(data.factor_covariance, dtype=float))
            factor_exposure = data.exposures.T @ weights
            factor_var = float(factor_exposure @ factor_cov @ factor_exposure)
        else:
            factor_var = 0.0
        risk_variance = factor_var + float(np.sum(data.specific_variance * weights**2))
        cash_weight = quantize_float(max(0.0, 1.0 - float(weights.sum())), precision)

        diagnostics = _applicability_diagnostics(applicability) + tuple(
            make_diagnostic(
                DiagnosticCode.ALPHA_EXTRAPOLATED,
                component_id=_COMPONENT_ID,
                message=f"composite alpha for {symbol} dropped: not in risk model universe",
                overrides=policy.diagnostic_severity_overrides,
            )
            for symbol in dropped
        )

        return StockTargetSolution(
            status=RunStatus.OPTIMAL,
            rows=tuple(rows),
            cancel_suggestions=cancel_suggestions,
            cash_weight=cash_weight,
            expected_alpha=expected_alpha,
            predicted_risk=math.sqrt(max(risk_variance, 0.0)),
            predicted_cost=_compute_predicted_cost(weights, data),
            objective_value=outcome.objective_value,
            solver_metadata={
                "backend": outcome.solver_name,
                "status": outcome.status,
                "iterations": outcome.iterations,
                "universe_size": len(universe),
                "covariance_psd_projected": outcome.covariance_psd_projected,
                "covariance_asymmetry_max": outcome.covariance_asymmetry_max,
                "covariance_min_eigenvalue_raw": outcome.covariance_min_eigenvalue_raw,
            },
            audit=audit,
            diagnostics=diagnostics,
        )

    def audit(
        self, solution: StockTargetSolution, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> AuditResult:
        release_set, alpha_rows, portfolio_state, risk_model, cost_model, restrictions = self._load(inputs)
        stock_policy: StockTargetPolicy = policy.extension
        applicability = _compute_applicability_map(
            release_set,
            alpha_rows,
            dynamic_feedback_enabled=stock_policy.dynamic_feedback_enabled,
            degradation_overrides=inputs.optional("degradation_overrides", dict),
        )
        merge_mode = HorizonMergeMode(stock_policy.horizon_merge_mode)
        composite = synthesize_composite_alpha(
            alpha_rows,
            applicability,
            target_horizon_days=stock_policy.decision_horizon_days,
            merge_mode=merge_mode,
            correlation_inflation=stock_policy.correlation_inflation,
        )
        universe = risk_model.symbols
        composite_by_symbol = {row.symbol: row for row in composite if row.symbol in universe}
        alpha_pos_caps, alpha_adv_caps = _alpha_symbol_limits(alpha_rows, applicability, release_set)
        data = _build_problem_data(
            universe=universe,
            composite_rows=composite_by_symbol,
            portfolio_state=portfolio_state,
            risk_model=risk_model,
            cost_model=cost_model,
            restrictions=restrictions,
            policy=stock_policy,
            alpha_position_caps=alpha_pos_caps,
            alpha_adv_fractions=alpha_adv_caps,
            gross_limits=strategy_gross_limits(alpha_rows, release_set, portfolio_state, universe),
        )
        row_by_symbol: dict[str, float] = {}
        structural_violations: list[str] = []
        for row in solution.rows:
            if row.symbol in row_by_symbol:
                structural_violations.append(f"DUPLICATE_SYMBOL:{row.symbol}")
            row_by_symbol[row.symbol] = float(row.target_weight)
        universe_set = set(universe)
        for sym in sorted(set(row_by_symbol) - universe_set):
            structural_violations.append(f"UNKNOWN_SYMBOL:{sym}")
        for sym in universe:
            if sym not in row_by_symbol:
                structural_violations.append(f"MISSING_SYMBOL:{sym}")
        if structural_violations:
            return AuditResult(status="AUDIT_FAILED", violations=tuple(structural_violations))
        weights = np.asarray([row_by_symbol[sym] for sym in universe], dtype=float)
        try:
            detail = _self_audit(weights, data, tolerance=policy.audit_tolerance.absolute)
        except AuditFailure as exc:
            return AuditResult(status="AUDIT_FAILED", violations=tuple(str(exc).split(",")))
        return AuditResult(status="PASS", violations=(), detail=detail)

    def fallback_solution(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy, stage: FallbackStage
    ) -> StockTargetSolution:
        release_set, alpha_rows, portfolio_state, risk_model, cost_model, restrictions = self._load(inputs)
        stock_policy: StockTargetPolicy = policy.extension
        precision = policy.decision_precision.weight
        universe = risk_model.symbols

        if stage.objective == "CASH":
            factor = 0.0
        elif stage.objective == "RISK_REDUCING_ONLY_TRADES":
            factor = float(stage.overrides.get("derisk_factor", 0.5))
            if not math.isfinite(factor) or not (0.0 <= factor <= 1.0):
                raise ModelBlocked(f"invalid derisk_factor for fallback: {factor!r}")
        elif stage.objective == "MINIMIZE_DEVIATION_FROM_CURRENT":
            factor = 1.0
        else:
            raise ModelBlocked(f"StockTargetModel has no fallback_solution for objective {stage.objective!r}")

        applicability = _compute_applicability_map(
            release_set,
            alpha_rows,
            dynamic_feedback_enabled=stock_policy.dynamic_feedback_enabled,
            degradation_overrides=inputs.optional("degradation_overrides", dict),
        )
        merge_mode = HorizonMergeMode(stock_policy.horizon_merge_mode)
        composite = synthesize_composite_alpha(
            alpha_rows,
            applicability,
            target_horizon_days=stock_policy.decision_horizon_days,
            merge_mode=merge_mode,
            correlation_inflation=stock_policy.correlation_inflation,
        )
        composite_by_symbol = {row.symbol: row for row in composite if row.symbol in universe}
        alpha_pos_caps, alpha_adv_caps = _alpha_symbol_limits(alpha_rows, applicability, release_set)
        data = _build_problem_data(
            universe=universe,
            composite_rows=composite_by_symbol,
            portfolio_state=portfolio_state,
            risk_model=risk_model,
            cost_model=cost_model,
            restrictions=restrictions,
            policy=stock_policy,
            alpha_position_caps=alpha_pos_caps,
            alpha_adv_fractions=alpha_adv_caps,
            gross_limits=strategy_gross_limits(alpha_rows, release_set, portfolio_state, universe),
        )

        reductions = np.zeros(len(universe))
        for i in range(len(universe)):
            current = float(data.current[i])
            desired = current * factor
            if desired < current and data.sell_allowed[i]:
                max_sell = min(float(data.sellable[i]), float(data.participation_cap[i]), current)
                reductions[i] = min(current - desired, max(0.0, max_sell))
        total_reduction = float(reductions.sum())
        if total_reduction > data.max_turnover and total_reduction > 0.0:
            reductions *= data.max_turnover / total_reduction

        tol = policy.audit_tolerance.absolute
        rows = []
        target_deltas: dict[str, float] = {}
        weights = np.zeros(len(universe))
        for i, symbol in enumerate(universe):
            current = float(data.current[i])
            red = float(reductions[i])
            if red <= 0.0:
                q_cur = quantize_float(current, precision)
                if (not data.buy_allowed[i] and q_cur > current + tol) or (
                    not data.sell_allowed[i] and q_cur < current - tol
                ):
                    target = current
                else:
                    target = q_cur
            else:
                raw_target = max(0.0, current - red)
                target = min(current, _quantize_ceil(raw_target, precision))
            weights[i] = target
            delta = target - current
            target_deltas[symbol] = delta
            rows.append(
                StockTargetRow(
                    symbol=symbol,
                    target_weight=target,
                    current_weight=current,
                    delta_weight=delta,
                    reason=f"FALLBACK_{stage.objective}",
                )
            )
        cancel_suggestions = suggest_cancellations(portfolio_state, target_deltas)
        cash_weight = quantize_float(max(0.0, 1.0 - float(weights.sum())), precision)

        alpha_vector = np.asarray(
            [composite_by_symbol[s].composite_return if s in composite_by_symbol else 0.0 for s in universe]
        )
        exposures = np.asarray(risk_model.exposures, dtype=float)
        specific_variance = np.asarray(risk_model.specific_variance, dtype=float)
        n_factors = exposures.shape[1] if exposures.ndim == 2 else 0
        if n_factors > 0:
            factor_covariance = project_psd(np.asarray(risk_model.factor_covariance, dtype=float))
            factor_exposure = exposures.T @ weights
            factor_var = float(factor_exposure @ factor_covariance @ factor_exposure)
        else:
            factor_var = 0.0
        risk_variance = factor_var + float(np.sum(specific_variance * weights**2))
        audit = _self_audit(weights, data, tolerance=policy.audit_tolerance.absolute)

        return StockTargetSolution(
            status=RunStatus.ANCHOR_FALLBACK,
            rows=tuple(rows),
            cancel_suggestions=cancel_suggestions,
            cash_weight=cash_weight,
            expected_alpha=float(alpha_vector @ weights),
            predicted_risk=math.sqrt(max(risk_variance, 0.0)),
            predicted_cost=_compute_predicted_cost(weights, data),
            objective_value=0.0,
            solver_metadata={"fallback_objective": stage.objective, "fallback_factor": factor},
            audit=audit,
            diagnostics=_applicability_diagnostics(applicability),
        )

    def apply_stage_overrides(
        self, policy: CompiledPolicy, overrides: Mapping[str, float]
    ) -> StockTargetPolicy:
        stock_policy: StockTargetPolicy = policy.extension
        values = dict(overrides)
        updates: dict[str, Any] = {}
        if "risk_aversion_multiplier" in values:
            base = stock_policy.risk_aversion or 1e-3
            updates["risk_aversion"] = base * float(values["risk_aversion_multiplier"])
        if "uncertainty_penalty_multiplier" in values:
            base = stock_policy.uncertainty_penalty or 1e-3
            updates["uncertainty_penalty"] = base * float(values["uncertainty_penalty_multiplier"])
        if "max_turnover_multiplier" in values:
            # max_turnover lives on TradingRestrictions (a hard input, not Policy);
            # StockTargetPolicy has no field to tighten here, so this key is a no-op
            # for this Pack, same as max_turnover_multiplier is for STRATEGY_BUDGET.
            pass
        if not updates:
            return stock_policy
        return replace(stock_policy, **updates)
