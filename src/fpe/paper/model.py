from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np
from quant_core.risk.covariance import project_psd
from scipy.optimize import minimize

from fpe.core.contracts import (
    AuditResult,
    DecisionLevel,
    Diagnostic,
    RunContext,
    RunStatus,
    Severity,
    StrategyRuntimeContext,
    ValidationResult,
)
from fpe.core.decision_spi import DecisionInputs
from fpe.core.degradation import apply_bounded_degradation
from fpe.core.diagnostics import DiagnosticCode, DiagnosticSeverityOverrides, make_diagnostic
from fpe.core.errors import AuditFailure, DataBlocked, ModelBlocked, SolverFailure
from fpe.core.hashing import quantize_float
from fpe.core.policy import CompiledPolicy, FallbackStage, StrategyBudgetPolicy
from fpe.paper.types import (
    AllocationRow,
    ShortAlphaStrategyInputs,
    StrategyBudgetSolution,
    StrategyDataset,
)


@dataclass(frozen=True)
class _CandidateResult:
    included_ids: tuple[str, ...]
    weights: np.ndarray
    objective: float
    solver_metadata: dict[str, object]
    robust_mean: np.ndarray
    covariance: np.ndarray
    daily_returns: np.ndarray
    daily_cvar: float


def _quantize_floor(value: float, precision: float) -> float:
    q = quantize_float(value, precision)
    if q > value + 1e-15:
        q = quantize_float(q - precision, precision)
    return max(0.0, q)


def _risk_inputs(returns: np.ndarray, policy: StrategyBudgetPolicy) -> tuple[np.ndarray, np.ndarray]:
    n_obs = returns.shape[0]
    if n_obs < 5:
        raise ModelBlocked("at least five observations are required for strategy risk estimation")
    if not np.isfinite(returns).all():
        raise DataBlocked("strategy return matrix contains non-finite values")
    mean = returns.mean(axis=0)
    sample_std = returns.std(axis=0, ddof=1)
    robust_mean = mean - policy.uncertainty_penalty * sample_std / math.sqrt(n_obs)
    covariance = np.cov(returns, rowvar=False, ddof=1)
    covariance = np.atleast_2d(np.asarray(covariance, dtype=float))
    diagonal = np.diag(np.diag(covariance))
    covariance = (1.0 - policy.covariance_shrinkage) * covariance + policy.covariance_shrinkage * diagonal
    return robust_mean, project_psd(covariance)


def _family_combinations(
    dataset: StrategyDataset,
    robust_mean: np.ndarray,
    policy: StrategyBudgetPolicy,
    *,
    effective_caps: Mapping[str, float] | None = None,
) -> tuple[tuple[str, ...], ...]:
    score = {sid: float(robust_mean[index]) for index, sid in enumerate(dataset.strategy_ids)}
    cap_source = (
        effective_caps
        if effective_caps is not None
        else {sid: dataset.metadata[sid].max_weight for sid in dataset.strategy_ids}
    )
    ungrouped: list[str] = []
    groups: dict[str, list[str]] = {}
    for sid in dataset.strategy_ids:
        family = dataset.metadata[sid].family_id
        if family:
            groups.setdefault(family, []).append(sid)
        else:
            ungrouped.append(sid)
    choices: list[tuple[str, ...]] = []
    for family in sorted(groups):
        members = sorted(
            groups[family],
            key=lambda sid: (
                0 if cap_source[sid] >= policy.selection_epsilon else 1,
                -score[sid],
                sid,
            ),
        )
        members = members[: policy.max_versions_per_family]
        choices.append(tuple(members))
    count = math.prod(len(item) for item in choices) if choices else 1
    if count > policy.max_family_combinations:
        raise ModelBlocked(
            f"family enumeration requires {count} combinations; cap is {policy.max_family_combinations}"
        )
    if not choices:
        return (tuple(sorted(ungrouped)),)
    return tuple(tuple(sorted([*ungrouped, *selected])) for selected in itertools.product(*choices))


def _empirical_cvar(portfolio_returns: np.ndarray, alpha: float) -> float:
    losses = -np.asarray(portfolio_returns, dtype=float)
    threshold = float(np.quantile(losses, alpha))
    tail = losses[losses >= threshold - 1e-15]
    return float(tail.mean()) if len(tail) else threshold


def _extract_runtime_context(inputs: DecisionInputs) -> StrategyRuntimeContext | None:
    explicit = inputs.optional("strategy_runtime_context", StrategyRuntimeContext)
    if explicit is not None:
        return explicit
    for value in inputs.values.values():
        if isinstance(value, StrategyRuntimeContext):
            return value
    return None


def _resolve_effective_caps(
    dataset: StrategyDataset,
    policy: StrategyBudgetPolicy,
    runtime_context: StrategyRuntimeContext | None,
    *,
    component_id: str,
    overrides: DiagnosticSeverityOverrides | None = None,
) -> tuple[dict[str, float], dict[str, str], tuple[Diagnostic, ...]]:
    """Compute per-strategy effective weight caps after applying optional
    regime-applicability and realized-degradation scaling (Scheme A).

    Both signals are strictly one-directional (can only reduce or zero out a
    strategy's cap, never raise it above its approved max_weight). When either
    switch is enabled, a missing runtime context or a missing strategy entry
    fails closed with DataBlocked.
    """
    needs_context = policy.regime_scaling_enabled or policy.dynamic_feedback_enabled
    if not needs_context:
        return (
            {sid: dataset.metadata[sid].max_weight for sid in dataset.strategy_ids},
            {},
            (),
        )
    if runtime_context is None:
        raise DataBlocked(
            "regime_scaling_enabled or dynamic_feedback_enabled requires a strategy_runtime_context input"
        )

    effective_caps: dict[str, float] = {}
    zero_reasons: dict[str, str] = {}
    diagnostics: list[Diagnostic] = []
    for sid in dataset.strategy_ids:
        entry = runtime_context.strategies.get(sid)
        if entry is None:
            raise DataBlocked(f"strategy_runtime_context is missing strategy_id: {sid}")
        base_cap = dataset.metadata[sid].max_weight
        regime_mult = entry.regime_multiplier if policy.regime_scaling_enabled else 1.0
        degradation = (
            apply_bounded_degradation(0.0, entry.degradation_score)
            if policy.dynamic_feedback_enabled
            else 0.0
        )
        effective_cap = base_cap * regime_mult * (1.0 - degradation)
        effective_caps[sid] = effective_cap

        if effective_cap < policy.selection_epsilon:
            if policy.dynamic_feedback_enabled and degradation >= 1.0 - 1e-12:
                zero_reasons[sid] = "DEGRADATION_KILLED"
                diagnostics.append(
                    make_diagnostic(
                        DiagnosticCode.STRATEGY_KILLED,
                        component_id=component_id,
                        message=f"{sid}: effective cap zeroed by realized degradation ({degradation:.4f})",
                        evidence_refs=entry.reason_codes,
                        overrides=overrides,
                    )
                )
            elif policy.regime_scaling_enabled and regime_mult <= 1e-12:
                zero_reasons[sid] = "REGIME_DISABLED"
                diagnostics.append(
                    make_diagnostic(
                        DiagnosticCode.APPLICABILITY_ZERO,
                        component_id=component_id,
                        message=f"{sid}: effective cap zeroed by market regime multiplier ({regime_mult:.4f})",
                        evidence_refs=entry.reason_codes,
                        overrides=overrides,
                    )
                )
            else:
                zero_reasons[sid] = "APPLICABILITY_ZERO"
                diagnostics.append(
                    make_diagnostic(
                        DiagnosticCode.APPLICABILITY_ZERO,
                        component_id=component_id,
                        message=f"{sid}: effective cap reduced below selection_epsilon ({effective_cap:.6f})",
                        evidence_refs=entry.reason_codes,
                        overrides=overrides,
                    )
                )
        elif effective_cap < base_cap - 1e-12:
            code = (
                DiagnosticCode.STRATEGY_DEGRADED
                if (policy.dynamic_feedback_enabled and degradation > 0.0)
                else DiagnosticCode.APPLICABILITY_REDUCED
            )
            diagnostics.append(
                make_diagnostic(
                    code,
                    component_id=component_id,
                    message=(
                        f"{sid}: effective cap reduced from {base_cap:.4f} to {effective_cap:.4f} "
                        f"(regime={regime_mult:.4f}, degradation={degradation:.4f})"
                    ),
                    evidence_refs=entry.reason_codes,
                    overrides=overrides,
                )
            )
    return effective_caps, zero_reasons, tuple(diagnostics)


def _risk_contributions(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    var = float(w @ covariance @ w)
    if var <= 1e-18:
        return np.zeros_like(w)
    return (w * (covariance @ w)) / var


def _volatility_tightened_caps(
    caps: np.ndarray,
    covariance: np.ndarray,
    policy: StrategyBudgetPolicy,
) -> np.ndarray:
    if policy.max_strategy_annual_vol_budget is None:
        return caps.copy()
    ann_vol = np.sqrt(np.maximum(np.diag(covariance), 0.0) * float(policy.annualization))
    safe_vol = np.where(ann_vol > 1e-12, ann_vol, 1.0)
    vol_caps = np.where(ann_vol > 1e-12, policy.max_strategy_annual_vol_budget / safe_vol, caps)
    return np.minimum(caps, np.maximum(vol_caps, 0.0))


def _role_floors_feasible(
    dataset: StrategyDataset,
    included_ids: tuple[str, ...],
    caps: np.ndarray,
    policy: StrategyBudgetPolicy,
) -> bool:
    for role, floor in policy.role_min_allocations.items():
        cap_sum = float(
            sum(
                caps[idx]
                for idx, sid in enumerate(included_ids)
                if role in dataset.metadata[sid].role.qualified_functions
            )
        )
        if cap_sum + 1e-9 < floor:
            return False
    return True


def _solve_once(
    dataset: StrategyDataset,
    included_ids: tuple[str, ...],
    returns: np.ndarray,
    robust_mean: np.ndarray,
    covariance: np.ndarray,
    current_raw: np.ndarray,
    caps: np.ndarray,
    policy: StrategyBudgetPolicy,
) -> _CandidateResult:
    n_obs, n_strategies = returns.shape
    if n_obs <= 0 or n_strategies <= 0:
        raise SolverFailure(f"invalid strategy budget problem shape: ({n_obs}, {n_strategies})")
    for arr_name, arr_val in (
        ("returns", returns),
        ("robust_mean", robust_mean),
        ("covariance", covariance),
        ("caps", caps),
        ("current_raw", current_raw),
    ):
        if not np.isfinite(arr_val).all():
            raise SolverFailure(f"non-finite value (NaN/Inf) in strategy budget input '{arr_name}'")
    actual_current = np.maximum(np.asarray(current_raw, dtype=float), 0.0)
    init_q = np.minimum(actual_current, caps)
    for group, cap in sorted(policy.style_group_max_allocations.items()):
        mask = np.asarray(
            [1.0 if group in dataset.metadata[sid].role.style_groups else 0.0 for sid in included_ids]
        )
        group_total = float(mask @ init_q)
        if group_total > cap and group_total > 0.0:
            scale = cap / group_total
            init_q = np.where(mask > 0.0, init_q * scale, init_q)
    if init_q.sum() > policy.max_total_allocation and init_q.sum() > 0.0:
        init_q = init_q * (policy.max_total_allocation / init_q.sum())

    q_slice = slice(0, n_strategies)
    eta_index = n_strategies
    z_slice = slice(n_strategies + 1, n_strategies + 1 + n_obs)
    u_slice = slice(n_strategies + 1 + n_obs, n_strategies + 1 + n_obs + n_strategies)
    denominator = (1.0 - policy.cvar_alpha) * n_obs
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise SolverFailure(f"invalid CVaR tail denominator: {denominator}")

    if policy.solver.method == "CLARABEL":
        import cvxpy as cp

        q_var = cp.Variable(n_strategies, nonneg=True)
        eta_var = cp.Variable()
        z_var = cp.Variable(n_obs, nonneg=True)
        u_var = cp.Variable(n_strategies, nonneg=True)
        cvar_expr = eta_var + cp.sum(z_var) / denominator
        obj_expr = (
            -robust_mean @ q_var
            + 0.5 * policy.risk_aversion * cp.quad_form(q_var, cp.psd_wrap(covariance))
            + policy.tail_aversion * cvar_expr
            + policy.weight_change_penalty * cp.sum(u_var)
        )
        cp_constraints: list[Any] = [
            q_var <= caps,
            cp.sum(q_var) <= policy.max_total_allocation,
            z_var + returns @ q_var + eta_var >= 0.0,
            u_var >= q_var - actual_current,
            u_var >= -(q_var - actual_current),
        ]
        for role, cap in sorted(policy.role_max_allocations.items()):
            mask = np.asarray(
                [
                    1.0 if role in dataset.metadata[sid].role.qualified_functions else 0.0
                    for sid in included_ids
                ]
            )
            cp_constraints.append(mask @ q_var <= cap)
        for role, floor in sorted(policy.role_min_allocations.items()):
            mask = np.asarray(
                [
                    1.0 if role in dataset.metadata[sid].role.qualified_functions else 0.0
                    for sid in included_ids
                ]
            )
            cp_constraints.append(mask @ q_var >= floor)
        for group, cap in sorted(policy.style_group_max_allocations.items()):
            mask = np.asarray(
                [1.0 if group in dataset.metadata[sid].role.style_groups else 0.0 for sid in included_ids]
            )
            cp_constraints.append(mask @ q_var <= cap)
        prob = cp.Problem(cp.Minimize(obj_expr), cp_constraints)
        tol = max(policy.solver.tolerance, 1e-9)
        try:
            prob.solve(
                solver=cp.CLARABEL,
                max_iter=policy.solver.max_iterations,
                tol_gap_abs=tol,
                tol_gap_rel=tol,
                tol_feas=tol,
                verbose=False,
            )
        except (cp.SolverError, cp.DCPError, ValueError) as exc:
            raise SolverFailure(f"CLARABEL failed for family candidate {included_ids}: {exc}") from exc
        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or q_var.value is None:
            raise SolverFailure(f"CLARABEL failed for family candidate {included_ids}: {prob.status}")
        raw_q = np.asarray(q_var.value, dtype=float)
        if not np.isfinite(raw_q).all():
            raise SolverFailure(f"CLARABEL returned non-finite weights for family candidate {included_ids}")
        if prob.value is None:
            raise SolverFailure(f"CLARABEL returned no objective value for family candidate {included_ids}")
        obj_value = float(np.asarray(prob.value, dtype=float).item())
        if not math.isfinite(obj_value):
            raise SolverFailure(
                f"CLARABEL returned non-finite objective value for family candidate {included_ids}"
            )
        q = np.round(np.clip(raw_q, 0.0, None), 12)
        q[q < policy.selection_epsilon] = 0.0
        portfolio_returns = returns @ q
        return _CandidateResult(
            included_ids=included_ids,
            weights=q,
            objective=obj_value,
            solver_metadata={
                "method": policy.solver.method,
                "success": True,
                "message": str(prob.status),
                "iterations": int(getattr(prob.solver_stats, "num_iters", 0) or 0),
                "function_evaluations": 0,
            },
            robust_mean=robust_mean,
            covariance=covariance,
            daily_returns=portfolio_returns,
            daily_cvar=_empirical_cvar(portfolio_returns, policy.cvar_alpha),
        )

    def cvar_from_x(x: np.ndarray) -> float:
        return float(x[eta_index] + x[z_slice].sum() / denominator)

    def objective(x: np.ndarray) -> float:
        q = x[q_slice]
        return float(
            -robust_mean @ q
            + 0.5 * policy.risk_aversion * (q @ covariance @ q)
            + policy.tail_aversion * cvar_from_x(x)
            + policy.weight_change_penalty * x[u_slice].sum()
        )

    constraints: list[dict[str, object]] = [
        {"type": "ineq", "fun": lambda x: policy.max_total_allocation - x[q_slice].sum()},
        {"type": "ineq", "fun": lambda x: x[z_slice] + returns @ x[q_slice] + x[eta_index]},
        {"type": "ineq", "fun": lambda x: x[u_slice] - (x[q_slice] - actual_current)},
        {"type": "ineq", "fun": lambda x: x[u_slice] + (x[q_slice] - actual_current)},
    ]
    for role, cap in sorted(policy.role_max_allocations.items()):
        mask = np.asarray(
            [1.0 if role in dataset.metadata[sid].role.qualified_functions else 0.0 for sid in included_ids]
        )
        constraints.append({"type": "ineq", "fun": lambda x, mask=mask, cap=cap: cap - mask @ x[q_slice]})
    for role, floor in sorted(policy.role_min_allocations.items()):
        mask = np.asarray(
            [1.0 if role in dataset.metadata[sid].role.qualified_functions else 0.0 for sid in included_ids]
        )
        constraints.append(
            {"type": "ineq", "fun": lambda x, mask=mask, floor=floor: mask @ x[q_slice] - floor}
        )
    for group, cap in sorted(policy.style_group_max_allocations.items()):
        mask = np.asarray(
            [1.0 if group in dataset.metadata[sid].role.style_groups else 0.0 for sid in included_ids]
        )
        constraints.append({"type": "ineq", "fun": lambda x, mask=mask, cap=cap: cap - mask @ x[q_slice]})

    initial_returns = returns @ init_q
    initial_eta = float(np.quantile(-initial_returns, policy.cvar_alpha))
    initial_z = np.maximum(-initial_returns - initial_eta, 0.0)
    initial = np.concatenate([init_q, [initial_eta], initial_z, np.abs(init_q - actual_current)])
    bounds = (
        [(0.0, float(cap)) for cap in caps]
        + [(None, None)]
        + [(0.0, None)] * n_obs
        + [(0.0, None)] * n_strategies
    )
    result = minimize(
        objective,
        initial,
        method=policy.solver.method,
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": policy.solver.max_iterations,
            "ftol": policy.solver.tolerance,
            "disp": False,
        },
    )
    if not result.success or result.x is None or not np.isfinite(result.x).all():
        raise SolverFailure(f"SLSQP failed for family candidate {included_ids}: {result.message}")
    obj_value = float(objective(result.x))
    if not math.isfinite(obj_value):
        raise SolverFailure(f"SLSQP returned non-finite objective value for family candidate {included_ids}")
    q = np.round(np.clip(np.asarray(result.x[q_slice], dtype=float), 0.0, None), 12)
    q[q < policy.selection_epsilon] = 0.0
    portfolio_returns = returns @ q
    return _CandidateResult(
        included_ids=included_ids,
        weights=q,
        objective=obj_value,
        solver_metadata={
            "method": policy.solver.method,
            "success": bool(result.success),
            "message": str(result.message),
            "iterations": int(result.nit),
            "function_evaluations": int(result.nfev),
        },
        robust_mean=robust_mean,
        covariance=covariance,
        daily_returns=portfolio_returns,
        daily_cvar=_empirical_cvar(portfolio_returns, policy.cvar_alpha),
    )


def _solve_candidate(
    dataset: StrategyDataset,
    included_ids: tuple[str, ...],
    policy: StrategyBudgetPolicy,
    *,
    effective_caps: Mapping[str, float] | None = None,
) -> _CandidateResult:
    global_index = {sid: index for index, sid in enumerate(dataset.strategy_ids)}
    columns = [global_index[sid] for sid in included_ids]
    returns = np.asarray(dataset.returns[:, columns], dtype=float)
    robust_mean, covariance = _risk_inputs(returns, policy)
    current = np.asarray([dataset.metadata[sid].current_weight for sid in included_ids], dtype=float)
    cap_source = (
        effective_caps
        if effective_caps is not None
        else {sid: dataset.metadata[sid].max_weight for sid in included_ids}
    )
    base_caps = np.asarray([cap_source[sid] for sid in included_ids], dtype=float)
    working_caps = _volatility_tightened_caps(base_caps, covariance, policy)

    result = _solve_once(
        dataset, included_ids, returns, robust_mean, covariance, current, working_caps, policy
    )
    if policy.max_strategy_risk_contribution is None:
        return result

    rc_limit = float(policy.max_strategy_risk_contribution)
    rc_iters = 0
    for _ in range(40):
        rc = _risk_contributions(result.weights, covariance)
        max_rc = float(rc.max(initial=0.0))
        if max_rc <= rc_limit + 1e-4:
            break
        rc_iters += 1
        next_caps = working_caps.copy()
        changed = False
        for idx, rc_val in enumerate(rc):
            if rc_val > rc_limit + 1e-4 and result.weights[idx] > policy.selection_epsilon:
                ratio = max(rc_limit / float(rc_val), 0.05)
                tightened = float(result.weights[idx]) * (ratio**0.85)
                if tightened < next_caps[idx] - 1e-8:
                    next_caps[idx] = max(0.0, tightened)
                    changed = True
        if not changed:
            break
        if not _role_floors_feasible(dataset, included_ids, next_caps, policy):
            feasible_caps = None
            for alpha in (0.75, 0.5, 0.25, 0.1):
                cand_caps = working_caps + alpha * (next_caps - working_caps)
                if _role_floors_feasible(dataset, included_ids, cand_caps, policy):
                    feasible_caps = cand_caps
                    break
            if feasible_caps is None:
                break
            next_caps = feasible_caps
        working_caps = next_caps
        result = _solve_once(
            dataset, included_ids, returns, robust_mean, covariance, current, working_caps, policy
        )

    final_rc = _risk_contributions(result.weights, covariance)
    meta = {
        **result.solver_metadata,
        "risk_cap_iterations": rc_iters,
        "max_risk_contribution_shrunk": float(final_rc.max(initial=0.0)),
    }
    return replace(result, solver_metadata=meta)


def _audit(
    dataset: StrategyDataset,
    included_ids: tuple[str, ...],
    weights: np.ndarray,
    policy: StrategyBudgetPolicy,
    *,
    effective_caps: Mapping[str, float] | None = None,
) -> dict[str, object]:
    violations: list[str] = []
    role_allocations: dict[str, float] = {}
    style_group_allocations: dict[str, float] = {}
    if not np.isfinite(weights).all():
        violations.append("NON_FINITE_WEIGHT")
    if float(weights.min(initial=0.0)) < -1e-9:
        violations.append("NEGATIVE_WEIGHT")
    if float(weights.sum()) > policy.max_total_allocation + 1e-7:
        violations.append("TOTAL_ALLOCATION_EXCEEDED")
    for sid, weight in zip(included_ids, weights, strict=True):
        cap = effective_caps[sid] if effective_caps is not None else dataset.metadata[sid].max_weight
        if weight > cap + 1e-7:
            violations.append(f"STRATEGY_CAP_EXCEEDED:{sid}")
    for role, cap in policy.role_max_allocations.items():
        total = sum(
            float(weight)
            for sid, weight in zip(included_ids, weights, strict=True)
            if role in dataset.metadata[sid].role.qualified_functions
        )
        role_allocations[role] = total
        if total > cap + 1e-7:
            violations.append(f"ROLE_CAP_EXCEEDED:{role}")
    for role, floor in policy.role_min_allocations.items():
        total = role_allocations.get(
            role,
            sum(
                float(weight)
                for sid, weight in zip(included_ids, weights, strict=True)
                if role in dataset.metadata[sid].role.qualified_functions
            ),
        )
        role_allocations[role] = total
        if total < floor - 1e-7:
            violations.append(f"ROLE_FLOOR_NOT_MET:{role}")
    for group, cap in policy.style_group_max_allocations.items():
        total = sum(
            float(weight)
            for sid, weight in zip(included_ids, weights, strict=True)
            if group in dataset.metadata[sid].role.style_groups
        )
        style_group_allocations[group] = total
        if total > cap + 1e-7:
            violations.append(f"STYLE_GROUP_CAP_EXCEEDED:{group}")
    family_positive: dict[str, int] = {}
    for sid, weight in zip(included_ids, weights, strict=True):
        family = dataset.metadata[sid].family_id
        if family and weight > policy.selection_epsilon:
            family_positive[family] = family_positive.get(family, 0) + 1
    if any(count > 1 for count in family_positive.values()):
        violations.append("FAMILY_EXCLUSIVITY_VIOLATED")
    risk_audit_extra: dict[str, object] = {}
    if (
        (
            policy.max_strategy_annual_vol_budget is not None
            or policy.max_strategy_risk_contribution is not None
        )
        and len(included_ids) > 0
        and float(weights.sum()) > policy.selection_epsilon
    ):
        global_index = {sid: idx for idx, sid in enumerate(dataset.strategy_ids)}
        cols = [global_index[sid] for sid in included_ids]
        sub_returns = np.asarray(dataset.returns[:, cols], dtype=float)
        _, cov = _risk_inputs(sub_returns, policy)
        if policy.max_strategy_annual_vol_budget is not None:
            ann_vol = np.sqrt(np.maximum(np.diag(cov), 0.0) * float(policy.annualization))
            for sid, weight, vol in zip(included_ids, weights, ann_vol, strict=True):
                if weight * float(vol) > policy.max_strategy_annual_vol_budget + 1e-5:
                    violations.append(f"VOL_BUDGET_EXCEEDED:{sid}")
        rc = _risk_contributions(weights, cov)
        rc_map = {sid: float(val) for sid, val in zip(included_ids, rc, strict=True)}
        max_rc = float(rc.max(initial=0.0))
        eff_n_risk = float(1.0 / float(np.sum(rc**2))) if float(np.sum(rc**2)) > 1e-12 else 0.0
        risk_audit_extra = {
            "strategy_risk_contributions": rc_map,
            "max_risk_contribution_realized": max_rc,
            "effective_risk_count": eff_n_risk,
        }
    if violations:
        raise AuditFailure(",".join(violations))
    detail: dict[str, object] = {
        "schema_version": "post_solve_audit/1.0",
        "status": "PASS",
        "hard_constraint_violations": [],
        "total_allocation": float(weights.sum()),
        "min_cash": float(1.0 - weights.sum()),
        "role_allocations": role_allocations,
        "role_min_allocations": dict(policy.role_min_allocations),
        "role_max_allocations": dict(policy.role_max_allocations),
        "family_positive_counts": family_positive,
    }
    if policy.style_group_max_allocations:
        detail["style_group_allocations"] = style_group_allocations
        detail["style_group_max_allocations"] = dict(policy.style_group_max_allocations)
    if effective_caps is not None and (policy.regime_scaling_enabled or policy.dynamic_feedback_enabled):
        detail["effective_caps"] = {sid: float(effective_caps[sid]) for sid in sorted(effective_caps)}
    detail.update(risk_audit_extra)
    return detail


class StrategyBudgetModel:
    plugin_id = "fpe.decision.strategy_budget"
    plugin_version = "1.0.0"
    decision_level = DecisionLevel.STRATEGY_BUDGET

    def validate_inputs(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> ValidationResult:
        dataset = inputs.require("strategy_returns", ShortAlphaStrategyInputs).dataset
        budget_policy: StrategyBudgetPolicy = policy.extension
        runtime_context = _extract_runtime_context(inputs)
        effective_caps, _, context_diagnostics = _resolve_effective_caps(
            dataset,
            budget_policy,
            runtime_context,
            component_id=self.plugin_id,
            overrides=policy.diagnostic_severity_overrides,
        )
        diagnostics: list[Diagnostic] = list(context_diagnostics)
        for role, floor in budget_policy.role_min_allocations.items():
            qualified_capacity = sum(
                effective_caps[sid]
                for sid in dataset.strategy_ids
                if role in dataset.metadata[sid].role.qualified_functions
            )
            if qualified_capacity + 1e-12 < floor:
                return ValidationResult(
                    ok=False,
                    diagnostics=(
                        make_diagnostic(
                            DiagnosticCode.INSUFFICIENT_EVIDENCE,
                            component_id=self.plugin_id,
                            message=(
                                f"role floor cannot be met for {role}: "
                                f"required={floor}, capacity={qualified_capacity}"
                            ),
                            severity=Severity.BLOCK,
                        ),
                    ),
                )
        return ValidationResult(ok=True, diagnostics=tuple(diagnostics))

    def optimize(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> StrategyBudgetSolution:
        dataset = inputs.require("strategy_returns", ShortAlphaStrategyInputs).dataset
        budget_policy: StrategyBudgetPolicy = policy.extension
        runtime_context = _extract_runtime_context(inputs)
        effective_caps, zero_reasons, context_diagnostics = _resolve_effective_caps(
            dataset,
            budget_policy,
            runtime_context,
            component_id=self.plugin_id,
            overrides=policy.diagnostic_severity_overrides,
        )
        for role, floor in budget_policy.role_min_allocations.items():
            qualified_capacity = sum(
                effective_caps[sid]
                for sid in dataset.strategy_ids
                if role in dataset.metadata[sid].role.qualified_functions
            )
            if qualified_capacity + 1e-12 < floor:
                raise ModelBlocked(
                    f"role floor cannot be met for {role}: required={floor}, capacity={qualified_capacity}"
                )
        robust_mean, _ = _risk_inputs(np.asarray(dataset.returns, dtype=float), budget_policy)
        combinations = _family_combinations(
            dataset, robust_mean, budget_policy, effective_caps=effective_caps
        )
        successes: list[_CandidateResult] = []
        failures: list[str] = []
        for included in combinations:
            try:
                successes.append(
                    _solve_candidate(dataset, included, budget_policy, effective_caps=effective_caps)
                )
            except SolverFailure as exc:
                failures.append(str(exc))
        if not successes:
            raise SolverFailure("all family candidates failed: " + "; ".join(failures))
        best = min(successes, key=lambda item: (item.objective, item.included_ids))

        precision = policy.decision_precision.weight
        quantized_weights = np.asarray(
            [
                min(
                    quantize_float(float(w), precision),
                    _quantize_floor(effective_caps[sid], precision),
                )
                if quantize_float(float(w), precision) > effective_caps[sid] + 1e-15
                and float(w) <= effective_caps[sid] + policy.audit_tolerance.absolute
                else quantize_float(float(w), precision)
                for sid, w in zip(best.included_ids, best.weights, strict=True)
            ],
            dtype=float,
        )

        # Constraint-aware absorption of pure quantization drift (<= n * precision)
        # across role_max, style_group_max, max_total_allocation, and role_min floors.
        def _role_sum(role_name: str) -> float:
            return sum(
                float(quantized_weights[j])
                for j, sid in enumerate(best.included_ids)
                if role_name in dataset.metadata[sid].role.qualified_functions
            )

        def _group_sum(group_name: str) -> float:
            return sum(
                float(quantized_weights[j])
                for j, sid in enumerate(best.included_ids)
                if group_name in dataset.metadata[sid].role.style_groups
            )

        def _max_trimmable(idx: int) -> float:
            avail = float(quantized_weights[idx])
            sid = best.included_ids[idx]
            for role_name, floor in budget_policy.role_min_allocations.items():
                if role_name in dataset.metadata[sid].role.qualified_functions:
                    avail = min(avail, max(0.0, _role_sum(role_name) - floor))
            return max(0.0, avail)

        def _trim_indices(indices: list[int], excess_val: float) -> None:
            rem = excess_val
            for idx in indices:
                if rem <= 1e-15:
                    break
                avail = _max_trimmable(idx)
                if avail >= precision - 1e-15:
                    steps = min(
                        int(math.floor((avail + 1e-15) / precision)),
                        int(math.ceil((rem - 1e-15) / precision)),
                    )
                    if steps > 0:
                        quantized_weights[idx] = quantize_float(
                            float(quantized_weights[idx]) - steps * precision, precision
                        )
                        rem -= steps * precision

        for role_name, cap in sorted(budget_policy.role_max_allocations.items()):
            members = [
                j
                for j, sid in enumerate(best.included_ids)
                if role_name in dataset.metadata[sid].role.qualified_functions
            ]
            role_excess = _role_sum(role_name) - cap
            if 0.0 < role_excess <= len(members) * precision:
                members.sort(key=lambda j: (-float(quantized_weights[j]), j))
                _trim_indices(members, role_excess)

        for group_name, cap in sorted(budget_policy.style_group_max_allocations.items()):
            members = [
                j
                for j, sid in enumerate(best.included_ids)
                if group_name in dataset.metadata[sid].role.style_groups
            ]
            group_excess = _group_sum(group_name) - cap
            if 0.0 < group_excess <= len(members) * precision:
                members.sort(key=lambda j: (-float(quantized_weights[j]), j))
                _trim_indices(members, group_excess)

        excess = float(quantized_weights.sum()) - budget_policy.max_total_allocation
        if 0.0 < excess <= len(best.included_ids) * precision:
            order = sorted(
                range(len(best.included_ids)),
                key=lambda j: (-float(quantized_weights[j]), j),
            )
            _trim_indices(order, excess)

        for role_name, floor in sorted(budget_policy.role_min_allocations.items()):
            members = [
                j
                for j, sid in enumerate(best.included_ids)
                if role_name in dataset.metadata[sid].role.qualified_functions
            ]
            shortfall = floor - _role_sum(role_name)
            if 0.0 < shortfall <= len(members) * precision:
                members.sort(key=lambda j: (-float(quantized_weights[j]), j))
                for idx in members:
                    if shortfall <= 1e-15:
                        break
                    sid = best.included_ids[idx]
                    room = min(
                        max(0.0, effective_caps[sid] - float(quantized_weights[idx])),
                        max(0.0, budget_policy.max_total_allocation - float(quantized_weights.sum())),
                    )
                    for r_cap_name, r_cap in budget_policy.role_max_allocations.items():
                        if r_cap_name in dataset.metadata[sid].role.qualified_functions:
                            room = min(room, max(0.0, r_cap - _role_sum(r_cap_name)))
                    for g_cap_name, g_cap in budget_policy.style_group_max_allocations.items():
                        if g_cap_name in dataset.metadata[sid].role.style_groups:
                            room = min(room, max(0.0, g_cap - _group_sum(g_cap_name)))
                    if room >= precision - 1e-15:
                        steps = min(
                            int(math.floor((room + 1e-15) / precision)),
                            int(math.ceil((shortfall - 1e-15) / precision)),
                        )
                        if steps > 0:
                            quantized_weights[idx] = quantize_float(
                                float(quantized_weights[idx]) + steps * precision, precision
                            )
                            shortfall = floor - _role_sum(role_name)
        quantized_weights[quantized_weights <= budget_policy.selection_epsilon] = 0.0
        best = replace(best, weights=quantized_weights)

        audit = _audit(dataset, best.included_ids, best.weights, budget_policy, effective_caps=effective_caps)
        selected_map = {
            sid: float(weight) for sid, weight in zip(best.included_ids, best.weights, strict=True)
        }
        allocations: list[AllocationRow] = []
        for sid in dataset.strategy_ids:
            weight = selected_map.get(sid, 0.0)
            selected = weight > budget_policy.selection_epsilon
            if selected:
                reason = "SELECTED"
            elif sid in zero_reasons:
                reason = zero_reasons[sid]
            elif sid not in best.included_ids:
                reason = "FAMILY_NOT_SELECTED"
            else:
                reason = "ZERO_OPTIMAL_WEIGHT"
            meta = dataset.metadata[sid]
            allocations.append(
                AllocationRow(
                    strategy_id=sid,
                    version=meta.version,
                    family_id=meta.family_id,
                    allocation=weight,
                    selected=selected,
                    qualified_functions=meta.role.qualified_functions,
                    reason=reason,
                )
            )
        total_weights = np.asarray([selected_map.get(sid, 0.0) for sid in best.included_ids])
        expected_daily = float(best.robust_mean @ total_weights)
        variance = float(total_weights @ best.covariance @ total_weights)
        cash_weight = quantize_float(max(0.0, 1.0 - float(total_weights.sum())), precision)
        diagnostics = context_diagnostics + tuple(
            make_diagnostic(
                DiagnosticCode.FAMILY_CANDIDATE_SOLVER_FAILED,
                component_id=self.plugin_id,
                message=message,
                overrides=policy.diagnostic_severity_overrides,
            )
            for message in failures
        )
        return StrategyBudgetSolution(
            status=RunStatus.OPTIMAL,
            allocations=tuple(allocations),
            expected_daily_return=expected_daily,
            expected_annual_return=expected_daily * budget_policy.annualization,
            predicted_annual_volatility=math.sqrt(max(variance, 0.0) * budget_policy.annualization),
            predicted_daily_cvar=best.daily_cvar,
            cash_weight=cash_weight,
            objective_value=best.objective,
            solver_metadata={
                **best.solver_metadata,
                "family_combination_count": len(combinations),
                "successful_combination_count": len(successes),
                "selected_combination": list(best.included_ids),
            },
            audit=audit,
            diagnostics=diagnostics,
        )

    def audit(
        self, solution: StrategyBudgetSolution, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> AuditResult:
        """The Pack's own fast self-audit on a published solution. Distinct
        from the kernel's independent post-solve auditor (W-X-4), which
        re-parses raw input files rather than trusting this Pack's own
        loaded dataset object."""
        dataset = inputs.require("strategy_returns", ShortAlphaStrategyInputs).dataset
        budget_policy: StrategyBudgetPolicy = policy.extension
        runtime_context = _extract_runtime_context(inputs)
        effective_caps, _, _ = _resolve_effective_caps(
            dataset,
            budget_policy,
            runtime_context,
            component_id=self.plugin_id,
            overrides=policy.diagnostic_severity_overrides,
        )
        seen_ids: set[str] = set()
        structural_violations: list[str] = []
        for row in solution.allocations:
            if row.strategy_id in seen_ids:
                structural_violations.append(f"DUPLICATE_STRATEGY:{row.strategy_id}")
            seen_ids.add(row.strategy_id)
            if row.strategy_id not in dataset.metadata:
                structural_violations.append(f"UNKNOWN_STRATEGY:{row.strategy_id}")
        if structural_violations:
            return AuditResult(status="AUDIT_FAILED", violations=tuple(structural_violations))
        included_ids = tuple(row.strategy_id for row in solution.allocations)
        weights = np.asarray([row.allocation for row in solution.allocations], dtype=float)
        try:
            detail = _audit(dataset, included_ids, weights, budget_policy, effective_caps=effective_caps)
        except AuditFailure as exc:
            return AuditResult(status="AUDIT_FAILED", violations=tuple(str(exc).split(",")))
        return AuditResult(status="PASS", violations=(), detail=detail)

    def fallback_solution(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy, stage: FallbackStage
    ) -> StrategyBudgetSolution:
        """Closed-form fallback stages over the input's current weights —
        no solver call. Supports the three non-PRIMARY objectives the
        fallback ladder can declare (W-X-3): holding the current book,
        uniformly de-risking it, or moving fully to cash."""
        dataset = inputs.require("strategy_returns", ShortAlphaStrategyInputs).dataset
        budget_policy: StrategyBudgetPolicy = policy.extension
        runtime_context = _extract_runtime_context(inputs)
        effective_caps, _, context_diagnostics = _resolve_effective_caps(
            dataset,
            budget_policy,
            runtime_context,
            component_id=self.plugin_id,
            overrides=policy.diagnostic_severity_overrides,
        )
        precision = policy.decision_precision.weight
        objective = stage.objective
        overrides = dict(stage.overrides)

        if objective == "CASH":
            factor = 0.0
        elif objective == "RISK_REDUCING_ONLY_TRADES":
            factor = float(overrides.get("derisk_factor", 0.5))
            if not math.isfinite(factor) or not (0.0 <= factor <= 1.0):
                raise ModelBlocked(f"invalid derisk_factor for fallback: {factor!r}")
        elif objective == "MINIMIZE_DEVIATION_FROM_CURRENT":
            factor = 1.0
        else:
            raise ModelBlocked(f"StrategyBudgetModel has no fallback_solution for objective {objective!r}")

        base_caps_arr = np.asarray([effective_caps[sid] for sid in dataset.strategy_ids], dtype=float)
        if budget_policy.max_strategy_annual_vol_budget is not None and len(dataset.strategy_ids) > 0:
            _, full_cov = _risk_inputs(np.asarray(dataset.returns, dtype=float), budget_policy)
            vol_caps_arr = _volatility_tightened_caps(base_caps_arr, full_cov, budget_policy)
            fb_caps = {sid: float(cap) for sid, cap in zip(dataset.strategy_ids, vol_caps_arr, strict=True)}
        else:
            fb_caps = dict(effective_caps)

        raw_weights = {
            sid: min(max(dataset.metadata[sid].current_weight, 0.0), fb_caps[sid]) * factor
            for sid in dataset.strategy_ids
        }
        # Enforce family exclusivity deterministically: keep only highest-weight member per family
        by_family: dict[str, list[str]] = {}
        for sid in dataset.strategy_ids:
            fam = dataset.metadata[sid].family_id
            if fam and raw_weights[sid] > budget_policy.selection_epsilon:
                by_family.setdefault(fam, []).append(sid)
        for fam, members in sorted(by_family.items()):
            if len(members) > 1:
                winner = sorted(members, key=lambda s: (-raw_weights[s], s))[0]
                for sid in members:
                    if sid != winner:
                        raw_weights[sid] = 0.0
        for role, cap in sorted(budget_policy.role_max_allocations.items()):
            members = [
                sid for sid in dataset.strategy_ids if role in dataset.metadata[sid].role.qualified_functions
            ]
            role_total = sum(raw_weights[sid] for sid in members)
            if role_total > cap and role_total > 0.0:
                scale = cap / role_total
                for sid in members:
                    raw_weights[sid] *= scale
        for group, cap in sorted(budget_policy.style_group_max_allocations.items()):
            members = [
                sid for sid in dataset.strategy_ids if group in dataset.metadata[sid].role.style_groups
            ]
            group_total = sum(raw_weights[sid] for sid in members)
            if group_total > cap and group_total > 0.0:
                scale = cap / group_total
                for sid in members:
                    raw_weights[sid] *= scale
        total = sum(raw_weights.values())
        if total > budget_policy.max_total_allocation and total > 0:
            scale = budget_policy.max_total_allocation / total
            raw_weights = {sid: w * scale for sid, w in raw_weights.items()}

        allocations: list[AllocationRow] = []
        for sid in dataset.strategy_ids:
            weight = _quantize_floor(raw_weights[sid], precision)
            selected = weight > budget_policy.selection_epsilon
            if not selected:
                weight = 0.0
            meta = dataset.metadata[sid]
            allocations.append(
                AllocationRow(
                    strategy_id=sid,
                    version=meta.version,
                    family_id=meta.family_id,
                    allocation=weight,
                    selected=selected,
                    qualified_functions=meta.role.qualified_functions,
                    reason=f"FALLBACK_{objective}",
                )
            )
        included_ids = tuple(row.strategy_id for row in allocations)
        weights_array = np.asarray([row.allocation for row in allocations], dtype=float)

        if included_ids:
            global_index = {sid: index for index, sid in enumerate(dataset.strategy_ids)}
            columns = [global_index[sid] for sid in included_ids]
            returns = np.asarray(dataset.returns[:, columns], dtype=float)
            robust_mean, covariance = _risk_inputs(returns, budget_policy)
            expected_daily = float(robust_mean @ weights_array)
            variance = float(weights_array @ covariance @ weights_array)
            daily_cvar = _empirical_cvar(returns @ weights_array, budget_policy.cvar_alpha)
        else:
            expected_daily = 0.0
            variance = 0.0
            daily_cvar = 0.0

        audit = _audit(dataset, included_ids, weights_array, budget_policy, effective_caps=effective_caps)
        cash_weight = quantize_float(max(0.0, 1.0 - float(weights_array.sum())), precision)
        return StrategyBudgetSolution(
            status=RunStatus.ANCHOR_FALLBACK,
            allocations=tuple(allocations),
            expected_daily_return=expected_daily,
            expected_annual_return=expected_daily * budget_policy.annualization,
            predicted_annual_volatility=math.sqrt(max(variance, 0.0) * budget_policy.annualization),
            predicted_daily_cvar=daily_cvar,
            cash_weight=cash_weight,
            objective_value=0.0,
            solver_metadata={"fallback_objective": objective, "fallback_factor": factor},
            audit=audit,
            diagnostics=context_diagnostics,
        )

    @staticmethod
    def _tighten(base: float, multiplier: float, floor: float = 1e-3) -> float:
        # Multiplying a zero base never tightens anything; give it a small
        # floor so an escalating multiplier still escalates the penalty.
        return floor * multiplier if base <= 0.0 else base * multiplier

    def apply_stage_overrides(
        self, policy: CompiledPolicy, overrides: Mapping[str, float]
    ) -> StrategyBudgetPolicy:
        budget_policy: StrategyBudgetPolicy = policy.extension
        values: dict[str, float] = dict(overrides)
        updates: dict[str, Any] = {}
        if "risk_aversion_multiplier" in values:
            updates["risk_aversion"] = self._tighten(
                budget_policy.risk_aversion, values["risk_aversion_multiplier"]
            )
        if "tail_aversion_multiplier" in values:
            updates["tail_aversion"] = self._tighten(
                budget_policy.tail_aversion, values["tail_aversion_multiplier"]
            )
        if "uncertainty_penalty_multiplier" in values:
            updates["uncertainty_penalty"] = self._tighten(
                budget_policy.uncertainty_penalty, values["uncertainty_penalty_multiplier"]
            )
        if "weight_change_penalty_multiplier" in values:
            updates["weight_change_penalty"] = self._tighten(
                budget_policy.weight_change_penalty, values["weight_change_penalty_multiplier"]
            )
        if "max_total_allocation_multiplier" in values:
            new_total = budget_policy.max_total_allocation * float(values["max_total_allocation_multiplier"])
            updates["max_total_allocation"] = new_total
            updates["min_cash"] = 1.0 - new_total
        if not updates:
            return budget_policy
        return replace(budget_policy, **updates)
