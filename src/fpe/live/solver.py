# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportArgumentType=false
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import cvxpy as cp
import numpy as np
from quant_core.risk.covariance import project_psd

from fpe.core.errors import SolverFailure
from fpe.core.policy import StockTargetPolicy
from fpe.live.alpha.capacity import GrossLimit

_SOLVER_MAP = {"OSQP": cp.OSQP, "CLARABEL": cp.CLARABEL}


@dataclass(frozen=True)
class StockTargetProblemData:
    """Everything the solver needs, already aligned to one fixed symbol
    order. Building this from the raw input contracts is the caller's
    (model.py's) job — this module is pure numerics."""

    symbols: tuple[str, ...]
    alpha: np.ndarray
    composite_variance: np.ndarray
    current: np.ndarray
    sellable: np.ndarray
    caps: np.ndarray
    buy_allowed: np.ndarray
    sell_allowed: np.ndarray
    participation_cap: np.ndarray
    exposures: np.ndarray
    factor_covariance: np.ndarray
    specific_variance: np.ndarray
    linear_cost: np.ndarray
    sell_tax: float
    quad_cost: np.ndarray
    max_total_allocation: float
    max_turnover: float
    # Optional hard risk-envelope constraints (backward-compatible defaults):
    # - sector_matrix: [n_sectors, n_symbols] membership matrix
    # - max_sector_weight: scalar or [n_sectors] hard cap on sector_matrix @ x
    # - max_sector_dev: scalar or [n_sectors] hard cap on |sector_matrix @ (x - b)|
    # - style_matrix: [n_symbols, n_styles] Barra style exposure z-score matrix
    # - style_limit: scalar or [n_styles] symmetric bound on style_matrix.T @ (x - b)
    #   (or style_matrix.T @ x when benchmark_weights is None)
    # - benchmark_weights: optional [n_symbols] benchmark vector b
    # - style_normalize_by_invested: when True and benchmark_weights is None,
    #   enforces |style_matrix.T @ x| <= style_limit * sum(x) (still linear in x)
    #   so invested-book weighted-average z-scores also stay within +-style_limit.
    sector_matrix: np.ndarray | None = None
    sector_names: tuple[str, ...] | None = None
    max_sector_weight: float | np.ndarray | None = None
    max_sector_dev: float | np.ndarray | None = None
    style_matrix: np.ndarray | None = None
    style_names: tuple[str, ...] | None = None
    style_limit: float | np.ndarray | None = None
    benchmark_weights: np.ndarray | None = None
    style_normalize_by_invested: bool = False
    impact_exponent: float | np.ndarray = 2.0
    buy_tax: float = 0.0
    gross_limits: tuple[GrossLimit, ...] = ()


@dataclass(frozen=True)
class SolveOutcome:
    weights: np.ndarray
    status: str
    objective_value: float
    solver_name: str
    iterations: int | None
    dual_values: Mapping[str, Any]
    covariance_psd_projected: bool = False
    covariance_asymmetry_max: float = 0.0
    covariance_min_eigenvalue_raw: float = 0.0


def _broadcast_bound(bound: float | np.ndarray, size: int, name: str) -> np.ndarray:
    arr = np.asarray(bound, dtype=float)
    if arr.ndim == 0:
        out = np.full(size, float(arr), dtype=float)
    elif arr.shape == (size,):
        out = arr.astype(float, copy=False)
    else:
        raise SolverFailure(f"{name} must be scalar or shape ({size},), got {arr.shape}")
    if not np.isfinite(out).all() or np.any(out < 0.0):
        raise SolverFailure(f"{name} must be finite and non-negative")
    return out


def require_risk_inputs(data: StockTargetProblemData, policy: StockTargetPolicy | None = None) -> None:
    """Reject unverifiable limits, including in fallback and post-rounding audits."""
    sector = data.max_sector_weight is not None or (
        policy is not None and policy.max_sector_weight is not None
    )
    deviation = data.max_sector_dev is not None or (
        policy is not None and policy.max_sector_deviation is not None
    )
    style = data.style_limit is not None or (policy is not None and policy.style_exposure_limit is not None)
    n = len(data.symbols)
    if sector or deviation:
        matrix = np.asarray(data.sector_matrix, dtype=float)
        if (
            matrix.ndim != 2
            or matrix.shape[1] != n
            or not matrix.shape[0]
            or not np.isfinite(matrix).all()
            or np.any(matrix < 0)
            or not np.all(np.any(matrix > 0, axis=0))
        ):
            raise SolverFailure("sector_matrix must cover every symbol for active sector limits")
    if style:
        matrix = np.asarray(data.style_matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != n or not matrix.shape[1] or not np.isfinite(matrix).all():
            raise SolverFailure("active style limits: missing, empty or non-finite style_matrix")
    if data.benchmark_weights is not None:
        benchmark_arr = np.asarray(data.benchmark_weights, dtype=float)
        if benchmark_arr.shape != (n,):
            raise SolverFailure(
                f"benchmark_weights shape {benchmark_arr.shape} does not match universe size {n}"
            )
        if not np.isfinite(benchmark_arr).all():
            raise SolverFailure("benchmark_weights must be finite")
    if deviation and data.benchmark_weights is None:
        raise SolverFailure("max_sector_dev constraint requires benchmark_weights")


def solve_stock_target(data: StockTargetProblemData, policy: StockTargetPolicy) -> SolveOutcome:
    """Long-only stock-target convex QP: x >= 0 throughout (no short positions).
    Gross exposure equals sum(x), so sum(x) <= max_total_allocation preserves
    cash automatically when signals are sparse (never forcing full investment).
    Optional hard constraints enforce industry/sector caps, sector benchmark
    deviations, and Barra style exposure bounds when provided.
    """
    n = len(data.symbols)
    if n == 0:
        raise SolverFailure("stock target problem has no symbols in its universe")

    require_risk_inputs(data, policy)
    for arr_name, arr_val in (
        ("alpha", data.alpha),
        ("composite_variance", data.composite_variance),
        ("current", data.current),
        ("sellable", data.sellable),
        ("caps", data.caps),
        ("participation_cap", data.participation_cap),
        ("exposures", data.exposures),
        ("factor_covariance", data.factor_covariance),
        ("specific_variance", data.specific_variance),
        ("linear_cost", data.linear_cost),
        ("quad_cost", data.quad_cost),
    ):
        arr = np.asarray(arr_val, dtype=float)
        if not np.isfinite(arr).all():
            raise SolverFailure(f"non-finite value (NaN/Inf) in problem data '{arr_name}'")

    for scalar_name, scalar_val in (
        ("sell_tax", data.sell_tax),
        ("buy_tax", data.buy_tax),
        ("max_total_allocation", data.max_total_allocation),
        ("max_turnover", data.max_turnover),
    ):
        if not np.isfinite(float(scalar_val)):
            raise SolverFailure(f"non-finite scalar in problem data '{scalar_name}'")
    if float(data.buy_tax) < 0.0 or float(data.sell_tax) < 0.0:
        raise SolverFailure("tax rates in problem data must be non-negative")
    if float(data.max_total_allocation) < 0.0 or float(data.max_turnover) < 0.0:
        raise SolverFailure("max_total_allocation and max_turnover must be non-negative")

    for nonneg_name, nonneg_val in (
        ("current", data.current),
        ("sellable", data.sellable),
        ("caps", data.caps),
        ("participation_cap", data.participation_cap),
        ("specific_variance", data.specific_variance),
        ("quad_cost", data.quad_cost),
        ("composite_variance", data.composite_variance),
        ("linear_cost", data.linear_cost),
    ):
        if np.any(np.asarray(nonneg_val, dtype=float) < 0.0):
            raise SolverFailure(f"negative value in problem data '{nonneg_name}'")

    exposures_arr = np.asarray(data.exposures, dtype=float)
    n_factors = exposures_arr.shape[1] if exposures_arr.ndim == 2 else 0

    x = cp.Variable(n, nonneg=True)
    u_plus = cp.Variable(n, nonneg=True)
    u_minus = cp.Variable(n, nonneg=True)

    cov_psd_projected = False
    cov_asym_max = 0.0
    cov_min_eig_raw = 0.0
    if n_factors > 0:
        raw_cov = np.asarray(data.factor_covariance, dtype=float)
        cov_asym_max = float(np.max(np.abs(raw_cov - raw_cov.T)))
        sym_cov = 0.5 * (raw_cov + raw_cov.T)
        cov_min_eig_raw = float(np.linalg.eigvalsh(sym_cov).min())
        cov_psd_projected = cov_asym_max > 1e-12 or cov_min_eig_raw < -1e-12
        factor_covariance = project_psd(raw_cov)
        factor_exposure = exposures_arr.T @ x
        factor_risk = cp.quad_form(factor_exposure, cp.psd_wrap(factor_covariance))
    else:
        factor_risk = 0.0
    specific_risk = cp.sum(cp.multiply(data.specific_variance, cp.square(x)))
    risk = factor_risk + specific_risk

    if np.ndim(data.impact_exponent) == 0:
        exp_arr = np.full(n, float(data.impact_exponent), dtype=float)
    else:
        exp_arr = np.asarray(data.impact_exponent, dtype=float)
        if exp_arr.shape != (n,):
            raise SolverFailure(f"impact_exponent must be scalar or shape ({n},), got {exp_arr.shape}")
    if not np.isfinite(exp_arr).all() or np.any(exp_arr < 1.0):
        raise SolverFailure("impact_exponent must be finite and >= 1.0 for convexity")

    turnover = u_plus + u_minus
    if np.allclose(exp_arr, 2.0, atol=1e-12, rtol=0.0):
        impact_cost: Any = cp.sum(cp.multiply(data.quad_cost, cp.square(turnover)))
    else:
        if policy.solver.backend == "OSQP":
            raise SolverFailure(
                "non-quadratic impact_exponent (!= 2.0) requires a conic solver backend "
                "(e.g. CLARABEL), not OSQP"
            )
        impact_terms: list[Any] = []
        for exp_val in sorted({float(v) for v in exp_arr}):
            mask = exp_arr == exp_val
            if abs(exp_val - 2.0) <= 1e-12:
                impact_terms.append(cp.sum(cp.multiply(data.quad_cost[mask], cp.square(turnover[mask]))))
            elif abs(exp_val - 1.0) <= 1e-12:
                impact_terms.append(cp.sum(cp.multiply(data.quad_cost[mask], turnover[mask])))
            else:
                impact_terms.append(
                    cp.sum(cp.multiply(data.quad_cost[mask], cp.power(turnover[mask], exp_val)))
                )
        impact_cost = sum(impact_terms) if impact_terms else 0.0

    cost = cp.sum(cp.multiply(data.linear_cost, turnover)) + data.sell_tax * cp.sum(u_minus) + impact_cost
    if data.buy_tax > 0.0:
        cost = cost + data.buy_tax * cp.sum(u_plus)
    uncertainty_penalty = cp.sum(cp.multiply(data.composite_variance, cp.square(x)))

    objective = cp.Maximize(
        data.alpha @ x
        - (policy.risk_aversion / 2.0) * risk
        - cost
        - policy.uncertainty_penalty * uncertainty_penalty
        - policy.turnover_penalty * cp.sum(turnover)
    )

    constraints: list[Any] = [
        x == data.current + u_plus - u_minus,
        cp.sum(x) <= data.max_total_allocation,
        x <= data.caps,
        u_minus <= data.sellable,
        cp.sum(turnover) <= data.max_turnover,
        turnover <= data.participation_cap,
    ]
    named_extra_constraints: list[tuple[str, Any]] = []

    for limit in data.gross_limits:
        bound = cp.sum(x[list(limit.indices)]) <= limit.max_weight
        constraints.append(bound)
        named_extra_constraints.append((f"gross_capacity:{limit.strategy_id}", bound))

    not_buy = np.where(~data.buy_allowed)[0]
    if not_buy.size:
        constraints.append(u_plus[not_buy] == 0)
    not_sell = np.where(~data.sell_allowed)[0]
    if not_sell.size:
        constraints.append(u_minus[not_sell] == 0)

    benchmark: np.ndarray | None = None
    if data.benchmark_weights is not None:
        benchmark = np.asarray(data.benchmark_weights, dtype=float)

    effective_max_sector_weight = (
        data.max_sector_weight if data.max_sector_weight is not None else policy.max_sector_weight
    )
    effective_max_sector_dev = (
        data.max_sector_dev if data.max_sector_dev is not None else policy.max_sector_deviation
    )
    if data.sector_matrix is not None:
        sector_matrix = np.asarray(data.sector_matrix, dtype=float)
        if not np.isfinite(sector_matrix).all():
            raise SolverFailure("non-finite value (NaN/Inf) in problem data 'sector_matrix'")
        if sector_matrix.ndim != 2 or sector_matrix.shape[1] != n:
            raise SolverFailure(f"sector_matrix must have shape (n_sectors, {n}), got {sector_matrix.shape}")
        n_sectors = sector_matrix.shape[0]
        if n_sectors > 0 and effective_max_sector_weight is not None:
            sector_caps = _broadcast_bound(effective_max_sector_weight, n_sectors, "max_sector_weight")
            c_sec_cap = sector_matrix @ x <= sector_caps
            constraints.append(c_sec_cap)
            named_extra_constraints.append(("sector_max_weight", c_sec_cap))
        if n_sectors > 0 and effective_max_sector_dev is not None:
            if benchmark is None:
                raise SolverFailure("max_sector_dev constraint requires benchmark_weights")
            sector_dev = _broadcast_bound(effective_max_sector_dev, n_sectors, "max_sector_dev")
            active_sector = sector_matrix @ (x - benchmark)
            c_sec_dev_hi = active_sector <= sector_dev
            c_sec_dev_lo = active_sector >= -sector_dev
            constraints.extend([c_sec_dev_hi, c_sec_dev_lo])
            named_extra_constraints.extend(
                [("sector_dev_upper", c_sec_dev_hi), ("sector_dev_lower", c_sec_dev_lo)]
            )

    effective_style_limit = data.style_limit if data.style_limit is not None else policy.style_exposure_limit
    if data.style_matrix is not None and effective_style_limit is not None:
        style_matrix = np.asarray(data.style_matrix, dtype=float)
        if not np.isfinite(style_matrix).all():
            raise SolverFailure("non-finite value (NaN/Inf) in problem data 'style_matrix'")
        if style_matrix.ndim != 2 or style_matrix.shape[0] != n:
            raise SolverFailure(f"style_matrix must have shape ({n}, n_styles), got {style_matrix.shape}")
        n_styles = style_matrix.shape[1]
        if n_styles > 0:
            limits = _broadcast_bound(effective_style_limit, n_styles, "style_limit")
            if benchmark is not None:
                style_exp = style_matrix.T @ (x - benchmark)
                c_style_hi = style_exp <= limits
                c_style_lo = style_exp >= -limits
            elif data.style_normalize_by_invested:
                style_exp = style_matrix.T @ x
                c_style_hi = style_exp <= limits * cp.sum(x)
                c_style_lo = style_exp >= -limits * cp.sum(x)
            else:
                style_exp = style_matrix.T @ x
                c_style_hi = style_exp <= limits
                c_style_lo = style_exp >= -limits
            constraints.extend([c_style_hi, c_style_lo])
            named_extra_constraints.extend([("style_upper", c_style_hi), ("style_lower", c_style_lo)])

    problem = cp.Problem(objective, constraints)
    solver = _SOLVER_MAP.get(policy.solver.backend)
    if solver is None:
        raise SolverFailure(f"unsupported solver backend: {policy.solver.backend}")

    solve_kwargs: dict[str, Any] = {
        "solver": solver,
        "max_iter": policy.solver.max_iterations,
        "verbose": False,
    }
    if policy.solver.backend == "OSQP":
        solve_kwargs["eps_abs"] = policy.solver.eps_abs
        solve_kwargs["eps_rel"] = policy.solver.eps_rel
        solve_kwargs["adaptive_rho"] = False
    elif policy.solver.backend == "CLARABEL":
        solve_kwargs["tol_gap_abs"] = policy.solver.eps_abs
        solve_kwargs["tol_gap_rel"] = policy.solver.eps_rel
        solve_kwargs["tol_feas"] = policy.solver.eps_abs
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Solution may be inaccurate.*", category=UserWarning)
            problem.solve(**solve_kwargs)
    except (cp.error.SolverError, cp.error.DCPError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise SolverFailure(f"CVXPY solver raised: {exc}") from exc

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise SolverFailure(f"stock target solve failed with status {problem.status}")
    if x.value is None:
        raise SolverFailure("solver reported success but returned no solution")
    weights_arr = np.asarray(x.value, dtype=float)
    if not np.isfinite(weights_arr).all():
        raise SolverFailure("solver returned non-finite weights")
    if problem.value is None or not np.isfinite(float(problem.value)):
        raise SolverFailure("solver returned non-finite objective value")

    dual_values: dict[str, Any] = {
        constraint_name: constraint.dual_value
        for constraint_name, constraint in zip(
            ("current_link", "total_allocation", "caps", "sellable", "turnover", "participation"),
            constraints[:6],
        )
        if constraint.dual_value is not None
    }
    for name, constraint in named_extra_constraints:
        if constraint.dual_value is not None:
            dual_values[name] = constraint.dual_value

    return SolveOutcome(
        weights=weights_arr,
        status=str(problem.status),
        objective_value=float(problem.value),
        solver_name=policy.solver.backend,
        iterations=getattr(problem.solver_stats, "num_iters", None),
        dual_values=dual_values,
        covariance_psd_projected=cov_psd_projected,
        covariance_asymmetry_max=cov_asym_max,
        covariance_min_eigenvalue_raw=cov_min_eig_raw,
    )


class CvxpyStockTargetBackend:
    """Reference SolverBackend SPI implementation wrapping solve_stock_target."""

    backend_id = "fpe.solvers.cvxpy.stock_target"
    supports_power_cone = True
    supports_integer = False

    def solve(self, problem: Any, config: StockTargetPolicy) -> SolveOutcome:
        data = problem.data if hasattr(problem, "data") else problem
        return solve_stock_target(data, config)
