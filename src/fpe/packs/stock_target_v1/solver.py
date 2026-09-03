# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportArgumentType=false
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import cvxpy as cp
import numpy as np

from fpe.kernel.errors import SolverFailure
from fpe.kernel.policy import StockTargetPolicy

_SOLVER_MAP = {"OSQP": cp.OSQP, "CLARABEL": cp.CLARABEL}


def _nearest_psd(matrix: np.ndarray) -> np.ndarray:
    symmetric = (matrix + matrix.T) / 2.0
    values, vectors = np.linalg.eigh(symmetric)
    clipped = np.clip(values, 1e-12, None)
    return (vectors * clipped) @ vectors.T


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


@dataclass(frozen=True)
class SolveOutcome:
    weights: np.ndarray
    status: str
    objective_value: float
    solver_name: str
    iterations: int | None
    dual_values: Mapping[str, Any]


def solve_stock_target(data: StockTargetProblemData, policy: StockTargetPolicy) -> SolveOutcome:
    """Long-only MVP: x >= 0 throughout (no short positions). Gross exposure
    therefore equals sum(x), so a single sum(x) <= max_total_allocation
    constraint stands in for a general gross-exposure cap. See
    implementation-plan.md W-P3-7 for the full target-state formulation this
    is a first version of; short positions, sector/style/beta constraints
    and lot-size rounding are explicitly out of scope for this MVP (the
    latter is SAA's execution-projection responsibility per ADR-0001).
    """
    n = len(data.symbols)
    if n == 0:
        raise SolverFailure("stock target problem has no symbols in its universe")

    factor_covariance = _nearest_psd(np.asarray(data.factor_covariance, dtype=float))

    x = cp.Variable(n, nonneg=True)
    u_plus = cp.Variable(n, nonneg=True)
    u_minus = cp.Variable(n, nonneg=True)

    factor_exposure = data.exposures.T @ x
    factor_risk = cp.quad_form(factor_exposure, cp.psd_wrap(factor_covariance))
    specific_risk = cp.sum(cp.multiply(data.specific_variance, cp.square(x)))
    risk = factor_risk + specific_risk

    turnover = u_plus + u_minus
    cost = (
        cp.sum(cp.multiply(data.linear_cost, turnover))
        + data.sell_tax * cp.sum(u_minus)
        + cp.sum(cp.multiply(data.quad_cost, cp.square(turnover)))
    )
    uncertainty_penalty = cp.sum(cp.multiply(data.composite_variance, cp.square(x)))

    objective = cp.Maximize(
        data.alpha @ x
        - (policy.risk_aversion / 2.0) * risk
        - cost
        - policy.uncertainty_penalty * uncertainty_penalty
        - policy.turnover_penalty * cp.sum(turnover)
    )

    constraints = [
        x == data.current + u_plus - u_minus,
        cp.sum(x) <= data.max_total_allocation,
        x <= data.caps,
        u_minus <= data.sellable,
        cp.sum(turnover) <= data.max_turnover,
        turnover <= data.participation_cap,
    ]
    not_buy = np.where(~data.buy_allowed)[0]
    if not_buy.size:
        constraints.append(u_plus[not_buy] == 0)
    not_sell = np.where(~data.sell_allowed)[0]
    if not_sell.size:
        constraints.append(u_minus[not_sell] == 0)

    problem = cp.Problem(objective, constraints)
    solver = _SOLVER_MAP.get(policy.solver.backend)
    if solver is None:
        raise SolverFailure(f"unsupported solver backend: {policy.solver.backend}")

    solve_kwargs: dict[str, Any] = {
        "solver": solver,
        "max_iter": policy.solver.max_iterations,
        "eps_abs": policy.solver.eps_abs,
        "eps_rel": policy.solver.eps_rel,
        "verbose": False,
    }
    if policy.solver.backend == "OSQP":
        solve_kwargs["adaptive_rho"] = False
    try:
        problem.solve(**solve_kwargs)
    except cp.error.SolverError as exc:
        raise SolverFailure(f"CVXPY solver raised: {exc}") from exc

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise SolverFailure(f"stock target solve failed with status {problem.status}")
    if x.value is None:
        raise SolverFailure("solver reported success but returned no solution")

    return SolveOutcome(
        weights=np.asarray(x.value, dtype=float),
        status=str(problem.status),
        objective_value=float(problem.value),
        solver_name=policy.solver.backend,
        iterations=getattr(problem.solver_stats, "num_iters", None),
        dual_values={
            constraint_name: constraint.dual_value
            for constraint_name, constraint in zip(
                ("current_link", "total_allocation", "caps", "sellable", "turnover", "participation"),
                constraints[:6],
            )
            if constraint.dual_value is not None
        },
    )
