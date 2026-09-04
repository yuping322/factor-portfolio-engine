"""W-T-3 optimizer property tests for the STOCK_TARGET solver: the
properties implementation-plan.md section 10 calls out (no NaN/Inf, zero
Alpha implies near-zero trading, higher cost implies no more turnover,
higher uncertainty implies no more risk, order invariance), run against the
real CVXPY/OSQP solver rather than a fake."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from fpe.kernel.policy import compile_stock_target_policy
from fpe.packs.stock_target_v1.solver import StockTargetProblemData, solve_stock_target

N = 6


def _base_data(rng: np.random.Generator, **overrides: Any) -> StockTargetProblemData:
    n_factors = 2
    exposures = rng.normal(0.5, 0.2, size=(N, n_factors))
    raw = rng.normal(0.0, 0.01, size=(n_factors, n_factors))
    factor_covariance = raw @ raw.T + np.eye(n_factors) * 0.02
    values: dict[str, Any] = dict(
        symbols=tuple(f"S{i}" for i in range(N)),
        alpha=rng.uniform(-0.01, 0.02, size=N),
        composite_variance=rng.uniform(0.0001, 0.0005, size=N),
        current=np.zeros(N),
        sellable=np.zeros(N),
        caps=np.full(N, 0.15),
        buy_allowed=np.ones(N, dtype=bool),
        sell_allowed=np.ones(N, dtype=bool),
        participation_cap=np.full(N, 0.1),
        exposures=exposures,
        factor_covariance=factor_covariance,
        specific_variance=rng.uniform(0.0003, 0.0008, size=N),
        linear_cost=np.full(N, 0.001),
        sell_tax=0.001,
        quad_cost=np.full(N, 0.01),
        max_total_allocation=0.8,
        max_turnover=1.0,
    )
    values.update(overrides)
    return StockTargetProblemData(**values)


def _policy(**overrides):
    raw = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": "STOCK_TARGET",
        "objective": {"risk_aversion": 4.0, "uncertainty_penalty": 1.0, "turnover_penalty": 0.0},
        "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.15},
        "solver": {"backend": "OSQP", "max_iterations": 20000, "eps_abs": 1e-6, "eps_rel": 1e-6},
    }
    raw.update(overrides)
    return compile_stock_target_policy(raw)


def test_solution_has_no_nan_or_inf() -> None:
    rng = np.random.default_rng(0)
    outcome = solve_stock_target(_base_data(rng), _policy())
    assert np.isfinite(outcome.weights).all()


def test_weights_respect_bounds() -> None:
    rng = np.random.default_rng(1)
    data = _base_data(rng)
    outcome = solve_stock_target(data, _policy())
    assert (outcome.weights >= -1e-6).all()
    assert (outcome.weights <= data.caps + 1e-6).all()


def test_zero_alpha_produces_near_zero_positions() -> None:
    rng = np.random.default_rng(2)
    data = _base_data(rng, alpha=np.zeros(N))
    outcome = solve_stock_target(data, _policy())
    assert np.allclose(outcome.weights, 0.0, atol=1e-4)


def test_higher_cost_does_not_increase_turnover() -> None:
    rng = np.random.default_rng(3)
    base = _base_data(rng)
    low_cost = solve_stock_target(base, _policy())
    high_cost_data = StockTargetProblemData(
        **{**base.__dict__, "linear_cost": base.linear_cost * 20, "quad_cost": base.quad_cost * 20}
    )
    high_cost = solve_stock_target(high_cost_data, _policy())
    low_turnover = float(np.abs(low_cost.weights - base.current).sum())
    high_turnover = float(np.abs(high_cost.weights - base.current).sum())
    assert high_turnover <= low_turnover + 1e-4


def test_higher_uncertainty_penalty_does_not_increase_risk_taking() -> None:
    rng = np.random.default_rng(4)
    data = _base_data(rng)
    low = solve_stock_target(
        data, _policy(objective={"risk_aversion": 4.0, "uncertainty_penalty": 0.0, "turnover_penalty": 0.0})
    )
    high = solve_stock_target(
        data, _policy(objective={"risk_aversion": 4.0, "uncertainty_penalty": 50.0, "turnover_penalty": 0.0})
    )
    assert float(np.abs(high.weights).sum()) <= float(np.abs(low.weights).sum()) + 1e-4


def test_symbol_order_invariance() -> None:
    rng = np.random.default_rng(5)
    data = _base_data(rng)
    outcome = solve_stock_target(data, _policy())

    permutation = np.array([3, 1, 4, 0, 5, 2])
    permuted = StockTargetProblemData(
        symbols=tuple(data.symbols[i] for i in permutation),
        alpha=data.alpha[permutation],
        composite_variance=data.composite_variance[permutation],
        current=data.current[permutation],
        sellable=data.sellable[permutation],
        caps=data.caps[permutation],
        buy_allowed=data.buy_allowed[permutation],
        sell_allowed=data.sell_allowed[permutation],
        participation_cap=data.participation_cap[permutation],
        exposures=data.exposures[permutation, :],
        factor_covariance=data.factor_covariance,
        specific_variance=data.specific_variance[permutation],
        linear_cost=data.linear_cost[permutation],
        sell_tax=data.sell_tax,
        quad_cost=data.quad_cost[permutation],
        max_total_allocation=data.max_total_allocation,
        max_turnover=data.max_turnover,
    )
    permuted_outcome = solve_stock_target(permuted, _policy())

    for i, symbol in enumerate(permuted.symbols):
        original_index = data.symbols.index(symbol)
        assert permuted_outcome.weights[i] == pytest.approx(outcome.weights[original_index], abs=1e-4)


def test_infeasible_universe_raises_solver_failure() -> None:
    from fpe.kernel.errors import SolverFailure

    with pytest.raises(SolverFailure):
        solve_stock_target(_base_data(np.random.default_rng(6), symbols=()), _policy())
