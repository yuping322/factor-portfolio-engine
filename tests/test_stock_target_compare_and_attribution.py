from __future__ import annotations

import numpy as np

from fpe.application.compare import compare_stock_target_baselines
from fpe.audit.attribution import decompose_stock_target_objective
from fpe.kernel.policy import compile_stock_target_policy
from fpe.packs.stock_target_v1.solver import StockTargetProblemData, solve_stock_target

N = 4


def _data() -> StockTargetProblemData:
    rng = np.random.default_rng(42)
    exposures = rng.normal(0.5, 0.2, size=(N, 2))
    raw = rng.normal(0.0, 0.01, size=(2, 2))
    factor_covariance = raw @ raw.T + np.eye(2) * 0.02
    return StockTargetProblemData(
        symbols=tuple(f"S{i}" for i in range(N)),
        alpha=np.array([0.02, -0.01, 0.015, 0.0]),
        composite_variance=np.full(N, 0.0002),
        current=np.zeros(N),
        sellable=np.zeros(N),
        caps=np.full(N, 0.2),
        buy_allowed=np.ones(N, dtype=bool),
        sell_allowed=np.ones(N, dtype=bool),
        participation_cap=np.full(N, 0.1),
        exposures=exposures,
        factor_covariance=factor_covariance,
        specific_variance=np.full(N, 0.0005),
        linear_cost=np.full(N, 0.001),
        sell_tax=0.001,
        quad_cost=np.full(N, 0.01),
        max_total_allocation=0.6,
        max_turnover=1.0,
    )


def _policy():
    return compile_stock_target_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "objective": {"risk_aversion": 4.0, "uncertainty_penalty": 1.0, "turnover_penalty": 0.0},
            "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.2},
            "solver": {"backend": "OSQP", "max_iterations": 20000, "eps_abs": 1e-6, "eps_rel": 1e-6},
        }
    )


def test_baselines_include_solved_hold_cash_equal_weight() -> None:
    data = _data()
    outcome = solve_stock_target(data, _policy())
    baselines = compare_stock_target_baselines(data, outcome.weights)
    names = {b.name for b in baselines}
    assert names == {"SOLVED", "HOLD_CURRENT", "CASH", "EQUAL_WEIGHT"}


def test_cash_baseline_has_zero_alpha_risk_and_no_cost_from_empty_start() -> None:
    data = _data()
    baselines = compare_stock_target_baselines(data, np.zeros(N))
    cash = next(b for b in baselines if b.name == "CASH")
    assert cash.expected_alpha == 0.0
    assert cash.predicted_risk == 0.0
    assert cash.predicted_cost == 0.0


def test_solved_baseline_expected_alpha_matches_direct_computation() -> None:
    data = _data()
    outcome = solve_stock_target(data, _policy())
    baselines = compare_stock_target_baselines(data, outcome.weights)
    solved = next(b for b in baselines if b.name == "SOLVED")
    assert solved.expected_alpha == float(data.alpha @ outcome.weights)


def test_objective_decomposition_sums_close_to_objective_value() -> None:
    data = _data()
    policy = _policy()
    outcome = solve_stock_target(data, policy)
    decomposition = decompose_stock_target_objective(data, outcome.weights, policy)
    total = (
        decomposition["expected_alpha"]
        + decomposition["risk_penalty"]
        + decomposition["linear_cost"]
        + decomposition["sell_tax_cost"]
        + decomposition["quadratic_impact_cost"]
        + decomposition["uncertainty_penalty"]
        + decomposition["turnover_penalty"]
    )
    assert abs(total - outcome.objective_value) < 1e-3


def test_objective_decomposition_zero_weights_is_all_zero() -> None:
    data = _data()
    policy = _policy()
    decomposition = decompose_stock_target_objective(data, np.zeros(N), policy)
    assert decomposition["expected_alpha"] == 0.0
    assert decomposition["risk_penalty"] == 0.0
    assert decomposition["linear_cost"] == 0.0
