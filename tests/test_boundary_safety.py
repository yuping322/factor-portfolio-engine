from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from fpe.kernel.contracts import DecisionLevel
from fpe.kernel.contracts.portfolio import Holding, PendingOrder, PortfolioState
from fpe.kernel.errors import ContractError, SolverFailure
from fpe.kernel.policy import StockTargetPolicy, StockTargetSolverPolicy
from fpe.packs.stock_target_v1.solver import StockTargetProblemData, solve_stock_target


def _make_base_data(n: int = 10, k: int = 3, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "symbols": tuple(f"SYM_{i:04d}" for i in range(n)),
        "alpha": rng.normal(0.005, 0.01, size=n),
        "composite_variance": np.full(n, 0.0004),
        "current": np.zeros(n),
        "sellable": np.zeros(n),
        "caps": np.full(n, min(1.0, max(0.1, 5.0 / max(n, 1)))),
        "buy_allowed": np.ones(n, dtype=bool),
        "sell_allowed": np.ones(n, dtype=bool),
        "participation_cap": np.full(n, 0.2),
        "exposures": rng.normal(0.0, 1.0, size=(n, k)),
        "factor_covariance": np.eye(k) * 0.01,
        "specific_variance": np.full(n, 0.04),
        "linear_cost": np.full(n, 0.0005),
        "sell_tax": 0.001,
        "quad_cost": np.full(n, 0.01),
        "max_total_allocation": 1.0,
        "max_turnover": 2.0,
    }


def _make_policy(backend: str = "CLARABEL") -> StockTargetPolicy:
    return StockTargetPolicy(
        schema_version="stock_target_policy/1.0",
        decision_level=DecisionLevel.STOCK_TARGET,
        decision_horizon_days=5,
        risk_aversion=2.0,
        uncertainty_penalty=1.0,
        turnover_penalty=0.0,
        correlation_inflation=1.0,
        min_cash=0.0,
        default_max_position_weight=0.10,
        horizon_merge_mode="DECAY_WEIGHTED",
        solver=StockTargetSolverPolicy(backend=backend, max_iterations=10000, eps_abs=1e-7, eps_rel=1e-7),
    )


def test_nan_alpha_raises_solver_failure_not_value_error() -> None:
    d = _make_base_data(n=5)
    d["alpha"][2] = np.nan
    with pytest.raises(SolverFailure, match="non-finite"):
        solve_stock_target(StockTargetProblemData(**d), _make_policy())


def test_inf_quad_cost_raises_solver_failure_not_value_error() -> None:
    d = _make_base_data(n=5)
    d["quad_cost"][1] = np.inf
    with pytest.raises(SolverFailure, match="non-finite"):
        solve_stock_target(StockTargetProblemData(**d), _make_policy())


def test_t1_frozen_holding_exceeding_cap_fails_cleanly() -> None:
    d = _make_base_data(n=5)
    d["current"] = np.array([0.15, 0.0, 0.0, 0.0, 0.0])
    d["sellable"] = np.zeros(5)
    d["caps"] = np.array([0.10, 0.20, 0.20, 0.20, 0.20])
    with pytest.raises(SolverFailure, match="infeasible"):
        solve_stock_target(StockTargetProblemData(**d), _make_policy())


def test_pending_buy_on_unheld_symbol_valued_via_reference_price() -> None:
    now = datetime(2026, 9, 1, 9, 30, tzinfo=timezone.utc)
    ps = PortfolioState(
        as_of=now,
        known_at=now,
        nav=1_000_000.0,
        cash=500_000.0,
        holdings={"600519.SH": Holding("600519.SH", 100.0, 100.0, 1500.0)},
        pending_orders=(PendingOrder("000001.SZ", "BUY", 1000.0, reference_price=12.5),),
    )
    assert ps.effective_weight("000001.SZ") == pytest.approx(0.0125)


def test_pending_buy_on_unheld_symbol_valued_via_mark_prices() -> None:
    now = datetime(2026, 9, 1, 9, 30, tzinfo=timezone.utc)
    ps = PortfolioState(
        as_of=now,
        known_at=now,
        nav=1_000_000.0,
        cash=500_000.0,
        holdings={},
        pending_orders=(PendingOrder("000001.SZ", "BUY", 2000.0),),
        mark_prices={"000001.SZ": 10.0},
    )
    assert ps.effective_weight("000001.SZ") == pytest.approx(0.02)


def test_pending_buy_on_unheld_symbol_still_fails_closed_without_any_price() -> None:
    now = datetime(2026, 9, 1, 9, 30, tzinfo=timezone.utc)
    ps = PortfolioState(
        as_of=now,
        known_at=now,
        nav=1_000_000.0,
        cash=500_000.0,
        holdings={},
        pending_orders=(PendingOrder("000001.SZ", "BUY", 1000.0),),
    )
    with pytest.raises(ContractError, match="no price"):
        ps.effective_weight("000001.SZ")


def test_indefinite_cov_and_zero_specific_variance_converges() -> None:
    d = _make_base_data(n=10, k=3)
    d["factor_covariance"] = np.array([[0.01, 0.05, 0.0], [0.05, 0.01, 0.0], [0.0, 0.0, -0.02]])
    d["specific_variance"] = np.zeros(10)
    out = solve_stock_target(StockTargetProblemData(**d), _make_policy())
    assert np.isfinite(out.weights).all()


def test_barra_normalized_style_all_cash_boundary() -> None:
    d = _make_base_data(n=20, k=3)
    d["alpha"] = np.full(20, -0.02)
    rng = np.random.default_rng(7)
    d["style_matrix"] = rng.normal(0.0, 1.0, size=(20, 4))
    d["style_limit"] = 0.3
    d["style_normalize_by_invested"] = True
    out = solve_stock_target(StockTargetProblemData(**d), _make_policy())
    assert float(np.sum(out.weights)) < 1e-6


def test_contradictory_sector_bounds_fails_cleanly() -> None:
    d = _make_base_data(n=10, k=3)
    sec = np.zeros((2, 10))
    sec[0, :5] = 1.0
    sec[1, 5:] = 1.0
    d["sector_matrix"] = sec
    d["benchmark_weights"] = np.full(10, 0.1)
    d["max_sector_weight"] = 0.30
    d["max_sector_dev"] = 0.10
    with pytest.raises(SolverFailure, match="infeasible"):
        solve_stock_target(StockTargetProblemData(**d), _make_policy())
