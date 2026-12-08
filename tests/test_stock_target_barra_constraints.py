"""Unit tests for hard industry/sector caps, Barra style factor exposure bounds,
and sparse-signal single-stock cash preservation in stock_target_v1."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from fpe.kernel.errors import AuditFailure, PolicyError, SolverFailure
from fpe.kernel.policy import compile_stock_target_policy
from fpe.packs.stock_target_v1.model import _self_audit
from fpe.packs.stock_target_v1.solver import StockTargetProblemData, solve_stock_target


def _policy(**constraint_overrides: Any):
    constraints = {"min_cash": 0.2, "default_max_position_weight": 0.05}
    constraints.update(constraint_overrides)
    return compile_stock_target_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "objective": {"risk_aversion": 4.0, "uncertainty_penalty": 0.5, "turnover_penalty": 0.0},
            "constraints": constraints,
            "solver": {"backend": "CLARABEL", "max_iterations": 20000, "eps_abs": 1e-7, "eps_rel": 1e-7},
        }
    )


def _problem(n: int = 30, seed: int = 42, **overrides: Any) -> StockTargetProblemData:
    rng = np.random.default_rng(seed)
    n_factors = 3
    exposures = rng.normal(0.0, 0.5, size=(n, n_factors))
    raw = rng.normal(0.0, 0.01, size=(n_factors, n_factors))
    factor_covariance = raw @ raw.T + np.eye(n_factors) * 0.01
    values: dict[str, Any] = dict(
        symbols=tuple(f"S{i:03d}" for i in range(n)),
        alpha=rng.uniform(0.005, 0.03, size=n),
        composite_variance=np.full(n, 0.0002),
        current=np.zeros(n),
        sellable=np.zeros(n),
        caps=np.full(n, 0.05),
        buy_allowed=np.ones(n, dtype=bool),
        sell_allowed=np.ones(n, dtype=bool),
        participation_cap=np.full(n, 0.05),
        exposures=exposures,
        factor_covariance=factor_covariance,
        specific_variance=np.full(n, 0.0004),
        linear_cost=np.full(n, 0.001),
        sell_tax=0.001,
        quad_cost=np.full(n, 0.005),
        max_total_allocation=0.80,
        max_turnover=1.0,
    )
    values.update(overrides)
    return StockTargetProblemData(**values)


def test_sparse_signal_preserves_cash_without_forcing_full_investment() -> None:
    """When only 4 out of 40 stocks carry positive alpha and each is capped at 1.5%,
    total allocation must not exceed 6% even though max_total_allocation is 80%."""
    n = 40
    alpha = np.zeros(n)
    alpha[:4] = 0.05
    data = _problem(
        n=n,
        alpha=alpha,
        caps=np.full(n, 0.015),
        participation_cap=np.full(n, 0.05),
        max_total_allocation=0.80,
    )
    outcome = solve_stock_target(data, _policy(default_max_position_weight=0.015))
    w = outcome.weights
    assert np.all(w >= -1e-6)
    assert np.all(w <= 0.015 + 1e-6)
    assert float(w.sum()) <= 4 * 0.015 + 1e-5
    assert float(w[4:].sum()) <= 1e-5
    # Cash preserved > 93%
    assert 1.0 - float(w.sum()) >= 0.93


def test_industry_max_weight_hard_constraint_strictly_enforced() -> None:
    """Strongly concentrated alpha in Sector 0 must be capped strictly at max_sector_weight."""
    n = 30
    # 3 sectors of 10 stocks each; Sector 0 has huge alpha
    sector_matrix = np.zeros((3, n))
    sector_matrix[0, :10] = 1.0
    sector_matrix[1, 10:20] = 1.0
    sector_matrix[2, 20:30] = 1.0

    alpha = np.full(n, 0.01)
    alpha[:10] = 0.10  # would absorb 0.50 without sector cap

    unconstrained = solve_stock_target(
        _problem(n=n, alpha=alpha, caps=np.full(n, 0.05), max_total_allocation=0.80),
        _policy(),
    )
    assert float((sector_matrix @ unconstrained.weights)[0]) > 0.25

    constrained_data = _problem(
        n=n,
        alpha=alpha,
        caps=np.full(n, 0.05),
        max_total_allocation=0.80,
        sector_matrix=sector_matrix,
        sector_names=("SW_Bank", "SW_Tech", "SW_Consumer"),
        max_sector_weight=0.10,
    )
    constrained = solve_stock_target(constrained_data, _policy())
    sec_w = sector_matrix @ constrained.weights
    assert np.all(sec_w <= 0.10 + 1e-6)
    assert sec_w[0] == pytest.approx(0.10, abs=1e-4)
    audit = _self_audit(constrained.weights, constrained_data, tolerance=1e-5)
    assert audit["status"] == "PASS"
    assert float(audit["max_sector_weight_realized"]) <= 0.10 + 1e-6


def test_industry_benchmark_deviation_bound_enforced() -> None:
    """|sector_matrix @ (x - b)| <= max_sector_dev holds for every sector."""
    n = 24
    sector_matrix = np.zeros((3, n))
    sector_matrix[0, :8] = 1.0
    sector_matrix[1, 8:16] = 1.0
    sector_matrix[2, 16:24] = 1.0

    benchmark = np.full(n, 0.75 / n)  # 0.25 per sector, total 0.75
    alpha = np.full(n, 0.01)
    alpha[:8] = 0.08
    alpha[16:24] = -0.02

    data = _problem(
        n=n,
        alpha=alpha,
        caps=np.full(n, 0.08),
        participation_cap=np.full(n, 0.08),
        max_total_allocation=0.80,
        sector_matrix=sector_matrix,
        sector_names=("S0", "S1", "S2"),
        max_sector_dev=0.05,
        benchmark_weights=benchmark,
    )
    outcome = solve_stock_target(data, _policy())
    active_sec = sector_matrix @ (outcome.weights - benchmark)
    assert np.all(np.abs(active_sec) <= 0.05 + 1e-6)
    audit = _self_audit(outcome.weights, data, tolerance=1e-5)
    assert audit["status"] == "PASS"
    assert float(audit["max_sector_deviation_realized"]) <= 0.05 + 1e-6


@pytest.mark.parametrize("backend", ["OSQP", "CLARABEL"])
def test_barra_style_exposure_bounds_with_and_without_benchmark(backend: str) -> None:
    """Barra style z-scores stay strictly within +-style_limit both relative to a
    benchmark and in absolute / invested-normalized mode."""
    n = 40
    rng = np.random.default_rng(7)
    style_names = ("Size", "Value", "Momentum", "Volatility", "Liquidity")
    style_matrix = rng.normal(0.0, 1.0, size=(n, len(style_names)))
    # Alpha strongly tilted to Size (+2) and Momentum (+2)
    alpha = 0.02 + 0.03 * style_matrix[:, 0] + 0.03 * style_matrix[:, 2]

    policy = compile_stock_target_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "objective": {"risk_aversion": 4.0, "uncertainty_penalty": 0.5, "turnover_penalty": 0.0},
            "constraints": {
                "min_cash": 0.30,
                "default_max_position_weight": 0.04,
                "style_exposure_limit": 0.5,
            },
            "solver": {"backend": backend, "max_iterations": 20000, "eps_abs": 1e-6, "eps_rel": 1e-6},
        }
    )

    # 1) Relative to benchmark b
    b = np.full(n, 0.70 / n)
    data_rel = _problem(
        n=n,
        alpha=alpha,
        caps=np.full(n, 0.04),
        max_total_allocation=0.70,
        style_matrix=style_matrix,
        style_names=style_names,
        benchmark_weights=b,
    )
    out_rel = solve_stock_target(data_rel, policy)
    active_style = style_matrix.T @ (out_rel.weights - b)
    assert np.all(np.abs(active_style) <= 0.5 + 1e-5)

    # 2) Absolute mode (b=None)
    data_abs = _problem(
        n=n,
        alpha=alpha,
        caps=np.full(n, 0.04),
        max_total_allocation=0.70,
        style_matrix=style_matrix,
        style_names=style_names,
        style_limit=0.25,
    )
    out_abs = solve_stock_target(data_abs, policy)
    abs_style = style_matrix.T @ out_abs.weights
    assert np.all(np.abs(abs_style) <= 0.25 + 1e-5)

    # 3) Invested-normalized mode (b=None, style_normalize_by_invested=True):
    # ensures weighted-average z-score of the invested book is within +-0.5 sigma
    data_norm = _problem(
        n=n,
        alpha=alpha,
        caps=np.full(n, 0.04),
        max_total_allocation=0.60,
        style_matrix=style_matrix,
        style_names=style_names,
        style_limit=0.5,
        style_normalize_by_invested=True,
    )
    out_norm = solve_stock_target(data_norm, policy)
    invested = float(out_norm.weights.sum())
    assert invested > 0.10
    norm_z = (style_matrix.T @ out_norm.weights) / invested
    assert np.all(np.abs(norm_z) <= 0.5 + 1e-4)
    audit = _self_audit(out_norm.weights, data_norm, tolerance=1e-4)
    assert audit["status"] == "PASS"


def test_combined_single_stock_sector_and_style_caps_all_hold() -> None:
    """Simultaneous single-stock <= 1.5%, industry <= 10%, and Barra style <= 0.5 sigma."""
    n = 120
    rng = np.random.default_rng(123)
    n_sectors = 12
    sector_matrix = np.zeros((n_sectors, n))
    for i in range(n):
        sector_matrix[i % n_sectors, i] = 1.0
    style_matrix = rng.normal(0.0, 1.0, size=(n, 5))
    # Bias alpha toward first 2 sectors and small/high-vol style
    alpha = rng.uniform(0.005, 0.025, size=n) + 0.02 * (style_matrix[:, 0] < -0.5)
    alpha[sector_matrix[0] > 0] += 0.04
    alpha[sector_matrix[1] > 0] += 0.03

    data = _problem(
        n=n,
        alpha=alpha,
        caps=np.full(n, 0.015),
        participation_cap=np.full(n, 0.05),
        max_total_allocation=0.65,
        sector_matrix=sector_matrix,
        max_sector_weight=0.10,
        style_matrix=style_matrix,
        style_limit=0.5,
        style_normalize_by_invested=True,
    )
    outcome = solve_stock_target(data, _policy(default_max_position_weight=0.015, min_cash=0.35))
    w = outcome.weights
    invested = float(w.sum())
    assert invested <= 0.65 + 1e-6
    assert float(w.max()) <= 0.015 + 1e-6
    assert float((sector_matrix @ w).max()) <= 0.10 + 1e-6
    assert float(np.abs((style_matrix.T @ w) / invested).max()) <= 0.50 + 1e-4


def test_validation_and_self_audit_catch_violations() -> None:
    with pytest.raises(PolicyError):
        _policy(max_sector_weight=1.5)
    with pytest.raises(PolicyError):
        _policy(max_sector_deviation=-0.1)
    with pytest.raises(PolicyError):
        _policy(style_exposure_limit=-0.5)

    n = 10
    sector_matrix = np.ones((1, n))
    with pytest.raises(SolverFailure, match="benchmark_weights"):
        solve_stock_target(
            _problem(n=n, sector_matrix=sector_matrix, max_sector_dev=0.05),
            _policy(),
        )

    data = _problem(
        n=n,
        sector_matrix=sector_matrix,
        sector_names=("OnlySector",),
        max_sector_weight=0.10,
        style_matrix=np.ones((n, 1)),
        style_names=("Size",),
        style_limit=0.20,
    )
    bad_weights = np.full(n, 0.04)  # sector sum = 0.40 > 0.10, style = 0.40 > 0.20
    with pytest.raises(AuditFailure) as exc_info:
        _self_audit(bad_weights, data, tolerance=1e-6)
    msg = str(exc_info.value)
    assert "SECTOR_CAP_EXCEEDED:OnlySector" in msg
    assert "STYLE_EXPOSURE_EXCEEDED:Size" in msg
