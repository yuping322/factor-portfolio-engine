from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from unittest.mock import patch

import numpy as np
import pytest

from fpe.kernel.contracts import DecisionLevel, RunContext
from fpe.kernel.contracts.cost import CostModelSnapshot, SymbolCostParams
from fpe.kernel.contracts.portfolio import Holding, PortfolioState
from fpe.kernel.contracts.restrictions import TradingRestrictions
from fpe.kernel.contracts.risk import RiskModelSnapshot
from fpe.kernel.errors import SolverFailure
from fpe.kernel.policy import StockTargetPolicy, StockTargetSolverPolicy
from fpe.kernel.registry import CapabilityManifest, CapabilityRegistry
from fpe.kernel.temporal import SnapshotHeader
from fpe.packs.stock_target_v1.model import _build_problem_data
from fpe.packs.stock_target_v1.solver import StockTargetProblemData, solve_stock_target
from fpe.providers import base as providers_base
from fpe.providers.base import InputKind, InputRef


def _clarabel_policy(max_iterations: int = 200) -> StockTargetPolicy:
    return StockTargetPolicy(
        schema_version="stock_target_policy/1.0",
        decision_level=DecisionLevel.STOCK_TARGET,
        decision_horizon_days=5,
        risk_aversion=1.0,
        uncertainty_penalty=1.0,
        turnover_penalty=0.0,
        correlation_inflation=1.0,
        min_cash=0.0,
        default_max_position_weight=0.5,
        horizon_merge_mode="single",
        solver=StockTargetSolverPolicy(backend="CLARABEL", max_iterations=max_iterations, eps_abs=1e-7, eps_rel=1e-7),
    )


def _osqp_policy() -> StockTargetPolicy:
    return StockTargetPolicy(
        schema_version="stock_target_policy/1.0",
        decision_level=DecisionLevel.STOCK_TARGET,
        decision_horizon_days=5,
        risk_aversion=1.0,
        uncertainty_penalty=1.0,
        turnover_penalty=0.0,
        correlation_inflation=1.0,
        min_cash=0.0,
        default_max_position_weight=0.5,
        horizon_merge_mode="single",
        solver=StockTargetSolverPolicy(backend="OSQP", max_iterations=20000),
    )


def _make_problem(n: int = 8, k: int = 3, **overrides: Any) -> StockTargetProblemData:
    rng = np.random.default_rng(42)
    base: dict[str, Any] = {
        "symbols": tuple(f"S{i:04d}" for i in range(n)),
        "alpha": rng.uniform(0.002, 0.025, size=n),
        "composite_variance": np.full(n, 0.0004),
        "current": np.zeros(n),
        "sellable": np.zeros(n),
        "caps": np.full(n, min(0.5, 4.0 / max(n, 1))),
        "participation_cap": np.full(n, 0.5),
        "buy_allowed": np.ones(n, dtype=bool),
        "sell_allowed": np.ones(n, dtype=bool),
        "exposures": rng.normal(0.0, 0.5, size=(n, k)),
        "factor_covariance": np.eye(k) * 0.01,
        "specific_variance": np.full(n, 0.04),
        "linear_cost": np.full(n, 0.0005),
        "sell_tax": 0.001,
        "quad_cost": np.full(n, 0.005),
        "max_total_allocation": 1.0,
        "max_turnover": 1.0,
    }
    base.update(overrides)
    return StockTargetProblemData(**base)


def test_power_cone_three_halves_converges_and_is_monotone() -> None:
    policy = _clarabel_policy()
    low_impact = solve_stock_target(_make_problem(quad_cost=np.full(8, 0.002), impact_exponent=1.5), policy)
    high_impact = solve_stock_target(_make_problem(quad_cost=np.full(8, 0.05), impact_exponent=1.5), policy)
    assert np.isfinite(low_impact.weights).all()
    assert np.isfinite(high_impact.weights).all()
    assert low_impact.status in ("optimal", "optimal_inaccurate")
    assert high_impact.status in ("optimal", "optimal_inaccurate")
    assert float(np.sum(high_impact.weights)) < float(np.sum(low_impact.weights))


def test_heterogeneous_impact_exponents_solve_cleanly() -> None:
    exps = np.array([1.5, 1.5, 2.0, 2.0, 1.0, 1.5, 2.0, 1.0])
    out = solve_stock_target(_make_problem(n=8, impact_exponent=exps), _clarabel_policy())
    assert np.isfinite(out.weights).all()
    assert out.status in ("optimal", "optimal_inaccurate")


def test_power_cone_with_osqp_fails_closed() -> None:
    with pytest.raises(SolverFailure, match="conic solver backend"):
        solve_stock_target(_make_problem(impact_exponent=1.5), _osqp_policy())


def test_invalid_impact_exponent_and_buy_tax_fail_closed() -> None:
    policy = _clarabel_policy()
    with pytest.raises(SolverFailure, match="impact_exponent"):
        solve_stock_target(_make_problem(impact_exponent=0.8), policy)
    with pytest.raises(SolverFailure, match="impact_exponent"):
        solve_stock_target(_make_problem(impact_exponent=float("nan")), policy)
    with pytest.raises(SolverFailure, match="impact_exponent"):
        solve_stock_target(_make_problem(impact_exponent=np.array([1.5, 2.0])), policy)
    with pytest.raises(SolverFailure, match="tax rates"):
        solve_stock_target(_make_problem(buy_tax=-0.001), policy)
    with pytest.raises(SolverFailure, match="non-finite scalar"):
        solve_stock_target(_make_problem(buy_tax=float("nan")), policy)


def test_buy_tax_reduces_buy_turnover() -> None:
    policy = _clarabel_policy()
    no_tax = solve_stock_target(_make_problem(buy_tax=0.0), policy)
    with_tax = solve_stock_target(_make_problem(buy_tax=0.015), policy)
    assert float(np.sum(with_tax.weights)) < float(np.sum(no_tax.weights))


def test_build_problem_data_scales_power_cone_and_propagates_buy_tax() -> None:
    now = datetime(2026, 6, 1, 9, 30, tzinfo=timezone.utc)
    universe = ("A", "B")
    ps = PortfolioState(
        as_of=now,
        known_at=now,
        nav=10_000_000.0,
        cash=10_000_000.0,
        holdings={"A": Holding(symbol="A", quantity=0.0, sellable_quantity=0.0, price=10.0)},
    )
    risk = RiskModelSnapshot(
        as_of=now,
        known_at=now,
        symbols=universe,
        factor_names=("f1",),
        exposures=np.array([[0.5], [-0.5]]),
        factor_covariance=np.array([[0.01]]),
        specific_variance=np.array([0.04, 0.04]),
        covered_symbols=universe,
    )
    cost = CostModelSnapshot(
        as_of=now,
        known_at=now,
        commission_rate=0.0003,
        sell_tax_rate=0.0005,
        buy_tax_rate=0.0002,
        default_params=SymbolCostParams(
            spread_bps=4.0,
            impact_coefficient=0.2,
            daily_volatility=0.02,
            adv_currency=2_500_000.0,  # nav / adv = 4.0 => sqrt(4.0) = 2.0
            impact_exponent=1.5,
        ),
    )
    restrictions = TradingRestrictions(as_of=now, known_at=now)
    prob = _build_problem_data(
        universe=universe,
        composite_rows={},
        portfolio_state=ps,
        risk_model=risk,
        cost_model=cost,
        restrictions=restrictions,
        policy=_clarabel_policy(),
    )
    assert prob.buy_tax == pytest.approx(0.0002)
    assert np.allclose(prob.impact_exponent, np.array([1.5, 1.5]))
    # 0.2 * 0.02 * (10_000_000 / 2_500_000) ** 0.5 = 0.004 * 2.0 = 0.008
    assert np.allclose(prob.quad_cost, np.array([0.008, 0.008]))


def test_power_cone_n500_scale_converges_with_clarabel() -> None:
    prob = _make_problem(n=500, k=10, impact_exponent=1.5, quad_cost=np.full(500, 0.005))
    out = solve_stock_target(prob, _clarabel_policy(max_iterations=200))
    assert out.status in ("optimal", "optimal_inaccurate")
    assert np.isfinite(out.weights).all()
    assert float(np.sum(out.weights)) <= 1.0 + 1e-5


def test_entry_points_dynamic_plugin_discovery_for_models_and_providers() -> None:
    manifest = CapabilityManifest(
        plugin_id="ext.third_party.model",
        plugin_version="2.0.0",
        spi_version="2.0",
        capability="DECISION_MODEL",
        deterministic=True,
        decision_level=DecisionLevel.STOCK_TARGET,
    )
    reg = CapabilityRegistry()
    with patch("fpe.spi.discovery.discover_plugins", return_value={"ext_model": lambda: (manifest, object)}):
        assert reg.load_entry_points("models") == 1
        assert reg.load_entry_points("models") == 0  # idempotent on duplicate
    resolved_manifest, _ = reg.resolve(DecisionLevel.STOCK_TARGET, "ext.third_party.model", "2.0.0")
    assert resolved_manifest == manifest

    class _DummyProvider:
        provider_id = "ext.third_party.provider"
        provider_version = "2.0.0"
        kind = InputKind.ALPHA_SNAPSHOT

        def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
            raise NotImplementedError

        def load(self, ref: InputRef, context: RunContext, policy: Any) -> Any:
            return None

        def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
            return {}

        def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
            return {}

    prev_frozen = providers_base._FROZEN
    providers_base._FROZEN = False
    try:
        with patch("fpe.spi.discovery.discover_plugins", return_value={"ext_prov": _DummyProvider}):
            assert providers_base.load_provider_entry_points() == 1
            assert providers_base.load_provider_entry_points() == 0
            assert providers_base.resolve_provider("ext.third_party.provider").provider_version == "2.0.0"
    finally:
        providers_base._PROVIDERS.pop("ext.third_party.provider", None)
        providers_base._FROZEN = prev_frozen
