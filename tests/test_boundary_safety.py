from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from fpe.core.contracts import DecisionLevel
from fpe.core.contracts.portfolio import Holding, PendingOrder, PortfolioState
from fpe.core.errors import ContractError, SolverFailure
from fpe.core.policy import StockTargetPolicy, StockTargetSolverPolicy
from fpe.live.solver import StockTargetProblemData, solve_stock_target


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


def test_solver_rejects_nan_in_sector_and_style_matrices() -> None:
    d_sec = _make_base_data(n=10, k=3)
    sec = np.zeros((2, 10))
    sec[0, 0] = np.nan
    d_sec["sector_matrix"] = sec
    with pytest.raises(SolverFailure, match="non-finite"):
        solve_stock_target(StockTargetProblemData(**d_sec), _make_policy())

    d_sty = _make_base_data(n=10, k=3)
    sty = np.zeros((10, 2))
    sty[1, 0] = np.inf
    d_sty["style_matrix"] = sty
    d_sty["style_limit"] = 0.5
    with pytest.raises(SolverFailure, match="non-finite"):
        solve_stock_target(StockTargetProblemData(**d_sty), _make_policy())


def test_portfolio_multiplier_and_short_weights() -> None:
    now = datetime(2026, 6, 1, 9, 30, tzinfo=timezone.utc)
    h_long = Holding(
        symbol="IF2606",
        quantity=2.0,
        sellable_quantity=1.0,
        price=4000.0,
        asset_class="FUTURES",
        multiplier=300.0,
    )
    h_short = Holding(
        symbol="IC2606",
        quantity=-1.0,
        sellable_quantity=0.0,
        price=5000.0,
        asset_class="FUTURES",
        multiplier=200.0,
        allow_short=True,
    )
    ps = PortfolioState(
        as_of=now,
        known_at=now,
        nav=10_000_000.0,
        cash=8_000_000.0,
        holdings={"IF2606": h_long, "IC2606": h_short},
        pending_orders=(PendingOrder(symbol="IF2606", side="BUY", remaining_quantity=1.0),),
    )
    assert ps.actual_weight("IF2606") == pytest.approx(2.0 * 4000.0 * 300.0 / 10_000_000.0)
    assert ps.sellable_weight("IF2606") == pytest.approx(1.0 * 4000.0 * 300.0 / 10_000_000.0)
    assert ps.frozen_weight("IF2606") == pytest.approx(1.0 * 4000.0 * 300.0 / 10_000_000.0)
    assert ps.effective_weight("IF2606") == pytest.approx(3.0 * 4000.0 * 300.0 / 10_000_000.0)
    assert ps.actual_weight("IC2606") == pytest.approx(-1.0 * 5000.0 * 200.0 / 10_000_000.0)


def test_pending_orders_multi_order_vwap_valuation() -> None:
    now = datetime(2026, 6, 1, 9, 30, tzinfo=timezone.utc)
    ps = PortfolioState(
        as_of=now,
        known_at=now,
        nav=100_000.0,
        cash=100_000.0,
        holdings={},
        pending_orders=(
            PendingOrder(symbol="000001.SZ", side="BUY", remaining_quantity=100.0, reference_price=10.0),
            PendingOrder(symbol="000001.SZ", side="BUY", remaining_quantity=300.0, reference_price=14.0),
        ),
    )
    # VWAP = (100*10 + 300*14) / 400 = 13.0; total qty = 400 => notional = 5200 => weight = 0.052
    assert ps.effective_weight("000001.SZ") == pytest.approx(0.052)


def test_contracts_reject_nan_inf_and_invalid_v2_bounds() -> None:
    from fpe.core.contracts.alpha import AlphaRow, Horizon
    from fpe.core.contracts.cost import CostModelSnapshot, SymbolCostParams
    from fpe.core.contracts.execution import ExecutionEvent, ExecutionEventType
    from fpe.core.contracts.restrictions import SymbolRestriction, TradingRestrictions
    from fpe.core.contracts.risk import RiskModelSnapshot
    from fpe.core.contracts.strategy import ApprovedBounds, ThresholdCondition

    now = datetime(2026, 6, 1, 9, 30, tzinfo=timezone.utc)
    with pytest.raises(ContractError):
        Holding(symbol="A", quantity=10.0, sellable_quantity=10.0, price=float("nan"))
    with pytest.raises(ContractError):
        Holding(symbol="A", quantity=10.0, sellable_quantity=10.0, price=10.0, multiplier=float("inf"))
    with pytest.raises(ContractError):
        PendingOrder(symbol="A", side="BUY", remaining_quantity=float("nan"))
    with pytest.raises(ContractError):
        PortfolioState(as_of=now, known_at=now, nav=float("nan"), cash=0.0)
    with pytest.raises(ContractError):
        PortfolioState(as_of=now, known_at=now, nav=100.0, cash=0.0, mark_prices={"A": float("nan")})
    with pytest.raises(ContractError):
        PortfolioState(as_of=now, known_at=now, nav=100.0, cash=0.0, mark_prices={"A": -1.0})
    with pytest.raises(ContractError):
        ApprovedBounds(max_gross_capacity=-10.0)
    with pytest.raises(ContractError):
        ApprovedBounds(max_gross_capacity=float("nan"))
    with pytest.raises(ContractError):
        ThresholdCondition(metric="dd", operator="gt", threshold=float("nan"), action="ZERO")
    with pytest.raises(ContractError):
        SymbolRestriction(symbol="A", lot_size=0.0)
    with pytest.raises(ContractError):
        SymbolRestriction(symbol="A", borrow_rate_annual=-0.01)
    with pytest.raises(ContractError):
        SymbolRestriction(symbol="A", lot_size=float("nan"))
    with pytest.raises(ContractError):
        TradingRestrictions(as_of=now, known_at=now, max_gross=float("inf"))
    with pytest.raises(ContractError):
        SymbolCostParams(
            spread_bps=float("nan"), impact_coefficient=0.1, daily_volatility=0.02, adv_currency=1e6
        )
    with pytest.raises(ContractError):
        CostModelSnapshot(as_of=now, known_at=now, commission_rate=float("nan"), sell_tax_rate=0.0)
    with pytest.raises(ContractError):
        AlphaRow(
            strategy_id="s1",
            strategy_version="1.0",
            model_sha256="abc",
            symbol="A",
            horizon=Horizon.D5,
            expected_return=float("nan"),
            forecast_std=0.01,
            confidence=0.5,
            decay_half_life_days=5.0,
            max_position_weight=0.1,
            max_adv_fraction=0.1,
            as_of=now,
            known_at=now,
        )
    with pytest.raises(ContractError):
        RiskModelSnapshot(
            as_of=now,
            known_at=now,
            symbols=("A", "B"),
            factor_names=("f1", "f2"),
            factor_categories=("style",),
            exposures=np.zeros((2, 2)),
            factor_covariance=np.eye(2),
            specific_variance=np.array([0.01, 0.01]),
        )
    with pytest.raises(ContractError):
        RiskModelSnapshot(
            as_of=now,
            known_at=now,
            symbols=("A", "B"),
            factor_names=("f1",),
            exposures=np.array([[np.nan], [0.0]]),
            factor_covariance=np.eye(1),
            specific_variance=np.array([0.01, 0.01]),
        )
    with pytest.raises(ContractError):
        ExecutionEvent(
            event_id="e1",
            order_id="o1",
            portfolio_release_id="r1",
            symbol="A",
            side="BUY",
            event_type=ExecutionEventType.FILLED,
            quantity=10.0,
            price=10.0,
            timestamp=now,
            arrival_price=-1.0,
        )
    with pytest.raises(ContractError):
        ExecutionEvent(
            event_id="e1",
            order_id="o1",
            portfolio_release_id="r1",
            symbol="A",
            side="BUY",
            event_type=ExecutionEventType.FILLED,
            quantity=10.0,
            price=10.0,
            timestamp=now,
            fees=-5.0,
        )


def test_zero_factor_diagonal_risk_model_converges() -> None:
    d = _make_base_data(n=5, k=0)
    out = solve_stock_target(StockTargetProblemData(**d), _make_policy())
    assert np.isfinite(out.weights).all()
    assert out.status in ("optimal", "optimal_inaccurate")


def test_negative_variance_or_quad_cost_raises_solver_failure_not_dcp_error() -> None:
    d_var = _make_base_data(n=5, k=2)
    d_var["specific_variance"] = np.full(5, -0.01)
    with pytest.raises(SolverFailure, match="negative value"):
        solve_stock_target(StockTargetProblemData(**d_var), _make_policy())

    d_quad = _make_base_data(n=5, k=2)
    d_quad["quad_cost"] = np.full(5, -0.01)
    with pytest.raises(SolverFailure, match="negative value"):
        solve_stock_target(StockTargetProblemData(**d_quad), _make_policy())


def test_run_writer_rejects_non_finite_json(tmp_path: Path) -> None:
    from fpe.core.artifacts import LocalRunStore

    store = LocalRunStore(tmp_path / "runs")
    writer = store.start("run_nan_check")
    try:
        with pytest.raises(ValueError):
            writer.write_json("bad.json", {"x": float("nan")})
    finally:
        writer.abort()


def test_empty_alpha_parquet_header_raises_data_blocked(tmp_path: Path) -> None:
    import pandas as pd

    from fpe.core.errors import DataBlocked
    from fpe.core.provider_base import InputRef
    from fpe.live.providers.alpha_parquet import AlphaSnapshotProvider

    empty_pq = tmp_path / "empty_alpha.parquet"
    pd.DataFrame(
        {"as_of": pd.Series(dtype="datetime64[ns, UTC]"), "known_at": pd.Series(dtype="datetime64[ns, UTC]")}
    ).to_parquet(empty_pq)
    with pytest.raises(DataBlocked, match="no rows"):
        AlphaSnapshotProvider().header(
            InputRef(
                name="a",
                kind="alpha_snapshot",
                provider_id="fpe.providers.alpha.parquet_long",
                paths={"primary": empty_pq},
            ),
            None,  # type: ignore[arg-type]
            None,
        )


def test_execution_slippage_arrival_fallback_and_nan_guard() -> None:
    from fpe.core.contracts.execution import ExecutionEvent, ExecutionEventType
    from fpe.live.execution.slippage import compute_slippage

    now = datetime(2026, 6, 1, 9, 30, tzinfo=timezone.utc)
    ev_fallback = ExecutionEvent(
        event_id="e1",
        order_id="o1",
        portfolio_release_id="r1",
        symbol="000001.SZ",
        side="BUY",
        event_type=ExecutionEventType.FILLED,
        quantity=100.0,
        price=10.1,
        timestamp=now,
        arrival_price=10.0,
    )
    ev_nan = ExecutionEvent(
        event_id="e2",
        order_id="o2",
        portfolio_release_id="r1",
        symbol="000002.SZ",
        side="BUY",
        event_type=ExecutionEventType.FILLED,
        quantity=100.0,
        price=20.0,
        timestamp=now,
    )
    obs = compute_slippage((ev_fallback, ev_nan), {"000002.SZ": float("nan")})
    assert len(obs) == 1
    assert obs[0].symbol == "000001.SZ"
    assert obs[0].slippage_bps == pytest.approx(100.0)


def test_reconcile_layers_rejects_nan_weight() -> None:
    from fpe.live.execution.reconciliation import reconcile_layers

    with pytest.raises(ContractError, match="non-finite"):
        reconcile_layers(
            target={"A": 0.1},
            feasible={"A": float("nan")},
            filled={"A": 0.1},
            actual={"A": 0.1},
        )
