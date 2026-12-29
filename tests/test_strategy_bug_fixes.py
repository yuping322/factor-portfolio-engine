"""Regression tests for quant strategy, trading constraint, and audit bug fixes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml
from test_stock_target_end_to_end import _build_scenario

from fpe import PortfolioEngine
from fpe.core.contracts import (
    Holding,
    PendingOrder,
    PortfolioState,
)
from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.contracts.strategy import ApprovedBounds, StrategyReleaseEntry
from fpe.core.errors import ContractError
from fpe.core.policy import compile_policy
from fpe.live.alpha.composite import synthesize_composite_alpha
from fpe.live.alpha.horizon import HorizonMergeMode
from fpe.live.audit import independent_audit_stock_target
from fpe.live.market_context.applicability import ApplicabilityFactors, compute_applicability
from fpe.live.netting import suggest_cancellations


def _dt(day: int = 2) -> datetime:
    return datetime(2026, 9, day, 0, 0, tzinfo=timezone.utc)


def test_participation_cap_uses_adv_over_nav_not_raw_rate(tmp_path: Path) -> None:
    """A liquid stock (ADV=500M, NAV=10M, max_participation_rate=0.02 -> 100% NAV cap)
    must NOT be artificially capped at 2% of NAV."""
    run_spec = _build_scenario(tmp_path, run_id="bug-participation")
    # Keep demand above 5% even under the missing-evidence discount so
    # this remains a test of the participation constraint, not alpha size.
    alpha = pd.read_parquet(tmp_path / "alpha.parquet")
    alpha.loc[0, "expected_return"] = 0.08
    alpha.to_parquet(tmp_path / "alpha.parquet", index=False)
    # Set max_participation_rate=0.02 and huge ADV=500M so liquidity cap is 1.0 of NAV
    rest = yaml.safe_load((tmp_path / "restrictions.yaml").read_text(encoding="utf-8"))
    rest["account"]["max_participation_rate"] = 0.02
    (tmp_path / "restrictions.yaml").write_text(yaml.safe_dump(rest), encoding="utf-8")

    cost = yaml.safe_load((tmp_path / "cost_model.yaml").read_text(encoding="utf-8"))
    cost["default_params"]["adv_currency"] = 500_000_000.0
    (tmp_path / "cost_model.yaml").write_text(yaml.safe_dump(cost), encoding="utf-8")

    res = PortfolioEngine().optimize(run_spec, publish=False)
    max_weight = max(r["target_weight"] for r in res.portfolio_release["rows"])
    assert max_weight > 0.05, f"liquid stock was wrongly capped at raw participation rate: {max_weight}"


def test_restrictions_min_cash_and_max_net_are_enforced(tmp_path: Path) -> None:
    """Account-level restrictions.min_cash and restrictions.max_net must bound total allocation
    even when policy.min_cash is looser."""
    run_spec = _build_scenario(tmp_path, run_id="bug-max-net")
    rest = yaml.safe_load((tmp_path / "restrictions.yaml").read_text(encoding="utf-8"))
    rest["account"]["min_cash"] = 0.60  # tighter than policy.min_cash=0.20
    rest["account"]["max_net"] = 0.35  # even tighter
    (tmp_path / "restrictions.yaml").write_text(yaml.safe_dump(rest), encoding="utf-8")

    res = PortfolioEngine().optimize(run_spec, publish=False)
    total_alloc = sum(r["target_weight"] for r in res.portfolio_release["rows"])
    assert total_alloc <= 0.35 + 1e-6


def test_alpha_per_symbol_max_position_weight_is_enforced(tmp_path: Path) -> None:
    """AlphaRow.max_position_weight tighter than policy.default_max_position_weight must be respected."""
    run_spec = _build_scenario(tmp_path, run_id="bug-alpha-pos-cap")
    df = pd.read_parquet(tmp_path / "alpha.parquet")
    df.loc[df["symbol"] == "SYM_A", "max_position_weight"] = 0.03
    df.to_parquet(tmp_path / "alpha.parquet", index=False)

    res = PortfolioEngine().optimize(run_spec, publish=False)
    sym_a = next(r for r in res.portfolio_release["rows"] if r["symbol"] == "SYM_A")
    assert sym_a["target_weight"] <= 0.03 + 1e-6


def test_validate_blocks_alpha_version_hash_horizon_and_expiry_mismatch(tmp_path: Path) -> None:
    engine = PortfolioEngine()

    # 1. Wrong strategy_version
    d1 = tmp_path / "bad_ver"
    spec1 = _build_scenario(d1, run_id="bad-ver")
    df = pd.read_parquet(d1 / "alpha.parquet")
    df.loc[df["strategy_id"] == "mom_1", "strategy_version"] = "v999"
    df.to_parquet(d1 / "alpha.parquet", index=False)
    with pytest.raises(ContractError, match="version"):
        engine.validate(spec1)

    # 2. Wrong model_sha256
    d2 = tmp_path / "bad_sha"
    spec2 = _build_scenario(d2, run_id="bad-sha")
    df = pd.read_parquet(d2 / "alpha.parquet")
    df.loc[df["strategy_id"] == "mom_1", "model_sha256"] = "tampered_sha"
    df.to_parquet(d2 / "alpha.parquet", index=False)
    with pytest.raises(ContractError, match="model_sha256"):
        engine.validate(spec2)

    # 3. Unapproved horizon
    d3 = tmp_path / "bad_horizon"
    spec3 = _build_scenario(d3, run_id="bad-horizon")
    df = pd.read_parquet(d3 / "alpha.parquet")
    df.loc[df["strategy_id"] == "mom_1", "horizon"] = "20D"
    df.to_parquet(d3 / "alpha.parquet", index=False)
    with pytest.raises(ContractError, match="unapproved horizon"):
        engine.validate(spec3)

    # 4. Expired valid_until
    d4 = tmp_path / "expired"
    spec4 = _build_scenario(d4, run_id="expired")
    df = pd.read_parquet(d4 / "alpha.parquet")
    df["valid_until"] = pd.Timestamp("2026-09-01T00:00:00Z")
    df.to_parquet(d4 / "alpha.parquet", index=False)
    with pytest.raises(ContractError, match="expired"):
        engine.validate(spec4)


def test_predicted_cost_includes_quadratic_impact(tmp_path: Path) -> None:
    """predicted_cost must include quadratic market impact, not only linear + sell_tax."""
    run_spec = _build_scenario(tmp_path, run_id="bug-quad-cost")
    cost = yaml.safe_load((tmp_path / "cost_model.yaml").read_text(encoding="utf-8"))
    cost["commission_rate"] = 0.0
    cost["sell_tax_rate"] = 0.0
    cost["default_params"]["spread_bps"] = 0.0
    cost["default_params"]["impact_coefficient"] = 0.5
    (tmp_path / "cost_model.yaml").write_text(yaml.safe_dump(cost), encoding="utf-8")

    res = PortfolioEngine().optimize(run_spec, publish=False)
    total_alloc = sum(r["target_weight"] for r in res.portfolio_release["rows"])
    assert total_alloc > 0.0
    assert res.portfolio_release["predicted_cost"] > 0.0


def test_fallback_cash_respects_locked_positions_and_liquidates_sellable(tmp_path: Path) -> None:
    """When PRIMARY fails and falls back to CASH, a limit-down/no_sell position within cap
    must be held while sellable positions liquidate cleanly (with non-zero predicted_cost)."""
    run_spec = _build_scenario(
        tmp_path,
        run_id="bug-fallback-locked",
        holdings=[
            {"symbol": "SYM_A", "quantity": 100_000.0, "sellable_quantity": 0.0, "price": 10.0},
            {"symbol": "SYM_B", "quantity": 100_000.0, "sellable_quantity": 100_000.0, "price": 10.0},
        ],
    )
    rest = yaml.safe_load((tmp_path / "restrictions.yaml").read_text(encoding="utf-8"))
    rest["per_symbol"] = [{"symbol": "SYM_A", "limit_down": True}]
    (tmp_path / "restrictions.yaml").write_text(yaml.safe_dump(rest), encoding="utf-8")

    pol = yaml.safe_load((tmp_path / "policy.yaml").read_text(encoding="utf-8"))
    pol["solver"]["max_iterations"] = 1
    pol["common"] = {
        "fallback_ladder": [
            {"stage": "PRIMARY", "objective": "PRIMARY", "status_on_success": "OPTIMAL"},
            {"stage": "CASH_FALLBACK", "objective": "CASH", "status_on_success": "CASH_FALLBACK"},
        ]
    }
    (tmp_path / "policy.yaml").write_text(yaml.safe_dump(pol), encoding="utf-8")

    res = PortfolioEngine().optimize(run_spec, publish=False)
    assert res.status == "CASH_FALLBACK"
    by_sym = {r["symbol"]: r["target_weight"] for r in res.portfolio_release["rows"]}
    assert by_sym["SYM_A"] == pytest.approx(0.10, abs=1e-5)  # held because locked/limit_down
    assert by_sym["SYM_B"] == pytest.approx(0.0, abs=1e-5)  # liquidated
    assert res.portfolio_release["predicted_cost"] > 0.0


def test_netting_ignores_floating_point_noise_on_pending_orders() -> None:
    state = PortfolioState(
        as_of=_dt(),
        known_at=_dt(),
        nav=1_000_000.0,
        cash=500_000.0,
        holdings={"SYM_A": Holding("SYM_A", 1000.0, 1000.0, 10.0)},
        pending_orders=(PendingOrder("SYM_A", "BUY", 100.0),),
    )
    assert suggest_cancellations(state, {"SYM_A": -1e-13}) == ()
    assert len(suggest_cancellations(state, {"SYM_A": -0.01})) == 1


def test_composite_alpha_uses_selected_horizon_confidence() -> None:
    """Under SELECT_NEAREST, confidence must come from the selected nearest horizon,
    not the max confidence across rejected horizons."""
    release = StrategyReleaseEntry(
        strategy_id="s1",
        strategy_version="v1",
        model_sha256="sha",
        approval_state="ACTIVE",
        approved_at=_dt(1),
        approved_horizons=("5D", "20D"),
        qualified_functions=("RETURN",),
        implementation_form="STANDALONE",
        approved_bounds=ApprovedBounds(),
    )
    app = compute_applicability(
        release,
        ApplicabilityFactors(
            evidence_strength=1.0,
            regime_match=1.0,
            live_calibration=1.0,
            degradation=0.0,
            capacity_factor=1.0,
            model_uncertainty=0.0,
            evidence_sample_size=100,
        ),
    )
    rows = [
        AlphaRow("s1", "v1", "sha", "SYM_A", Horizon.D5, 0.02, 0.01, 0.2, 5.0, 0.15, 0.1, _dt(), _dt()),
        AlphaRow("s1", "v1", "sha", "SYM_A", Horizon.D20, 0.05, 0.02, 0.95, 60.0, 0.15, 0.1, _dt(), _dt()),
    ]
    comp = synthesize_composite_alpha(
        rows, {"s1": app}, target_horizon_days=5, merge_mode=HorizonMergeMode.SELECT_NEAREST
    )
    # Selected 5D row has expected_return=0.02 and confidence=0.2 -> weighted return = 0.004
    assert comp[0].composite_return == pytest.approx(0.02 * 0.2 * app.value, rel=1e-6)


def test_independent_auditor_catches_tampered_current_weight(tmp_path: Path) -> None:
    """Independent auditor must recompute current_weight from portfolio_state.yaml
    and reject tampered row['current_weight']."""
    _build_scenario(
        tmp_path,
        run_id="bug-audit-current",
        holdings=[{"symbol": "SYM_A", "quantity": 100_000.0, "sellable_quantity": 100_000.0, "price": 10.0}],
    )
    policy = compile_policy(yaml.safe_load((tmp_path / "policy.yaml").read_text(encoding="utf-8")))
    tampered_rows = (
        {"symbol": "SYM_A", "target_weight": 0.10, "current_weight": 0.0},  # real current is 0.10!
    )
    audit = independent_audit_stock_target(
        rows=tampered_rows,
        portfolio_state_path=tmp_path / "portfolio_state.yaml",
        restrictions_path=tmp_path / "restrictions.yaml",
        policy=policy.extension,
        tolerance=1e-6,
    )
    assert not audit.passed
    assert any("CURRENT_WEIGHT_MISMATCH:SYM_A" in v for v in audit.violations)


def test_composite_alpha_normalizes_multi_strategy_weights() -> None:
    """Bug 11: Overlapping strategies predicting +1% must not sum to +N%."""
    releases = {
        sid: StrategyReleaseEntry(
            strategy_id=sid,
            strategy_version="v1",
            model_sha256="sha",
            approval_state="ACTIVE",
            approved_at=_dt(1),
            approved_horizons=("5D",),
            qualified_functions=("RETURN",),
            implementation_form="STANDALONE",
            approved_bounds=ApprovedBounds(),
        )
        for sid in ("s1", "s2", "s3", "s4", "s5")
    }
    factors = ApplicabilityFactors(
        evidence_strength=1.0,
        regime_match=1.0,
        live_calibration=1.0,
        degradation=0.0,
        capacity_factor=1.0,
        model_uncertainty=0.0,
        evidence_sample_size=100,
    )
    apps = {sid: compute_applicability(rel, factors) for sid, rel in releases.items()}
    rows = [
        AlphaRow(sid, "v1", "sha", "SYM_A", Horizon.D5, 0.01, 0.01, 0.8, 5.0, 0.15, 0.1, _dt(), _dt())
        for sid in releases
    ]
    comp = synthesize_composite_alpha(rows, apps, target_horizon_days=5)
    assert comp[0].composite_return == pytest.approx(0.01, rel=1e-6)
    assert sum(comp[0].contributions.values()) == pytest.approx(0.01, rel=1e-9)
    # 5 equal uncorrelated strategies reduce variance by 1/5
    assert comp[0].composite_variance == pytest.approx((0.01**2) / 5.0, rel=1e-6)


def test_default_applicability_does_not_cube_confidence() -> None:
    """Bug 12: _default_applicability_factors must not triple-attenuate confidence."""
    from fpe.live.model import _default_applicability_factors

    rows = [
        AlphaRow("s1", "v1", "sha", "SYM_A", Horizon.D5, 0.02, 0.01, 0.5, 5.0, 0.15, 0.1, _dt(), _dt()),
    ]
    f = _default_applicability_factors(rows)
    assert f.live_calibration == 1.0
    assert f.model_uncertainty == 0.0
    f_empty = _default_applicability_factors([])
    assert f_empty.live_calibration == 0.0


def test_fallback_cash_respects_max_turnover_limit(tmp_path: Path) -> None:
    """Bug 13: fallback_solution must respect restrictions.max_turnover and pass _self_audit."""
    run_spec = _build_scenario(
        tmp_path,
        run_id="bug-fallback-turnover",
        holdings=[
            {"symbol": "SYM_A", "quantity": 100_000.0, "sellable_quantity": 100_000.0, "price": 10.0},
            {"symbol": "SYM_B", "quantity": 100_000.0, "sellable_quantity": 100_000.0, "price": 10.0},
            {"symbol": "SYM_C", "quantity": 100_000.0, "sellable_quantity": 100_000.0, "price": 10.0},
        ],
    )
    rest_path = tmp_path / "restrictions.yaml"
    rest = yaml.safe_load(rest_path.read_text(encoding="utf-8"))
    rest["account"]["max_turnover"] = 0.15
    rest_path.write_text(yaml.safe_dump(rest, sort_keys=False), encoding="utf-8")

    pol_path = tmp_path / "policy.yaml"
    pol = yaml.safe_load(pol_path.read_text(encoding="utf-8"))
    pol["solver"]["max_iterations"] = 1
    pol["common"] = {
        "fallback_ladder": [
            {"stage": "PRIMARY", "objective": "PRIMARY", "status_on_success": "OPTIMAL"},
            {"stage": "CASH_FALLBACK", "objective": "CASH", "status_on_success": "CASH_FALLBACK"},
        ]
    }
    pol_path.write_text(yaml.safe_dump(pol, sort_keys=False), encoding="utf-8")

    result = PortfolioEngine().optimize(run_spec, publish=False)
    assert result.status == "CASH_FALLBACK"
    assert result.portfolio_release["audit"]["status"] == "PASS"
    total_to = sum(abs(r["delta_weight"]) for r in result.portfolio_release["rows"])
    assert total_to <= 0.15 + 1e-6


def test_self_audit_checks_participation_cap() -> None:
    """Bug 14: _self_audit must reject weights violating per-symbol participation_cap."""
    import numpy as np

    from fpe.core.errors import AuditFailure
    from fpe.live.model import _self_audit
    from fpe.live.solver import StockTargetProblemData

    data = StockTargetProblemData(
        symbols=("SYM_A",),
        alpha=np.array([0.02]),
        composite_variance=np.array([1e-4]),
        current=np.array([0.0]),
        sellable=np.array([0.0]),
        caps=np.array([0.20]),
        buy_allowed=np.array([True]),
        sell_allowed=np.array([True]),
        participation_cap=np.array([0.02]),
        exposures=np.array([[1.0]]),
        factor_covariance=np.array([[0.01]]),
        specific_variance=np.array([0.001]),
        linear_cost=np.array([0.001]),
        sell_tax=0.0005,
        quad_cost=np.array([0.001]),
        max_total_allocation=0.95,
        max_turnover=0.50,
    )
    with pytest.raises(AuditFailure, match="PARTICIPATION_CAP_EXCEEDED:SYM_A"):
        _self_audit(np.array([0.05]), data, tolerance=1e-6)


def test_effective_sellable_weight_accounts_for_pending_orders_t1() -> None:
    """Bug 15: Pending SELL consumes T+1 sellable shares; pending BUY can be cancelled."""
    # Held 1000 (600 sellable, 400 T+1 frozen), price=10, nav=100_000
    state_sell = PortfolioState(
        as_of=_dt(),
        known_at=_dt(),
        nav=100_000.0,
        cash=0.0,
        holdings={"SYM_A": Holding("SYM_A", 1000.0, 600.0, 10.0)},
        pending_orders=(PendingOrder("SYM_A", "SELL", 500.0),),
    )
    # Effective position = 500 (0.05), frozen = 400 (0.04) -> max additional sell = 100 (0.01)
    assert state_sell.effective_weight("SYM_A") == pytest.approx(0.05)
    assert state_sell.effective_sellable_weight("SYM_A") == pytest.approx(0.01)

    # Held 1000 (0 sellable, all T+1 frozen), pending BUY 300 -> can cancel 300 (0.03), cannot sell frozen 1000
    state_buy = PortfolioState(
        as_of=_dt(),
        known_at=_dt(),
        nav=100_000.0,
        cash=0.0,
        holdings={"SYM_A": Holding("SYM_A", 1000.0, 0.0, 10.0)},
        pending_orders=(PendingOrder("SYM_A", "BUY", 300.0),),
    )
    assert state_buy.effective_weight("SYM_A") == pytest.approx(0.13)
    assert state_buy.effective_sellable_weight("SYM_A") == pytest.approx(0.03)


def test_validate_inputs_blocks_uncovered_pending_order_symbol(tmp_path: Path) -> None:
    """Bug 16: validate_inputs must block if a pending_order symbol is absent from risk_model."""
    run_spec = _build_scenario(
        tmp_path,
        run_id="bug-pending-uncovered",
        holdings=[{"symbol": "SYM_A", "quantity": 1000.0, "sellable_quantity": 1000.0, "price": 10.0}],
    )
    ps_path = tmp_path / "portfolio_state.yaml"
    ps_data = yaml.safe_load(ps_path.read_text(encoding="utf-8"))
    ps_data["pending_orders"] = [{"symbol": "UNCOVERED_SYM", "side": "BUY", "remaining_quantity": 100.0}]
    ps_path.write_text(yaml.safe_dump(ps_data, sort_keys=False), encoding="utf-8")

    engine = PortfolioEngine()
    with pytest.raises(ContractError, match="UNCOVERED_SYM"):
        engine.validate(run_spec)


def test_no_buy_symbol_never_emits_solver_residual_dust(tmp_path: Path) -> None:
    """Bug 17: A no_buy symbol starting at 0 must have exact 0.0 target_weight (no 1e-7 OSQP dust)."""
    run_spec = _build_scenario(tmp_path, run_id="bug-nobuy-dust")
    rest_path = tmp_path / "restrictions.yaml"
    rest = yaml.safe_load(rest_path.read_text(encoding="utf-8"))
    rest["per_symbol"] = [{"symbol": "SYM_B", "no_buy": True}]
    rest_path.write_text(yaml.safe_dump(rest, sort_keys=False), encoding="utf-8")
    engine = PortfolioEngine()
    res = engine.optimize(run_spec)
    assert res.status == "OPTIMAL"
    sym_b = next(r for r in res.portfolio_release["rows"] if r["symbol"] == "SYM_B")
    assert sym_b["target_weight"] == 0.0


def _make_live_policy(**overrides: object) -> object:
    raw: dict[str, object] = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": "STOCK_TARGET",
        "decision_horizon_days": 5,
        "risk_aversion": 0.5,
        "uncertainty_penalty": 0.0,
        "turnover_penalty": 0.0,
        "correlation_inflation": 1.0,
        "min_cash": 0.05,
        "default_max_position_weight": 0.40,
        "horizon_merge_mode": "SELECT_NEAREST",
    }
    raw.update(overrides)
    return compile_policy(raw)


def test_solver_fails_closed_on_non_finite_inputs() -> None:
    """Bug 19: Non-finite NaN/Inf in solver inputs must raise SolverFailure (not ValueError)."""
    import numpy as np

    from fpe.core.errors import SolverFailure
    from fpe.live.solver import StockTargetProblemData, solve_stock_target

    policy = _make_live_policy().extension
    base = StockTargetProblemData(
        symbols=("A", "B"),
        alpha=np.array([0.05, float("nan")]),
        composite_variance=np.array([0.01, 0.01]),
        current=np.array([0.0, 0.0]),
        sellable=np.array([0.0, 0.0]),
        caps=np.array([0.5, 0.5]),
        buy_allowed=np.array([True, True]),
        sell_allowed=np.array([True, True]),
        participation_cap=np.array([0.5, 0.5]),
        exposures=np.zeros((2, 1)),
        factor_covariance=np.array([[0.01]]),
        specific_variance=np.array([0.04, 0.04]),
        linear_cost=np.array([0.001, 0.001]),
        sell_tax=0.001,
        quad_cost=np.array([0.01, 0.01]),
        max_total_allocation=0.95,
        max_turnover=0.5,
    )
    with pytest.raises(SolverFailure, match="non-finite"):
        solve_stock_target(base, policy)

    bad_scalar = StockTargetProblemData(
        symbols=("A", "B"),
        alpha=np.array([0.05, 0.03]),
        composite_variance=np.array([0.01, 0.01]),
        current=np.array([0.0, 0.0]),
        sellable=np.array([0.0, 0.0]),
        caps=np.array([0.5, 0.5]),
        buy_allowed=np.array([True, True]),
        sell_allowed=np.array([True, True]),
        participation_cap=np.array([0.5, 0.5]),
        exposures=np.zeros((2, 1)),
        factor_covariance=np.array([[0.01]]),
        specific_variance=np.array([0.04, 0.04]),
        linear_cost=np.array([0.001, 0.001]),
        sell_tax=0.001,
        quad_cost=np.array([0.01, 0.01]),
        max_total_allocation=float("inf"),
        max_turnover=0.5,
    )
    with pytest.raises(SolverFailure, match="non-finite"):
        solve_stock_target(bad_scalar, policy)


def test_unheld_pending_order_valued_end_to_end_and_passes_audit(tmp_path: Path) -> None:
    """Bug 20: Unheld PendingOrder with reference_price/mark_prices is valued in both model and audit."""
    run_spec = _build_scenario(
        tmp_path,
        run_id="bug-unheld-pending",
        holdings=[{"symbol": "SYM_A", "quantity": 1000.0, "sellable_quantity": 1000.0, "price": 10.0}],
    )
    ps_path = tmp_path / "portfolio_state.yaml"
    ps_data = yaml.safe_load(ps_path.read_text(encoding="utf-8"))
    nav = float(ps_data["nav"])
    # SYM_B is NOT in holdings; pending BUY 200 shares @ reference_price=25 => 5000 / nav
    # SYM_C is NOT in holdings; pending BUY 100 shares @ mark_prices=20 => 2000 / nav
    ps_data["mark_prices"] = {"SYM_C": 20.0}
    ps_data["pending_orders"] = [
        {"symbol": "SYM_B", "side": "BUY", "remaining_quantity": 200.0, "reference_price": 25.0},
        {"symbol": "SYM_C", "side": "BUY", "remaining_quantity": 100.0},
    ]
    ps_path.write_text(yaml.safe_dump(ps_data, sort_keys=False), encoding="utf-8")

    res = PortfolioEngine().optimize(run_spec, publish=False)
    assert res.status == "OPTIMAL"
    rows = {r["symbol"]: r for r in res.portfolio_release["rows"]}
    assert rows["SYM_B"]["current_weight"] == pytest.approx(5000.0 / nav)
    assert rows["SYM_C"]["current_weight"] == pytest.approx(2000.0 / nav)


def test_horizon_merge_inverse_variance_handles_zero_std_exact_row() -> None:
    """Bug 21: INVERSE_VARIANCE_WEIGHTED must not give weight 0 to exact forecast_std==0 rows."""
    from fpe.live.alpha.horizon import merge_horizons

    exact_row = AlphaRow(
        strategy_id="s1",
        strategy_version="1.0",
        model_sha256="abc",
        symbol="SYM_A",
        horizon=Horizon.D5,
        expected_return=0.05,
        forecast_std=0.0,
        confidence=1.0,
        decay_half_life_days=5.0,
        max_position_weight=0.1,
        max_adv_fraction=0.05,
        as_of=_dt(),
        known_at=_dt(),
        horizon_trading_days=5.0,
    )
    noisy_row = AlphaRow(
        strategy_id="s1",
        strategy_version="1.0",
        model_sha256="abc",
        symbol="SYM_A",
        horizon=Horizon.D5,
        expected_return=-0.02,
        forecast_std=0.10,
        confidence=0.5,
        decay_half_life_days=5.0,
        max_position_weight=0.1,
        max_adv_fraction=0.05,
        as_of=_dt(),
        known_at=_dt(),
        horizon_trading_days=5.0,
    )
    merged = merge_horizons(
        [exact_row, noisy_row], target_days=5, mode=HorizonMergeMode.INVERSE_VARIANCE_WEIGHTED
    )
    assert merged.expected_return == pytest.approx(0.05)
    assert merged.variance == pytest.approx(0.0)


def _make_release_set(strategy_id: str = "s1") -> object:
    from fpe.core.contracts import StrategyReleaseSet

    return StrategyReleaseSet(
        schema_version="strategy_release/1.0",
        source_id="test_suite",
        source_version="1.0",
        known_at=_dt(),
        releases={
            strategy_id: StrategyReleaseEntry(
                strategy_id=strategy_id,
                strategy_version="1.0",
                model_sha256="abc",
                approval_state="ACTIVE",
                approved_at=_dt(),
                approved_horizons=(Horizon.D5,),
                qualified_functions=("alpha",),
                implementation_form="stock_alpha",
                approved_bounds=ApprovedBounds(),
            ),
        },
    )


def test_stock_target_model_auto_wires_sector_and_style_caps_from_factor_categories() -> None:
    """Bug 22: StockTargetModel must automatically enforce max_sector_weight & style_exposure_limit
    when RiskModelSnapshot provides factor_categories."""
    import numpy as np

    from fpe.core.contracts import DecisionLevel, RunContext
    from fpe.core.contracts.cost import CostModelSnapshot
    from fpe.core.contracts.restrictions import TradingRestrictions
    from fpe.core.contracts.risk import RiskModelSnapshot
    from fpe.core.decision_spi import DecisionInputs
    from fpe.live.model import StockTargetModel, _build_problem_data

    symbols = ("BANK_1", "BANK_2", "TECH_1", "TECH_2")
    exposures = np.array(
        [
            [1.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [0.0, 1.0, -0.5],
            [0.0, 1.0, -0.5],
        ],
        dtype=float,
    )
    risk_model = RiskModelSnapshot(
        as_of=_dt(),
        known_at=_dt(),
        symbols=symbols,
        factor_names=("ind_bank", "ind_tech", "style_size"),
        factor_categories=("industry", "industry", "style"),
        exposures=exposures,
        factor_covariance=np.diag([0.01, 0.01, 0.005]),
        specific_variance=np.array([0.02, 0.02, 0.02, 0.02]),
    )
    alpha_rows = tuple(
        AlphaRow(
            strategy_id="s1",
            strategy_version="1.0",
            model_sha256="abc",
            symbol=sym,
            horizon=Horizon.D5,
            expected_return=0.10 if sym.startswith("BANK") else 0.03,
            forecast_std=0.05,
            confidence=0.9,
            decay_half_life_days=5.0,
            max_position_weight=0.50,
            max_adv_fraction=0.10,
            as_of=_dt(),
            known_at=_dt(),
        )
        for sym in symbols
    )
    release_set = _make_release_set("s1")
    ps = PortfolioState(as_of=_dt(), known_at=_dt(), nav=10_000_000.0, cash=10_000_000.0)
    cost = CostModelSnapshot(as_of=_dt(), known_at=_dt(), commission_rate=0.0003, sell_tax_rate=0.0005)
    restr = TradingRestrictions(as_of=_dt(), known_at=_dt(), max_turnover=1.0, max_net=0.95)
    policy = _make_live_policy(
        default_max_position_weight=0.40,
        min_cash=0.05,
        constraints={
            "max_sector_weight": 0.30,
            "style_exposure_limit": 0.50,
        },
    )

    app = {
        "s1": compute_applicability(
            release_set.releases["s1"], ApplicabilityFactors(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        )
    }
    comp = synthesize_composite_alpha(alpha_rows, app, target_horizon_days=5)
    pdata = _build_problem_data(
        universe=symbols,
        composite_rows={r.symbol: r for r in comp},
        portfolio_state=ps,
        risk_model=risk_model,
        cost_model=cost,
        restrictions=restr,
        policy=policy.extension,
    )
    assert pdata.sector_matrix is not None and pdata.sector_names == ("ind_bank", "ind_tech")
    assert pdata.style_matrix is not None and pdata.style_names == ("style_size",)
    assert pdata.max_sector_weight == pytest.approx(0.30)
    assert pdata.style_limit == pytest.approx(0.50)

    model = StockTargetModel()
    inputs = DecisionInputs(
        values={
            "strategy_release": release_set,
            "alpha": alpha_rows,
            "portfolio_state": ps,
            "risk_model": risk_model,
            "cost_model": cost,
            "restrictions": restr,
        },
        input_headers={},
    )
    ctx = RunContext(
        run_id="bug22-sector-style",
        decision_at=_dt(),
        known_at_cutoff=_dt(),
        decision_level=DecisionLevel.STOCK_TARGET,
        policy_sha256=policy.sha256,
        seed=0,
        publish_root=None,
    )
    sol = model.optimize(ctx, inputs, policy)
    assert sol.status.value == "OPTIMAL"
    assert sol.audit["status"] == "PASS"
    rows = {r.symbol: r.target_weight for r in sol.rows}
    bank_weight = rows["BANK_1"] + rows["BANK_2"]
    assert bank_weight <= 0.30 + 1e-5
    w_vec = np.array([rows[s] for s in symbols])
    style_exp = abs(float(exposures[:, 2] @ w_vec))
    assert style_exp <= 0.50 + 1e-5


def test_quantization_drift_trimmed_on_large_n_without_audit_failure() -> None:
    """Bug 23: Large-N rounding drift must be trimmed so quantized sum <= max_total_allocation."""
    import numpy as np

    from fpe.core.contracts import DecisionLevel, RunContext
    from fpe.core.contracts.cost import CostModelSnapshot
    from fpe.core.contracts.restrictions import TradingRestrictions
    from fpe.core.contracts.risk import RiskModelSnapshot
    from fpe.core.decision_spi import DecisionInputs
    from fpe.live.model import StockTargetModel

    # 60 symmetric stocks with decision_precision=3: 0.95 / 60 = 0.015833... rounds to 0.016 each,
    # making raw quantized sum 0.960 > 0.950; Bug 23 fix must trim the pure rounding drift cleanly.
    n = 60
    symbols = tuple(f"SYM_{i:03d}" for i in range(n))
    risk_model = RiskModelSnapshot(
        as_of=_dt(),
        known_at=_dt(),
        symbols=symbols,
        factor_names=("mkt",),
        exposures=np.ones((n, 1), dtype=float),
        factor_covariance=np.array([[0.01]], dtype=float),
        specific_variance=np.full(n, 0.04, dtype=float),
    )
    alpha_rows = tuple(
        AlphaRow(
            strategy_id="s1",
            strategy_version="1.0",
            model_sha256="abc",
            symbol=sym,
            horizon=Horizon.D5,
            expected_return=0.08,
            forecast_std=0.05,
            confidence=0.9,
            decay_half_life_days=5.0,
            max_position_weight=0.05,
            max_adv_fraction=0.20,
            as_of=_dt(),
            known_at=_dt(),
        )
        for sym in symbols
    )
    release_set = _make_release_set("s1")
    ps = PortfolioState(as_of=_dt(), known_at=_dt(), nav=10_000_000.0, cash=10_000_000.0)
    cost = CostModelSnapshot(as_of=_dt(), known_at=_dt(), commission_rate=0.0001, sell_tax_rate=0.0005)
    restr = TradingRestrictions(as_of=_dt(), known_at=_dt(), max_turnover=1.0, max_net=0.95)
    policy = _make_live_policy(
        decision_precision=3,
        default_max_position_weight=0.05,
        min_cash=0.05,
    )

    model = StockTargetModel()
    inputs = DecisionInputs(
        values={
            "strategy_release": release_set,
            "alpha": alpha_rows,
            "portfolio_state": ps,
            "risk_model": risk_model,
            "cost_model": cost,
            "restrictions": restr,
        },
        input_headers={},
    )
    ctx = RunContext(
        run_id="bug23-quant-drift",
        decision_at=_dt(),
        known_at_cutoff=_dt(),
        decision_level=DecisionLevel.STOCK_TARGET,
        policy_sha256=policy.sha256,
        seed=0,
        publish_root=None,
    )
    sol = model.optimize(ctx, inputs, policy)
    assert sol.status.value == "OPTIMAL"
    assert sol.audit["status"] == "PASS"
    assert sum(r.target_weight for r in sol.rows) <= 0.95 + 1e-12
