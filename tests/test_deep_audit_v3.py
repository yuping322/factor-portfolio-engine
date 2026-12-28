from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from fpe.core.contracts import (
    CostModelSnapshot,
    DecisionLevel,
    IndicatorEstimate,
    PortfolioState,
    RiskModelSnapshot,
    RunContext,
    RunStatus,
    StrategyReleaseSet,
    SymbolCostParams,
    TradingRestrictions,
)
from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.contracts.execution import ExecutionBundleRef, ExecutionEvent, ExecutionEventType
from fpe.core.contracts.strategy import ApprovedBounds, StrategyReleaseEntry
from fpe.core.decision_spi import DecisionInputs
from fpe.core.degradation import apply_bounded_degradation
from fpe.core.errors import ContractError, ModelBlocked
from fpe.core.hashing import quantize_float
from fpe.core.policy import FallbackStage, compile_policy
from fpe.core.registry import CapabilityManifest, CapabilityRegistry
from fpe.live.alpha.calibration import CalibrationFit, apply_calibration, fit_linear_calibration
from fpe.live.alpha.composite import synthesize_composite_alpha
from fpe.live.alpha.horizon import HorizonMergeMode, merge_horizons, rescale_to_horizon
from fpe.live.attribution import decompose_stock_target_objective
from fpe.live.audit import independent_audit_stock_target
from fpe.live.compare import compare_stock_target_baselines
from fpe.live.execution.bundle import ExecutionBundle
from fpe.live.execution.feasibility import FeasibleTargetRow
from fpe.live.market_context.applicability import (
    ApplicabilityFactors,
    ApplicabilityLabel,
    ApplicabilityResult,
)
from fpe.live.market_context.indicators import (
    correlation_concentration,
    realized_volatility,
    trend_strength,
)
from fpe.live.market_context.macro_controller import MacroControllerConfig
from fpe.live.model import StockTargetModel
from fpe.live.providers.cost_linear import load_cost_model
from fpe.live.providers.portfolio_state import load_portfolio_state
from fpe.live.providers.restrictions import load_trading_restrictions
from fpe.live.solver import StockTargetProblemData
from fpe.paper.audit import independent_audit_strategy_budget
from fpe.paper.model import StrategyBudgetModel
from fpe.paper.runtime_context import load_strategy_runtime_context
from fpe.paper.types import (
    RoleEvidence,
    ShortAlphaStrategyInputs,
    StrategyDataset,
    StrategyMetadata,
)


def _utc(day: int = 2, hour: int = 9) -> datetime:
    return datetime(2026, 9, day, hour, 0, tzinfo=timezone.utc)


def _stock_policy(tmp_path: Path, **overrides: object):
    raw = {
        "schema_version": "portfolio_policy/1.0",
        "policy_id": "deep-audit-st",
        "policy_version": "1.0.0",
        "decision_level": "STOCK_TARGET",
        "decision_precision": {"weight": 1e-4},
        "audit_tolerance": {"absolute": 1e-6},
        "objective": {
            "risk_aversion": 1.0,
            "uncertainty_penalty": 0.1,
            "turnover_penalty": 0.0,
            "decision_horizon_days": 5,
            "horizon_merge_mode": "SELECT_NEAREST",
            "correlation_inflation": 1.0,
        },
        "constraints": {
            "default_max_position_weight": 0.5,
            "min_cash": 0.0,
            **overrides,
        },
        "solver": {
            "backend": "CLARABEL",
            "max_iterations": 200,
            "eps_abs": 1e-8,
            "eps_rel": 1e-8,
        },
    }
    return compile_policy(raw)


def _budget_policy(**overrides: object):
    constraints = {
        "max_total_allocation": 0.80,
        "min_cash": 0.20,
        "default_max_strategy_weight": 0.50,
        "role_max_allocations": {},
        "role_min_allocations": {},
        "style_group_max_allocations": {},
    }
    constraints.update(overrides)
    raw = {
        "schema_version": "portfolio_policy/1.0",
        "policy_id": "deep-audit-sb",
        "policy_version": "1.0.0",
        "decision_level": "STRATEGY_BUDGET",
        "decision_precision": {"weight": 1e-4},
        "audit_tolerance": {"absolute": 1e-7},
        "objective": {
            "risk_aversion": 2.0,
            "tail_aversion": 0.1,
            "uncertainty_penalty": 0.1,
            "weight_change_penalty": 0.0,
            "cvar_alpha": 0.95,
            "covariance_shrinkage": 0.1,
            "annualization": 252,
        },
        "constraints": constraints,
        "solver": {
            "method": "CLARABEL",
            "max_iterations": 200,
            "tolerance": 1e-9,
        },
    }
    return compile_policy(raw)


# ---------------------------------------------------------------------------
# FPE-11: Post-quantization drift on sector_cap & max_turnover in live/model.py
# ---------------------------------------------------------------------------


def test_fpe11_stock_target_quantization_absorbs_sector_and_turnover_drift(tmp_path: Path) -> None:
    """Binding sector cap (0.3000 across 6 stocks) and binding max_turnover (0.3000)
    must never fail post-quantization audit due to per-symbol round-half-even drift."""
    n = 6
    symbols = tuple(f"S{i}" for i in range(n))
    policy = _stock_policy(tmp_path, max_sector_weight=0.30)
    # 6 identical alpha stocks in the same sector -> continuous optimum is 0.0500 each,
    # test with 7 stocks where 0.30/7 = 0.04285714... rounds UP to 0.0429 * 7 = 0.3003!
    n = 7
    symbols = tuple(f"S{i}" for i in range(n))
    release = StrategyReleaseEntry(
        strategy_id="alpha_1",
        strategy_version="v1",
        model_sha256="sha",
        approval_state="ACTIVE",
        approved_at=_utc(1),
        approved_horizons=("5D",),
        qualified_functions=("RETURN",),
        implementation_form="model",
        approved_bounds=ApprovedBounds(max_portfolio_weight=0.5),
    )
    release_set = StrategyReleaseSet(
        schema_version="strategy_release/1.0",
        source_id="test",
        source_version="1.0",
        known_at=_utc(1),
        releases={"alpha_1": release},
    )
    alpha_rows = tuple(
        AlphaRow(
            strategy_id="alpha_1",
            strategy_version="v1",
            model_sha256="sha",
            symbol=s,
            horizon=Horizon.D5,
            expected_return=0.05,
            forecast_std=0.01,
            confidence=1.0,
            decay_half_life_days=5.0,
            max_position_weight=0.5,
            max_adv_fraction=0.5,
            as_of=_utc(2),
            known_at=_utc(2),
        )
        for s in symbols
    )
    portfolio = PortfolioState(as_of=_utc(2), known_at=_utc(2), nav=1_000_000.0, cash=1_000_000.0)
    risk = RiskModelSnapshot(
        as_of=_utc(2),
        known_at=_utc(2),
        symbols=symbols,
        factor_names=("SEC_TECH",),
        factor_categories=("sector",),
        exposures=np.ones((n, 1), dtype=float),
        factor_covariance=np.array([[0.0004]], dtype=float),
        specific_variance=np.full(n, 0.0004, dtype=float),
        covered_symbols=symbols,
    )
    cost = CostModelSnapshot(
        as_of=_utc(2),
        known_at=_utc(2),
        commission_rate=0.0001,
        sell_tax_rate=0.001,
        default_params=SymbolCostParams(
            spread_bps=1.0, impact_coefficient=0.01, daily_volatility=0.02, adv_currency=1e8
        ),
    )
    restrictions = TradingRestrictions(
        as_of=_utc(2),
        known_at=_utc(2),
        max_gross=1.0,
        max_net=1.0,
        min_cash=0.0,
        max_turnover=0.30,
        max_participation_rate=0.5,
    )
    ctx = RunContext(
        run_id="fpe11-test",
        decision_at=_utc(2, 10),
        known_at_cutoff=_utc(2, 10),
        decision_level=DecisionLevel.STOCK_TARGET,
        policy_sha256=policy.sha256,
        seed=0,
        publish_root=tmp_path,
    )
    inputs = DecisionInputs(
        values={
            "strategy_release": release_set,
            "alpha": alpha_rows,
            "portfolio_state": portfolio,
            "risk_model": risk,
            "cost_model": cost,
            "restrictions": restrictions,
        }
    )
    model = StockTargetModel()
    sol = model.optimize(ctx, inputs, policy)
    weights = np.array([r.target_weight for r in sol.rows], dtype=float)
    assert weights.sum() <= 0.30 + 1e-9
    assert sol.audit["status"] == "PASS"

    # Invalid derisk_factor must fail closed with ModelBlocked
    bad_stage = FallbackStage(
        stage="DERISK",
        objective="RISK_REDUCING_ONLY_TRADES",
        status_on_success=RunStatus.ANCHOR_FALLBACK,
        overrides={"derisk_factor": float("nan")},
    )
    with pytest.raises(ModelBlocked):
        model.fallback_solution(ctx, inputs, policy, bad_stage)


# ---------------------------------------------------------------------------
# FPE-12: StrategyBudgetModel constraint-aware quantization drift absorption
# ---------------------------------------------------------------------------


def test_fpe12_strategy_budget_quantization_preserves_role_floor_and_caps(tmp_path: Path) -> None:
    """When role_min_allocations is binding across 3 strategies (0.30/3 = 0.10) or
    7 strategies (0.30/7 = 0.042857 -> rounds UP to 0.0429 * 7 = 0.3003), quantization
    drift absorption must satisfy BOTH role_max, role_min, and max_total_allocation."""
    rng = np.random.default_rng(42)
    n_obs = 80
    # 7 strategies in role A (role_max=0.30, role_min=0.30 -> exact 0.30!)
    # + 7 strategies in role B (max_total_allocation=0.60)
    sids = tuple(f"s{i}" for i in range(14))
    returns = np.column_stack([0.002 + 0.005 * rng.standard_normal(n_obs) for _ in range(14)])
    metadata = {}
    for i, sid in enumerate(sids):
        role_name = "PROTECTION" if i < 7 else "RETURN"
        metadata[sid] = StrategyMetadata(
            strategy_id=sid,
            version="v1",
            family_id=None,
            max_weight=0.50,
            current_weight=0.0,
            card_sha256="sha",
            role=RoleEvidence(
                strategy_id=sid,
                eligibility_state="ELIGIBLE",
                intended_functions=(role_name,),
                qualified_functions=(role_name,),
                implementation_form="model",
                return_sources=("alpha",),
                evidence_id="ev-1",
                logic_status="PASS",
                empirical_status="PASS",
                style_groups=(role_name,),
            ),
        )
    dataset = StrategyDataset(
        scenario_id="fpe12",
        dates=tuple(f"2026-01-{d:02d}" for d in range(1, n_obs + 1)),
        strategy_ids=sids,
        returns=returns,
        metadata=metadata,
        source_hashes={},
    )
    policy = _budget_policy(
        max_total_allocation=0.60,
        min_cash=0.40,
        role_min_allocations={"PROTECTION": 0.30},
        role_max_allocations={"PROTECTION": 0.30, "RETURN": 0.30},
        style_group_max_allocations={"PROTECTION": 0.30, "RETURN": 0.30},
    )
    ctx = RunContext(
        run_id="fpe12-test",
        decision_at=_utc(2, 10),
        known_at_cutoff=_utc(2, 10),
        decision_level=DecisionLevel.STRATEGY_BUDGET,
        policy_sha256=policy.sha256,
        seed=0,
        publish_root=tmp_path,
    )
    inputs = DecisionInputs(
        values={"strategy_returns": ShortAlphaStrategyInputs(dataset=dataset, base_profile={})}
    )
    model = StrategyBudgetModel()
    sol = model.optimize(ctx, inputs, policy)
    by_id = {r.strategy_id: r.allocation for r in sol.allocations}
    def_sum = sum(by_id[f"s{i}"] for i in range(7))
    off_sum = sum(by_id[f"s{i}"] for i in range(7, 14))
    assert abs(def_sum - 0.30) <= 1e-7
    assert off_sum <= 0.30 + 1e-7
    assert def_sum + off_sum <= 0.60 + 1e-7


# ---------------------------------------------------------------------------
# FPE-13: Duplicate symbol rejection across providers & RiskModelSnapshot
# ---------------------------------------------------------------------------


def test_fpe13_duplicate_symbols_fail_fast(tmp_path: Path) -> None:
    """Duplicate symbols in restrictions, holdings, cost_model, or risk_model must
    fail closed with ContractError instead of silently overwriting prior entries."""
    restr_path = tmp_path / "restrictions.yaml"
    restr_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "trading_restrictions/1.0",
                "as_of": "2026-09-02T09:00:00+00:00",
                "known_at": "2026-09-02T09:00:00+00:00",
                "per_symbol": [
                    {"symbol": "000001.SZ", "halted": True},
                    {"symbol": "000001.SZ", "no_buy": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="duplicate symbol"):
        load_trading_restrictions(restr_path)

    pf_path = tmp_path / "portfolio_state.yaml"
    pf_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "portfolio_state/1.0",
                "as_of": "2026-09-02T09:00:00+00:00",
                "known_at": "2026-09-02T09:00:00+00:00",
                "nav": 1_000_000.0,
                "cash": 500_000.0,
                "holdings": [
                    {"symbol": "000001.SZ", "quantity": 1000, "price": 10.0},
                    {"symbol": "000001.SZ", "quantity": 2000, "price": 10.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="duplicate symbol"):
        load_portfolio_state(pf_path)

    cost_path = tmp_path / "cost_model.yaml"
    cost_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "cost_model/1.0",
                "as_of": "2026-09-02T09:00:00+00:00",
                "known_at": "2026-09-02T09:00:00+00:00",
                "per_symbol": [
                    {
                        "symbol": "000001.SZ",
                        "spread_bps": 2.0,
                        "impact_coefficient": 0.1,
                        "daily_volatility": 0.02,
                        "adv_currency": 1e7,
                    },
                    {
                        "symbol": "000001.SZ",
                        "spread_bps": 5.0,
                        "impact_coefficient": 0.1,
                        "daily_volatility": 0.02,
                        "adv_currency": 1e7,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="duplicate symbol"):
        load_cost_model(cost_path)

    with pytest.raises(ContractError, match="duplicates"):
        RiskModelSnapshot(
            as_of=_utc(2),
            known_at=_utc(2),
            symbols=("000001.SZ", "000001.SZ"),
            factor_names=("F1",),
            exposures=np.ones((2, 1)),
            factor_covariance=np.ones((1, 1)),
            specific_variance=np.ones(2),
        )


# ---------------------------------------------------------------------------
# FPE-14: Independent auditor multi-order VWAP + duplicate/omitted symbol checks
# ---------------------------------------------------------------------------


def test_fpe14_independent_auditors_vwap_duplicates_and_missing_holdings(tmp_path: Path) -> None:
    """Multi-order reference_price uses quantity-weighted average (matching PortfolioState);
    duplicate symbols/strategies and omitted held symbols fail audit."""
    pf_path = tmp_path / "portfolio_state.yaml"
    pf_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "portfolio_state/1.0",
                "as_of": "2026-09-02T09:00:00+00:00",
                "known_at": "2026-09-02T09:00:00+00:00",
                "nav": 1_000_000.0,
                "cash": 900_000.0,
                "holdings": [],
                "pending_orders": [
                    {"symbol": "A", "side": "BUY", "remaining_quantity": 1000, "reference_price": 10.0},
                    {"symbol": "A", "side": "BUY", "remaining_quantity": 3000, "reference_price": 20.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    restr_path = tmp_path / "restrictions.yaml"
    restr_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "trading_restrictions/1.0",
                "as_of": "2026-09-02T09:00:00+00:00",
                "known_at": "2026-09-02T09:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    policy = _stock_policy(tmp_path)
    # Quantity-weighted avg price = (1000*10 + 3000*20) / 4000 = 17.5 -> eff_weight = 4000 * 17.5 / 1e6 = 0.07
    res_ok = independent_audit_stock_target(
        rows=({"symbol": "A", "target_weight": 0.07, "current_weight": 0.07},),
        portfolio_state_path=pf_path,
        restrictions_path=restr_path,
        policy=policy.extension,
        tolerance=1e-6,
    )
    assert res_ok.passed

    res_dup = independent_audit_stock_target(
        rows=(
            {"symbol": "A", "target_weight": 0.07, "current_weight": 0.07},
            {"symbol": "A", "target_weight": 0.07, "current_weight": 0.07},
        ),
        portfolio_state_path=pf_path,
        restrictions_path=restr_path,
        policy=policy.extension,
        tolerance=1e-6,
    )
    assert not res_dup.passed
    assert "DUPLICATE_SYMBOL:A" in res_dup.violations

    res_missing = independent_audit_stock_target(
        rows=(),
        portfolio_state_path=pf_path,
        restrictions_path=restr_path,
        policy=policy.extension,
        tolerance=1e-6,
    )
    assert not res_missing.passed
    assert "MISSING_HELD_SYMBOL:A" in res_missing.violations

    # Strategy budget duplicate strategy check
    bundle_dir = tmp_path / "sb_bundle"
    bundle_dir.mkdir()
    (bundle_dir / "runtime_specs.json").write_text(
        '{"schema_version": "runtime_specs/1.0", "specs": {"s1": {"max_portfolio_weight": 0.5}}}',
        encoding="utf-8",
    )
    role_path = tmp_path / "role_evidence.yaml"
    role_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "role_evidence_set/1.0",
                "known_at": "2026-09-02T00:00:00+00:00",
                "strategies": [{"strategy_id": "s1", "qualified_functions": ["RETURN"], "limits": {}}],
            }
        ),
        encoding="utf-8",
    )
    sb_res = independent_audit_strategy_budget(
        allocations=(
            {"strategy_id": "s1", "allocation": 0.1},
            {"strategy_id": "s1", "allocation": 0.1},
        ),
        bundle_dir=bundle_dir,
        role_evidence_path=role_path,
        policy=_budget_policy().extension,
        tolerance=1e-6,
    )
    assert not sb_res.passed
    assert "DUPLICATE_STRATEGY:s1" in sb_res.violations


# ---------------------------------------------------------------------------
# FPE-15: Cost consistency in attribution.py & compare.py
# ---------------------------------------------------------------------------


def test_fpe15_attribution_and_compare_include_buy_tax_and_impact_exponent() -> None:
    """compare_stock_target_baselines and decompose_stock_target_objective must
    incorporate buy_tax and non-quadratic impact_exponent consistently."""
    data = StockTargetProblemData(
        symbols=("A",),
        alpha=np.array([0.05]),
        composite_variance=np.array([0.001]),
        current=np.array([0.0]),
        sellable=np.array([0.0]),
        caps=np.array([0.5]),
        buy_allowed=np.array([True]),
        sell_allowed=np.array([True]),
        participation_cap=np.array([0.5]),
        exposures=np.array([[1.0]]),
        factor_covariance=np.array([[0.01]]),
        specific_variance=np.array([0.01]),
        linear_cost=np.array([0.001]),
        sell_tax=0.001,
        buy_tax=0.002,
        quad_cost=np.array([0.1]),
        impact_exponent=1.5,
        max_total_allocation=0.5,
        max_turnover=0.5,
    )
    weights = np.array([0.25])
    expected_cost = 0.001 * 0.25 + 0.002 * 0.25 + 0.1 * (0.25**1.5)
    baselines = compare_stock_target_baselines(data, weights)
    assert math.isclose(baselines[0].predicted_cost, expected_cost, rel_tol=1e-12)

    policy_stub = SimpleNamespace(risk_aversion=1.0, uncertainty_penalty=0.1, turnover_penalty=0.0)
    decomp = decompose_stock_target_objective(data, weights, policy_stub)  # type: ignore[arg-type]
    assert math.isclose(decomp["buy_tax_cost"], -0.002 * 0.25, rel_tol=1e-12)
    assert math.isclose(decomp["quadratic_impact_cost"], -0.1 * (0.25**1.5), rel_tol=1e-12)


# ---------------------------------------------------------------------------
# FPE-16: ExecutionBundle.pending_symbols multi-order per symbol
# ---------------------------------------------------------------------------


def test_fpe16_execution_bundle_pending_symbols_tracks_per_order_id() -> None:
    """A terminal event on order o2 must not hide an open order o1 on the same symbol."""
    ref = ExecutionBundleRef(
        bundle_id="b1", portfolio_release_id="pr-1", decision_sha256="abc", created_at=_utc(2, 9)
    )
    events = (
        ExecutionEvent(
            event_id="e1",
            order_id="o1",
            portfolio_release_id="pr-1",
            symbol="000001.SZ",
            side="BUY",
            event_type=ExecutionEventType.SUBMITTED,
            quantity=100.0,
            price=None,
            timestamp=_utc(2, 9),
        ),
        ExecutionEvent(
            event_id="e2",
            order_id="o2",
            portfolio_release_id="pr-1",
            symbol="000001.SZ",
            side="BUY",
            event_type=ExecutionEventType.CANCELLED,
            quantity=50.0,
            price=None,
            timestamp=_utc(2, 10),
        ),
    )
    bundle = ExecutionBundle(ref=ref, events=events)
    assert bundle.pending_symbols() == ("000001.SZ",)


# ---------------------------------------------------------------------------
# FPE-17: Indicators (zero-var RuntimeWarning & NaN) + MacroControllerConfig
# ---------------------------------------------------------------------------


def test_fpe17_indicators_warning_free_and_finite() -> None:
    """Constant-return columns in correlation_concentration must emit zero RuntimeWarning;
    non-finite values in indicators and invalid MacroControllerConfig must fail closed."""
    panel = np.column_stack(
        [
            np.zeros(20),  # suspended / constant stock
            np.linspace(-0.02, 0.03, 20),
            np.linspace(0.01, -0.02, 20),
        ]
    )
    est = correlation_concentration(panel)
    assert 0.0 <= est.value <= 1.0

    with pytest.raises(ContractError):
        correlation_concentration(np.array([[0.01, float("nan")], [0.02, 0.01], [0.03, 0.02]]))
    with pytest.raises(ContractError):
        trend_strength(np.array([0.01, float("nan"), 0.02]))
    with pytest.raises(ContractError):
        realized_volatility(np.array([0.01, float("inf"), 0.02]), halflife=5.0)
    with pytest.raises(ContractError):
        realized_volatility(np.array([0.01, 0.02, 0.03]), halflife=float("nan"))
    with pytest.raises(ContractError):
        IndicatorEstimate(value=float("nan"), uncertainty=0.1, sample_size=10)
    with pytest.raises(ContractError):
        MacroControllerConfig(breadth_scale_bound=0.0)
    with pytest.raises(ContractError):
        MacroControllerConfig(vol_halflife=-5.0)
    with pytest.raises(ContractError):
        MacroControllerConfig(annualization=0)


# ---------------------------------------------------------------------------
# FPE-18: Alpha calibration, horizon cancellation/tie-break, composite inflation
# ---------------------------------------------------------------------------


def test_fpe18_alpha_calibration_horizon_and_composite_hardening() -> None:
    fit = fit_linear_calibration("s1", "5D", [1.0, 2.0, 3.0], [0.01, 0.02, 0.03])
    with pytest.raises(ContractError):
        apply_calibration(float("nan"), fit)
    with pytest.raises(ContractError):
        fit_linear_calibration("s1", "5D", [1.0, float("nan")], [0.01, 0.02])
    with pytest.raises(ContractError):
        CalibrationFit("s1", "5D", float("nan"), 1.0, 0.0, 1.0, 10)

    # Large half-life must not suffer 1 - exp(-x) cancellation to 0.0
    row_long = AlphaRow(
        strategy_id="s1",
        strategy_version="v1",
        model_sha256="sha",
        symbol="A",
        horizon=Horizon.D5,
        expected_return=0.01,
        forecast_std=0.02,
        confidence=1.0,
        decay_half_life_days=1e15,
        max_position_weight=0.2,
        max_adv_fraction=0.1,
        as_of=_utc(2),
        known_at=_utc(2),
    )
    adj = rescale_to_horizon(row_long, target_days=10)
    assert math.isclose(adj.expected_return, 0.02, rel_tol=1e-9)

    # Deterministic tie-breaking in merge_horizons(SELECT_NEAREST)
    r1 = AlphaRow(
        strategy_id="s1",
        strategy_version="v1",
        model_sha256="sha",
        symbol="A",
        horizon=Horizon.D1,
        expected_return=0.01,
        forecast_std=0.02,
        confidence=1.0,
        decay_half_life_days=10.0,
        max_position_weight=0.2,
        max_adv_fraction=0.1,
        as_of=_utc(2),
        known_at=_utc(2),
    )
    r5 = AlphaRow(
        strategy_id="s1",
        strategy_version="v1",
        model_sha256="sha",
        symbol="A",
        horizon=Horizon.D5,
        expected_return=0.05,
        forecast_std=0.02,
        confidence=1.0,
        decay_half_life_days=10.0,
        max_position_weight=0.2,
        max_adv_fraction=0.1,
        as_of=_utc(2),
        known_at=_utc(2),
    )
    # target_days=3 is equidistant from 1 and 5 -> order-invariant
    assert merge_horizons([r1, r5], 3, mode=HorizonMergeMode.SELECT_NEAREST) == merge_horizons(
        [r5, r1], 3, mode=HorizonMergeMode.SELECT_NEAREST
    )

    app = {
        "s1": ApplicabilityResult(
            strategy_id="s1",
            value=1.0,
            label=ApplicabilityLabel.FULL,
            factors=ApplicabilityFactors(1.0, 1.0, 1.0, 0.0, 1.0, 0.0),
            diagnostics=(),
        )
    }
    with pytest.raises(ContractError):
        synthesize_composite_alpha([r1], app, target_horizon_days=5, correlation_inflation=0.5)
    with pytest.raises(ContractError):
        synthesize_composite_alpha([r1], app, target_horizon_days=5, correlation_inflation=float("nan"))


# ---------------------------------------------------------------------------
# FPE-19: Runtime context, degradation, hashing, registry, StrategyReleaseSet, FeasibleTargetRow
# ---------------------------------------------------------------------------


def test_fpe19_core_contract_and_determinism_hardening(tmp_path: Path) -> None:
    ctx_path = tmp_path / "runtime_context.yaml"
    ctx_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "strategy_runtime_context/1.0",
                "source_id": "test",
                "source_version": "1.0",
                "as_of": "2026-09-02T09:00:00+00:00",
                "known_at": "2026-09-02T09:00:00+00:00",
                "strategies": [{"strategy_id": "s1", "regime_multiplier": ".nan", "degradation_score": 0.0}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_strategy_runtime_context(ctx_path)

    with pytest.raises(ContractError):
        apply_bounded_degradation(0.1, float("nan"))
    with pytest.raises(ValueError):
        quantize_float(0.1, float("nan"))
    with pytest.raises(ValueError):
        quantize_float(0.1, float("inf"))

    reg = CapabilityRegistry()
    m2 = CapabilityManifest("p", "2.0.0", "1.0", "c", True, DecisionLevel.STOCK_TARGET)
    m1 = CapabilityManifest("p", "1.0.0", "1.0", "c", True, DecisionLevel.STOCK_TARGET)
    reg.register(m2, lambda: None)
    reg.register(m1, lambda: None)
    assert [m.plugin_version for m in reg.manifests()] == ["1.0.0", "2.0.0"]

    with pytest.raises(ContractError):
        StrategyReleaseSet(
            schema_version="strategy_release/1.0",
            source_id="t",
            source_version="1.0",
            known_at=datetime(2026, 9, 2, 9, 0),  # naive datetime
        )

    with pytest.raises(ContractError):
        FeasibleTargetRow(symbol="A", feasible_weight=float("nan"))
    with pytest.raises(ContractError):
        FeasibleTargetRow(symbol="A", feasible_weight=-0.01)
