from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fpe.core.contracts import (
    ApprovedBounds,
    CostModelSnapshot,
    DecisionLevel,
    Holding,
    PortfolioState,
    RiskModelSnapshot,
    RunContext,
    RunStatus,
    StrategyReleaseEntry,
    StrategyReleaseSet,
    SymbolCostParams,
    ThresholdCondition,
    TradingRestrictions,
)
from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.decision_spi import DecisionInputs
from fpe.core.errors import ContractError, DataBlocked, ModelBlocked, PolicyError, TemporalError
from fpe.core.orchestrator import validate
from fpe.core.policy import FallbackStage, compile_policy
from fpe.core.temporal import assert_row_known_at_admissible
from fpe.core.yaml_io import write_yaml
from fpe.live.market_context.macro_controller import effective_strategy_caps
from fpe.live.model import StockTargetModel
from fpe.live.providers.alpha_parquet import load_alpha_rows
from fpe.live.providers.risk_factor import load_risk_model
from fpe.live.providers.strategy_release import load_strategy_release_set
from fpe.live.solver import StockTargetProblemData, solve_stock_target
from fpe.live.types import StockTargetRow, StockTargetSolution
from fpe.paper.model import StrategyBudgetModel, _volatility_tightened_caps
from fpe.paper.provider import load_strategy_dataset
from fpe.paper.types import (
    AllocationRow,
    RoleEvidence,
    ShortAlphaStrategyInputs,
    StrategyBudgetSolution,
    StrategyDataset,
    StrategyMetadata,
)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def _make_strategy_dataset() -> StrategyDataset:
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.01, size=(30, 2))
    dates = tuple(f"2026-01-{i + 1:02d}" for i in range(30))
    role_a = RoleEvidence(
        strategy_id="s_a",
        eligibility_state="ELIGIBLE",
        intended_functions=("RETURN",),
        qualified_functions=("RETURN",),
        implementation_form="STANDALONE",
        return_sources=("alpha",),
        evidence_id="ev_a",
        logic_status="PASS",
        empirical_status="PASS",
    )
    role_b = RoleEvidence(
        strategy_id="s_b",
        eligibility_state="ELIGIBLE",
        intended_functions=("PROTECTION",),
        qualified_functions=("PROTECTION",),
        implementation_form="STANDALONE",
        return_sources=("hedge",),
        evidence_id="ev_b",
        logic_status="PASS",
        empirical_status="PASS",
    )
    meta = {
        "s_a": StrategyMetadata("s_a", "1.0", None, 0.5, "sha_a", 0.3, role_a),
        "s_b": StrategyMetadata("s_b", "1.0", None, 0.5, "sha_b", 5e-7, role_b),
    }
    return StrategyDataset(
        strategy_ids=("s_a", "s_b"),
        dates=dates,
        returns=returns,
        metadata=meta,
        source_hashes={},
        scenario_id="base",
    )


def test_fpe20_orchestrator_blocks_expired_valid_until_by_default(tmp_path: Path) -> None:
    """FPE-20: Expired snapshot valid_until under default BLOCK staleness must raise DataBlocked."""
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    dates = pd.date_range("2026-08-01", periods=10, freq="B")
    df = pd.DataFrame(
        {
            "strategy_id": ["s1"] * len(dates),
            "strategy_version": ["1.0"] * len(dates),
            "scenario_id": ["base"] * len(dates),
            "trade_date": dates,
            "net_return": np.linspace(0.001, 0.002, len(dates)),
        }
    )
    df.to_parquet(bundle_dir / "standalone_strategy_daily_pnl.parquet", index=False)
    (bundle_dir / "runtime_specs.json").write_text(
        '{"schema_version": "runtime_specs/1.0", "specs": {"s1": {"strategy_version": "1.0", "max_portfolio_weight": 0.5}}}',
        encoding="utf-8",
    )
    role_path = tmp_path / "role_evidence.yaml"
    write_yaml(
        role_path,
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": "2026-09-01T00:00:00Z",
            "strategies": [
                {
                    "strategy_id": "s1",
                    "eligibility_state": "ELIGIBLE",
                    "intended_functions": ["RETURN"],
                    "qualified_functions": ["RETURN"],
                    "implementation_form": "STANDALONE",
                    "return_sources": ["alpha"],
                    "evidence_id": "ev1",
                    "logic_status": "PASS",
                    "empirical_status": "PASS",
                }
            ],
        },
    )
    base_profile_path = tmp_path / "base_profile.yaml"
    write_yaml(
        base_profile_path,
        {
            "schema_version": "short_alpha_profile/1.0",
            "strategies": [{"strategy_id": "s1", "version": "1.0", "allocation": 0.1}],
        },
    )
    runtime_ctx_path = tmp_path / "runtime_ctx.yaml"
    write_yaml(
        runtime_ctx_path,
        {
            "schema_version": "strategy_runtime_context/1.0",
            "source_id": "ctx_src",
            "source_version": "1.0",
            "as_of": "2026-09-01T00:00:00Z",
            "known_at": "2026-09-01T00:00:00Z",
            "valid_until": "2026-09-02T00:00:00Z",
            "strategies": [{"strategy_id": "s1", "regime_multiplier": 1.0, "degradation_score": 0.0}],
        },
    )
    policy_path = tmp_path / "policy.yaml"
    write_yaml(
        policy_path,
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "regime_scaling_enabled": True,
            "constraints": {"min_cash": 0.0, "max_total_allocation": 1.0, "default_max_strategy_weight": 0.5},
        },
    )
    spec_path = tmp_path / "run_spec.yaml"
    write_yaml(
        spec_path,
        {
            "schema_version": "run_spec/2.0",
            "run_id": "test_stale_block",
            "decision_at": "2026-09-05T00:00:00Z",
            "known_at_cutoff": "2026-09-05T00:00:00Z",
            "valid_from": "2026-09-05",
            "decision_level": "STRATEGY_BUDGET",
            "policy": str(policy_path),
            "inputs": [
                {
                    "name": "strategy_returns",
                    "kind": "STRATEGY_RETURNS_BUNDLE",
                    "provider": "fpe.providers.strategy.short_alpha_bundle",
                    "paths": {
                        "bundle": str(bundle_dir),
                        "role_evidence": str(role_path),
                        "base_profile": str(base_profile_path),
                    },
                },
                {
                    "name": "strategy_runtime_context",
                    "kind": "STRATEGY_RUNTIME_CONTEXT",
                    "provider": "fpe.providers.strategy.runtime_context",
                    "path": str(runtime_ctx_path),
                },
            ],
        },
    )
    with pytest.raises(DataBlocked, match="valid_until"):
        validate(spec_path)


def test_fpe21_stock_and_strategy_audit_detect_order_duplicate_and_unknown() -> None:
    """FPE-21: StockTargetModel.audit & StrategyBudgetModel.audit catch order, duplicate, and unknown IDs."""
    # StrategyBudgetModel.audit duplicate & unknown strategy
    dataset = _make_strategy_dataset()
    sb_policy = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {"min_cash": 0.0, "max_total_allocation": 1.0, "default_max_strategy_weight": 0.5},
        }
    )
    sb_inputs = DecisionInputs(
        values={"strategy_returns": ShortAlphaStrategyInputs(dataset=dataset, base_profile={})},
        input_headers={},
    )
    sb_model = StrategyBudgetModel()
    dup_solution = StrategyBudgetSolution(
        status=RunStatus.OPTIMAL,
        allocations=(
            AllocationRow("s_a", "1.0", None, 0.3, True, ("RETURN",), "SELECTED"),
            AllocationRow("s_a", "1.0", None, 0.3, True, ("RETURN",), "SELECTED"),
            AllocationRow("s_ghost", "1.0", None, 0.1, True, ("RETURN",), "SELECTED"),
        ),
        expected_daily_return=0.0,
        expected_annual_return=0.0,
        predicted_annual_volatility=0.0,
        predicted_daily_cvar=0.0,
        cash_weight=0.3,
        objective_value=0.0,
        solver_metadata={},
        audit={},
    )
    sb_audit = sb_model.audit(dup_solution, sb_inputs, sb_policy)
    assert not sb_audit.passed
    assert "DUPLICATE_STRATEGY:s_a" in sb_audit.violations
    assert "UNKNOWN_STRATEGY:s_ghost" in sb_audit.violations

    # StockTargetModel.audit reversed order vs duplicate/unknown/missing
    t0 = _utc(2026, 9, 1)
    st_policy = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.0, "default_max_position_weight": 0.5},
        }
    )
    release = StrategyReleaseEntry(
        strategy_id="strat1",
        strategy_version="1.0",
        model_sha256="abc",
        approval_state="ACTIVE",
        approved_at=t0,
        approved_horizons=("5D",),
        qualified_functions=("RETURN",),
        implementation_form="STANDALONE",
        approved_bounds=ApprovedBounds(),
    )
    alpha_rows = (
        AlphaRow("strat1", "1.0", "abc", "AAA", Horizon.D5, 0.01, 0.02, 1.0, 5.0, 0.10, 0.1, t0, t0),
        AlphaRow("strat1", "1.0", "abc", "BBB", Horizon.D5, 0.01, 0.02, 1.0, 5.0, 0.50, 0.1, t0, t0),
    )
    st_inputs = DecisionInputs(
        values={
            "strategy_release": StrategyReleaseSet("strategy_release/1.0", "s", "1", t0, {"strat1": release}),
            "alpha": alpha_rows,
            "portfolio_state": PortfolioState(as_of=t0, known_at=t0, nav=1e6, cash=1e6),
            "risk_model": RiskModelSnapshot(
                as_of=t0,
                known_at=t0,
                symbols=("AAA", "BBB"),
                factor_names=("f1",),
                exposures=[[1.0], [1.0]],
                factor_covariance=[[0.01]],
                specific_variance=[0.01, 0.01],
            ),
            "cost_model": CostModelSnapshot(
                as_of=t0,
                known_at=t0,
                commission_rate=0.0003,
                sell_tax_rate=0.001,
                default_params=SymbolCostParams(5.0, 0.1, 0.02, 1e8),
            ),
            "restrictions": TradingRestrictions(as_of=t0, known_at=t0),
        },
        input_headers={},
    )
    st_model = StockTargetModel()
    # Reversed order where BBB=0.30 (valid for BBB cap 0.50) and AAA=0.05 (valid for AAA cap 0.10)
    reversed_valid = StockTargetSolution(
        status=RunStatus.OPTIMAL,
        rows=(
            StockTargetRow("BBB", 0.30, 0.0, 0.30, "SOLVED"),
            StockTargetRow("AAA", 0.05, 0.0, 0.05, "SOLVED"),
        ),
        cancel_suggestions=(),
        cash_weight=0.65,
        expected_alpha=0.0,
        predicted_risk=0.0,
        predicted_cost=0.0,
        objective_value=0.0,
        solver_metadata={},
        audit={},
    )
    assert st_model.audit(reversed_valid, st_inputs, st_policy).passed

    # Duplicate/unknown/missing symbols caught cleanly
    bad_rows = StockTargetSolution(
        status=RunStatus.OPTIMAL,
        rows=(
            StockTargetRow("AAA", 0.05, 0.0, 0.05, "SOLVED"),
            StockTargetRow("AAA", 0.05, 0.0, 0.05, "SOLVED"),
            StockTargetRow("ZZZ", 0.05, 0.0, 0.05, "SOLVED"),
        ),
        cancel_suggestions=(),
        cash_weight=0.85,
        expected_alpha=0.0,
        predicted_risk=0.0,
        predicted_cost=0.0,
        objective_value=0.0,
        solver_metadata={},
        audit={},
    )
    st_audit = st_model.audit(bad_rows, st_inputs, st_policy)
    assert not st_audit.passed
    assert "DUPLICATE_SYMBOL:AAA" in st_audit.violations
    assert "UNKNOWN_SYMBOL:ZZZ" in st_audit.violations
    assert "MISSING_SYMBOL:BBB" in st_audit.violations


def test_fpe22_paper_fallback_consistency_derisk_validation_and_zero_var_vol_cap() -> None:
    """FPE-22: Zero-variance vol cap emits no RuntimeWarning; fallback zeros sub-epsilon dust and validates derisk_factor."""
    dataset = _make_strategy_dataset()
    policy = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {
                "min_cash": 0.0,
                "max_total_allocation": 1.0,
                "default_max_strategy_weight": 0.5,
                "max_strategy_annual_vol_budget": 0.10,
            },
        }
    )
    # Zero-variance diagonal must NOT trigger RuntimeWarning: divide by zero
    caps = _volatility_tightened_caps(np.array([0.5, 0.5]), np.diag([0.0, 0.0001]), policy.extension)
    assert np.isfinite(caps).all()
    assert caps[0] == pytest.approx(0.5)

    model = StrategyBudgetModel()
    ctx = RunContext(
        "r1",
        _utc(2026, 9, 1),
        _utc(2026, 9, 1),
        DecisionLevel.STRATEGY_BUDGET,
        policy.sha256,
        0,
        Path("/tmp"),
    )
    inputs = DecisionInputs(
        values={"strategy_returns": ShortAlphaStrategyInputs(dataset=dataset, base_profile={})},
        input_headers={},
    )
    # Invalid derisk_factor raises ModelBlocked
    bad_stage = FallbackStage(
        stage="DERISK",
        status_on_success=RunStatus.ANCHOR_FALLBACK,
        objective="RISK_REDUCING_ONLY_TRADES",
        overrides={"derisk_factor": float("nan")},
    )
    with pytest.raises(ModelBlocked, match="derisk_factor"):
        model.fallback_solution(ctx, inputs, policy, bad_stage)

    # Sub-epsilon current weight (5e-7 < 1e-6) must be zeroed so allocations sum + cash == 1.0
    hold_stage = FallbackStage(
        stage="HOLD",
        status_on_success=RunStatus.ANCHOR_FALLBACK,
        objective="MINIMIZE_DEVIATION_FROM_CURRENT",
    )
    sol = model.fallback_solution(ctx, inputs, policy, hold_stage)
    alloc_sum = sum(row.allocation for row in sol.allocations)
    assert alloc_sum + sol.cash_weight == pytest.approx(1.0, abs=1e-7)
    row_b = next(r for r in sol.allocations if r.strategy_id == "s_b")
    assert not row_b.selected
    assert row_b.allocation == 0.0


def test_fpe23_provider_and_macro_controller_reject_nan_and_out_of_range_caps(tmp_path: Path) -> None:
    """FPE-23: Reject NaN or >1.0 caps and invalid current_weight instead of silently clamping."""
    with pytest.raises(ContractError, match="card_max_weight"):
        effective_strategy_caps(card_max_weights={"s1": 5.0}, applicability_map={}, dispersion_cap=0.10)
    with pytest.raises(ContractError, match="card_max_weight"):
        effective_strategy_caps(
            card_max_weights={"s1": float("inf")}, applicability_map={}, dispersion_cap=0.10
        )

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    dates = pd.date_range("2026-08-01", periods=10, freq="B")
    pd.DataFrame(
        {
            "strategy_id": ["s1"] * len(dates),
            "strategy_version": ["1.0"] * len(dates),
            "scenario_id": ["base"] * len(dates),
            "trade_date": dates,
            "net_return": np.linspace(0.001, 0.002, len(dates)),
        }
    ).to_parquet(bundle_dir / "standalone_strategy_daily_pnl.parquet", index=False)
    (bundle_dir / "runtime_specs.json").write_text(
        '{"schema_version": "runtime_specs/1.0", "specs": {"s1": {"strategy_version": "1.0", "max_portfolio_weight": 5.0}}}',
        encoding="utf-8",
    )
    role_path = tmp_path / "role.yaml"
    write_yaml(
        role_path,
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": "2026-09-01T00:00:00Z",
            "strategies": [
                {
                    "strategy_id": "s1",
                    "eligibility_state": "ELIGIBLE",
                    "intended_functions": ["RETURN"],
                    "qualified_functions": ["RETURN"],
                    "implementation_form": "STANDALONE",
                    "return_sources": ["alpha"],
                    "evidence_id": "ev1",
                    "logic_status": "PASS",
                    "empirical_status": "PASS",
                }
            ],
        },
    )
    base_path = tmp_path / "base.yaml"
    write_yaml(
        base_path,
        {
            "schema_version": "short_alpha_profile/1.0",
            "strategies": [{"strategy_id": "s1", "version": "1.0", "allocation": 0.1}],
        },
    )
    policy = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {"min_cash": 0.0, "max_total_allocation": 1.0, "default_max_strategy_weight": 0.2},
        }
    ).extension
    with pytest.raises(ContractError, match="invalid strategy cap"):
        load_strategy_dataset(bundle_dir, role_path, base_path, policy, known_at_cutoff=_utc(2026, 9, 5))

    # Fix cap, poison base_profile allocation with negative weight
    (bundle_dir / "runtime_specs.json").write_text(
        '{"schema_version": "runtime_specs/1.0", "specs": {"s1": {"strategy_version": "1.0", "max_portfolio_weight": 0.2}}}',
        encoding="utf-8",
    )
    write_yaml(
        base_path,
        {
            "schema_version": "short_alpha_profile/1.0",
            "strategies": [{"strategy_id": "s1", "version": "1.0", "allocation": -0.5}],
        },
    )
    with pytest.raises(ContractError, match="invalid base profile allocation"):
        load_strategy_dataset(bundle_dir, role_path, base_path, policy, known_at_cutoff=_utc(2026, 9, 5))


def test_fpe24_policy_contracts_and_temporal_guards() -> None:
    """FPE-24: NaN role caps, non-list fallback_ladder, NaN kill-switch, min_net > max_net, frozen_weight, naive temporal."""
    with pytest.raises(PolicyError, match="role_max_allocations"):
        compile_policy(
            {
                "schema_version": "portfolio_policy/1.0",
                "decision_level": "STRATEGY_BUDGET",
                "constraints": {"role_max_allocations": {"RETURN": float("nan")}},
            }
        )
    with pytest.raises(PolicyError, match="fallback_ladder must be a list"):
        compile_policy(
            {
                "schema_version": "portfolio_policy/1.0",
                "decision_level": "STRATEGY_BUDGET",
                "common": {"fallback_ladder": "not_a_list"},
            }
        )
    cond = ThresholdCondition(metric="drawdown", operator="lt", threshold=-0.1, action="ZERO")
    with pytest.raises(ContractError, match="finite"):
        cond.triggered(float("nan"))

    t0 = _utc(2026, 9, 1)
    with pytest.raises(ContractError, match="min_net"):
        TradingRestrictions(as_of=t0, known_at=t0, min_net=0.8, max_net=0.5)

    h = Holding(symbol="AAA", quantity=100.0, sellable_quantity=100.0 + 1e-10, price=10.0)
    ps = PortfolioState(as_of=t0, known_at=t0, nav=10000.0, cash=9000.0, holdings={"AAA": h})
    assert ps.frozen_weight("AAA") >= 0.0

    ctx = RunContext("r", t0, t0, DecisionLevel.STOCK_TARGET, "sha", 0, Path("/tmp"))
    with pytest.raises(TemporalError, match="timezone"):
        assert_row_known_at_admissible(datetime(2026, 9, 1), t0, ctx, component_id="c")


def test_fpe25_solver_no_double_counting_on_close_impact_exponents() -> None:
    """FPE-25: Distinct impact exponents within 1e-12 must not double-count impact cost."""
    policy = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "solver": {"backend": "CLARABEL"},
        }
    ).extension
    base_kwargs = dict(
        symbols=("A", "B"),
        alpha=np.array([0.05, 0.05]),
        composite_variance=np.array([0.0, 0.0]),
        current=np.array([0.0, 0.0]),
        sellable=np.array([0.0, 0.0]),
        caps=np.array([0.5, 0.5]),
        buy_allowed=np.array([True, True]),
        sell_allowed=np.array([True, True]),
        participation_cap=np.array([0.5, 0.5]),
        exposures=np.zeros((2, 1)),
        factor_covariance=np.zeros((1, 1)),
        specific_variance=np.array([0.01, 0.01]),
        linear_cost=np.array([0.0, 0.0]),
        sell_tax=0.0,
        quad_cost=np.array([0.5, 0.5]),
        max_total_allocation=0.8,
        max_turnover=0.8,
    )
    out_same = solve_stock_target(
        StockTargetProblemData(**base_kwargs, impact_exponent=np.array([1.5, 1.5])), policy
    )
    out_close = solve_stock_target(
        StockTargetProblemData(**base_kwargs, impact_exponent=np.array([1.5, 1.5 + 5e-13])), policy
    )
    assert np.allclose(out_same.weights, out_close.weights, atol=1e-5)
    assert out_same.objective_value == pytest.approx(out_close.objective_value, rel=1e-4)


def test_fpe26_providers_reject_duplicate_alpha_and_missing_fields(tmp_path: Path) -> None:
    """FPE-26: Duplicate (strategy_id, symbol, horizon) in alpha parquet and missing fields in risk/release raise ContractError."""
    t0 = _utc(2026, 9, 1)
    alpha_path = tmp_path / "alpha.parquet"
    pd.DataFrame(
        [
            {
                "strategy_id": "s1",
                "strategy_version": "1.0",
                "model_sha256": "abc",
                "symbol": "000001.SZ",
                "horizon": "5D",
                "expected_return": 0.01,
                "forecast_std": 0.02,
                "confidence": 0.9,
                "decay_half_life_days": 5.0,
                "max_position_weight": 0.05,
                "max_adv_fraction": 0.1,
                "as_of": t0,
                "known_at": t0,
            },
            {
                "strategy_id": "s1",
                "strategy_version": "1.0",
                "model_sha256": "abc",
                "symbol": "000001.SZ",
                "horizon": "5D",
                "expected_return": 0.02,
                "forecast_std": 0.02,
                "confidence": 0.9,
                "decay_half_life_days": 5.0,
                "max_position_weight": 0.05,
                "max_adv_fraction": 0.1,
                "as_of": t0,
                "known_at": t0,
            },
        ]
    ).to_parquet(alpha_path, index=False)
    with pytest.raises(ContractError, match="duplicate alpha row"):
        load_alpha_rows(alpha_path, known_at_cutoff=_utc(2026, 9, 5))

    bad_risk = tmp_path / "risk.json"
    bad_risk.write_text(
        '{"schema_version": "risk_model/1.0", "as_of": "2026-09-01T00:00:00Z", "known_at": "2026-09-01T00:00:00Z"}',
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="missing required field"):
        load_risk_model(bad_risk)

    bad_rel = tmp_path / "release.yaml"
    write_yaml(
        bad_rel,
        {
            "schema_version": "strategy_release/1.0",
            "source_id": "s",
            "source_version": "1",
            "known_at": "2026-09-01T00:00:00Z",
            "releases": [
                {
                    "strategy_id": "s1",
                    "approved_at": "2026-09-01T00:00:00Z",
                    "kill_conditions": [{"metric": "dd"}],
                }
            ],
        },
    )
    with pytest.raises(ContractError, match="missing required field"):
        load_strategy_release_set(bad_rel)
