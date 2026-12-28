"""Convergent full-audit regression tests covering all 6 high-risk areas:
1. Optimizer infeasibility & ill-conditioned covariance
2. Hard constraint strictness (quantization, normalization, fallback, independent audit)
3. Suspended / limit-down / T+1 holding lock
4. qdata & upstream strategy-evaluation export-fpe contract compatibility
5. SPI determinism & invalid config fail-fast
6. Static gate (no silent except / no warnings)
"""

from __future__ import annotations

import ast
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_stock_target_end_to_end import _build_scenario

from fpe import PortfolioEngine
from fpe.core.contracts import (
    CostModelSnapshot,
    DecisionLevel,
    PortfolioState,
    RiskModelSnapshot,
    RunContext,
    RunStatus,
    StrategyReleaseSet,
    SymbolCostParams,
    TradingRestrictions,
)
from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.contracts.strategy import ApprovedBounds, StrategyReleaseEntry
from fpe.core.decision_spi import DecisionInputs
from fpe.core.errors import ContractError, DataBlocked, PolicyError, SolverFailure
from fpe.core.policy import FallbackStage, compile_policy, compile_strategy_budget_policy
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.run_spec import load_run_spec
from fpe.live.audit import independent_audit_stock_target
from fpe.live.model import StockTargetModel
from fpe.live.providers.alpha_parquet import AlphaSnapshotProvider, load_alpha_rows
from fpe.live.solver import StockTargetProblemData, solve_stock_target
from fpe.paper.audit import independent_audit_strategy_budget
from fpe.paper.model import StrategyBudgetModel, _risk_inputs, _solve_once
from fpe.paper.provider import ShortAlphaStrategyInputsProvider, load_strategy_dataset
from fpe.paper.types import RoleEvidence, ShortAlphaStrategyInputs, StrategyDataset, StrategyMetadata


def _dt(day: int = 2) -> datetime:
    return datetime(2026, 9, day, 0, 0, tzinfo=timezone.utc)


def _stock_target_problem(
    *,
    factor_covariance: np.ndarray | None = None,
    alpha: np.ndarray | None = None,
    current: np.ndarray | None = None,
    sellable: np.ndarray | None = None,
    caps: np.ndarray | None = None,
    buy_allowed: np.ndarray | None = None,
    sell_allowed: np.ndarray | None = None,
    sector_matrix: np.ndarray | None = None,
    max_sector_weight: float | None = None,
    max_total_allocation: float = 0.8,
    max_turnover: float = 1.0,
) -> StockTargetProblemData:
    n = 4
    return StockTargetProblemData(
        symbols=tuple(f"S{i}" for i in range(n)),
        alpha=np.array([0.02, 0.015, 0.01, 0.005]) if alpha is None else alpha,
        composite_variance=np.zeros(n),
        current=np.zeros(n) if current is None else current,
        sellable=np.zeros(n) if sellable is None else sellable,
        caps=np.full(n, 0.30) if caps is None else caps,
        buy_allowed=np.ones(n, dtype=bool) if buy_allowed is None else buy_allowed,
        sell_allowed=np.ones(n, dtype=bool) if sell_allowed is None else sell_allowed,
        participation_cap=np.full(n, 0.50),
        exposures=np.ones((n, 2)) * 0.5,
        factor_covariance=np.eye(2) * 0.01 if factor_covariance is None else factor_covariance,
        specific_variance=np.full(n, 1e-4),
        linear_cost=np.full(n, 1e-3),
        sell_tax=1e-3,
        quad_cost=np.full(n, 1e-3),
        max_total_allocation=max_total_allocation,
        max_turnover=max_turnover,
        sector_matrix=sector_matrix,
        max_sector_weight=max_sector_weight,
    )


# ---------------------------------------------------------------------------
# Area 1: Infeasible & ill-conditioned covariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cov",
    [
        np.zeros((2, 2)),  # singular zero
        np.ones((2, 2)) * 0.04,  # rank-1 singular
        np.array([[0.01, 0.05], [0.05, 0.01]]),  # indefinite / negative eigenvalue
        np.diag([1e4, 1e-12]),  # extreme condition number
    ],
)
def test_stock_target_ill_conditioned_and_singular_covariance_is_stable(cov: np.ndarray) -> None:
    pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.3},
            "solver": {"backend": "CLARABEL"},
        }
    ).extension
    out = solve_stock_target(_stock_target_problem(factor_covariance=cov), pol)
    assert out.status in ("optimal", "optimal_inaccurate")
    assert np.isfinite(out.weights).all()
    assert math.isfinite(out.objective_value)
    assert out.weights.min() >= -1e-6
    assert out.weights.sum() <= 0.8 + 1e-5


def test_stock_target_infeasible_sector_vs_locked_holding_fails_closed() -> None:
    pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.3},
            "solver": {"backend": "CLARABEL"},
        }
    ).extension
    # S0 & S1 locked at 0.20 each (=0.40 in sector 0), but sector 0 cap is 0.15 -> infeasible
    data = _stock_target_problem(
        current=np.array([0.20, 0.20, 0.0, 0.0]),
        sellable=np.zeros(4),
        sell_allowed=np.array([False, False, True, True]),
        sector_matrix=np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]),
        max_sector_weight=0.15,
    )
    with pytest.raises(SolverFailure, match="infeasible"):
        solve_stock_target(data, pol)


def test_stock_target_rejects_nonfinite_solver_output(monkeypatch: pytest.MonkeyPatch) -> None:
    import cvxpy as cp

    pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.3},
            "solver": {"backend": "CLARABEL"},
        }
    ).extension
    orig_solve = cp.Problem.solve

    def _poison_solve(self, *args, **kwargs):
        orig_solve(self, *args, **kwargs)
        for v in self.variables():
            if v.shape == (4,):
                v._value = np.array([np.nan, 0.0, 0.0, 0.0])
                break
        return self.value

    monkeypatch.setattr(cp.Problem, "solve", _poison_solve)
    with pytest.raises(SolverFailure, match="non-finite"):
        solve_stock_target(_stock_target_problem(), pol)


@pytest.mark.parametrize("method", ["SLSQP", "CLARABEL"])
def test_strategy_budget_all_equal_returns_and_nonfinite_fail_fast(method: str) -> None:
    sb_pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {
                "min_cash": 0.2,
                "max_total_allocation": 0.8,
                "default_max_strategy_weight": 0.5,
            },
            "solver": {"method": method},
        }
    ).extension
    # Non-finite returns must fail fast in _risk_inputs
    nan_rets = np.full((20, 2), np.nan)
    with pytest.raises(DataBlocked, match="non-finite"):
        _risk_inputs(nan_rets, sb_pol)

    # All-equal returns (singular zero covariance) must converge cleanly with finite weights
    eq_rets = np.full((25, 3), 0.001)
    role = RoleEvidence(
        "s0", "ELIGIBLE", ("RETURN",), ("RETURN",), "STANDALONE", ("oos",), "ev", "PASS", "PASS"
    )
    meta = {f"s{i}": StrategyMetadata(f"s{i}", "v1", None, 0.5, "sha", 0.0, role) for i in range(3)}
    ds = StrategyDataset(
        ("s0", "s1", "s2"), tuple(f"2026-01-{d:02d}" for d in range(1, 26)), eq_rets, meta, {}, "sc"
    )
    rm, cov = _risk_inputs(eq_rets, sb_pol)
    res = _solve_once(ds, ds.strategy_ids, eq_rets, rm, cov, np.zeros(3), np.full(3, 0.5), sb_pol)
    assert np.isfinite(res.weights).all()
    assert math.isfinite(res.objective)
    assert res.weights.sum() <= 0.8 + 1e-6


# ---------------------------------------------------------------------------
# Area 2: Hard constraints strictly never violated
# ---------------------------------------------------------------------------


def test_stock_target_quantization_trims_excess_without_breaching_constraints() -> None:
    """Coarse weight precision (0.01) rounding 3 stocks up to 0.27 each (=0.81 > 0.80)
    must trim excess cleanly using step=precision (not 10**(-precision)) without
    violating caps, participation_cap, or max_turnover."""
    pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.30},
            "solver": {"backend": "CLARABEL"},
            "common": {"decision_precision": {"weight": 0.01, "money": 1e-4}},
        }
    )
    symbols = ("A", "B", "C")
    release = StrategyReleaseSet(
        schema_version="strategy_release/2.0",
        source_id="test",
        source_version="1.0",
        known_at=_dt(1),
        releases={
            "s1": StrategyReleaseEntry(
                strategy_id="s1",
                strategy_version="v1",
                model_sha256="sha",
                approval_state="ACTIVE",
                approved_at=_dt(1),
                approved_horizons=("5D",),
                qualified_functions=("RETURN",),
                implementation_form="STANDALONE",
                approved_bounds=ApprovedBounds(),
            )
        },
    )
    alpha_rows = tuple(
        AlphaRow("s1", "v1", "sha", sym, Horizon.D5, 0.05, 0.01, 1.0, 5.0, 0.30, 0.50, _dt(), _dt())
        for sym in symbols
    )
    portfolio = PortfolioState(as_of=_dt(), known_at=_dt(), nav=1_000_000.0, cash=1_000_000.0)
    risk = RiskModelSnapshot(
        as_of=_dt(),
        known_at=_dt(),
        symbols=symbols,
        factor_names=("f1",),
        exposures=np.ones((3, 1)) * 0.1,
        factor_covariance=np.array([[1e-4]]),
        specific_variance=np.full(3, 1e-4),
        covered_symbols=symbols,
    )
    cost = CostModelSnapshot(
        as_of=_dt(),
        known_at=_dt(),
        commission_rate=0.0,
        sell_tax_rate=0.0,
        default_params=SymbolCostParams(0.0, 0.0, 0.01, 1e8),
    )
    restrictions = TradingRestrictions(
        as_of=_dt(), known_at=_dt(), max_gross=0.80, max_net=0.80, min_cash=0.20, max_turnover=0.80
    )
    ctx = RunContext("q-trim", _dt(3), _dt(3), DecisionLevel.STOCK_TARGET, pol.sha256, 1, Path("/tmp"))
    inputs = DecisionInputs(
        values={
            "strategy_release": release,
            "alpha": alpha_rows,
            "portfolio_state": portfolio,
            "risk_model": risk,
            "cost_model": cost,
            "restrictions": restrictions,
        }
    )
    sol = StockTargetModel().optimize(ctx, inputs, pol)
    total = sum(r.target_weight for r in sol.rows)
    assert total <= 0.80 + 1e-9
    assert all(0.0 <= r.target_weight <= 0.30 + 1e-9 for r in sol.rows)
    assert sol.audit["status"] == "PASS"


def test_strategy_budget_fallback_enforces_role_caps_family_exclusivity_and_vol_budget() -> None:
    """Fallback MINIMIZE_DEVIATION_FROM_CURRENT must enforce family exclusivity,
    role_max_allocations, and max_strategy_annual_vol_budget without failing audit."""
    pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {
                "min_cash": 0.2,
                "max_total_allocation": 0.8,
                "default_max_strategy_weight": 0.5,
                "role_max_allocations": {"RETURN": 0.30},
                "max_strategy_annual_vol_budget": 0.05,
            },
        }
    )
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0005, 0.015, size=(40, 3))
    role_r = RoleEvidence(
        "r", "ELIGIBLE", ("RETURN",), ("RETURN",), "STANDALONE", ("oos",), "ev", "PASS", "PASS"
    )
    # s0 and s1 share family "famA" and together exceed RETURN cap 0.30; s2 is another RETURN strategy
    meta = {
        "s0": StrategyMetadata("s0", "v1", "famA", 0.5, "sha", 0.25, role_r),
        "s1": StrategyMetadata("s1", "v2", "famA", 0.5, "sha", 0.20, role_r),
        "s2": StrategyMetadata("s2", "v1", "famB", 0.5, "sha", 0.25, role_r),
    }
    ds = StrategyDataset(
        ("s0", "s1", "s2"), tuple(f"2026-01-{d:02d}" for d in range(1, 41)), rets, meta, {}, "sc"
    )
    inputs = DecisionInputs(values={"strategy_returns": ShortAlphaStrategyInputs(ds, {})})
    ctx = RunContext("sb-fb", _dt(3), _dt(3), DecisionLevel.STRATEGY_BUDGET, pol.sha256, 1, Path("/tmp"))
    stage = FallbackStage(
        stage="HOLD_CURRENT",
        status_on_success=RunStatus.ANCHOR_FALLBACK,
        objective="MINIMIZE_DEVIATION_FROM_CURRENT",
    )
    sol = StrategyBudgetModel().fallback_solution(ctx, inputs, pol, stage)
    assert sol.audit["status"] == "PASS"
    by_id = {r.strategy_id: r.allocation for r in sol.allocations}
    # Family exclusivity: at most one of s0/s1 positive
    assert not (by_id["s0"] > 1e-6 and by_id["s1"] > 1e-6)
    # Role max cap respected
    assert sum(by_id.values()) <= 0.30 + 1e-7


def test_independent_auditors_reject_nan_weights(tmp_path: Path) -> None:
    """NaN weights must NEVER pass independent_audit_stock_target or independent_audit_strategy_budget."""
    _build_scenario(tmp_path, run_id="nan-audit")
    st_pol = compile_policy(yaml.safe_load((tmp_path / "policy.yaml").read_text(encoding="utf-8")))
    st_res = independent_audit_stock_target(
        rows=({"symbol": "SYM_A", "target_weight": float("nan"), "current_weight": 0.0},),
        portfolio_state_path=tmp_path / "portfolio_state.yaml",
        restrictions_path=tmp_path / "restrictions.yaml",
        policy=st_pol.extension,
        tolerance=1e-5,
    )
    assert not st_res.passed
    assert "NON_FINITE_WEIGHT:SYM_A" in st_res.violations

    bundle_dir = tmp_path / "sb_bundle"
    bundle_dir.mkdir()
    (bundle_dir / "runtime_specs.json").write_text(
        json.dumps(
            {
                "schema_version": "runtime_specs/1.0",
                "specs": {"alpha_a": {"strategy_version": "v1", "max_portfolio_weight": 0.3}},
            }
        ),
        encoding="utf-8",
    )
    role_path = tmp_path / "role_evidence.yaml"
    role_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "role_evidence_set/1.0",
                "known_at": "2026-09-02T00:00:00+00:00",
                "strategies": [{"strategy_id": "alpha_a", "qualified_functions": ["RETURN"], "limits": {}}],
            }
        ),
        encoding="utf-8",
    )
    sb_pol = compile_strategy_budget_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {
                "min_cash": 0.2,
                "max_total_allocation": 0.8,
                "default_max_strategy_weight": 0.45,
            },
        }
    )
    sb_res = independent_audit_strategy_budget(
        allocations=({"strategy_id": "alpha_a", "allocation": float("nan"), "selected": True},),
        bundle_dir=bundle_dir,
        role_evidence_path=role_path,
        policy=sb_pol,
        tolerance=1e-5,
    )
    assert not sb_res.passed
    assert "NON_FINITE_WEIGHT:alpha_a" in sb_res.violations


# ---------------------------------------------------------------------------
# Area 3: Suspended / limit-down holding lock
# ---------------------------------------------------------------------------


def test_halted_and_limit_down_non_grid_holdings_stay_locked_in_optimize_and_fallback(
    tmp_path: Path,
) -> None:
    """Previous holdings that are halted or limit_down with non-grid weights (e.g. 1/3 * 0.1)
    must remain strictly locked at their current weight in both PRIMARY and CASH_FALLBACK,
    while sellable holdings liquidate cleanly within max_turnover."""
    run_spec = _build_scenario(
        tmp_path,
        run_id="locked-non-grid",
        holdings=[
            {"symbol": "SYM_A", "quantity": 33_333.0, "sellable_quantity": 33_333.0, "price": 10.0},
            {"symbol": "SYM_B", "quantity": 33_333.0, "sellable_quantity": 33_333.0, "price": 10.0},
            {"symbol": "SYM_C", "quantity": 100_000.0, "sellable_quantity": 100_000.0, "price": 10.0},
        ],
    )
    rest = yaml.safe_load((tmp_path / "restrictions.yaml").read_text(encoding="utf-8"))
    rest["per_symbol"] = [
        {"symbol": "SYM_A", "halted": True},
        {"symbol": "SYM_B", "limit_down": True},
    ]
    rest["account"]["max_turnover"] = 0.05
    (tmp_path / "restrictions.yaml").write_text(yaml.safe_dump(rest), encoding="utf-8")

    # 1. Primary optimize locks SYM_A (halted) and SYM_B (limit_down)
    pol = yaml.safe_load((tmp_path / "policy.yaml").read_text(encoding="utf-8"))
    pol["common"] = {"decision_precision": {"weight": 0.001, "money": 1e-4}}
    (tmp_path / "policy.yaml").write_text(yaml.safe_dump(pol), encoding="utf-8")
    res_opt = PortfolioEngine().optimize(run_spec, publish=False)
    by_sym_opt = {r["symbol"]: r["target_weight"] for r in res_opt.portfolio_release["rows"]}
    expected_locked = 33_333.0 * 10.0 / 10_000_000.0
    assert by_sym_opt["SYM_A"] == pytest.approx(expected_locked, abs=1e-9)
    assert by_sym_opt["SYM_B"] >= expected_locked - 1e-9

    # 2. CASH fallback locks SYM_A & SYM_B and respects max_turnover=0.05 on SYM_C
    pol["solver"]["max_iterations"] = 1
    pol["common"]["fallback_ladder"] = [
        {"stage": "PRIMARY", "objective": "PRIMARY", "status_on_success": "OPTIMAL"},
        {"stage": "CASH_FALLBACK", "objective": "CASH", "status_on_success": "CASH_FALLBACK"},
    ]
    (tmp_path / "policy.yaml").write_text(yaml.safe_dump(pol), encoding="utf-8")
    res_fb = PortfolioEngine().optimize(run_spec, publish=False)
    assert res_fb.status == "CASH_FALLBACK"
    by_sym_fb = {r["symbol"]: r["target_weight"] for r in res_fb.portfolio_release["rows"]}
    assert by_sym_fb["SYM_A"] == pytest.approx(expected_locked, abs=1e-9)
    assert by_sym_fb["SYM_B"] == pytest.approx(expected_locked, abs=1e-9)
    # SYM_C started at 0.10 and max_turnover is 0.05 -> target must be >= 0.05
    assert by_sym_fb["SYM_C"] >= 0.05 - 1e-9


# ---------------------------------------------------------------------------
# Area 4: qdata & export-fpe contract compatibility
# ---------------------------------------------------------------------------


def test_alpha_parquet_missing_file_and_columns_raise_data_blocked(tmp_path: Path) -> None:
    provider = AlphaSnapshotProvider()
    ctx = RunContext("a-blk", _dt(3), _dt(3), DecisionLevel.STOCK_TARGET, "0" * 64, 1, tmp_path)

    missing_ref = InputRef(
        "alpha", InputKind.ALPHA_SNAPSHOT, provider.provider_id, {"primary": tmp_path / "nope.parquet"}
    )
    with pytest.raises(DataBlocked, match="not found"):
        provider.header(missing_ref, ctx, None)

    bad_pq = tmp_path / "bad_alpha.parquet"
    pd.DataFrame({"symbol": ["000001.SZ"], "expected_return": [0.01]}).to_parquet(bad_pq, index=False)
    bad_ref = InputRef("alpha", InputKind.ALPHA_SNAPSHOT, provider.provider_id, {"primary": bad_pq})
    with pytest.raises(DataBlocked, match="missing required timestamp columns"):
        provider.header(bad_ref, ctx, None)


def test_alpha_parquet_loads_preset_and_weights_sha256_for_export_fpe_gate(tmp_path: Path) -> None:
    """Alpha parquet columns preset and weights_sha256 must populate AlphaRow.extensions
    so export-fpe's approved_presets / weights_sha256 passport boundary is enforced."""
    run_spec = _build_scenario(tmp_path, run_id="export-fpe-preset")
    rel = yaml.safe_load((tmp_path / "strategy_release.yaml").read_text(encoding="utf-8"))
    rel["schema_version"] = "strategy_release/2.0"
    rel["releases"][0]["approved_presets"] = ["default_1x"]
    rel["releases"][0]["weights_sha256"] = "expected-weights-sha"
    (tmp_path / "strategy_release.yaml").write_text(yaml.safe_dump(rel), encoding="utf-8")

    df = pd.read_parquet(tmp_path / "alpha.parquet")
    df["preset"] = "default_1x"
    df["weights_sha256"] = "expected-weights-sha"
    df.to_parquet(tmp_path / "alpha.parquet", index=False)

    rows = load_alpha_rows(tmp_path / "alpha.parquet", known_at_cutoff=_dt(5))
    assert rows[0].extensions["preset"] == "default_1x"
    assert rows[0].extensions["weights_sha256"] == "expected-weights-sha"
    assert PortfolioEngine().validate(run_spec)["status"] == "VALID"

    # Tamper preset -> must fail validation
    df["preset"] = "unapproved_preset"
    df.to_parquet(tmp_path / "alpha.parquet", index=False)
    with pytest.raises(ContractError, match="unapproved preset"):
        PortfolioEngine().validate(run_spec)


def test_strategy_dataset_rejects_inf_returns_and_naive_known_at_in_header(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    dates = pd.date_range("2026-07-01", periods=10, freq="B")
    df = pd.DataFrame(
        {
            "strategy_id": ["s1"] * 10,
            "strategy_version": ["v1"] * 10,
            "scenario_id": ["se_1x"] * 10,
            "trade_date": dates,
            "net_return": [0.001] * 9 + [float("inf")],
        }
    )
    df.to_parquet(bundle / "standalone_strategy_daily_pnl.parquet", index=False)
    (bundle / "runtime_specs.json").write_text(
        json.dumps({"schema_version": "runtime_specs/1.0", "specs": {"s1": {"strategy_version": "v1"}}}),
        encoding="utf-8",
    )
    role_path = tmp_path / "role_evidence.yaml"
    role_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "role_evidence_set/1.0",
                "known_at": "2026-09-02T00:00:00",  # naive, missing timezone
                "strategies": [],
            }
        ),
        encoding="utf-8",
    )
    base_path = tmp_path / "base_profile.yaml"
    base_path.write_text(
        yaml.safe_dump({"strategies": [{"strategy_id": "s1", "version": "v1"}]}), encoding="utf-8"
    )

    pol = compile_strategy_budget_policy(
        {"schema_version": "portfolio_policy/1.0", "decision_level": "STRATEGY_BUDGET"}
    )
    with pytest.raises(DataBlocked, match="non-finite"):
        load_strategy_dataset(bundle, role_path, base_path, pol, known_at_cutoff=_dt(5))

    provider = ShortAlphaStrategyInputsProvider()
    ref = InputRef(
        "strategy_returns",
        InputKind.STRATEGY_RETURNS_BUNDLE,
        provider.provider_id,
        {"bundle": bundle, "role_evidence": role_path, "base_profile": base_path},
    )
    ctx = RunContext("hdr-tz", _dt(3), _dt(3), DecisionLevel.STRATEGY_BUDGET, "0" * 64, 1, tmp_path)
    with pytest.raises(ContractError, match="timezone"):
        provider.header(ref, ctx, pol)


# ---------------------------------------------------------------------------
# Area 5: SPI determinism & invalid config fail-fast
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_raw",
    [
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "objective": {"risk_aversion": float("nan")},
        },
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "solver": {"max_iterations": 0},
        },
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "solver": {"tolerance": float("inf")},
        },
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "objective": {"correlation_inflation": float("nan")},
        },
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "solver": {"eps_abs": -1e-6},
        },
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "common": {"audit_tolerance": {"absolute": float("nan")}},
        },
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "common": {
                "fallback_ladder": [
                    {"stage": "PRIMARY", "status_on_success": "OPTIMAL"},
                    {
                        "stage": "DERISK",
                        "objective": "RISK_REDUCING_ONLY_TRADES",
                        "status_on_success": "ANCHOR_FALLBACK",
                        "overrides": {"derisk_factor": -0.5},
                    },
                ]
            },
        },
    ],
)
def test_invalid_policy_configs_fail_fast(bad_raw: dict) -> None:
    with pytest.raises(PolicyError):
        compile_policy(bad_raw)


def test_run_spec_empty_run_id_fails_fast(tmp_path: Path) -> None:
    run_spec = _build_scenario(tmp_path, run_id="valid-id")
    raw = yaml.safe_load(run_spec.read_text(encoding="utf-8"))
    raw["run_id"] = "   "
    run_spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ContractError, match="run_id"):
        load_run_spec(run_spec)


def test_spi_determinism_repeated_solves_produce_identical_weights_and_hash(tmp_path: Path) -> None:
    run_spec = _build_scenario(tmp_path, run_id="det-check")
    engine = PortfolioEngine()
    results = [engine.optimize(run_spec, publish=False) for _ in range(3)]
    shas = {r.decision_sha256 for r in results}
    assert len(shas) == 1
    weights_list = [[row["target_weight"] for row in r.portfolio_release["rows"]] for r in results]
    assert weights_list[0] == weights_list[1] == weights_list[2]


# ---------------------------------------------------------------------------
# Area 6: Static gate — zero bare except or silent except Exception in src/fpe
# ---------------------------------------------------------------------------


def test_no_bare_or_silent_broad_except_in_src() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "fpe"
    offenders: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None:
                offenders.append(f"{py_file.relative_to(src_root)}:{node.lineno}: bare except")
            elif isinstance(node.type, ast.Name) and node.type.id == "Exception":
                has_raise = any(isinstance(sub, ast.Raise) for sub in ast.walk(node))
                if not has_raise:
                    offenders.append(
                        f"{py_file.relative_to(src_root)}:{node.lineno}: silent except Exception"
                    )
    assert offenders == [], f"Found silent/bare except handlers: {offenders}"
