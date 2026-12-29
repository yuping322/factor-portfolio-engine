from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.optimize as opt
import yaml

from fpe.core.contracts import (
    CostModelSnapshot,
    DecisionLevel,
    Holding,
    PortfolioState,
    RiskModelSnapshot,
    RunContext,
    SymbolCostParams,
    SymbolRestriction,
    TradingRestrictions,
)
from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.contracts.strategy import ApprovedBounds, StrategyReleaseEntry, StrategyReleaseSet
from fpe.core.decision_spi import DecisionInputs
from fpe.core.errors import AuditFailure, PolicyError, SolverFailure
from fpe.core.policy import compile_policy, compile_stock_target_policy, compile_strategy_budget_policy
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.temporal import assert_admissible
from fpe.live.attribution import decompose_stock_target_objective
from fpe.live.audit import independent_audit_stock_target
from fpe.live.model import StockTargetModel
from fpe.live.providers.cost_linear import CostModelProvider
from fpe.live.providers.portfolio_state import PortfolioStateProvider
from fpe.live.providers.restrictions import TradingRestrictionsProvider
from fpe.live.providers.risk_factor import RiskModelProvider
from fpe.live.providers.strategy_release import StrategyReleaseProvider
from fpe.live.solver import StockTargetProblemData, solve_stock_target
from fpe.paper.audit import independent_audit_strategy_budget
from fpe.paper.model import _risk_inputs, _solve_candidate
from fpe.paper.provider import ShortAlphaStrategyInputsProvider
from fpe.paper.types import RoleEvidence, StrategyDataset, StrategyMetadata

T0 = datetime(2026, 9, 10, 8, 0, tzinfo=timezone.utc)
T_EXPIRED = datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc)


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _make_ctx(
    tmp_path: Path, level: DecisionLevel = DecisionLevel.STOCK_TARGET, run_id: str = "audit_run"
) -> RunContext:
    return RunContext(
        run_id=run_id,
        decision_at=T0,
        known_at_cutoff=T0,
        decision_level=level,
        policy_sha256="0" * 64,
        seed=0,
        publish_root=tmp_path,
    )


def _make_st_inputs(
    *,
    symbols: tuple[str, ...] = ("S1", "S2", "S3"),
    alphas: tuple[float, ...] = (0.03, 0.025, 0.02),
    holdings: dict[str, Holding] | None = None,
    cash: float = 1_000_000.0,
    nav: float = 1_000_000.0,
    per_symbol_restrictions: dict[str, SymbolRestriction] | None = None,
    factor_cov: np.ndarray | None = None,
    exposures: np.ndarray | None = None,
    spec_var: np.ndarray | None = None,
    cost_per_symbol: dict[str, SymbolCostParams] | None = None,
    approval_state: str = "ACTIVE",
    include_alpha: bool = True,
    alpha_valid_until: datetime | None = None,
    release_max_weight: float = 0.5,
    sector_matrix: np.ndarray | None = None,
) -> DecisionInputs:
    n = len(symbols)
    exp_arr = exposures if exposures is not None else np.eye(n)
    fcov = factor_cov if factor_cov is not None else np.eye(exp_arr.shape[1]) * 0.04
    svar = spec_var if spec_var is not None else np.full(n, 0.01)
    ext: dict = {}
    if sector_matrix is not None:
        ext["sector_matrix"] = sector_matrix
    risk = RiskModelSnapshot(
        as_of=T0,
        known_at=T0,
        symbols=symbols,
        factor_names=tuple(f"F{i}" for i in range(exp_arr.shape[1])),
        exposures=exp_arr,
        factor_covariance=fcov,
        specific_variance=svar,
        covered_symbols=symbols,
        extensions=ext,
    )
    release_set = StrategyReleaseSet(
        schema_version="strategy_release/2.0",
        source_id="test",
        source_version="1.0",
        known_at=T0,
        releases={
            "strat_a": StrategyReleaseEntry(
                strategy_id="strat_a",
                strategy_version="v1",
                model_sha256="a" * 64,
                approval_state=approval_state,
                approved_at=T0,
                approved_horizons=("5D",),
                qualified_functions=("RETURN",),
                implementation_form="STANDALONE",
                approved_bounds=ApprovedBounds(max_portfolio_weight=release_max_weight, max_adv_fraction=0.2),
            )
        },
    )
    alpha_rows = (
        tuple(
            AlphaRow(
                strategy_id="strat_a",
                strategy_version="v1",
                model_sha256="a" * 64,
                symbol=sym,
                horizon=Horizon.D5,
                expected_return=float(a),
                forecast_std=0.01,
                confidence=0.9,
                decay_half_life_days=10.0,
                max_position_weight=0.4,
                max_adv_fraction=0.2,
                as_of=T0,
                known_at=T0,
                valid_until=alpha_valid_until,
            )
            for sym, a in zip(symbols, alphas)
        )
        if include_alpha
        else ()
    )
    ps = PortfolioState(as_of=T0, known_at=T0, nav=nav, cash=cash, holdings=holdings or {})
    default_cost = SymbolCostParams(
        spread_bps=5.0, impact_coefficient=0.1, daily_volatility=0.02, adv_currency=1e7
    )
    cost = CostModelSnapshot(
        as_of=T0,
        known_at=T0,
        commission_rate=0.0003,
        sell_tax_rate=0.001,
        per_symbol=cost_per_symbol or {},
        default_params=default_cost,
    )
    restr = TradingRestrictions(
        as_of=T0,
        known_at=T0,
        per_symbol=per_symbol_restrictions or {},
        max_gross=1.0,
        max_net=1.0,
        min_cash=0.1,
        max_turnover=2.0,
        max_participation_rate=0.2,
    )
    return DecisionInputs(
        values={
            "strategy_release": release_set,
            "alpha": alpha_rows,
            "portfolio_state": ps,
            "risk_model": risk,
            "cost_model": cost,
            "restrictions": restr,
        }
    )


def test_differential_stock_target_clarabel_osqp_vs_scipy_slsqp() -> None:
    alpha = np.array([0.04, 0.03, 0.015])
    B = np.array([[1.0, 0.2], [0.5, 0.8], [0.2, 0.9]])
    F = np.array([[0.04, 0.01], [0.01, 0.03]])
    D = np.array([0.01, 0.015, 0.008])
    Sigma = B @ F @ B.T + np.diag(D)
    x0 = np.array([0.10, 0.20, 0.15])
    sellable = np.array([0.05, 0.20, 0.15])
    caps = np.array([0.40, 0.40, 0.40])
    lin_cost = np.array([0.001, 0.001, 0.001])
    quad_cost = np.array([0.02, 0.02, 0.02])
    sell_tax, buy_tax = 0.001, 0.0005
    comp_var = np.array([0.002, 0.001, 0.003])
    sector_mat = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    data = StockTargetProblemData(
        symbols=("A", "B", "C"),
        alpha=alpha,
        composite_variance=comp_var,
        current=x0,
        sellable=sellable,
        caps=caps,
        buy_allowed=np.array([True, True, True]),
        sell_allowed=np.array([True, True, True]),
        participation_cap=np.array([0.30, 0.30, 0.30]),
        exposures=B,
        factor_covariance=F,
        specific_variance=D,
        linear_cost=lin_cost,
        sell_tax=sell_tax,
        buy_tax=buy_tax,
        quad_cost=quad_cost,
        max_total_allocation=0.80,
        max_turnover=0.50,
        sector_matrix=sector_mat,
        max_sector_weight=0.55,
    )

    def neg_obj(v: np.ndarray) -> float:
        up, um = v[:3], v[3:]
        w = x0 + up - um
        turn = up + um
        cost = float(lin_cost @ turn + sell_tax * um.sum() + buy_tax * up.sum() + quad_cost @ (turn**2))
        return -float(
            alpha @ w - 2.0 * (w @ Sigma @ w) - cost - float(comp_var @ (w**2)) - 0.002 * turn.sum()
        )

    res = opt.minimize(
        neg_obj,
        np.zeros(6),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 6,
        constraints=[
            {"type": "ineq", "fun": lambda v: x0 + v[:3] - v[3:]},
            {"type": "ineq", "fun": lambda v: caps - (x0 + v[:3] - v[3:])},
            {"type": "ineq", "fun": lambda v: 0.80 - np.sum(x0 + v[:3] - v[3:])},
            {"type": "ineq", "fun": lambda v: sellable - v[3:]},
            {"type": "ineq", "fun": lambda v: 0.50 - np.sum(v[:3] + v[3:])},
            {"type": "ineq", "fun": lambda v: 0.30 - (v[:3] + v[3:])},
            {"type": "ineq", "fun": lambda v: 0.55 - (sector_mat @ (x0 + v[:3] - v[3:]))},
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    assert res.success
    obj_ref = -float(res.fun)
    w_ref = x0 + res.x[:3] - res.x[3:]

    for backend in ("CLARABEL", "OSQP"):
        pol = compile_stock_target_policy(
            {
                "schema_version": "portfolio_policy/1.0",
                "decision_level": "STOCK_TARGET",
                "objective": {"risk_aversion": 4.0, "uncertainty_penalty": 1.0, "turnover_penalty": 0.002},
                "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.4},
                "solver": {"backend": backend, "max_iterations": 20000, "eps_abs": 1e-7, "eps_rel": 1e-7},
            }
        )
        out = solve_stock_target(data, pol)
        assert abs(out.objective_value - obj_ref) < 1e-6
        assert float(np.max(np.abs(out.weights - w_ref))) < 1e-4


def test_differential_strategy_budget_slsqp_clarabel_vs_grid() -> None:
    rng = np.random.default_rng(123)
    n_obs = 100
    r = rng.normal([0.004, 0.003], [0.01, 0.009], size=(n_obs, 2))
    sids = ("s1", "s2")
    meta = {
        sid: StrategyMetadata(
            strategy_id=sid,
            version="v1",
            family_id=None,
            max_weight=0.5,
            card_sha256="0" * 64,
            current_weight=0.1,
            role=RoleEvidence(
                strategy_id=sid,
                eligibility_state="ELIGIBLE",
                intended_functions=("RETURN",),
                qualified_functions=("RETURN",),
                implementation_form="STANDALONE",
                return_sources=("test",),
                evidence_id=f"ev-{sid}",
                logic_status="PASS",
                empirical_status="PASS",
            ),
        )
        for sid in sids
    }
    ds = StrategyDataset(
        strategy_ids=sids,
        dates=tuple(f"2026-01-{(i % 28) + 1:02d}" for i in range(n_obs)),
        returns=r,
        metadata=meta,
        source_hashes={"a": "0" * 64},
        scenario_id="s",
    )
    results = {}
    for method in ("SLSQP", "CLARABEL"):
        pol = compile_strategy_budget_policy(
            {
                "schema_version": "portfolio_policy/1.0",
                "decision_level": "STRATEGY_BUDGET",
                "objective": {
                    "risk_aversion": 4.0,
                    "tail_aversion": 0.1,
                    "weight_change_penalty": 0.0005,
                    "uncertainty_penalty": 0.5,
                    "covariance_shrinkage": 0.25,
                    "cvar_alpha": 0.95,
                },
                "constraints": {
                    "min_cash": 0.2,
                    "max_total_allocation": 0.8,
                    "default_max_strategy_weight": 0.5,
                },
                "solver": {"method": method, "max_iterations": 1000, "tolerance": 1e-10},
            }
        )
        results[method] = _solve_candidate(ds, sids, pol)

    assert abs(results["SLSQP"].objective - results["CLARABEL"].objective) < 1e-7
    assert np.allclose(results["SLSQP"].weights, results["CLARABEL"].weights, atol=1e-5)

    rm, cov = _risk_inputs(r, pol)
    denom = (1.0 - 0.95) * n_obs
    best_obj = 1e9
    for w0 in np.linspace(0.0, 0.5, 101):
        for w1 in np.linspace(0.0, 0.5, 101):
            if w0 + w1 > 0.8 + 1e-12:
                continue
            q = np.array([w0, w1])
            losses = -(r @ q)
            cvar_ru = min(float(e + np.maximum(losses - e, 0.0).sum() / denom) for e in np.sort(losses))
            obj_v = (
                -float(rm @ q)
                + 2.0 * float(q @ cov @ q)
                + 0.1 * cvar_ru
                + 0.0005 * float(np.abs(q - 0.1).sum())
            )
            best_obj = min(best_obj, obj_v)
    assert abs(results["CLARABEL"].objective - best_obj) < 1e-5


def test_independent_audit_stock_target_checks_sector_style_and_participation(tmp_path: Path) -> None:
    ps = _write_yaml(
        tmp_path / "portfolio_state.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": T0.isoformat(),
            "known_at": T0.isoformat(),
            "nav": 1_000_000.0,
            "cash": 1_000_000.0,
            "holdings": [],
        },
    )
    rs = _write_yaml(
        tmp_path / "restrictions.yaml",
        {
            "schema_version": "trading_restrictions/1.0",
            "as_of": T0.isoformat(),
            "known_at": T0.isoformat(),
            "account": {
                "max_gross": 1.0,
                "max_net": 1.0,
                "min_cash": 0.0,
                "max_turnover": 2.0,
                "max_participation_rate": 0.1,
            },
            "per_symbol": [],
        },
    )
    cm = _write_yaml(
        tmp_path / "cost_model.yaml",
        {
            "schema_version": "cost_model/1.0",
            "as_of": T0.isoformat(),
            "known_at": T0.isoformat(),
            "commission_rate": 0.0003,
            "sell_tax_rate": 0.001,
            "per_symbol": [
                {
                    "symbol": "S1",
                    "spread_bps": 5.0,
                    "impact_coefficient": 0.1,
                    "daily_volatility": 0.02,
                    "adv_currency": 1_000_000.0,
                },
                {
                    "symbol": "S2",
                    "spread_bps": 5.0,
                    "impact_coefficient": 0.1,
                    "daily_volatility": 0.02,
                    "adv_currency": 1_000_000.0,
                },
            ],
        },
    )
    rm = tmp_path / "risk_model.json"
    rm.write_text(
        json.dumps(
            {
                "schema_version": "risk_model/1.0",
                "as_of": T0.isoformat(),
                "known_at": T0.isoformat(),
                "symbols": ["S1", "S2"],
                "factor_names": ["TECH", "SIZE"],
                "factor_categories": ["sector", "style"],
                "exposures": [[1.0, 2.0], [1.0, 2.0]],
                "factor_covariance": [[0.04, 0.0], [0.0, 0.04]],
                "specific_variance": [0.01, 0.01],
            }
        ),
        encoding="utf-8",
    )
    pol = compile_stock_target_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {
                "min_cash": 0.0,
                "default_max_position_weight": 0.5,
                "max_sector_weight": 0.25,
                "style_exposure_limit": 0.30,
            },
        }
    )
    # Tampered rows violate participation (0.20 > 0.10), sector (0.40 > 0.25), and style (0.80 > 0.30)
    res = independent_audit_stock_target(
        rows=(
            {"symbol": "S1", "target_weight": 0.20, "current_weight": 0.0},
            {"symbol": "S2", "target_weight": 0.20, "current_weight": 0.0},
        ),
        portfolio_state_path=ps,
        restrictions_path=rs,
        policy=pol,
        tolerance=1e-5,
        risk_model_path=rm,
        cost_model_path=cm,
    )
    assert not res.passed
    assert "PARTICIPATION_CAP_EXCEEDED:S1" in res.violations
    assert "SECTOR_CAP_EXCEEDED:TECH" in res.violations
    assert "STYLE_EXPOSURE_EXCEEDED:SIZE" in res.violations


def test_expired_valid_until_blocked_across_all_providers(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    ps = _write_yaml(
        tmp_path / "ps.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": T_EXPIRED.isoformat(),
            "known_at": T_EXPIRED.isoformat(),
            "valid_until": T_EXPIRED.isoformat(),
            "nav": 1e6,
            "cash": 1e6,
        },
    )
    rs = _write_yaml(
        tmp_path / "rs.yaml",
        {
            "schema_version": "trading_restrictions/1.0",
            "as_of": T_EXPIRED.isoformat(),
            "known_at": T_EXPIRED.isoformat(),
            "valid_until": T_EXPIRED.isoformat(),
        },
    )
    cm = _write_yaml(
        tmp_path / "cm.yaml",
        {
            "schema_version": "cost_model/1.0",
            "as_of": T_EXPIRED.isoformat(),
            "known_at": T_EXPIRED.isoformat(),
            "valid_until": T_EXPIRED.isoformat(),
        },
    )
    sr = _write_yaml(
        tmp_path / "sr.yaml",
        {
            "schema_version": "strategy_release/2.0",
            "known_at": T_EXPIRED.isoformat(),
            "valid_until": T_EXPIRED.isoformat(),
            "releases": [],
        },
    )
    rm = tmp_path / "rm.json"
    rm.write_text(
        json.dumps(
            {
                "schema_version": "risk_model/1.0",
                "as_of": T_EXPIRED.isoformat(),
                "known_at": T_EXPIRED.isoformat(),
                "valid_until": T_EXPIRED.isoformat(),
                "symbols": ["S1"],
                "factor_names": ["F1"],
                "exposures": [[1.0]],
                "factor_covariance": [[0.04]],
                "specific_variance": [0.01],
            }
        ),
        encoding="utf-8",
    )

    checks = [
        (
            PortfolioStateProvider(),
            InputRef("ps", InputKind.PORTFOLIO_STATE, "fpe.providers.portfolio.state", {"primary": ps}),
        ),
        (
            TradingRestrictionsProvider(),
            InputRef(
                "rs", InputKind.TRADING_RESTRICTIONS, "fpe.providers.restrictions.loader", {"primary": rs}
            ),
        ),
        (
            CostModelProvider(),
            InputRef("cm", InputKind.COST_MODEL, "fpe.providers.cost.linear_model", {"primary": cm}),
        ),
        (
            StrategyReleaseProvider(),
            InputRef(
                "sr", InputKind.STRATEGY_RELEASE, "fpe.providers.strategy.strategy_release", {"primary": sr}
            ),
        ),
        (
            RiskModelProvider(),
            InputRef("rm", InputKind.RISK_MODEL, "fpe.providers.risk.factor_model", {"primary": rm}),
        ),
    ]
    for provider, ref in checks:
        header = provider.header(ref, ctx, None)
        assert header.valid_until == T_EXPIRED
        diags = assert_admissible(header, ctx, component_id=ref.name)
        assert any(d.code == "STALE_INPUT" and d.severity.value == "BLOCK" for d in diags)

    # Also verify ShortAlphaStrategyInputsProvider reads valid_until from role_evidence.yaml
    re_path = _write_yaml(
        tmp_path / "role_evidence.yaml",
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": T_EXPIRED.isoformat(),
            "valid_until": T_EXPIRED.isoformat(),
            "strategies": [],
        },
    )
    bp_path = _write_yaml(tmp_path / "base_profile.yaml", {"strategies": []})
    b_dir = tmp_path / "bundle"
    b_dir.mkdir()
    sb_ref = InputRef(
        "strategy_returns",
        InputKind.STRATEGY_RETURNS_BUNDLE,
        "fpe.providers.strategy.short_alpha_bundle",
        {"role_evidence": re_path, "base_profile": bp_path, "bundle": b_dir},
    )
    sb_header = ShortAlphaStrategyInputsProvider().header(sb_ref, ctx, None)
    assert sb_header.valid_until == T_EXPIRED


def test_stock_target_audit_and_fallback_enforce_release_set_caps(tmp_path: Path) -> None:
    # StrategyReleaseSet caps max_portfolio_weight at 0.15, tighter than AlphaRow (0.40) and policy (0.40).
    inputs = _make_st_inputs(
        holdings={"S1": Holding("S1", 2500, 2500, 100.0)},
        cash=750_000.0,
        release_max_weight=0.15,
    )
    pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.1, "default_max_position_weight": 0.4},
            "solver": {"backend": "CLARABEL", "max_iterations": 2000, "eps_abs": 1e-7, "eps_rel": 1e-7},
        }
    )
    ctx = _make_ctx(tmp_path)
    model = StockTargetModel()
    sol = model.optimize(ctx, inputs, pol)
    s1_w = {r.symbol: r.target_weight for r in sol.rows}["S1"]
    assert s1_w <= 0.15 + 1e-6

    # Holding 0.25 violates release_max_weight=0.15 -> HOLD_CURRENT fallback MUST fail _self_audit!
    hold_stage = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "common": {
                "fallback_ladder": [
                    {"stage": "PRIMARY", "objective": "PRIMARY", "status_on_success": "OPTIMAL"},
                    {
                        "stage": "HOLD",
                        "objective": "MINIMIZE_DEVIATION_FROM_CURRENT",
                        "status_on_success": "ANCHOR_FALLBACK",
                    },
                ]
            },
        }
    ).fallback_ladder[1]
    with pytest.raises(AuditFailure, match="POSITION_CAP_EXCEEDED:S1"):
        model.fallback_solution(ctx, inputs, pol, hold_stage)


def test_covariance_psd_projection_is_auditable_and_consistent_with_attribution(tmp_path: Path) -> None:
    non_psd_f = np.array([[0.01, 0.06], [0.04, 0.01]])  # asymmetric AND indefinite
    inputs = _make_st_inputs(
        symbols=("S1", "S2"),
        alphas=(0.03, 0.025),
        exposures=np.eye(2),
        factor_cov=non_psd_f,
        spec_var=np.array([0.01, 0.01]),
    )
    pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.1, "default_max_position_weight": 0.5},
            "solver": {"backend": "CLARABEL", "max_iterations": 2000, "eps_abs": 1e-7, "eps_rel": 1e-7},
        }
    )
    sol = StockTargetModel().optimize(_make_ctx(tmp_path), inputs, pol)
    assert sol.solver_metadata["covariance_psd_projected"] is True
    assert sol.solver_metadata["covariance_asymmetry_max"] == pytest.approx(0.02)
    assert sol.solver_metadata["covariance_min_eigenvalue_raw"] < 0.0
    assert math.isfinite(sol.predicted_risk) and sol.predicted_risk >= 0.0

    # Attribution must also use PSD-projected covariance (factor_risk >= 0)
    data = StockTargetProblemData(
        symbols=("S1", "S2"),
        alpha=np.array([0.03, 0.025]),
        composite_variance=np.array([0.001, 0.001]),
        current=np.zeros(2),
        sellable=np.zeros(2),
        caps=np.array([0.5, 0.5]),
        buy_allowed=np.array([True, True]),
        sell_allowed=np.array([True, True]),
        participation_cap=np.array([0.5, 0.5]),
        exposures=np.eye(2),
        factor_covariance=non_psd_f,
        specific_variance=np.array([0.01, 0.01]),
        linear_cost=np.array([0.001, 0.001]),
        sell_tax=0.001,
        quad_cost=np.array([0.01, 0.01]),
        max_total_allocation=0.9,
        max_turnover=2.0,
    )
    attr = decompose_stock_target_objective(data, np.array([0.5, -0.5]), pol.extension)
    assert attr["factor_risk"] >= 0.0


def test_compile_stock_target_policy_rejects_booleans() -> None:
    with pytest.raises(PolicyError):
        compile_stock_target_policy(
            {
                "schema_version": "portfolio_policy/1.0",
                "decision_level": "STOCK_TARGET",
                "decision_horizon_days": True,
            }
        )
    with pytest.raises(PolicyError):
        compile_stock_target_policy(
            {
                "schema_version": "portfolio_policy/1.0",
                "decision_level": "STOCK_TARGET",
                "constraints": {"min_cash": True},
            }
        )


def test_independent_audit_strategy_budget_checks_vol_budget(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rng = np.random.default_rng(1)
    returns = rng.normal(0.0, 0.03, size=60)  # ~47% annualized vol
    df = pd.DataFrame(
        {
            "strategy_id": ["s1"] * 60,
            "strategy_version": ["v1"] * 60,
            "scenario_id": ["sc1"] * 60,
            "trade_date": [f"2026-01-{(i % 28) + 1:02d}" for i in range(60)],
            "net_return": returns,
        }
    )
    df.to_parquet(bundle / "standalone_strategy_daily_pnl.parquet", index=False)
    (bundle / "runtime_specs.json").write_text(
        json.dumps({"schema_version": "runtime_specs/1.0", "specs": {"s1": {"max_portfolio_weight": 0.5}}}),
        encoding="utf-8",
    )
    re_path = _write_yaml(
        tmp_path / "role_evidence.yaml",
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": T0.isoformat(),
            "strategies": [{"strategy_id": "s1", "qualified_functions": ["RETURN"], "limits": {}}],
        },
    )
    pol = compile_strategy_budget_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {
                "min_cash": 0.2,
                "max_total_allocation": 0.8,
                "default_max_strategy_weight": 0.5,
                "max_strategy_annual_vol_budget": 0.02,
            },
        }
    )
    res = independent_audit_strategy_budget(
        allocations=({"strategy_id": "s1", "allocation": 0.4, "selected": True},),
        bundle_dir=bundle,
        role_evidence_path=re_path,
        policy=pol,
        tolerance=1e-5,
    )
    assert not res.passed
    assert "VOL_BUDGET_EXCEEDED:s1" in res.violations


def test_extreme_scenarios_fail_closed_and_publish_idempotency(tmp_path: Path) -> None:
    pol = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.1, "default_max_position_weight": 0.4},
            "solver": {"backend": "CLARABEL", "max_iterations": 2000, "eps_abs": 1e-7, "eps_rel": 1e-7},
        }
    )
    model = StockTargetModel()
    ctx = _make_ctx(tmp_path)

    # Over-cap held position that is halted -> SolverFailure (infeasible, fail-closed)
    infeasible_inputs = _make_st_inputs(
        holdings={"S1": Holding("S1", 6000, 6000, 100.0)},
        cash=400_000.0,
        per_symbol_restrictions={"S1": SymbolRestriction("S1", halted=True)},
    )
    with pytest.raises(SolverFailure, match="infeasible"):
        model.optimize(ctx, infeasible_inputs, pol)

    # All halted with feasible holdings -> OPTIMAL hold-current
    halted_inputs = _make_st_inputs(
        holdings={"S1": Holding("S1", 2000, 2000, 100.0)},
        cash=800_000.0,
        per_symbol_restrictions={s: SymbolRestriction(s, halted=True) for s in ("S1", "S2", "S3")},
    )
    sol_halted = model.optimize(ctx, halted_inputs, pol)
    assert {r.symbol: r.target_weight for r in sol_halted.rows}["S1"] == pytest.approx(0.2, abs=1e-6)

    # Cost > expected return -> zero new allocation (100% cash)
    high_cost_inputs = _make_st_inputs(
        alphas=(0.0005, 0.0005, 0.0005),
        cost_per_symbol={
            s: SymbolCostParams(
                spread_bps=100.0, impact_coefficient=1.0, daily_volatility=0.05, adv_currency=1e6
            )
            for s in ("S1", "S2", "S3")
        },
    )
    sol_cost = model.optimize(ctx, high_cost_inputs, pol)
    assert sol_cost.cash_weight == pytest.approx(1.0, abs=1e-5)
    assert sum(r.target_weight for r in sol_cost.rows) < 1e-5

    # Input order invariance for alpha rows
    in_fwd = _make_st_inputs(symbols=("S1", "S2", "S3"), alphas=(0.03, 0.025, 0.02))
    rev_alpha = tuple(reversed(in_fwd.require("alpha", tuple)))
    in_rev = DecisionInputs(values={**in_fwd.values, "alpha": rev_alpha})
    sol_fwd = model.optimize(ctx, in_fwd, pol)
    sol_rev = model.optimize(ctx, in_rev, pol)
    assert sol_fwd.authoritative_payload() == sol_rev.authoritative_payload()


def test_strategy_budget_publish_replay_repeat_and_staging_recovery(tmp_path: Path) -> None:
    import json

    import yaml

    from fpe import PortfolioEngine
    from fpe.core.errors import ContractError, InfrastructureError

    bundle = tmp_path / "saa_run"
    bundle.mkdir()
    dates = pd.date_range("2026-07-01", periods=40, freq="B")
    rng = np.random.default_rng(7)
    rows = []
    definitions = {
        "alpha_a": ("v1", 0.0012, "family_a"),
        "hedge_b": ("v1", 0.0005, "family_b"),
    }
    for sid, (version, drift, _) in definitions.items():
        noise = rng.normal(0.0, 0.00045, len(dates))
        for trade_date, value in zip(dates, drift + noise, strict=True):
            rows.append(
                {
                    "strategy_id": sid,
                    "strategy_version": version,
                    "scenario_id": "next_vwap_15bp_2pct",
                    "trade_date": trade_date,
                    "known_at": pd.Timestamp("2026-09-02T17:00:00Z"),
                    "net_return": float(value),
                }
            )
    pd.DataFrame(rows).to_parquet(bundle / "standalone_strategy_daily_pnl.parquet", index=False)
    specs = {
        sid: {
            "strategy_version": version,
            "family_id": family,
            "max_portfolio_weight": 0.45,
            "card_sha256": f"card-{sid}",
        }
        for sid, (version, _, family) in definitions.items()
    }
    (bundle / "runtime_specs.json").write_text(
        json.dumps({"schema_version": "runtime_specs/1.0", "specs": specs}), encoding="utf-8"
    )
    (bundle / "manifest.json").write_text(
        json.dumps({"schema_version": "short_alpha_run_manifest/1.0"}), encoding="utf-8"
    )
    (tmp_path / "base_profile.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "admission_config/1.1",
                "mode": "paper_daily",
                "data": {"provider": "local_tushare", "root": "data", "strict": True},
                "run": {"run_id": "base", "start": "2021-01-01", "end": "2026-08-31"},
                "strategies": [
                    {
                        "strategy_id": sid,
                        "version": version,
                        "allocation": 0.0,
                        "run_state": "SHADOW",
                        "family_id": family,
                    }
                    for sid, (version, _, family) in definitions.items()
                ],
                "periods": {
                    "research": ["2021-01-01", "2022-12-31"],
                    "validation": ["2023-01-01", "2024-06-30"],
                    "lockbox": ["2024-07-01", "2026-08-31"],
                },
                "evaluation": {"sleeve_mode": "portfolio", "benchmark": "csi1000"},
                "execution": {
                    "default_entry": "next_vwap",
                    "scenarios": ["next_vwap"],
                    "one_way_costs": [0.0015],
                    "primary_scenario": "next_vwap_15bp_2pct",
                    "participation_rate": 0.02,
                    "min_amount_cny": 20000000,
                    "max_open_gap": 0.07,
                },
                "portfolio": {"capital_base_cny": 10000000},
                "outputs": {"root": "runs", "fingerprint_inputs": True},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "roles.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "role_evidence_set/1.0",
                "known_at": "2026-09-02T17:00:00+00:00",
                "strategies": [
                    {
                        "strategy_id": sid,
                        "eligibility_state": "ELIGIBLE",
                        "intended_functions": functions,
                        "qualified_functions": functions,
                        "implementation_form": "STANDALONE",
                        "return_sources": ["independent_oos"],
                        "evidence_id": f"evidence-{sid}",
                        "logic_status": "PASS",
                        "empirical_status": "PASS",
                        "limits": {"max_role_budget": 0.45},
                    }
                    for sid, functions in {
                        "alpha_a": ["RETURN"],
                        "hedge_b": ["PROTECTION", "DIVERSIFICATION"],
                    }.items()
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "policy.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "portfolio_policy/1.0",
                "decision_level": "STRATEGY_BUDGET",
                "return_column": "net_return",
                "scenario_id": "next_vwap_15bp_2pct",
                "objective": {
                    "risk_aversion": 1.0,
                    "tail_aversion": 0.0,
                    "weight_change_penalty": 0.0,
                    "uncertainty_penalty": 0.0,
                    "covariance_shrinkage": 0.25,
                    "cvar_alpha": 0.95,
                },
                "constraints": {
                    "min_cash": 0.2,
                    "max_total_allocation": 0.8,
                    "default_max_strategy_weight": 0.45,
                    "role_min_allocations": {"PROTECTION": 0.1},
                    "role_max_allocations": {"RETURN": 0.45, "PROTECTION": 0.35},
                },
                "family_selection": {"max_combinations": 10, "max_versions_per_family": 3},
                "solver": {"method": "SLSQP", "max_iterations": 1000, "tolerance": 1e-10},
            }
        ),
        encoding="utf-8",
    )
    spec_path = tmp_path / "run_spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "run_spec/1.0",
                "run_id": "run_sb_audit",
                "decision_at": "2026-09-03T18:00:00+08:00",
                "known_at_cutoff": "2026-09-03T17:00:00+08:00",
                "valid_from": "2026-09-04",
                "decision_level": "STRATEGY_BUDGET",
                "seed": 77,
                "publish_root": "runs",
                "policy": "policy.yaml",
                "inputs": {
                    "short_alpha_run_bundle": "saa_run",
                    "role_evidence": "roles.yaml",
                    "base_profile": "base_profile.yaml",
                },
                "components": {
                    "decision_model": {
                        "plugin_id": "fpe.decision.strategy_budget",
                        "plugin_version": "1.0.0",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    publish_root = tmp_path / "runs"
    publish_root.mkdir(parents=True, exist_ok=True)
    orphan = publish_root / ".staging-run_sb_audit-orphan"
    orphan.mkdir()
    (orphan / "partial.txt").write_text("interrupted", encoding="utf-8")

    engine = PortfolioEngine()
    result = engine.optimize(spec_path)
    assert result.run_path is not None
    release = json.loads((result.run_path / "output" / "portfolio_release.json").read_text(encoding="utf-8"))
    for row in release["allocations"]:
        assert bool(row["selected"]) == (float(row["allocation"]) > 1e-9)

    rep = engine.replay("run_sb_audit", publish_root)
    assert rep["status"] == "MATCH"
    assert rep["decision_sha256"] == result.decision_sha256

    with pytest.raises(InfrastructureError):
        engine.optimize(spec_path)

    snapshot_manifest = result.run_path / "input" / "short_alpha_run_bundle" / "manifest.json"
    snapshot_manifest.write_text(snapshot_manifest.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ContractError):
        engine.replay("run_sb_audit", publish_root)


def test_positive_allocations_require_eligible_versioned_evidence(tmp_path: Path) -> None:
    from fpe.core.errors import ContractError
    from fpe.paper.provider import _load_role_evidence

    (tmp_path / "runtime_specs.json").write_text(
        json.dumps({"schema_version": "runtime_specs/1.0", "specs": {"s": {"strategy_version": "v1"}}})
    )
    policy = compile_strategy_budget_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {"min_cash": 0.2, "max_total_allocation": 0.8, "default_max_strategy_weight": 0.5},
        }
    )

    def check(sid: str = "s", version: str = "v1", **changes: object) -> tuple[str, ...]:
        row = {
            "strategy_id": "s",
            "eligibility_state": "ELIGIBLE",
            "logic_status": "PASS",
            "empirical_status": "PASS",
            "implementation_form": "STANDALONE",
            "qualified_functions": ["RETURN"],
            "intended_functions": ["RETURN"],
            "evidence_id": "e1",
            **changes,
        }
        evidence = _write_yaml(
            tmp_path / "roles.yaml",
            {"schema_version": "role_evidence_set/1.0", "known_at": T0.isoformat(), "strategies": [row]},
        )
        return tuple(
            independent_audit_strategy_budget(
                allocations=({"strategy_id": sid, "version": version, "allocation": 0.1},),
                bundle_dir=tmp_path,
                role_evidence_path=evidence,
                policy=policy,
                tolerance=1e-8,
            ).violations
        )

    assert not check()
    assert "UNKNOWN_STRATEGY:x" in check(sid="x")
    assert "STRATEGY_VERSION_MISMATCH:s" in check(version="v2")
    assert "INELIGIBLE_STRATEGY:s" in check(eligibility_state="REJECTED")
    for invalid in (None, " ", 12):
        assert "MISSING_EVIDENCE_ID:s" in check(evidence_id=invalid)
        with pytest.raises(ContractError, match="evidence_id"):
            _load_role_evidence(tmp_path / "roles.yaml", T0)


@pytest.mark.parametrize("key", ["max_sector_weight", "max_sector_deviation", "style_exposure_limit"])
def test_risk_limit_requires_evidence(tmp_path: Path, key: str) -> None:
    policy = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {key: 0.1, "default_max_position_weight": 0.4},
        }
    )
    with pytest.raises(SolverFailure, match="matrix"):
        StockTargetModel().optimize(_make_ctx(tmp_path), _make_st_inputs(), policy)

    ps = _write_yaml(tmp_path / "state.yaml", {"nav": 1e6, "cash": 1e6, "holdings": []})
    rs = _write_yaml(tmp_path / "restrictions.yaml", {"account": {}, "per_symbol": []})
    rm = tmp_path / "risk.json"
    for ext in (None, {}, {"sector_matrix": [], "style_matrix": [[]]}):
        if ext is not None:
            rm.write_text(json.dumps({"symbols": ["S1"], "exposures": [[1.0]], "extensions": ext}))
        audit = independent_audit_stock_target(
            rows=({"symbol": "S1", "target_weight": 0.13, "current_weight": 0.0},),
            portfolio_state_path=ps,
            restrictions_path=rs,
            policy=policy.extension,
            tolerance=1e-6,
            risk_model_path=rm if ext is not None else None,
        )
        assert not audit.passed
        assert any("RISK_MODEL" in v or "MATRIX" in v for v in audit.violations)


def test_missing_market_evidence_is_not_a_hundred_observations(tmp_path: Path) -> None:
    from fpe.live.model import _compute_applicability_map

    inputs = _make_st_inputs()
    app = _compute_applicability_map(inputs.values["strategy_release"], inputs.values["alpha"])["strat_a"]
    assert app.factors.evidence_sample_size == 0
    assert app.label.value == "INSUFFICIENT_EVIDENCE"
    assert app.value <= 0.3
    policy = compile_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"default_max_position_weight": 0.4},
        }
    )
    solution = StockTargetModel().optimize(_make_ctx(tmp_path), inputs, policy)
    assert any(d.code == "INSUFFICIENT_EVIDENCE" for d in solution.diagnostics)
