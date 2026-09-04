"""Adversarial and scale tests for STOCK_TARGET (batch 9, points 3 and 5
of the "reduce speculative dependency" follow-up).

Two goals, deliberately kept separate:

1. Construct scenarios *designed to break things* — large universes,
   near-singular risk models, symbols locked by restrictions, genuinely
   infeasible constraint combinations — and assert the system either
   produces a correct decision or fails closed with a diagnosable error
   (SolverFailure / a fallback stage / a BLOCK diagnostic). A silent
   wrong answer or an unhandled crash is the only unacceptable outcome;
   "the solver correctly reports it cannot solve this" is a pass.
2. Empirically answer the question a single global solver-parameter
   constant cannot answer on its own: does a *fixed* (not adaptive,
   not retried) parameter set actually work as the universe scales up?
   ``test_fixed_global_default_is_insufficient_beyond_small_scale``
   below demonstrates it does not; ``kernel/solver_tuning.py``'s static,
   size-keyed table is what tests in this file validate as the standard
   in its place. No test here retries a solve with different parameters
   after a failure — that would be exactly the auto-tuning this batch
   was asked to defer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from fpe import PortfolioEngine
from fpe.kernel.errors import SolverFailure
from fpe.kernel.policy import compile_stock_target_policy
from fpe.kernel.solver_tuning import recommended_max_iterations
from fpe.packs.stock_target_v1.solver import StockTargetProblemData, solve_stock_target

# ---------------------------------------------------------------------------
# Solver-level scenarios: bypass the full engine so we can push symbol
# counts into the hundreds/thousands without parsing overhead dominating.
# ---------------------------------------------------------------------------


def _build_problem(
    n: int,
    *,
    n_factors: int = 8,
    alpha_scale: float = 0.02,
    seed: int = 0,
    cap: float | None = None,
    **overrides: Any,
) -> StockTargetProblemData:
    rng = np.random.default_rng(seed)
    exposures = rng.normal(0.5, 0.2, size=(n, n_factors))
    raw = rng.normal(0.0, 0.01, size=(n_factors, n_factors))
    factor_covariance = raw @ raw.T + np.eye(n_factors) * 0.02
    if cap is None:
        cap = min(5.0 / n, 1.0)
    values: dict[str, Any] = dict(
        symbols=tuple(f"S{i}" for i in range(n)),
        alpha=rng.uniform(-alpha_scale, alpha_scale, size=n),
        composite_variance=rng.uniform(0.0001, 0.0005, size=n),
        current=np.zeros(n),
        sellable=np.zeros(n),
        caps=np.full(n, cap),
        buy_allowed=np.ones(n, dtype=bool),
        sell_allowed=np.ones(n, dtype=bool),
        participation_cap=np.full(n, 0.1),
        exposures=exposures,
        factor_covariance=factor_covariance,
        specific_variance=rng.uniform(0.0003, 0.0008, size=n),
        linear_cost=np.full(n, 0.001),
        sell_tax=0.001,
        quad_cost=np.full(n, 0.01),
        max_total_allocation=0.8,
        max_turnover=1.0,
    )
    values.update(overrides)
    return StockTargetProblemData(**values)


def _policy_with_iterations(max_iterations: int, **objective_overrides: Any):
    objective = {"risk_aversion": 4.0, "uncertainty_penalty": 1.0, "turnover_penalty": 0.001}
    objective.update(objective_overrides)
    return compile_stock_target_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "objective": objective,
            "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.15},
            "solver": {"backend": "OSQP", "max_iterations": max_iterations, "eps_abs": 1e-6, "eps_rel": 1e-6},
        }
    )


@pytest.mark.parametrize("n", [20, 100, 500, 1000, 2000])
def test_scale_reaches_optimal_with_recommended_iterations(n: int) -> None:
    """The static, size-keyed table in kernel/solver_tuning.py — not a
    single global constant — is what makes 20..2000 symbols solvable."""
    policy = _policy_with_iterations(recommended_max_iterations(n))
    data = _build_problem(n)
    outcome = solve_stock_target(data, policy)
    assert outcome.status in ("optimal", "optimal_inaccurate")
    assert np.isfinite(outcome.weights).all()
    assert (outcome.weights <= data.caps + 1e-6).all()
    assert (outcome.weights >= -1e-6).all()


def test_fixed_global_default_is_insufficient_beyond_small_scale() -> None:
    """Empirical evidence for the point-5 decision: one fixed constant
    (the pre-batch-9 default, 20000 iterations) is NOT enough once the
    universe grows — this is exactly what motivates a size-keyed static
    table instead of either a single constant or adaptive retrying."""
    policy = _policy_with_iterations(20000)
    data = _build_problem(500)
    with pytest.raises(SolverFailure, match="user_limit"):
        solve_stock_target(data, policy)


def test_near_singular_factor_covariance_still_produces_finite_weights() -> None:
    n, n_factors = 40, 5
    rng = np.random.default_rng(11)
    exposures = rng.normal(0.5, 0.2, size=(n, n_factors))
    # All factors perfectly collinear: factor_covariance is rank 1 before
    # solver.py's _nearest_psd regularization.
    base = rng.normal(0.02, 0.005, size=n_factors)
    factor_covariance = np.outer(base, base)
    data = _build_problem(n, exposures=exposures, factor_covariance=factor_covariance)
    outcome = solve_stock_target(data, _policy_with_iterations(recommended_max_iterations(n)))
    assert outcome.status in ("optimal", "optimal_inaccurate")
    assert np.isfinite(outcome.weights).all()


def test_fully_locked_universe_holds_position_unchanged() -> None:
    n = 30
    current = np.full(n, 0.01)
    data = _build_problem(
        n,
        current=current,
        sellable=np.zeros(n),
        buy_allowed=np.zeros(n, dtype=bool),
        sell_allowed=np.zeros(n, dtype=bool),
        caps=np.full(n, 0.02),
    )
    outcome = solve_stock_target(data, _policy_with_iterations(recommended_max_iterations(n)))
    assert np.allclose(outcome.weights, current, atol=1e-6)


def test_infeasible_caps_below_locked_current_fails_closed() -> None:
    """A symbol that must be held (no_sell) above its own cap has no
    feasible point. The solver must report SolverFailure, never a
    negative/NaN/out-of-bound weight standing in for "no answer"."""
    n = 15
    current = np.zeros(n)
    current[0] = 0.5
    data = _build_problem(
        n,
        current=current,
        sellable=np.zeros(n),
        sell_allowed=np.zeros(n, dtype=bool),
        caps=np.full(n, 0.05),
    )
    with pytest.raises(SolverFailure):
        solve_stock_target(data, _policy_with_iterations(recommended_max_iterations(n)))


def test_zero_participation_cap_forces_zero_delta_for_that_symbol() -> None:
    n = 10
    participation_cap = np.full(n, 0.1)
    participation_cap[3] = 0.0
    data = _build_problem(n, participation_cap=participation_cap)
    outcome = solve_stock_target(data, _policy_with_iterations(recommended_max_iterations(n)))
    assert outcome.weights[3] == pytest.approx(0.0, abs=1e-6)


def test_extreme_alpha_magnitude_stays_finite_and_within_caps() -> None:
    n = 25
    data = _build_problem(n, alpha_scale=100.0)
    outcome = solve_stock_target(data, _policy_with_iterations(recommended_max_iterations(n)))
    assert np.isfinite(outcome.weights).all()
    assert (outcome.weights <= data.caps + 1e-6).all()


def test_zero_alpha_at_scale_stays_near_zero_even_if_inaccurate() -> None:
    """Documents accepted behavior, not a bug: a fully degenerate (zero
    signal) large problem can legitimately land on OPTIMAL_INACCURATE
    within a generous but still fixed iteration budget — the answer
    (near-zero weights) is still correct, just not certified to eps."""
    n = 500
    data = _build_problem(n, alpha_scale=0.0)
    outcome = solve_stock_target(data, _policy_with_iterations(recommended_max_iterations(n)))
    assert outcome.status in ("optimal", "optimal_inaccurate")
    assert np.allclose(outcome.weights, 0.0, atol=1e-3)


# ---------------------------------------------------------------------------
# Full-engine scenarios: real RunSpec/PortfolioEngine, smaller universes so
# parsing/provider/audit overhead stays reasonable, but still adversarial.
# ---------------------------------------------------------------------------


def _write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _build_full_engine_scenario(
    tmp_path: Path,
    *,
    run_id: str,
    n_symbols: int,
    n_factors: int = 6,
    seed: int = 3,
    holdings: list[dict] | None = None,
    restrictions_per_symbol: list[dict] | None = None,
    default_max_position_weight: float = 0.1,
    fallback_ladder: list[dict] | None = None,
) -> Path:
    symbols = [f"SYM_{i:04d}" for i in range(n_symbols)]
    rng = np.random.default_rng(seed)

    _write_yaml(
        tmp_path / "strategy_release.yaml",
        {
            "schema_version": "strategy_release/1.0",
            "source_id": "saa.governance",
            "source_version": "1.0",
            "known_at": "2026-09-02T00:00:00+00:00",
            "releases": [
                {
                    "strategy_id": "mom_1",
                    "strategy_version": "v1",
                    "model_sha256": "s1",
                    "approval_state": "ACTIVE",
                    "approved_at": "2026-08-01T00:00:00+00:00",
                    "approved_horizons": ["5D"],
                    "qualified_functions": ["RETURN"],
                    "implementation_form": "STANDALONE",
                    "approved_bounds": {"max_portfolio_weight": 0.5},
                },
            ],
        },
    )

    rows = [
        {
            "strategy_id": "mom_1",
            "strategy_version": "v1",
            "model_sha256": "s1",
            "symbol": symbol,
            "horizon": "5D",
            "expected_return": float(rng.uniform(-0.01, 0.02)),
            "forecast_std": 0.01,
            "confidence": 0.8,
            "decay_half_life_days": 5.0,
            "max_position_weight": 0.5,
            "max_adv_fraction": 0.1,
            "as_of": pd.Timestamp("2026-09-02T00:00:00Z"),
            "known_at": pd.Timestamp("2026-09-02T01:00:00Z"),
        }
        for symbol in symbols
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "alpha.parquet", index=False)

    _write_yaml(
        tmp_path / "portfolio_state.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T01:00:00+00:00",
            "nav": 10_000_000.0,
            "cash": 10_000_000.0,
            "holdings": holdings or [],
            "pending_orders": [],
        },
    )

    exposures = rng.normal(0.5, 0.2, size=(n_symbols, n_factors))
    raw = rng.normal(0.0, 0.01, size=(n_factors, n_factors))
    factor_cov = raw @ raw.T + np.eye(n_factors) * 0.02
    specific_variance = rng.uniform(0.0004, 0.001, size=n_symbols)
    (tmp_path / "risk_model.json").write_text(
        json.dumps(
            {
                "schema_version": "risk_model/1.0",
                "as_of": "2026-09-02T00:00:00+00:00",
                "known_at": "2026-09-02T01:00:00+00:00",
                "symbols": symbols,
                "factor_names": [f"f{i}" for i in range(n_factors)],
                "exposures": exposures.tolist(),
                "factor_covariance": factor_cov.tolist(),
                "specific_variance": specific_variance.tolist(),
                "covered_symbols": symbols,
            }
        ),
        encoding="utf-8",
    )

    _write_yaml(
        tmp_path / "cost_model.yaml",
        {
            "schema_version": "cost_model/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T01:00:00+00:00",
            "commission_rate": 0.0003,
            "sell_tax_rate": 0.001,
            "default_params": {
                "spread_bps": 10.0,
                "impact_coefficient": 0.1,
                "daily_volatility": 0.02,
                "adv_currency": 50_000_000.0,
            },
        },
    )
    _write_yaml(
        tmp_path / "restrictions.yaml",
        {
            "schema_version": "trading_restrictions/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T01:00:00+00:00",
            "per_symbol": restrictions_per_symbol or [],
            "account": {
                "max_gross": 0.9,
                "max_net": 0.9,
                "min_cash": 0.1,
                "max_turnover": 1.0,
                "max_participation_rate": 0.1,
            },
        },
    )
    policy_body: dict[str, Any] = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": "STOCK_TARGET",
        "decision_horizon_days": 5,
        "objective": {
            "risk_aversion": 4.0,
            "uncertainty_penalty": 1.0,
            "turnover_penalty": 0.001,
            "correlation_inflation": 1.2,
        },
        "constraints": {"min_cash": 0.2, "default_max_position_weight": default_max_position_weight},
        "horizon_merge_mode": "SELECT_NEAREST",
        "solver": {
            "backend": "OSQP",
            "max_iterations": recommended_max_iterations(n_symbols),
            "eps_abs": 1e-6,
            "eps_rel": 1e-6,
        },
    }
    if fallback_ladder is not None:
        policy_body["common"] = {"fallback_ladder": fallback_ladder}
    _write_yaml(tmp_path / "policy.yaml", policy_body)

    _write_yaml(
        tmp_path / "run_spec.yaml",
        {
            "schema_version": "run_spec/2.0",
            "run_id": run_id,
            "decision_at": "2026-09-03T18:00:00+08:00",
            "known_at_cutoff": "2026-09-03T17:00:00+08:00",
            "valid_from": "2026-09-04",
            "decision_level": "STOCK_TARGET",
            "seed": 7,
            "publish_root": "runs",
            "policy": "policy.yaml",
            "inputs": [
                {
                    "name": "strategy_release",
                    "kind": "STRATEGY_RELEASE",
                    "provider": "fpe.providers.strategy.strategy_release",
                    "path": "strategy_release.yaml",
                },
                {
                    "name": "alpha",
                    "kind": "ALPHA_SNAPSHOT",
                    "provider": "fpe.providers.alpha.parquet_long",
                    "path": "alpha.parquet",
                },
                {
                    "name": "portfolio_state",
                    "kind": "PORTFOLIO_STATE",
                    "provider": "fpe.providers.portfolio.state",
                    "path": "portfolio_state.yaml",
                },
                {
                    "name": "risk_model",
                    "kind": "RISK_MODEL",
                    "provider": "fpe.providers.risk.factor_model",
                    "path": "risk_model.json",
                },
                {
                    "name": "cost_model",
                    "kind": "COST_MODEL",
                    "provider": "fpe.providers.cost.linear_model",
                    "path": "cost_model.yaml",
                },
                {
                    "name": "restrictions",
                    "kind": "TRADING_RESTRICTIONS",
                    "provider": "fpe.providers.restrictions.loader",
                    "path": "restrictions.yaml",
                },
            ],
            "components": {
                "decision_model": {"plugin_id": "fpe.decision.stock_target", "plugin_version": "1.0.0"}
            },
        },
    )
    return tmp_path / "run_spec.yaml"


def test_numerically_hard_primary_falls_back_to_cash_cleanly(tmp_path: Path) -> None:
    """PRIMARY is made to fail for a purely *numerical* reason (an
    absurdly small max_iterations budget), not a real constraint
    conflict — all holdings start at zero, so CASH's closed form
    ("stay at zero") is trivially feasible. This is what the fallback
    ladder is actually for: rescuing a solver-numeric failure, not
    papering over a genuine infeasibility (see the next test, where the
    ladder correctly cannot rescue an unsellable over-cap position)."""
    run_spec = _build_full_engine_scenario(
        tmp_path,
        run_id="adv-numeric-fallback",
        n_symbols=15,
        fallback_ladder=[
            {"stage": "PRIMARY", "objective": "PRIMARY", "status_on_success": "OPTIMAL"},
            {"stage": "CASH_FALLBACK", "objective": "CASH", "status_on_success": "CASH_FALLBACK"},
        ],
    )
    policy_raw = yaml.safe_load((tmp_path / "policy.yaml").read_text(encoding="utf-8"))
    policy_raw["solver"]["max_iterations"] = 1
    _write_yaml(tmp_path / "policy.yaml", policy_raw)

    engine = PortfolioEngine()
    result = engine.optimize(run_spec)
    assert result.status == "CASH_FALLBACK"
    assert result.portfolio_release["audit"]["status"] == "PASS"
    assert all(
        row["target_weight"] == pytest.approx(0.0, abs=1e-9) for row in result.portfolio_release["rows"]
    )


def test_locked_position_exceeding_cap_has_no_valid_decision_at_any_ladder_stage(tmp_path: Path) -> None:
    """A position that (a) cannot be sold (no_sell) and (b) already
    exceeds the *current* policy cap has no feasible target under any
    objective this Pack knows how to fall back to — MINIMIZE_DEVIATION_
    FROM_CURRENT and CASH both still breach POSITION_CAP_EXCEEDED,
    because neither can move the symbol below its already-over-cap
    current weight. The system must fail closed rather than publish a
    cap violation, with or without a declared ladder: this is a
    data/policy conflict (the cap was tightened, or no_sell was
    declared, without checking existing holdings), not something a
    fallback objective can resolve after the fact."""
    kwargs: dict[str, Any] = dict(
        tmp_path=tmp_path,
        n_symbols=15,
        holdings=[{"symbol": "SYM_0000", "quantity": 400_000.0, "sellable_quantity": 0.0, "price": 10.0}],
        restrictions_per_symbol=[{"symbol": "SYM_0000", "no_buy": True, "no_sell": True}],
        default_max_position_weight=0.05,
    )
    engine = PortfolioEngine()

    run_spec = _build_full_engine_scenario(run_id="adv-locked-no-ladder", **kwargs)
    with pytest.raises(SolverFailure):
        engine.optimize(run_spec)
    assert not (tmp_path / "runs" / "adv-locked-no-ladder").exists()

    run_spec = _build_full_engine_scenario(
        run_id="adv-locked-with-ladder",
        fallback_ladder=[
            {"stage": "PRIMARY", "objective": "PRIMARY", "status_on_success": "OPTIMAL"},
            {"stage": "CASH_FALLBACK", "objective": "CASH", "status_on_success": "CASH_FALLBACK"},
            {
                "stage": "HOLD_CURRENT",
                "objective": "MINIMIZE_DEVIATION_FROM_CURRENT",
                "status_on_success": "ANCHOR_FALLBACK",
            },
        ],
        **kwargs,
    )
    with pytest.raises(SolverFailure):
        engine.optimize(run_spec)
    assert not (tmp_path / "runs" / "adv-locked-with-ladder").exists()


def test_large_universe_end_to_end_audit_and_replay(tmp_path: Path) -> None:
    """~120 symbols through the real engine, not just the bare solver:
    provider parsing, applicability, audit and replay all at once."""
    run_spec = _build_full_engine_scenario(tmp_path, run_id="adv-large", n_symbols=120)
    engine = PortfolioEngine()

    assert engine.validate(run_spec)["status"] == "VALID"
    result = engine.optimize(run_spec)
    assert result.status == "OPTIMAL"
    assert result.portfolio_release["audit"]["status"] == "PASS"

    replayed = engine.replay("adv-large", tmp_path / "runs")
    assert replayed["status"] == "MATCH"
