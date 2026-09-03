"""P3 acceptance test (implementation-plan.md W-P3): a full STOCK_TARGET run
through the public PortfolioEngine API — validate, optimize, publish,
independent audit, replay — mirroring scripts/create_stock_target_demo_inputs.py
but self-contained in tmp_path rather than the gitignored examples/ tree."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fpe import PortfolioEngine
from fpe.kernel.errors import ContractError

SYMBOLS = ["SYM_A", "SYM_B", "SYM_C", "SYM_D", "SYM_E"]
FACTORS = ["market", "value"]


def _write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _build_scenario(tmp_path: Path, *, run_id: str = "st-e2e", holdings: list[dict] | None = None) -> Path:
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
                    "approved_bounds": {"max_portfolio_weight": 0.2},
                },
            ],
        },
    )
    rng = np.random.default_rng(7)
    rows = [
        {
            "strategy_id": "mom_1",
            "strategy_version": "v1",
            "model_sha256": "s1",
            "symbol": symbol,
            "horizon": "5D",
            "expected_return": float(ret),
            "forecast_std": 0.01,
            "confidence": 0.8,
            "decay_half_life_days": 5.0,
            "max_position_weight": 0.2,
            "max_adv_fraction": 0.1,
            "as_of": pd.Timestamp("2026-09-02T00:00:00Z"),
            "known_at": pd.Timestamp("2026-09-02T01:00:00Z"),
        }
        for symbol, ret in zip(SYMBOLS, [0.02, -0.01, 0.015, 0.0, 0.01])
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

    exposures = rng.normal(0.8, 0.2, size=(len(SYMBOLS), len(FACTORS)))
    raw = rng.normal(0.0, 0.01, size=(len(FACTORS), len(FACTORS)))
    factor_cov = raw @ raw.T + np.eye(len(FACTORS)) * 0.02
    specific_variance = rng.uniform(0.0004, 0.001, size=len(SYMBOLS))
    (tmp_path / "risk_model.json").write_text(
        json.dumps(
            {
                "schema_version": "risk_model/1.0",
                "as_of": "2026-09-02T00:00:00+00:00",
                "known_at": "2026-09-02T01:00:00+00:00",
                "symbols": SYMBOLS,
                "factor_names": FACTORS,
                "exposures": exposures.tolist(),
                "factor_covariance": factor_cov.tolist(),
                "specific_variance": specific_variance.tolist(),
                "covered_symbols": SYMBOLS,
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
            "per_symbol": [{"symbol": "SYM_B", "no_buy": True, "no_sell": False}],
            "account": {
                "max_gross": 0.9,
                "max_net": 0.9,
                "min_cash": 0.1,
                "max_turnover": 1.0,
                "max_participation_rate": 0.1,
            },
        },
    )
    _write_yaml(
        tmp_path / "policy.yaml",
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "decision_horizon_days": 5,
            "objective": {
                "risk_aversion": 4.0,
                "uncertainty_penalty": 1.0,
                "turnover_penalty": 0.001,
                "correlation_inflation": 1.2,
            },
            "constraints": {"min_cash": 0.2, "default_max_position_weight": 0.15},
            "horizon_merge_mode": "SELECT_NEAREST",
            # max_iterations has headroom beyond OSQP's default: a near-degenerate
            # problem (e.g. all Alpha driven to zero, as in the P5 toggle tests)
            # can need more ADM iterations to certify optimality at 1e-6 than a
            # typical well-signaled problem does.
            "solver": {"backend": "OSQP", "max_iterations": 20000, "eps_abs": 1e-6, "eps_rel": 1e-6},
        },
    )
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


def test_stock_target_validate_optimize_publish_and_replay(tmp_path: Path) -> None:
    run_spec = _build_scenario(tmp_path)
    engine = PortfolioEngine()

    validation = engine.validate(run_spec)
    assert validation["status"] == "VALID"
    assert validation["decision_level"] == "STOCK_TARGET"

    result = engine.optimize(run_spec)
    assert result.status == "OPTIMAL"
    assert result.run_path is not None

    release = result.portfolio_release
    assert release["audit"]["status"] == "PASS"
    total = sum(row["target_weight"] for row in release["rows"])
    assert total <= 0.9 + 1e-6  # max_gross
    assert release["cash_weight"] >= 0.1 - 1e-6  # min_cash

    # SYM_B has no_buy: never a positive delta from a zero starting position.
    sym_b = next(row for row in release["rows"] if row["symbol"] == "SYM_B")
    assert sym_b["target_weight"] <= 1e-9

    manifest = json.loads((result.run_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["decision_sha256"] == result.decision_sha256
    assert (result.run_path / "audit" / "constraint_audit.json").is_file()
    constraint_audit = json.loads(
        (result.run_path / "audit" / "constraint_audit.json").read_text(encoding="utf-8")
    )
    assert constraint_audit["status"] == "PASS"

    replayed = engine.replay(run_spec.parent.name if False else "st-e2e", tmp_path / "runs")
    assert replayed["status"] == "MATCH"


def test_stock_target_holding_outside_risk_model_universe_is_blocked(tmp_path: Path) -> None:
    run_spec = _build_scenario(
        tmp_path,
        run_id="st-uncovered",
        holdings=[
            {"symbol": "NOT_IN_RISK_MODEL", "quantity": 100.0, "sellable_quantity": 100.0, "price": 10.0}
        ],
    )
    with pytest.raises(ContractError, match="does not cover"):
        PortfolioEngine().validate(run_spec)


def test_stock_target_determinism_same_input_same_decision_hash(tmp_path: Path) -> None:
    run_spec = _build_scenario(tmp_path, run_id="st-det")
    engine = PortfolioEngine()
    first = engine.optimize(run_spec, publish=False)
    second = engine.optimize(run_spec, publish=False)
    assert first.decision_sha256 == second.decision_sha256
    assert first.portfolio_release["rows"] == second.portfolio_release["rows"]
