from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1] / "examples" / "demo_stock_target"

SYMBOLS = ["SYM_A", "SYM_B", "SYM_C", "SYM_D", "SYM_E"]
FACTORS = ["market", "value"]


def write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)

    write_yaml(
        ROOT / "strategy_release.yaml",
        {
            "schema_version": "strategy_release/1.0",
            "source_id": "saa.governance",
            "source_version": "2026.09.1",
            "known_at": "2026-09-02T00:00:00+00:00",
            "releases": [
                {
                    "strategy_id": "mom_1",
                    "strategy_version": "v1",
                    "model_sha256": "mom1sha",
                    "approval_state": "ACTIVE",
                    "approved_at": "2026-08-01T00:00:00+00:00",
                    "approved_horizons": ["5D"],
                    "qualified_functions": ["RETURN"],
                    "implementation_form": "STANDALONE",
                    "approved_bounds": {"max_portfolio_weight": 0.2},
                },
                {
                    "strategy_id": "value_1",
                    "strategy_version": "v1",
                    "model_sha256": "value1sha",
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

    alpha_rows = []
    strategy_returns = {
        "mom_1": [0.02, 0.01, -0.005, 0.015, 0.0],
        "value_1": [0.005, 0.02, 0.01, -0.01, 0.02],
    }
    for strategy_id, returns in strategy_returns.items():
        for symbol, expected_return in zip(SYMBOLS, returns):
            alpha_rows.append(
                {
                    "strategy_id": strategy_id,
                    "strategy_version": "v1",
                    "model_sha256": f"{strategy_id.replace('_', '')}sha",
                    "symbol": symbol,
                    "horizon": "5D",
                    "expected_return": float(expected_return),
                    "forecast_std": 0.01,
                    "confidence": 0.7,
                    "decay_half_life_days": 5.0,
                    "max_position_weight": 0.15,
                    "max_adv_fraction": 0.1,
                    "as_of": pd.Timestamp("2026-09-02T00:00:00Z"),
                    "known_at": pd.Timestamp("2026-09-02T01:00:00Z"),
                }
            )
    pd.DataFrame(alpha_rows).to_parquet(ROOT / "alpha.parquet", index=False)

    write_yaml(
        ROOT / "portfolio_state.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T01:00:00+00:00",
            "nav": 10_000_000.0,
            "cash": 10_000_000.0,
            "holdings": [],
            "pending_orders": [],
        },
    )

    exposures = rng.normal(0.8, 0.3, size=(len(SYMBOLS), len(FACTORS))).round(3).tolist()
    factor_cov_raw = rng.normal(0.0, 0.01, size=(len(FACTORS), len(FACTORS)))
    factor_cov = (factor_cov_raw @ factor_cov_raw.T + np.eye(len(FACTORS)) * 0.02).round(6).tolist()
    specific_variance = (rng.uniform(0.0004, 0.001, size=len(SYMBOLS))).round(6).tolist()
    with (ROOT / "risk_model.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "schema_version": "risk_model/1.0",
                "as_of": "2026-09-02T00:00:00+00:00",
                "known_at": "2026-09-02T01:00:00+00:00",
                "symbols": SYMBOLS,
                "factor_names": FACTORS,
                "exposures": exposures,
                "factor_covariance": factor_cov,
                "specific_variance": specific_variance,
                "covered_symbols": SYMBOLS,
            },
            handle,
            indent=2,
        )

    write_yaml(
        ROOT / "cost_model.yaml",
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

    write_yaml(
        ROOT / "restrictions.yaml",
        {
            "schema_version": "trading_restrictions/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T01:00:00+00:00",
            "per_symbol": [],
            "account": {
                "max_gross": 0.9,
                "max_net": 0.9,
                "min_cash": 0.1,
                "max_turnover": 1.0,
                "max_participation_rate": 0.1,
            },
        },
    )

    write_yaml(
        ROOT / "policy.yaml",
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
            "solver": {"backend": "OSQP", "max_iterations": 20000, "eps_abs": 1e-6, "eps_rel": 1e-6},
        },
    )

    write_yaml(
        ROOT / "run_spec.yaml",
        {
            "schema_version": "run_spec/2.0",
            "run_id": "demo_stock_target",
            "decision_at": "2026-09-03T18:00:00+08:00",
            "known_at_cutoff": "2026-09-03T17:00:00+08:00",
            "valid_from": "2026-09-04",
            "decision_level": "STOCK_TARGET",
            "seed": 11,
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
    print(ROOT / "run_spec.yaml")


if __name__ == "__main__":
    main()
