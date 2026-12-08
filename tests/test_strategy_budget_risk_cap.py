from __future__ import annotations

import math

import numpy as np
import pytest

from fpe.kernel.contracts import DecisionLevel
from fpe.kernel.errors import PolicyError
from fpe.kernel.policy import SolverPolicy, StrategyBudgetPolicy, compile_strategy_budget_policy
from fpe.packs.strategy_budget_v1.model import _audit, _risk_contributions, _risk_inputs, _solve_candidate
from fpe.packs.strategy_budget_v1.types import RoleEvidence, StrategyDataset, StrategyMetadata


def _make_synthetic_dataset() -> StrategyDataset:
    rng = np.random.default_rng(42)
    n_obs = 500
    mkt = rng.normal(0.0004, 0.012, size=n_obs)
    # 5 sleeves: one high-vol/high-return dominant sleeve + 4 diverse sleeves
    r0 = 1.45 * mkt + rng.normal(0.0005, 0.007, size=n_obs)  # high vol (~29% ann), strong return
    r1 = 0.65 * mkt + rng.normal(0.0003, 0.005, size=n_obs)
    r2 = 0.55 * mkt + rng.normal(0.00028, 0.005, size=n_obs)
    r3 = 0.20 * mkt + rng.normal(0.00035, 0.0045, size=n_obs)
    r4 = 0.02 * mkt + rng.normal(0.00025, 0.0022, size=n_obs)  # low-vol ETF-like sleeve
    returns = np.column_stack([r0, r1, r2, r3, r4])
    sids = ("high_vol_star", "balanced_a", "balanced_b", "event_alpha", "etf_defense")
    dates = tuple(f"2025-01-{(i % 28) + 1:02d}" for i in range(n_obs))
    caps = {
        "high_vol_star": 0.15,
        "balanced_a": 0.15,
        "balanced_b": 0.15,
        "event_alpha": 0.15,
        "etf_defense": 0.20,
    }
    metadata = {}
    for sid in sids:
        role = RoleEvidence(
            strategy_id=sid,
            eligibility_state="ELIGIBLE",
            intended_functions=("RETURN", "DIVERSIFICATION"),
            qualified_functions=("RETURN", "DIVERSIFICATION"),
            implementation_form="STANDALONE",
            return_sources=("test",),
            evidence_id=f"ev-{sid}",
            logic_status="PASS",
            empirical_status="PASS",
            limits={"max_role_budget": caps[sid]},
        )
        metadata[sid] = StrategyMetadata(
            strategy_id=sid,
            version="v1",
            family_id=f"fam_{sid}",
            max_weight=caps[sid],
            card_sha256="0" * 64,
            current_weight=0.0,
            role=role,
        )
    return StrategyDataset(
        strategy_ids=sids,
        dates=dates,
        returns=returns,
        metadata=metadata,
        source_hashes={"test": "0" * 64},
        scenario_id="test_rc",
    )


def _make_policy(
    *,
    vol_budget: float | None = None,
    rc_cap: float | None = None,
) -> StrategyBudgetPolicy:
    return StrategyBudgetPolicy(
        schema_version="portfolio_policy/1.0",
        decision_level=DecisionLevel.STRATEGY_BUDGET,
        return_column="net_return",
        scenario_id="test_rc",
        annualization=252,
        risk_aversion=2.5,
        tail_aversion=0.002,
        weight_change_penalty=0.0,
        uncertainty_penalty=0.0,
        covariance_shrinkage=0.25,
        cvar_alpha=0.95,
        max_total_allocation=0.60,
        min_cash=0.40,
        default_max_strategy_weight=0.20,
        max_strategy_annual_vol_budget=vol_budget,
        max_strategy_risk_contribution=rc_cap,
        solver=SolverPolicy(method="CLARABEL", max_iterations=1000, tolerance=1e-9),
    )


def test_vol_budget_and_risk_contribution_cap_rebalance_dominant_sleeve() -> None:
    ds = _make_synthetic_dataset()
    base_pol = _make_policy()
    base_res = _solve_candidate(ds, ds.strategy_ids, base_pol)
    _, cov = _risk_inputs(ds.returns, base_pol)
    base_rc = _risk_contributions(base_res.weights, cov)
    assert base_rc[0] > 0.45, f"expected high_vol_star to dominate baseline risk, got {base_rc[0]:.3f}"

    # Apply both vol-budget cap (1.8% ann standalone vol) and max RC cap (28%)
    capped_pol = _make_policy(vol_budget=0.018, rc_cap=0.28)
    capped_res = _solve_candidate(ds, ds.strategy_ids, capped_pol)
    capped_rc = _risk_contributions(capped_res.weights, cov)

    assert capped_res.weights[0] < base_res.weights[0]
    assert float(capped_rc.max()) <= 0.281
    ann_vols = np.sqrt(np.diag(cov) * 252.0)
    assert np.all(capped_res.weights * ann_vols <= 0.018 + 1e-5)
    # Effective risk count must strictly improve
    base_eff_n = 1.0 / float(np.sum(base_rc**2))
    capped_eff_n = 1.0 / float(np.sum(capped_rc**2))
    assert capped_eff_n > base_eff_n

    audit = _audit(ds, ds.strategy_ids, capped_res.weights, capped_pol)
    assert audit["status"] == "PASS"
    assert audit["max_risk_contribution_realized"] <= 0.281
    assert audit["effective_risk_count"] > base_eff_n


def test_policy_compiler_validates_risk_caps_and_preserves_sha_when_omitted() -> None:
    base_raw = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": "STRATEGY_BUDGET",
        "constraints": {"min_cash": 0.4, "max_total_allocation": 0.6},
        "solver": {"method": "CLARABEL"},
    }
    p_base = compile_strategy_budget_policy(base_raw)
    assert p_base.max_strategy_annual_vol_budget is None
    assert p_base.max_strategy_risk_contribution is None
    assert "max_strategy_risk_contribution" not in p_base.raw

    p_capped = compile_strategy_budget_policy(
        {
            **base_raw,
            "constraints": {
                **base_raw["constraints"],
                "max_strategy_annual_vol_budget": 0.015,
                "max_strategy_risk_contribution": 0.25,
            },
        }
    )
    assert math.isclose(p_capped.max_strategy_annual_vol_budget or 0.0, 0.015)
    assert math.isclose(p_capped.max_strategy_risk_contribution or 0.0, 0.25)
    assert p_capped.sha256 != p_base.sha256

    with pytest.raises(PolicyError):
        compile_strategy_budget_policy(
            {**base_raw, "constraints": {**base_raw["constraints"], "max_strategy_risk_contribution": 1.5}}
        )
    with pytest.raises(PolicyError):
        compile_strategy_budget_policy(
            {**base_raw, "constraints": {**base_raw["constraints"], "max_strategy_annual_vol_budget": 0.0}}
        )
