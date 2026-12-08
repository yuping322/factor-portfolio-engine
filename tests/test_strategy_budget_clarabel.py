"""Verify that strategy_budget_v1's CLARABEL conic QP backend produces the same
optimal portfolio weights as the default SLSQP backend."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from fpe.kernel.contracts import DecisionLevel, RunContext
from fpe.kernel.decision_spi import DecisionInputs
from fpe.kernel.policy import compile_policy
from fpe.packs.strategy_budget_v1.model import StrategyBudgetModel
from fpe.packs.strategy_budget_v1.types import (
    RoleEvidence,
    ShortAlphaStrategyInputs,
    StrategyDataset,
    StrategyMetadata,
)


def _sample_dataset() -> StrategyDataset:
    rng = np.random.default_rng(7)
    n_obs, n_strat = 60, 4
    sids = ("strat_a", "strat_b", "strat_c", "strat_d")
    returns = rng.normal(loc=[0.0005, 0.0004, 0.0003, 0.0002], scale=0.008, size=(n_obs, n_strat))
    metadata = {}
    roles_map = {
        "strat_a": ("RETURN", "DIVERSIFICATION"),
        "strat_b": ("RETURN", "PROTECTION"),
        "strat_c": ("PROTECTION", "DIVERSIFICATION"),
        "strat_d": ("RETURN",),
    }
    for sid in sids:
        role = RoleEvidence(
            strategy_id=sid,
            eligibility_state="ELIGIBLE",
            intended_functions=roles_map[sid],
            qualified_functions=roles_map[sid],
            implementation_form="STANDALONE",
            return_sources=("test",),
            evidence_id=f"ev-{sid}",
            logic_status="PASS",
            empirical_status="PASS",
            limits={"max_role_budget": 0.30},
        )
        metadata[sid] = StrategyMetadata(
            strategy_id=sid,
            version="v1",
            family_id=f"fam_{sid}",
            max_weight=0.30,
            card_sha256="abc",
            current_weight=0.15,
            role=role,
        )
    return StrategyDataset(
        strategy_ids=sids,
        dates=tuple(f"2026-01-{i + 1:02d}" for i in range(n_obs)),
        returns=returns,
        metadata=metadata,
        source_hashes={},
        scenario_id="test",
    )


def test_clarabel_matches_slsqp_optimum(tmp_path: Path) -> None:
    dataset = _sample_dataset()
    model = StrategyBudgetModel()
    as_of = datetime(2026, 6, 1, tzinfo=timezone.utc)

    def _run(method: str):
        policy = compile_policy(
            {
                "schema_version": "portfolio_policy/1.0",
                "decision_level": "STRATEGY_BUDGET",
                "objective": {
                    "risk_aversion": 3.0,
                    "tail_aversion": 0.01,
                    "weight_change_penalty": 0.0001,
                    "uncertainty_penalty": 0.1,
                    "covariance_shrinkage": 0.25,
                    "cvar_alpha": 0.95,
                },
                "constraints": {
                    "min_cash": 0.25,
                    "max_total_allocation": 0.75,
                    "default_max_strategy_weight": 0.30,
                    "role_min_allocations": {"PROTECTION": 0.20},
                },
                "solver": {"method": method, "max_iterations": 1000, "tolerance": 1e-10},
            }
        )
        ctx = RunContext(
            run_id=f"test_{method}",
            decision_at=as_of,
            known_at_cutoff=as_of,
            decision_level=DecisionLevel.STRATEGY_BUDGET,
            policy_sha256=policy.sha256,
            seed=1,
            publish_root=tmp_path,
        )
        inputs = DecisionInputs(
            values={"strategy_returns": ShortAlphaStrategyInputs(dataset=dataset, base_profile={})},
            input_headers={},
        )
        return model.optimize(ctx, inputs, policy)

    sol_slsqp = _run("SLSQP")
    sol_clarabel = _run("CLARABEL")

    w_slsqp = {row.strategy_id: row.allocation for row in sol_slsqp.allocations}
    w_clarabel = {row.strategy_id: row.allocation for row in sol_clarabel.allocations}
    for sid in dataset.strategy_ids:
        assert w_clarabel[sid] == pytest.approx(w_slsqp[sid], abs=1e-4)
    assert sol_clarabel.cash_weight == pytest.approx(sol_slsqp.cash_weight, abs=1e-4)
    assert sol_clarabel.objective_value == pytest.approx(sol_slsqp.objective_value, abs=1e-5)
