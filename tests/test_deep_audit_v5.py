"""Round 5 deep audit regression tests (FPE-27 .. FPE-33)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from fpe.cli import _print
from fpe.core.contracts import (
    ApprovedBounds,
    DecisionLevel,
    RiskModelSnapshot,
    RunContext,
    StrategyReleaseEntry,
    StrategyReleaseSet,
)
from fpe.core.contracts.alpha import AlphaRow
from fpe.core.errors import ContractError
from fpe.core.policy import compile_stock_target_policy, compile_strategy_budget_policy
from fpe.live.audit import independent_audit_stock_target
from fpe.live.market_context.applicability import (
    ApplicabilityFactors,
    ApplicabilityLabel,
    ApplicabilityResult,
)
from fpe.live.model import _alpha_symbol_limits
from fpe.live.providers.cost_linear import load_cost_model
from fpe.live.providers.portfolio_state import load_portfolio_state
from fpe.live.providers.restrictions import load_trading_restrictions
from fpe.paper.adapter import build_short_alpha_profile
from fpe.paper.audit import independent_audit_strategy_budget
from fpe.paper.types import AllocationRow

UTC = timezone.utc


def _dt(year: int = 2026, month: int = 9, day: int = 2) -> datetime:
    return datetime(year, month, day, 0, 0, tzinfo=UTC)


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_fpe27_alpha_symbol_limits_enforces_strategy_release_approved_bounds() -> None:
    """Governance-approved bounds in StrategyReleaseSet must cap AlphaRow limits (W-P1-6)."""
    row = AlphaRow(
        strategy_id="mom_1",
        strategy_version="v1",
        model_sha256="sha1",
        symbol="SYM_A",
        horizon="5D",
        expected_return=0.02,
        forecast_std=0.01,
        confidence=0.9,
        decay_half_life_days=5.0,
        max_position_weight=0.25,
        max_adv_fraction=0.15,
        as_of=_dt(),
        known_at=_dt(),
    )
    release_set = StrategyReleaseSet(
        schema_version="strategy_release/1.0",
        source_id="saa",
        source_version="1.0",
        known_at=_dt(),
        releases={
            "mom_1": StrategyReleaseEntry(
                strategy_id="mom_1",
                strategy_version="v1",
                model_sha256="sha1",
                approval_state="ACTIVE",
                approved_at=_dt(),
                approved_horizons=("5D",),
                qualified_functions=("RETURN",),
                implementation_form="STANDALONE",
                approved_bounds=ApprovedBounds(max_portfolio_weight=0.05, max_adv_fraction=0.03),
            )
        },
    )
    applicability = {
        "mom_1": ApplicabilityResult(
            strategy_id="mom_1",
            value=0.8,
            label=ApplicabilityLabel.FULL,
            factors=ApplicabilityFactors(1.0, 1.0, 1.0, 0.0, 1.0, 0.0),
            diagnostics=(),
        )
    }
    pos_caps, adv_caps = _alpha_symbol_limits((row,), applicability, release_set)
    assert pos_caps["SYM_A"] == pytest.approx(0.05)
    assert adv_caps["SYM_A"] == pytest.approx(0.03)


def test_fpe28_strategy_budget_audit_rejects_nan_or_invalid_caps(tmp_path: Path) -> None:
    """NaN or out-of-range card_cap/role_cap must fail independent_audit_strategy_budget."""
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "runtime_specs.json").write_text(
        json.dumps(
            {
                "schema_version": "runtime_specs/1.0",
                "specs": {
                    "s1": {"strategy_version": "v1", "max_portfolio_weight": 0.4},
                },
            }
        ),
        encoding="utf-8",
    )
    role_path = _write_yaml(
        tmp_path / "role_evidence.yaml",
        {
            "schema_version": "role_evidence_set/1.0",
            "known_at": "2026-09-02T00:00:00+00:00",
            "strategies": [
                {
                    "strategy_id": "s1",
                    "qualified_functions": ["RETURN"],
                    "limits": {"max_role_budget": float("nan")},
                }
            ],
        },
    )
    policy = compile_strategy_budget_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STRATEGY_BUDGET",
            "constraints": {
                "min_cash": 0.1,
                "max_total_allocation": 0.9,
                "default_max_strategy_weight": 0.5,
            },
        }
    )
    res = independent_audit_strategy_budget(
        allocations=({"strategy_id": "s1", "allocation": 0.8, "selected": True},),
        bundle_dir=bundle_dir,
        role_evidence_path=role_path,
        policy=policy,
        tolerance=1e-7,
    )
    assert not res.passed
    assert "INVALID_STRATEGY_CAP:s1" in res.violations


def test_fpe29_stock_target_audit_rejects_nan_nav_and_nan_restrictions(tmp_path: Path) -> None:
    """Non-positive/NaN nav or NaN account restriction bounds must fail audit cleanly."""
    policy = compile_stock_target_policy(
        {
            "schema_version": "portfolio_policy/1.0",
            "decision_level": "STOCK_TARGET",
            "constraints": {"min_cash": 0.0, "default_max_position_weight": 0.5},
        }
    )
    bad_portfolio = _write_yaml(
        tmp_path / "bad_portfolio.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "nav": 0.0,
            "cash": 0.0,
            "holdings": [],
        },
    )
    good_restrictions = _write_yaml(
        tmp_path / "good_restrictions.yaml",
        {
            "schema_version": "trading_restrictions/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "account": {"max_gross": 1.0, "max_net": 1.0, "min_cash": 0.0, "max_turnover": 1.0},
        },
    )
    res_nav = independent_audit_stock_target(
        rows=({"symbol": "SYM_A", "target_weight": 0.1, "current_weight": 0.0},),
        portfolio_state_path=bad_portfolio,
        restrictions_path=good_restrictions,
        policy=policy,
        tolerance=1e-7,
    )
    assert not res_nav.passed
    assert "INVALID_PORTFOLIO_STATE" in res_nav.violations

    good_portfolio = _write_yaml(
        tmp_path / "good_portfolio.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "nav": 1_000_000.0,
            "cash": 1_000_000.0,
            "holdings": [],
        },
    )
    nan_restrictions = _write_yaml(
        tmp_path / "nan_restrictions.yaml",
        {
            "schema_version": "trading_restrictions/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "account": {
                "max_gross": float("nan"),
                "max_net": 1.0,
                "min_cash": 0.0,
                "max_turnover": float("nan"),
            },
        },
    )
    res_nan = independent_audit_stock_target(
        rows=({"symbol": "SYM_A", "target_weight": 0.5, "current_weight": 0.0},),
        portfolio_state_path=good_portfolio,
        restrictions_path=nan_restrictions,
        policy=policy,
        tolerance=1e-7,
    )
    assert not res_nan.passed
    assert "INVALID_RESTRICTIONS_BOUNDS" in res_nan.violations


def test_fpe30_risk_model_coverage_ratio_deduplicates_and_intersects_universe() -> None:
    """Duplicate or out-of-universe covered_symbols must not inflate coverage_ratio."""
    snap = RiskModelSnapshot(
        as_of=_dt(),
        known_at=_dt(),
        symbols=("A", "B", "C", "D"),
        factor_names=("mkt",),
        exposures=np.ones((4, 1)),
        factor_covariance=np.array([[0.04]]),
        specific_variance=np.array([0.01, 0.01, 0.01, 0.01]),
        covered_symbols=("A", "A", "A", "OUTSIDE_1", "OUTSIDE_2"),
    )
    assert snap.coverage_ratio == pytest.approx(0.25)


def test_fpe31_adapter_rejects_nan_in_base_profile_and_allocations() -> None:
    """build_short_alpha_profile must reject NaN in base_profile or allocations."""
    ctx = RunContext(
        run_id="r1",
        decision_at=_dt(),
        known_at_cutoff=_dt(),
        decision_level=DecisionLevel.STRATEGY_BUDGET,
        policy_sha256="p1",
        seed=0,
        publish_root=Path("/tmp"),
    )
    good_alloc = (
        AllocationRow(
            strategy_id="s1",
            version="v1",
            family_id=None,
            allocation=0.3,
            selected=True,
            qualified_functions=("RETURN",),
            reason="ok",
        ),
    )
    with pytest.raises(ContractError, match="NaN|JSON"):
        build_short_alpha_profile(
            {"strategies": [{"strategy_id": "s1", "score": float("nan")}]},
            good_alloc,
            ctx,
            "rel-1",
            "sha-1",
        )
    nan_alloc = (
        AllocationRow(
            strategy_id="s1",
            version="v1",
            family_id=None,
            allocation=float("nan"),
            selected=True,
            qualified_functions=("RETURN",),
            reason="bad",
        ),
    )
    with pytest.raises(ContractError, match="invalid allocation"):
        build_short_alpha_profile(
            {"strategies": [{"strategy_id": "s1"}]},
            nan_alloc,
            ctx,
            "rel-1",
            "sha-1",
        )


def test_fpe32_live_providers_raise_contract_error_on_missing_or_malformed_fields(tmp_path: Path) -> None:
    """Live YAML providers must raise ContractError rather than raw KeyError/TypeError."""
    ps_missing_nav = _write_yaml(
        tmp_path / "ps_missing.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "cash": 100.0,
        },
    )
    with pytest.raises(ContractError, match="nav"):
        load_portfolio_state(ps_missing_nav)

    ps_bad_pending = _write_yaml(
        tmp_path / "ps_bad_pending.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "nav": 1000.0,
            "cash": 1000.0,
            "pending_orders": [{"symbol": "A"}],
        },
    )
    with pytest.raises(ContractError, match="pending_orders"):
        load_portfolio_state(ps_bad_pending)

    cost_bad_default = _write_yaml(
        tmp_path / "cost_bad.yaml",
        {
            "schema_version": "cost_model/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "default_params": {"spread_bps": 5.0},
        },
    )
    with pytest.raises(ContractError, match="impact_coefficient"):
        load_cost_model(cost_bad_default)

    rest_bad_account = _write_yaml(
        tmp_path / "rest_bad.yaml",
        {
            "schema_version": "trading_restrictions/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "account": ["not-a-mapping"],
        },
    )
    with pytest.raises(ContractError, match="account"):
        load_trading_restrictions(rest_bad_account)


def test_fpe33_cli_print_rejects_nan() -> None:
    """CLI JSON serializer must fail fast on NaN/Inf rather than emitting invalid JSON."""
    with pytest.raises(ValueError):
        _print({"value": float("nan")})


def test_portfolio_numeric_overflow_is_a_contract_error(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "overflow.yaml",
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": "2026-09-02T00:00:00+00:00",
            "known_at": "2026-09-02T00:00:00+00:00",
            "nav": 10**400,
            "cash": 100.0,
        },
    )
    with pytest.raises(ContractError, match="nav"):
        load_portfolio_state(path)
