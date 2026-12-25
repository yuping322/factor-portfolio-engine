"""Tests for ADR-0003: StrategyRelease optional passport metadata (expires_at, presets, weights_sha256)
and fail-closed TTL enforcement in StockTargetModel.validate_inputs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fpe.core.contracts import (
    CostModelSnapshot,
    DecisionLevel,
    PortfolioState,
    RiskModelSnapshot,
    RunContext,
    TradingRestrictions,
)
from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.decision_spi import DecisionInputs
from fpe.core.policy import compile_policy
from fpe.live.model import StockTargetModel
from fpe.live.providers.strategy_release import load_strategy_release_set


def _write_release_yaml(path: Path, expires_at_iso: str) -> None:
    path.write_text(
        f"""
schema_version: strategy_release/2.0
source_id: strategy-evaluation
source_version: 0.3.3
known_at: "2026-12-21T00:00:00+00:00"
releases:
  - strategy_id: strat_se_v1
    strategy_version: "1.0.0"
    model_sha256: "abc123def456"
    approval_state: PAPER
    approved_at: "2026-12-01T00:00:00+00:00"
    expires_at: "{expires_at_iso}"
    approved_horizons: ["5D", "20D"]
    qualified_functions: ["RETURN"]
    implementation_form: STANDALONE
    approved_presets: ["compact_10", "std_20"]
    weights_sha256: "deadbeef12345678"
    approved_bounds:
      max_portfolio_weight: 0.25
      base_currency: CNY
      min_applicability: 0.0
      max_applicability: 1.0
    evidence_refs:
      - "strategy_passport:strat_se_v1_passport.json"
""".strip(),
        encoding="utf-8",
    )


def test_strategy_release_parses_se_passport_fields(tmp_path: Path) -> None:
    rel_path = tmp_path / "strategy_release.yaml"
    _write_release_yaml(rel_path, "2027-03-01T00:00:00+00:00")
    rset = load_strategy_release_set(rel_path)
    entry = rset.releases["strat_se_v1"]
    assert entry.approved_presets == ("compact_10", "std_20")
    assert entry.weights_sha256 == "deadbeef12345678"
    assert entry.expires_at == datetime(2027, 3, 1, 0, 0, tzinfo=timezone.utc)
    assert not entry.is_expired_at(datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc))
    assert entry.is_expired_at(datetime(2027, 3, 2, 0, 0, tzinfo=timezone.utc))


def test_stock_target_validate_inputs_blocks_expired_passport(tmp_path: Path) -> None:
    rel_path = tmp_path / "strategy_release.yaml"
    _write_release_yaml(rel_path, "2026-12-20T00:00:00+00:00")
    rset = load_strategy_release_set(rel_path)

    decision_at = datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc)
    ctx = RunContext(
        run_id="run_expired_check",
        decision_level=DecisionLevel.STOCK_TARGET,
        decision_at=decision_at,
        known_at_cutoff=decision_at,
        policy_sha256="0" * 64,
        seed=0,
        publish_root=tmp_path,
    )
    alpha = (
        AlphaRow(
            strategy_id="strat_se_v1",
            strategy_version="1.0.0",
            model_sha256="abc123def456",
            symbol="000001.SZ",
            horizon=Horizon.D5,
            expected_return=0.01,
            forecast_std=0.02,
            confidence=0.8,
            decay_half_life_days=5.0,
            max_position_weight=0.05,
            max_adv_fraction=0.05,
            as_of=decision_at - timedelta(days=1),
            known_at=decision_at - timedelta(hours=1),
            valid_until=decision_at + timedelta(days=1),
        ),
    )
    import numpy as np

    pstate = PortfolioState(
        as_of=decision_at,
        known_at=decision_at,
        nav=1_000_000.0,
        cash=1_000_000.0,
        holdings={},
        pending_orders=(),
    )
    rmodel = RiskModelSnapshot(
        as_of=decision_at,
        known_at=decision_at,
        symbols=("000001.SZ",),
        factor_names=("mkt",),
        exposures=np.array([[1.0]]),
        factor_covariance=np.array([[0.04]]),
        specific_variance=np.array([0.01]),
        covered_symbols=frozenset({"000001.SZ"}),
    )
    cmodel = CostModelSnapshot(
        as_of=decision_at,
        known_at=decision_at,
        commission_rate=0.0003,
        sell_tax_rate=0.0005,
        per_symbol={},
    )
    restrictions = TradingRestrictions(
        as_of=decision_at,
        known_at=decision_at,
        per_symbol={},
    )
    inputs = DecisionInputs(
        values={
            "strategy_release": rset,
            "alpha": alpha,
            "portfolio_state": pstate,
            "risk_model": rmodel,
            "cost_model": cmodel,
            "restrictions": restrictions,
        }
    )
    policy = compile_policy({"schema_version": "portfolio_policy/1.0", "decision_level": "STOCK_TARGET"})
    res = StockTargetModel().validate_inputs(ctx, inputs, policy)
    assert not res.ok
    assert any("expired" in d.message for d in res.diagnostics)


def _make_validation_inputs(
    tmp_path: Path,
    rel_path: Path,
    *,
    extensions: dict[str, object],
):
    import numpy as np

    rset = load_strategy_release_set(rel_path)
    decision_at = datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc)
    ctx = RunContext(
        run_id="run_passport_check",
        decision_level=DecisionLevel.STOCK_TARGET,
        decision_at=decision_at,
        known_at_cutoff=decision_at,
        policy_sha256="0" * 64,
        seed=0,
        publish_root=tmp_path,
    )
    alpha = (
        AlphaRow(
            strategy_id="strat_se_v1",
            strategy_version="1.0.0",
            model_sha256="abc123def456",
            symbol="000001.SZ",
            horizon=Horizon.D5,
            expected_return=0.01,
            forecast_std=0.02,
            confidence=0.8,
            decay_half_life_days=5.0,
            max_position_weight=0.05,
            max_adv_fraction=0.05,
            as_of=decision_at - timedelta(days=1),
            known_at=decision_at - timedelta(hours=1),
            valid_until=decision_at + timedelta(days=1),
            extensions=extensions,
        ),
    )
    pstate = PortfolioState(
        as_of=decision_at,
        known_at=decision_at,
        nav=1_000_000.0,
        cash=1_000_000.0,
        holdings={},
        pending_orders=(),
    )
    rmodel = RiskModelSnapshot(
        as_of=decision_at,
        known_at=decision_at,
        symbols=("000001.SZ",),
        factor_names=("mkt",),
        exposures=np.array([[1.0]]),
        factor_covariance=np.array([[0.04]]),
        specific_variance=np.array([0.01]),
        covered_symbols=frozenset({"000001.SZ"}),
    )
    cmodel = CostModelSnapshot(
        as_of=decision_at,
        known_at=decision_at,
        commission_rate=0.0003,
        sell_tax_rate=0.0005,
        per_symbol={},
    )
    restrictions = TradingRestrictions(
        as_of=decision_at,
        known_at=decision_at,
        per_symbol={},
    )
    inputs = DecisionInputs(
        values={
            "strategy_release": rset,
            "alpha": alpha,
            "portfolio_state": pstate,
            "risk_model": rmodel,
            "cost_model": cmodel,
            "restrictions": restrictions,
        }
    )
    policy = compile_policy({"schema_version": "portfolio_policy/1.0", "decision_level": "STOCK_TARGET"})
    return ctx, inputs, policy


def test_stock_target_validate_inputs_enforces_preset_and_weights_sha256(tmp_path: Path) -> None:
    rel_path = tmp_path / "strategy_release.yaml"
    _write_release_yaml(rel_path, "2027-03-01T00:00:00+00:00")

    ctx, inputs, policy = _make_validation_inputs(
        tmp_path, rel_path, extensions={"preset": "compact_10", "weights_sha256": "deadbeef12345678"}
    )
    assert StockTargetModel().validate_inputs(ctx, inputs, policy).ok

    ctx, inputs, policy = _make_validation_inputs(tmp_path, rel_path, extensions={"preset": "rogue_99"})
    res = StockTargetModel().validate_inputs(ctx, inputs, policy)
    assert not res.ok
    assert any("unapproved preset" in d.message for d in res.diagnostics)

    ctx, inputs, policy = _make_validation_inputs(
        tmp_path, rel_path, extensions={"preset": "compact_10", "weights_sha256": "badc0ffee"}
    )
    res = StockTargetModel().validate_inputs(ctx, inputs, policy)
    assert not res.ok
    assert any("weights_sha256" in d.message for d in res.diagnostics)


def test_strict_json_rejects_nan_and_infinity(tmp_path: Path) -> None:
    import pytest

    from fpe.core.json_io import loads_strict_json
    from fpe.core.replay import replay
    from fpe.live.providers.risk_factor import load_risk_model
    from fpe.paper.audit import independent_audit_strategy_budget

    for bad in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
        with pytest.raises(ValueError, match="Non-standard JSON constant"):
            loads_strict_json(bad)

    bad_rm = tmp_path / "risk_model.json"
    bad_rm.write_text('{"schema_version": "risk_model/1.0", "x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        load_risk_model(bad_rm)

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "runtime_specs.json").write_text(
        '{"schema_version": "runtime_specs/1.0", "x": Infinity}', encoding="utf-8"
    )
    role_yaml = tmp_path / "role_evidence.yaml"
    role_yaml.write_text("strategies: []\n", encoding="utf-8")
    policy = compile_policy({"schema_version": "portfolio_policy/1.0", "decision_level": "STRATEGY_BUDGET"})
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        independent_audit_strategy_budget(
            allocations=(),
            bundle_dir=bundle_dir,
            role_evidence_path=role_yaml,
            policy=policy,
            tolerance=1e-6,
        )

    run_dir = tmp_path / "run_1"
    (run_dir / "request").mkdir(parents=True)
    (run_dir / "manifest.json").write_text('{"decision_sha256": "abc", "x": NaN}', encoding="utf-8")
    (run_dir / "request" / "resolved_run_spec.yaml").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        replay("run_1", tmp_path)
