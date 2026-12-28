from __future__ import annotations

import ast
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.contracts.common import DecisionLevel, RunContext
from fpe.core.contracts.strategy import ApprovedBounds, ThresholdCondition
from fpe.core.errors import ContractError, DataBlocked, PolicyError, TemporalError
from fpe.core.hashing import quantize_float
from fpe.core.json_io import atomic_write_json, dumps_strict_json, loads_strict_json
from fpe.core.numerics import require_finite_float, require_strict_bool, require_strict_int
from fpe.core.policy import compile_policy
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.replay import replay
from fpe.core.temporal import (
    parse_iso_date,
    parse_iso_datetime,
    parse_trade_date_series,
)
from fpe.core.yaml_io import load_yaml_mapping, write_yaml
from fpe.live.alpha.horizon import HorizonMergeMode, merge_horizons
from fpe.live.providers.alpha_parquet import AlphaSnapshotProvider
from fpe.live.providers.portfolio_state import load_portfolio_state
from fpe.live.providers.restrictions import load_trading_restrictions

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "fpe"


def _iter_src_asts() -> list[tuple[str, ast.AST]]:
    result: list[tuple[str, ast.AST]] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        result.append((rel, ast.parse(path.read_text(encoding="utf-8"), filename=rel)))
    return result


def test_ast_guard_no_raw_json_io_outside_core_json_io() -> None:
    violations: list[str] = []
    for rel, tree in _iter_src_asts():
        if rel == "core/json_io.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                    and node.func.attr in {"dumps", "loads", "dump", "load"}
                ):
                    violations.append(f"{rel}:{node.lineno} json.{node.func.attr}")
    assert violations == [], f"Raw json I/O outside core/json_io.py: {violations}"


def test_ast_guard_no_raw_date_parsing_outside_core_temporal() -> None:
    violations: list[str] = []
    for rel, tree in _iter_src_asts():
        if rel == "core/temporal.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "fromisoformat":
                    violations.append(f"{rel}:{node.lineno} .fromisoformat")
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "pd"
                    and node.func.attr in {"to_datetime", "Timestamp"}
                ):
                    violations.append(f"{rel}:{node.lineno} pd.{node.func.attr}")
    assert violations == [], f"Raw date parsing outside core/temporal.py: {violations}"


def test_ast_guard_no_wall_clock_calls_in_src() -> None:
    violations: list[str] = []
    for rel, tree in _iter_src_asts():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                val = node.func.value
                if isinstance(val, ast.Name):
                    if (val.id == "date" and node.func.attr == "today") or (
                        val.id == "datetime" and node.func.attr in {"now", "utcnow"}
                    ):
                        violations.append(f"{rel}:{node.lineno} {val.id}.{node.func.attr}")
    assert violations == [], f"Wall-clock calls forbidden in src/fpe: {violations}"


def test_ast_guard_no_non_atomic_write_text_in_src() -> None:
    violations: list[str] = []
    for rel, tree in _iter_src_asts():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"write_text", "write_bytes"}:
                    violations.append(f"{rel}:{node.lineno} .{node.func.attr}")
    assert violations == [], f"Non-atomic file writes forbidden in src/fpe: {violations}"


def test_ast_guard_no_unsafe_yaml_load_in_src() -> None:
    violations: list[str] = []
    for rel, tree in _iter_src_asts():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "yaml"
                    and node.func.attr == "load"
                ):
                    violations.append(f"{rel}:{node.lineno} yaml.load")
    assert violations == [], f"Unsafe yaml.load forbidden in src/fpe: {violations}"


def test_ast_guard_bare_except_exception_must_reraise() -> None:
    violations: list[str] = []
    for rel, tree in _iter_src_asts():
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                if node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception"):
                    if not any(isinstance(sub, ast.Raise) for sub in ast.walk(node)):
                        violations.append(f"{rel}:{node.lineno}")
    assert violations == [], f"Swallowed bare/Exception handler in src/fpe: {violations}"


def test_alpha_parquet_header_mixed_timezone_utc_max(tmp_path: Path) -> None:
    parquet_path = tmp_path / "alpha.parquet"
    df = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ"],
            "strategy_id": ["s1", "s1"],
            "horizon": ["5D", "5D"],
            "expected_return": [0.01, 0.02],
            "forecast_std": [0.02, 0.02],
            "confidence": [0.8, 0.8],
            "model_sha256": ["m1", "m1"],
            "as_of": ["2026-01-01T15:00:00+08:00", "2026-01-01T15:00:00+08:00"],
            "known_at": ["2026-01-01T16:00:00+08:00", "2026-01-01T14:00:00-05:00"],
        }
    )
    df.to_parquet(parquet_path, index=False)
    ref = InputRef(
        name="alpha",
        kind=InputKind.ALPHA_SNAPSHOT,
        provider_id="fpe.providers.alpha.parquet",
        paths={"primary": parquet_path},
    )
    ctx = RunContext(
        run_id="r1",
        decision_at=datetime(2026, 1, 1, 16, 0, tzinfo=timezone.utc),
        known_at_cutoff=datetime(2026, 1, 1, 16, 0, tzinfo=timezone.utc),
        decision_level=DecisionLevel.STOCK_TARGET,
        policy_sha256="abc",
        seed=0,
        publish_root=tmp_path,
    )
    header = AlphaSnapshotProvider().header(ref, ctx, None)
    # 14:00-05:00 == 19:00Z, strictly later than 16:00+08:00 (08:00Z)
    assert header.known_at == datetime(2026, 1, 1, 19, 0, tzinfo=timezone.utc)


def test_restrictions_and_portfolio_state_reject_stringified_booleans(tmp_path: Path) -> None:
    r_path = tmp_path / "restrictions.yaml"
    write_yaml(
        r_path,
        {
            "schema_version": "trading_restrictions/1.0",
            "as_of": "2026-01-01T15:00:00+08:00",
            "known_at": "2026-01-01T15:00:00+08:00",
            "per_symbol": [{"symbol": "000001.SZ", "halted": "false"}],
        },
    )
    with pytest.raises(ContractError):
        load_trading_restrictions(r_path)

    p_path = tmp_path / "portfolio.yaml"
    write_yaml(
        p_path,
        {
            "schema_version": "portfolio_state/1.0",
            "as_of": "2026-01-01T15:00:00+08:00",
            "known_at": "2026-01-01T15:00:00+08:00",
            "nav": 1_000_000.0,
            "cash": 500_000.0,
            "holdings": [
                {
                    "symbol": "000001.SZ",
                    "quantity": 100.0,
                    "sellable_quantity": 100.0,
                    "price": 10.0,
                    "allow_short": "false",
                }
            ],
        },
    )
    with pytest.raises(ContractError):
        load_portfolio_state(p_path)


def test_yaml_io_json_io_and_replay_path_traversal_fail_closed(tmp_path: Path) -> None:
    for name, body in [("list.yaml", "[]\n"), ("false.yaml", "false\n"), ("zero.yaml", "0\n")]:
        p = tmp_path / name
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ContractError):
            load_yaml_mapping(p)

    with pytest.raises(ValueError):
        dumps_strict_json({"a": float("nan")})
    with pytest.raises(ValueError):
        loads_strict_json('{"a": NaN}')

    out_json = tmp_path / "strict.json"
    atomic_write_json(out_json, {"ok": 1.0})
    assert loads_strict_json(out_json.read_text(encoding="utf-8")) == {"ok": 1.0}

    with pytest.raises(ContractError):
        replay("../../etc", tmp_path)

    run_dir = tmp_path / "run_escape"
    (run_dir / "request").mkdir(parents=True)
    write_yaml(run_dir / "request" / "resolved_run_spec.yaml", {})
    atomic_write_json(run_dir / "manifest.json", {"artifacts": {"../escape.txt": "0" * 64}})
    with pytest.raises(ContractError):
        replay("run_escape", tmp_path)


def test_numerics_temporal_strategy_policy_and_horizon_hardening() -> None:
    with pytest.raises(ContractError):
        require_finite_float(np.bool_(True), field="w")
    with pytest.raises(ContractError):
        require_strict_int(np.bool_(False), field="n")
    with pytest.raises(ContractError):
        require_strict_bool("false", field="flag")
    with pytest.raises(ValueError):
        quantize_float(np.bool_(True), 1e-8)  # type: ignore[arg-type]
    with pytest.raises(TemporalError):
        parse_iso_datetime(np.bool_(True), field="as_of")
    with pytest.raises(TemporalError):
        parse_iso_date(np.bool_(True), field="trade_date")

    assert parse_iso_datetime("2026-01-01T00:00:00z", field="as_of") == datetime(
        2026, 1, 1, 0, 0, tzinfo=timezone.utc
    )

    for bad_series in (
        pd.Series([20250101, 20250102]),
        pd.Series([1.5, 2.5]),
        pd.Series([True, False]),
        pd.Series(["2025-01-01", 20250102], dtype=object),
    ):
        with pytest.raises(DataBlocked):
            parse_trade_date_series(bad_series, field="trade_date")

    bounds = ApprovedBounds(min_applicability=0.0, max_applicability=1.0)
    for bad_val in (float("nan"), float("inf"), True, np.bool_(True)):
        with pytest.raises(ContractError):
            bounds.clamp_applicability(bad_val)  # type: ignore[arg-type]

    tc = ThresholdCondition(metric="vol", operator="gt", threshold=0.2, action="REDUCE")
    for bad_val in (float("nan"), True, np.bool_(True)):
        with pytest.raises(ContractError):
            tc.triggered(bad_val)  # type: ignore[arg-type]

    for bad_patch in (
        {"objective": {"risk_aversion": True}},
        {"regime_scaling_enabled": "false"},
        {"dynamic_feedback_enabled": "false"},
    ):
        with pytest.raises(PolicyError):
            compile_policy(
                {
                    "schema_version": "portfolio_policy/1.0",
                    "decision_level": "STRATEGY_BUDGET",
                    **bad_patch,
                }
            )

    ts = datetime(2026, 1, 1, 15, 0, tzinfo=timezone.utc)
    r1 = AlphaRow(
        symbol="000001.SZ",
        strategy_id="s1",
        strategy_version="1.0",
        horizon=Horizon.D5,
        decay_half_life_days=5.0,
        max_position_weight=0.1,
        max_adv_fraction=0.1,
        expected_return=0.01,
        forecast_std=1e-160,
        confidence=0.9,
        as_of=ts,
        known_at=ts,
        model_sha256="m1",
    )
    r2 = AlphaRow(
        symbol="000001.SZ",
        strategy_id="s1",
        strategy_version="1.0",
        horizon=Horizon.D20,
        decay_half_life_days=10.0,
        max_position_weight=0.1,
        max_adv_fraction=0.1,
        expected_return=0.02,
        forecast_std=2e-160,
        confidence=0.8,
        as_of=ts,
        known_at=ts,
        model_sha256="m1",
    )
    merged = merge_horizons(
        [r1, r2],
        target_days=5,
        mode=HorizonMergeMode.INVERSE_VARIANCE_WEIGHTED,
    )
    assert math.isfinite(merged.expected_return)
    assert math.isfinite(merged.variance) and merged.variance > 0.0
    assert math.isfinite(merged.confidence)
