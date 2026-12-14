from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from fpe.core.contracts import ExecutionBundleRef, ExecutionEvent, ExecutionEventType
from fpe.core.errors import ContractError
from fpe.live.execution.bundle import ExecutionBundle
from fpe.live.execution.dedup import idempotency_key
from fpe.live.execution.feasibility import FeasibleTarget, FeasibleTargetRow
from fpe.live.execution.reconciliation import diagnostics_for_unexplained_divergences, reconcile_layers
from fpe.live.execution.slippage import compute_slippage

T0 = datetime(2026, 9, 3, 10, 0, tzinfo=timezone.utc)


def _event(**overrides: Any) -> ExecutionEvent:
    values: dict[str, Any] = dict(
        event_id="e1",
        order_id="o1",
        portfolio_release_id="pr1",
        symbol="SYM_A",
        side="BUY",
        event_type=ExecutionEventType.FILLED,
        quantity=100.0,
        price=10.0,
        timestamp=T0,
    )
    values.update(overrides)
    return ExecutionEvent(**values)


def test_execution_event_requires_price_on_fill() -> None:
    with pytest.raises(ContractError):
        _event(event_type=ExecutionEventType.FILLED, price=None)


def test_execution_event_rejects_bad_side() -> None:
    with pytest.raises(ContractError):
        _event(side="HOLD")


def test_bundle_net_filled_quantity_nets_buys_and_sells() -> None:
    bundle = ExecutionBundle(
        ref=ExecutionBundleRef(
            bundle_id="b1", portfolio_release_id="pr1", decision_sha256="x", created_at=T0
        ),
        events=(
            _event(event_id="e1", quantity=100.0, side="BUY"),
            _event(event_id="e2", quantity=30.0, side="SELL", timestamp=T0 + timedelta(minutes=1)),
        ),
    )
    assert bundle.net_filled_quantity() == {"SYM_A": 70.0}


def test_bundle_pending_symbols_excludes_terminal_states() -> None:
    bundle = ExecutionBundle(
        ref=ExecutionBundleRef(
            bundle_id="b1", portfolio_release_id="pr1", decision_sha256="x", created_at=T0
        ),
        events=(
            _event(event_id="e1", symbol="A", event_type=ExecutionEventType.SUBMITTED, price=None),
            _event(
                event_id="e2",
                symbol="B",
                event_type=ExecutionEventType.FILLED,
                timestamp=T0 + timedelta(minutes=1),
            ),
        ),
    )
    assert bundle.pending_symbols() == ("A",)


def test_bundle_rejected_symbols() -> None:
    bundle = ExecutionBundle(
        ref=ExecutionBundleRef(
            bundle_id="b1", portfolio_release_id="pr1", decision_sha256="x", created_at=T0
        ),
        events=(_event(event_id="e1", symbol="A", event_type=ExecutionEventType.REJECTED, price=None),),
    )
    assert bundle.rejected_symbols() == ("A",)


def test_feasible_target_rejects_non_projection_objective() -> None:
    with pytest.raises(ContractError):
        FeasibleTarget(
            portfolio_release_id="pr1",
            projection_objective="MAXIMIZE_SHARPE",
            rows={"A": FeasibleTargetRow(symbol="A", feasible_weight=0.1)},
        )


def test_feasible_target_accepts_allowed_objective() -> None:
    target = FeasibleTarget(
        portfolio_release_id="pr1",
        projection_objective="MINIMIZE_DEVIATION_FROM_TARGET",
        rows={"A": FeasibleTargetRow(symbol="A", feasible_weight=0.08, reason_code="T1_FROZEN")},
    )
    assert target.weights() == {"A": 0.08}


def test_reconcile_layers_detects_all_three_transitions() -> None:
    divergences = reconcile_layers(
        target={"A": 0.10, "B": 0.05},
        feasible={"A": 0.08, "B": 0.05},
        filled={"A": 0.08, "B": 0.03},
        actual={"A": 0.08, "B": 0.03},
        feasible_reasons={"A": "T1_FROZEN"},
        filled_reasons={"B": "PARTIAL_FILL"},
    )
    pairs = {(d.from_layer, d.to_layer, d.symbol) for d in divergences}
    assert ("target", "feasible", "A") in pairs
    assert ("feasible", "filled", "B") in pairs
    assert ("filled", "actual", "A") not in pairs


def test_reconcile_layers_never_mutates_inputs() -> None:
    target = {"A": 0.1}
    feasible = {"A": 0.1}
    reconcile_layers(target=target, feasible=feasible, filled=feasible, actual=feasible)
    assert target == {"A": 0.1}
    assert feasible == {"A": 0.1}


def test_unexplained_divergence_produces_diagnostic_explained_does_not() -> None:
    divergences = reconcile_layers(
        target={"A": 0.10, "B": 0.10},
        feasible={"A": 0.08, "B": 0.05},
        filled={"A": 0.08, "B": 0.05},
        actual={"A": 0.08, "B": 0.05},
        feasible_reasons={"A": "T1_FROZEN"},  # B has no supplied reason
    )
    diagnostics = diagnostics_for_unexplained_divergences(divergences)
    symbols_flagged = {d.evidence_refs[0] for d in diagnostics}
    assert "B" in symbols_flagged
    assert "A" not in symbols_flagged


def test_idempotency_key_stable_and_distinguishes_side() -> None:
    key1 = idempotency_key("pr1", "SYM_A", "BUY")
    key2 = idempotency_key("pr1", "SYM_A", "BUY")
    key3 = idempotency_key("pr1", "SYM_A", "SELL")
    assert key1 == key2
    assert key1 != key3


def test_idempotency_key_rejects_bad_side() -> None:
    with pytest.raises(ValueError, match="side"):
        idempotency_key("pr1", "SYM_A", "HOLD")


def test_compute_slippage_sign_convention_is_cost_oriented() -> None:
    events = (
        _event(event_id="e1", symbol="A", side="BUY", price=10.5),  # paid more than decision price -> bad
        _event(event_id="e2", symbol="B", side="SELL", price=9.5),  # received less than decision price -> bad
    )
    observations = compute_slippage(events, {"A": 10.0, "B": 10.0})
    by_symbol = {o.symbol: o for o in observations}
    assert by_symbol["A"].slippage_bps > 0
    assert by_symbol["B"].slippage_bps > 0


def test_compute_slippage_skips_events_without_decision_price() -> None:
    events = (_event(event_id="e1", symbol="UNKNOWN"),)
    assert compute_slippage(events, {}) == ()
