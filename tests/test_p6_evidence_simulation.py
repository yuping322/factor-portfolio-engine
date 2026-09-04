"""Simulates a multi-day Shadow run through the real STOCK_TARGET engine
to prove the P6 evidence *pipeline* is logically correct end to end
(batch 9, point 4) — not just that a hand-typed EvidenceRecord satisfies
its own thresholds (that is what test_p6_evidence_gate.py already
covers).

This repository has no real Paper/production execution history. The
simulation below is not a claim that one exists: each simulated "day" is
a real STOCK_TARGET decision through PortfolioEngine (real CVXPY solve,
real audit, real replay check), with the next day's ``portfolio_state``
derived by assuming that day's target was fully filled — a deliberately
simple fill model, adequate for testing whether
monitoring/evidence_assembly.py's aggregation and the P6 gate behave
correctly against a real sequence of runs, not adequate as a claim about
real fills, slippage, or partial execution (that is execution/'s job,
against real broker data FPE does not have).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_stock_target_adversarial import _build_full_engine_scenario

from fpe import PortfolioEngine
from fpe.kernel.contracts import EvidenceRecord
from fpe.kernel.decision_spi import DecisionInputs
from fpe.kernel.errors import ContractError, EvidenceInsufficient, NotImplementedMode
from fpe.monitoring.evidence_assembly import DailyRunRecord, assemble_evidence_record
from fpe.monitoring.metrics import RunOutcomeSummary
from fpe.packs import default_registry
from fpe.packs.multi_period_v1 import MultiPeriodStockTargetModel

_START = datetime(2026, 9, 4, tzinfo=timezone.utc)


def _fill_at_target(rows: list[dict[str, Any]], *, nav: float, price: float) -> list[dict[str, Any]]:
    holdings = []
    for row in rows:
        weight = float(row["target_weight"])
        if weight <= 1e-9:
            continue
        quantity = weight * nav / price
        holdings.append(
            {"symbol": row["symbol"], "quantity": quantity, "sellable_quantity": quantity, "price": price}
        )
    return holdings


def _simulate_shadow_history(
    tmp_path: Path,
    engine: PortfolioEngine,
    *,
    n_days: int,
    n_symbols: int = 10,
    force_failure_every: int | None = None,
) -> list[DailyRunRecord]:
    """Runs ``n_days`` of simulated Shadow decisions, one real engine
    optimize()+replay() call per day, feeding each day's filled target
    forward as the next day's starting holdings. ``force_failure_every``
    deliberately breaks every Nth day (an impossible policy override) to
    build a *low-quality* history for the quality-floor test below."""
    history: list[DailyRunRecord] = []
    holdings: list[dict[str, Any]] = []
    for day in range(n_days):
        decision_at = _START + timedelta(days=day)
        run_id = f"shadow-{day:04d}"
        run_spec = _build_full_engine_scenario(
            tmp_path,
            run_id=run_id,
            n_symbols=n_symbols,
            seed=100 + day,
            holdings=holdings,
        )
        raw = yaml.safe_load(run_spec.read_text(encoding="utf-8"))
        raw["decision_at"] = decision_at.isoformat()
        raw["known_at_cutoff"] = (decision_at - timedelta(hours=1)).isoformat()
        raw["valid_from"] = decision_at.date().isoformat()
        run_spec.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

        force_fail = force_failure_every is not None and day % force_failure_every == 0
        if force_fail:
            policy_raw = yaml.safe_load((tmp_path / "policy.yaml").read_text(encoding="utf-8"))
            # An unsatisfiable min_cash (>1) makes every run infeasible at
            # the policy-compile level — a clean, deterministic way to
            # force a bad day without hand-forging a failure status.
            policy_raw["constraints"]["min_cash"] = 1.5
            (tmp_path / "policy.yaml").write_text(
                yaml.safe_dump(policy_raw, sort_keys=False), encoding="utf-8"
            )

        try:
            result = engine.optimize(run_spec)
        except Exception:
            history.append(
                DailyRunRecord(
                    run_id=run_id,
                    decision_at=decision_at,
                    outcome=RunOutcomeSummary(run_id=run_id, status="AUDIT_FAILED"),
                )
            )
            continue

        replayed = engine.replay(run_id, tmp_path / "runs")
        history.append(
            DailyRunRecord(
                run_id=run_id,
                decision_at=decision_at,
                outcome=RunOutcomeSummary(
                    run_id=run_id,
                    status=result.status,
                    replay_checked=True,
                    replay_matched=replayed["status"] == "MATCH",
                ),
            )
        )
        holdings = _fill_at_target(result.portfolio_release["rows"], nav=10_000_000.0, price=10.0)
    return history


def _evidence_kwargs(capability_id: str, history: list[DailyRunRecord]) -> dict[str, Any]:
    return dict(
        capability_id=capability_id,
        history=history,
        single_period_shortfall_summary=(
            "SIMULATED HISTORY — not real Paper/production evidence. Built by "
            "test_p6_evidence_simulation.py to prove the assembly+gate pipeline is "
            "logically correct, never asserted as real justification for activating "
            "a P6 capability."
        ),
        approved_by="test-simulation-not-a-real-approver",
        approved_at=history[-1].decision_at + timedelta(days=1) if history else _START,
        evidence_refs=tuple(record.run_id for record in history),
    )


def test_short_simulated_history_is_correctly_insufficient(tmp_path: Path) -> None:
    engine = PortfolioEngine()
    history = _simulate_shadow_history(tmp_path, engine, n_days=10)
    assert len(history) == 10

    record = assemble_evidence_record(**_evidence_kwargs("fpe.decision.stock_target_multi_period", history))
    assert record.sample_size == 10
    assert not record.is_sufficient()

    with pytest.raises(EvidenceInsufficient):
        default_registry().resolve(
            MultiPeriodStockTargetModel.decision_level,
            MultiPeriodStockTargetModel.plugin_id,
            MultiPeriodStockTargetModel.plugin_version,
        )[1].optimize(None, DecisionInputs(values={"evidence_record": record}), None)  # type: ignore[arg-type]


def test_low_quality_history_is_rejected_at_assembly_even_if_long_enough(tmp_path: Path) -> None:
    """65 days and 65 samples would clear EvidenceRecord.is_sufficient()'s
    own thresholds, but every 3rd day is a forced solver failure here —
    assembly must refuse to call that "evidence the capability works"
    before the record ever reaches the window/sample-size gate."""
    engine = PortfolioEngine()
    history = _simulate_shadow_history(tmp_path, engine, n_days=65, force_failure_every=3)
    failures = sum(1 for record in history if record.outcome.status not in ("OPTIMAL", "OPTIMAL_INACCURATE"))
    assert failures > 0

    with pytest.raises(ContractError, match="solve_success_rate"):
        assemble_evidence_record(**_evidence_kwargs("fpe.decision.stock_target_multi_period", history))


def test_sufficient_simulated_history_passes_the_gate_into_honest_not_implemented(tmp_path: Path) -> None:
    """65 clean simulated days (>= the 60-day/20-sample floor) assembles
    into a record that clears the gate — and, correctly, still lands on
    NotImplementedMode: passing the evidence gate is not the same as the
    algorithm existing."""
    engine = PortfolioEngine()
    history = _simulate_shadow_history(tmp_path, engine, n_days=65)
    assert all(record.outcome.status in ("OPTIMAL", "OPTIMAL_INACCURATE") for record in history)
    assert all(record.outcome.replay_matched for record in history)

    record = assemble_evidence_record(**_evidence_kwargs("fpe.decision.stock_target_multi_period", history))
    assert isinstance(record, EvidenceRecord)
    assert record.sample_size == 65
    assert (record.evaluation_end - record.evaluation_start) >= timedelta(days=60)
    assert record.is_sufficient()

    manifest, model = default_registry().resolve(
        MultiPeriodStockTargetModel.decision_level,
        MultiPeriodStockTargetModel.plugin_id,
        MultiPeriodStockTargetModel.plugin_version,
    )
    assert manifest.plugin_id == "fpe.decision.stock_target_multi_period"
    inputs = DecisionInputs(values={"evidence_record": record})
    with pytest.raises(NotImplementedMode):
        model.optimize(None, inputs, None)  # type: ignore[arg-type]
