"""Unit tests for the deterministic monthly macro-regime controller
(market_context_v1.macro_controller)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from fpe.core.contracts.strategy import ApprovedBounds, StrategyReleaseEntry
from fpe.core.errors import ContractError
from fpe.live.market_context.macro_controller import (
    MacroControllerConfig,
    MacroRegimeLabel,
    StrategyRegimeArchetype,
    archetype_regime_match,
    compute_macro_applicability_map,
    effective_strategy_caps,
    evaluate_macro_regime,
)

AS_OF = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)


def _release(sid: str, *, max_app: float = 1.0, min_app: float = 0.0) -> StrategyReleaseEntry:
    return StrategyReleaseEntry(
        strategy_id=sid,
        strategy_version="v1",
        model_sha256="abc",
        approval_state="ACTIVE",
        approved_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        approved_horizons=("20D",),
        qualified_functions=("RETURN",),
        implementation_form="STANDALONE",
        approved_bounds=ApprovedBounds(min_applicability=min_app, max_applicability=max_app),
    )


def test_calm_bull_maps_to_high_allocation_and_low_cash() -> None:
    rng = np.random.default_rng(1)
    # Steady upward drift, low daily vol (~0.8% -> ~12.7% ann)
    rets = rng.normal(0.0022, 0.007, size=120)
    closes = 5000.0 * np.cumprod(1.0 + rets)
    adv = np.full(20, 3200.0)
    dec = np.full(20, 1800.0)

    snap = evaluate_macro_regime(
        as_of=AS_OF,
        benchmark_returns=rets,
        benchmark_closes=closes,
        advances=adv,
        declines=dec,
    )
    assert snap.regime_label is MacroRegimeLabel.CALM_BULL
    assert 0.85 <= snap.max_total_allocation <= 0.95
    assert 0.05 <= snap.target_min_cash <= 0.15
    assert abs(snap.max_total_allocation + snap.target_min_cash - 1.0) < 1e-9


def test_high_vol_bear_maps_to_defensive_allocation_and_high_cash() -> None:
    rng = np.random.default_rng(2)
    # Sharp downtrend with ~45% annualized vol and ~28% drawdown
    rets = rng.normal(-0.0045, 0.028, size=120)
    closes = 9000.0 * np.cumprod(1.0 + rets)
    adv = np.full(20, 1400.0)
    dec = np.full(20, 3600.0)

    snap = evaluate_macro_regime(
        as_of=AS_OF,
        benchmark_returns=rets,
        benchmark_closes=closes,
        advances=adv,
        declines=dec,
    )
    assert snap.regime_label is MacroRegimeLabel.HIGH_VOL_BEAR
    assert 0.55 <= snap.max_total_allocation <= 0.68
    assert 0.32 <= snap.target_min_cash <= 0.45


def test_archetype_tilts_defensive_up_and_offensive_down_without_zeroing() -> None:
    rng = np.random.default_rng(3)
    bear_rets = rng.normal(-0.005, 0.030, size=120)
    bear_closes = 9000.0 * np.cumprod(1.0 + bear_rets)
    bear = evaluate_macro_regime(as_of=AS_OF, benchmark_returns=bear_rets, benchmark_closes=bear_closes)

    bull_rets = rng.normal(0.0025, 0.007, size=120)
    bull_closes = 5000.0 * np.cumprod(1.0 + bull_rets)
    bull = evaluate_macro_regime(as_of=AS_OF, benchmark_returns=bull_rets, benchmark_closes=bull_closes)

    # In bear stress, defensive/timing/panic >= offensive and offensive stays > 0.35 (never zeroed)
    def_bear = archetype_regime_match(StrategyRegimeArchetype.DEFENSIVE_LOWVOL, bear)
    tim_bear = archetype_regime_match(StrategyRegimeArchetype.MACRO_TIMING, bear)
    pan_bear = archetype_regime_match(StrategyRegimeArchetype.PANIC_EVENT, bear)
    off_bear = archetype_regime_match(StrategyRegimeArchetype.OFFENSIVE_HIGH_BETA, bear)

    assert def_bear > off_bear
    assert tim_bear > off_bear
    assert pan_bear > off_bear
    assert off_bear >= 0.40

    # Offensive rises in calm bull; timing/panic tilt up in bear relative to bull
    off_bull = archetype_regime_match(StrategyRegimeArchetype.OFFENSIVE_HIGH_BETA, bull)
    tim_bull = archetype_regime_match(StrategyRegimeArchetype.MACRO_TIMING, bull)
    assert off_bull > off_bear
    assert tim_bear > tim_bull


def test_applicability_and_effective_caps_respect_strategy_card_and_approved_bounds() -> None:
    rng = np.random.default_rng(4)
    bear_rets = rng.normal(-0.004, 0.028, size=120)
    bear_closes = 9000.0 * np.cumprod(1.0 + bear_rets)
    bear = evaluate_macro_regime(as_of=AS_OF, benchmark_returns=bear_rets, benchmark_closes=bear_closes)

    releases = {
        "defensive": _release("defensive", max_app=1.0),
        "offensive": _release("offensive", max_app=0.80),
        "panic": _release("panic", max_app=1.0),
    }
    archetypes = {
        "defensive": StrategyRegimeArchetype.DEFENSIVE_LOWVOL,
        "offensive": StrategyRegimeArchetype.OFFENSIVE_HIGH_BETA,
        "panic": StrategyRegimeArchetype.PANIC_EVENT,
    }
    missing = compute_macro_applicability_map(regime=bear, releases=releases, archetypes=archetypes)
    assert all(
        result.factors.evidence_sample_size == 0 and result.value <= 0.3 for result in missing.values()
    )
    app_map = compute_macro_applicability_map(
        regime=bear,
        releases=releases,
        archetypes=archetypes,
        evidence_sample_sizes={sid: 100 for sid in releases},
    )
    assert 0.0 < app_map["offensive"].value <= 0.80
    assert app_map["defensive"].value > app_map["offensive"].value

    card_caps = {"defensive": 0.35, "offensive": 0.10, "panic": 0.05}
    eff_caps = effective_strategy_caps(
        card_max_weights=card_caps,
        applicability_map=app_map,
        dispersion_cap=0.10,
    )
    assert eff_caps["defensive"] <= 0.10
    assert eff_caps["panic"] <= 0.05
    assert eff_caps["offensive"] < 0.075
    assert eff_caps["offensive"] >= 0.045


def test_determinism_and_validation() -> None:
    rets = np.linspace(-0.01, 0.01, 80)
    closes = 5000.0 * np.cumprod(1.0 + rets)
    s1 = evaluate_macro_regime(as_of=AS_OF, benchmark_returns=rets, benchmark_closes=closes)
    s2 = evaluate_macro_regime(as_of=AS_OF, benchmark_returns=rets, benchmark_closes=closes)
    assert s1.to_dict() == s2.to_dict()

    with pytest.raises(ContractError):
        evaluate_macro_regime(as_of=datetime(2026, 12, 4), benchmark_returns=rets, benchmark_closes=closes)
    with pytest.raises(ContractError):
        MacroControllerConfig(min_total_allocation=0.9, max_total_allocation=0.5)
