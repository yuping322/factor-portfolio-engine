"""Deterministic, explainable monthly macro-regime controller built on
market_context_v1 indicators and applicability.

Maps observable market state (trend strength, EWMA realized volatility,
rolling drawdown, and optional market breadth) into:
  1. Dynamic portfolio max_total_allocation (and target min_cash = 1 - max_total_allocation);
  2. Per-strategy regime_match and StrategyRelease-clamped applicability multipliers in [0, 1].

Strictly causal: every input series must end on or before ``as_of``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Mapping, Sequence

import numpy as np

from fpe.core.contracts import IndicatorEstimate
from fpe.core.contracts.strategy import StrategyReleaseEntry
from fpe.core.errors import ContractError
from fpe.live.market_context.applicability import (
    ApplicabilityFactors,
    ApplicabilityResult,
    compute_applicability,
)
from fpe.live.market_context.indicators import breadth, realized_volatility, trend_strength


class MacroRegimeLabel(StrEnum):
    CALM_BULL = "CALM_BULL"
    NEUTRAL_SIDEWAYS = "NEUTRAL_SIDEWAYS"
    CAUTIOUS_VOLATILE = "CAUTIOUS_VOLATILE"
    HIGH_VOL_BEAR = "HIGH_VOL_BEAR"


class StrategyRegimeArchetype(StrEnum):
    """Economic regime sensitivity of a strategy sleeve."""

    DEFENSIVE_LOWVOL = "DEFENSIVE_LOWVOL"
    MACRO_TIMING = "MACRO_TIMING"
    PANIC_EVENT = "PANIC_EVENT"
    BALANCED_ALPHA = "BALANCED_ALPHA"
    OFFENSIVE_HIGH_BETA = "OFFENSIVE_HIGH_BETA"


@dataclass(frozen=True)
class MacroControllerConfig:
    """Parameters governing continuous regime scoring and allocation scaling.

    Defaults map severe high-vol bear stress -> ~58%-65% invested (35%-42% cash)
    and calm bull -> ~88%-92% invested (8%-12% cash).
    """

    min_total_allocation: float = 0.58
    max_total_allocation: float = 0.92
    long_trend_window: int = 60
    short_trend_window: int = 20
    vol_window: int = 60
    vol_halflife: float = 15.0
    annualization: int = 252
    vol_calm_floor: float = 0.16
    vol_stress_ceiling: float = 0.42
    drawdown_stress_depth: float = 0.25
    trend_scale_bound: float = 1.5
    breadth_scale_bound: float = 0.30

    def __post_init__(self) -> None:
        for fname, val in (
            ("min_total_allocation", self.min_total_allocation),
            ("max_total_allocation", self.max_total_allocation),
            ("vol_halflife", self.vol_halflife),
            ("vol_calm_floor", self.vol_calm_floor),
            ("vol_stress_ceiling", self.vol_stress_ceiling),
            ("drawdown_stress_depth", self.drawdown_stress_depth),
            ("trend_scale_bound", self.trend_scale_bound),
            ("breadth_scale_bound", self.breadth_scale_bound),
        ):
            if not math.isfinite(val):
                raise ContractError(f"MacroControllerConfig.{fname} must be finite")
        if not 0.0 <= self.min_total_allocation <= self.max_total_allocation <= 1.0:
            raise ContractError(
                "allocation bounds must satisfy 0 <= min_total_allocation <= max_total_allocation <= 1"
            )
        if self.vol_stress_ceiling <= self.vol_calm_floor:
            raise ContractError("vol_stress_ceiling must exceed vol_calm_floor")
        if self.vol_halflife <= 0.0 or self.annualization <= 0:
            raise ContractError("vol_halflife and annualization must be positive")
        if (
            self.drawdown_stress_depth <= 0.0
            or self.trend_scale_bound <= 0.0
            or self.breadth_scale_bound <= 0.0
        ):
            raise ContractError(
                "drawdown_stress_depth, trend_scale_bound, and breadth_scale_bound must be positive"
            )
        if self.long_trend_window < 5 or self.short_trend_window < 2 or self.vol_window < 5:
            raise ContractError("lookback windows must be sufficiently large")


@dataclass(frozen=True)
class MacroRegimeSnapshot:
    """Auditable breakdown of market_context_v1 indicators and composite health score."""

    as_of: datetime
    regime_label: MacroRegimeLabel
    health_score: float
    stress_score: float
    max_total_allocation: float
    target_min_cash: float
    trend_long: IndicatorEstimate
    trend_short: IndicatorEstimate
    blended_trend: float
    realized_vol_daily: IndicatorEstimate
    annualized_volatility: float
    drawdown_60d: float
    drawdown_120d: float
    effective_drawdown: float
    breadth_estimate: IndicatorEstimate | None
    sub_scores: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "as_of": self.as_of.isoformat(),
            "regime_label": self.regime_label.value,
            "health_score": round(self.health_score, 6),
            "stress_score": round(self.stress_score, 6),
            "max_total_allocation": round(self.max_total_allocation, 6),
            "target_min_cash": round(self.target_min_cash, 6),
            "trend_long_tstat": round(self.trend_long.value, 6),
            "trend_short_tstat": round(self.trend_short.value, 6),
            "blended_trend_tstat": round(self.blended_trend, 6),
            "annualized_volatility": round(self.annualized_volatility, 6),
            "drawdown_60d": round(self.drawdown_60d, 6),
            "drawdown_120d": round(self.drawdown_120d, 6),
            "effective_drawdown": round(self.effective_drawdown, 6),
            "breadth_value": (
                round(self.breadth_estimate.value, 6) if self.breadth_estimate is not None else None
            ),
            "sub_scores": {k: round(v, 6) for k, v in self.sub_scores.items()},
        }


def _clip01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def evaluate_macro_regime(
    *,
    as_of: datetime,
    benchmark_returns: Sequence[float] | np.ndarray,
    benchmark_closes: Sequence[float] | np.ndarray,
    advances: Sequence[float] | np.ndarray | None = None,
    declines: Sequence[float] | np.ndarray | None = None,
    config: MacroControllerConfig | None = None,
) -> MacroRegimeSnapshot:
    """Compute a deterministic, causal macro-regime snapshot from benchmark history."""
    if as_of.tzinfo is None:
        raise ContractError("evaluate_macro_regime.as_of must include a timezone")
    cfg = config or MacroControllerConfig()

    rets = np.asarray(benchmark_returns, dtype=float)
    closes = np.asarray(benchmark_closes, dtype=float)
    if rets.ndim != 1 or closes.ndim != 1:
        raise ContractError("benchmark_returns and benchmark_closes must be 1D arrays")
    if rets.shape[0] < 5 or closes.shape[0] < 5:
        raise ContractError("at least 5 benchmark observations are required")
    if not np.isfinite(rets).all() or not np.isfinite(closes).all() or np.any(closes <= 0.0):
        raise ContractError("benchmark series must be finite and closes must be positive")

    long_slice = rets[-cfg.long_trend_window :]
    short_slice = rets[-cfg.short_trend_window :]
    vol_slice = rets[-cfg.vol_window :]

    trend_long = trend_strength(long_slice)
    trend_short = trend_strength(short_slice)
    blended_trend = float(np.clip(0.65 * trend_long.value + 0.35 * trend_short.value, -3.0, 3.0))

    vol_daily = realized_volatility(vol_slice, halflife=cfg.vol_halflife)
    annual_vol = float(vol_daily.value * math.sqrt(cfg.annualization))

    close_60 = closes[-60:]
    close_120 = closes[-120:]
    dd_60 = float(close_60[-1] / np.max(close_60) - 1.0)
    dd_120 = float(close_120[-1] / np.max(close_120) - 1.0)
    effective_dd = 0.5 * dd_60 + 0.5 * dd_120

    s_trend = _clip01((blended_trend + cfg.trend_scale_bound) / (2.0 * cfg.trend_scale_bound))
    s_vol = _clip01((cfg.vol_stress_ceiling - annual_vol) / (cfg.vol_stress_ceiling - cfg.vol_calm_floor))
    s_dd = _clip01(1.0 + effective_dd / cfg.drawdown_stress_depth)

    breadth_est: IndicatorEstimate | None = None
    sub_scores: dict[str, float] = {
        "trend": s_trend,
        "volatility": s_vol,
        "drawdown": s_dd,
    }
    if advances is not None and declines is not None:
        adv_arr = np.asarray(advances, dtype=float)[-cfg.short_trend_window :]
        dec_arr = np.asarray(declines, dtype=float)[-cfg.short_trend_window :]
        breadth_est = breadth(adv_arr, dec_arr)
        s_breadth = _clip01((breadth_est.value + cfg.breadth_scale_bound) / (2.0 * cfg.breadth_scale_bound))
        sub_scores["breadth"] = s_breadth
        health = 0.35 * s_trend + 0.30 * s_vol + 0.25 * s_dd + 0.10 * s_breadth
    else:
        health = 0.40 * s_trend + 0.32 * s_vol + 0.28 * s_dd

    health = _clip01(health)
    stress = 1.0 - health

    if health >= 0.72:
        label = MacroRegimeLabel.CALM_BULL
    elif health >= 0.45:
        label = MacroRegimeLabel.NEUTRAL_SIDEWAYS
    elif health >= 0.22:
        label = MacroRegimeLabel.CAUTIOUS_VOLATILE
    else:
        label = MacroRegimeLabel.HIGH_VOL_BEAR

    max_alloc = round(
        cfg.min_total_allocation + (cfg.max_total_allocation - cfg.min_total_allocation) * health,
        4,
    )
    min_cash = round(1.0 - max_alloc, 4)

    return MacroRegimeSnapshot(
        as_of=as_of,
        regime_label=label,
        health_score=health,
        stress_score=stress,
        max_total_allocation=max_alloc,
        target_min_cash=min_cash,
        trend_long=trend_long,
        trend_short=trend_short,
        blended_trend=blended_trend,
        realized_vol_daily=vol_daily,
        annualized_volatility=annual_vol,
        drawdown_60d=dd_60,
        drawdown_120d=dd_120,
        effective_drawdown=effective_dd,
        breadth_estimate=breadth_est,
        sub_scores=sub_scores,
    )


def archetype_regime_match(
    archetype: StrategyRegimeArchetype,
    regime: MacroRegimeSnapshot,
) -> float:
    """Continuous regime_match score in [0, 1] for a strategy's economic archetype.

    - Defensive / macro-timing / panic engines are preserved or tilted UP under bear stress.
    - High-beta offensive engines are scaled DOWN in bear stress (never zeroed outright so
      cross-family diversification and recovery participation are preserved).
    """
    h = regime.health_score
    s = regime.stress_score
    if archetype is StrategyRegimeArchetype.DEFENSIVE_LOWVOL:
        return _clip01(0.85 + 0.15 * s)
    if archetype is StrategyRegimeArchetype.MACRO_TIMING:
        return _clip01(0.75 + 0.25 * s)
    if archetype is StrategyRegimeArchetype.PANIC_EVENT:
        return _clip01(0.70 + 0.30 * s)
    if archetype is StrategyRegimeArchetype.BALANCED_ALPHA:
        return _clip01(0.70 + 0.30 * h)
    if archetype is StrategyRegimeArchetype.OFFENSIVE_HIGH_BETA:
        return _clip01(0.55 + 0.45 * h)
    raise ContractError(f"unsupported strategy regime archetype: {archetype}")


def compute_macro_applicability_map(
    *,
    regime: MacroRegimeSnapshot,
    releases: Mapping[str, StrategyReleaseEntry],
    archetypes: Mapping[str, StrategyRegimeArchetype],
    evidence_strengths: Mapping[str, float] | None = None,
    evidence_sample_sizes: Mapping[str, int] | None = None,
    degradations: Mapping[str, float] | None = None,
    observed_metrics: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, ApplicabilityResult]:
    """Wire MacroRegimeSnapshot into market_context_v1.compute_applicability for
    every strategy release, always clamping to the release's ApprovedBounds."""
    strengths = evidence_strengths or {}
    samples = evidence_sample_sizes or {}
    degs = degradations or {}
    obs = observed_metrics or {}
    results: dict[str, ApplicabilityResult] = {}
    for sid, release in releases.items():
        arch = archetypes.get(sid, StrategyRegimeArchetype.BALANCED_ALPHA)
        rmatch = archetype_regime_match(arch, regime)
        factors = ApplicabilityFactors(
            evidence_strength=float(strengths.get(sid, 1.0)),
            regime_match=rmatch,
            live_calibration=1.0,
            degradation=float(degs.get(sid, 0.0)),
            capacity_factor=1.0,
            model_uncertainty=0.0,
            evidence_sample_size=int(samples.get(sid, 100)),
            observed_metrics=dict(obs.get(sid, {})),
        )
        results[sid] = compute_applicability(release, factors)
    return results


def effective_strategy_caps(
    *,
    card_max_weights: Mapping[str, float],
    applicability_map: Mapping[str, ApplicabilityResult],
    dispersion_cap: float = 0.10,
) -> dict[str, float]:
    """Combine SAA Strategy Card max_portfolio_weight, portfolio dispersion cap,
    and FPE macro applicability multiplier into per-strategy solver upper bounds.

    Guarantees: 0 <= effective_cap <= min(card_max_weight, dispersion_cap).
    """
    if not 0.0 < dispersion_cap <= 1.0:
        raise ContractError("dispersion_cap must be in (0, 1]")
    out: dict[str, float] = {}
    for sid, card_cap in card_max_weights.items():
        if isinstance(card_cap, bool):
            raise ContractError(f"invalid card_max_weight for {sid}: {card_cap!r}")
        card_val = float(card_cap)
        if not math.isfinite(card_val) or not (0.0 <= card_val <= 1.0):
            raise ContractError(f"invalid card_max_weight for {sid}: {card_cap}")
        base_cap = min(card_val, dispersion_cap)
        app = applicability_map.get(sid)
        multiplier = float(app.value) if app is not None else 1.0
        out[sid] = round(base_cap * _clip01(multiplier), 6)
    return out
