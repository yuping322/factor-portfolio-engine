from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Mapping

from fpe.core.contracts import Diagnostic, Severity
from fpe.core.contracts.strategy import StrategyReleaseEntry
from fpe.core.diagnostics import DiagnosticCode, make_diagnostic
from fpe.core.errors import ContractError

_COMPONENT_ID = "market_context_v1.applicability"
_DEFAULT_FULL_THRESHOLD = 0.75
_DEFAULT_MIN_EVIDENCE_SAMPLE = 30
_DEFAULT_INSUFFICIENT_EVIDENCE_CEILING = 0.3


class ApplicabilityLabel(StrEnum):
    FULL = "FULL"
    REDUCED = "REDUCED"
    ZERO = "ZERO"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True)
class ApplicabilityFactors:
    """The six inputs to target-system.md section 4.4's applicability
    formula, each in [0, 1] except ``degradation`` and ``model_uncertainty``
    which are also [0, 1] but interpreted as *penalties* (0 = no penalty).
    ``observed_metrics`` supplies current values for whatever metric names
    the StrategyReleaseEntry's degradation/kill conditions reference; a
    condition whose metric is absent here is simply not evaluated (treated
    as not triggered) rather than erroring, since not every release
    declares every possible condition.
    """

    evidence_strength: float
    regime_match: float
    live_calibration: float
    degradation: float
    capacity_factor: float
    model_uncertainty: float
    evidence_sample_size: int = 0
    observed_metrics: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ApplicabilityResult:
    strategy_id: str
    value: float
    label: ApplicabilityLabel
    factors: ApplicabilityFactors
    diagnostics: tuple[Diagnostic, ...]


def compute_applicability(
    release: StrategyReleaseEntry,
    factors: ApplicabilityFactors,
    *,
    full_threshold: float = _DEFAULT_FULL_THRESHOLD,
    min_evidence_sample: int = _DEFAULT_MIN_EVIDENCE_SAMPLE,
    insufficient_evidence_ceiling: float = _DEFAULT_INSUFFICIENT_EVIDENCE_CEILING,
) -> ApplicabilityResult:
    """Combines long-run evidence with current-state factors into a single
    [0, 1] applicability strength, always clamped within the release's own
    approved_bounds — FPE can lower a strategy's runtime strength but can
    never approve it beyond what governance already bounded (W-P2-5).
    """
    if type(factors.evidence_sample_size) is not int or factors.evidence_sample_size < 0:
        raise ContractError("evidence_sample_size must be a non-negative integer")
    if not release.is_runnable:
        return ApplicabilityResult(
            strategy_id=release.strategy_id,
            value=0.0,
            label=ApplicabilityLabel.ZERO,
            factors=factors,
            diagnostics=(
                make_diagnostic(
                    DiagnosticCode.APPLICABILITY_ZERO,
                    component_id=_COMPONENT_ID,
                    message=f"{release.strategy_id}: approval_state {release.approval_state} is not runnable",
                ),
            ),
        )

    diagnostics: list[Diagnostic] = []

    for condition in release.kill_conditions:
        observed = factors.observed_metrics.get(condition.metric)
        if observed is not None and condition.triggered(observed):
            diagnostics.append(
                make_diagnostic(
                    DiagnosticCode.STRATEGY_KILLED,
                    component_id=_COMPONENT_ID,
                    message=(
                        f"{release.strategy_id}: kill condition on {condition.metric} triggered "
                        f"({observed} {condition.operator} {condition.threshold})"
                    ),
                    evidence_refs=(condition.metric,),
                )
            )
            return ApplicabilityResult(
                strategy_id=release.strategy_id,
                value=0.0,
                label=ApplicabilityLabel.ZERO,
                factors=factors,
                diagnostics=tuple(diagnostics),
            )

    for name, value in (
        ("evidence_strength", factors.evidence_strength),
        ("regime_match", factors.regime_match),
        ("live_calibration", factors.live_calibration),
        ("degradation", factors.degradation),
        ("capacity_factor", factors.capacity_factor),
        ("model_uncertainty", factors.model_uncertainty),
    ):
        if not 0.0 <= value <= 1.0:
            raise ContractError(f"applicability factor {name} must be in [0, 1], got {value}")

    degradation = factors.degradation
    for condition in release.degradation_conditions:
        observed = factors.observed_metrics.get(condition.metric)
        if observed is not None and condition.triggered(observed):
            degradation = max(degradation, 0.5)
            diagnostics.append(
                make_diagnostic(
                    DiagnosticCode.STRATEGY_DEGRADED,
                    component_id=_COMPONENT_ID,
                    message=(
                        f"{release.strategy_id}: degradation condition on {condition.metric} triggered "
                        f"({observed} {condition.operator} {condition.threshold})"
                    ),
                    evidence_refs=(condition.metric,),
                )
            )

    raw = (
        factors.evidence_strength
        * factors.regime_match
        * factors.live_calibration
        * (1.0 - degradation)
        * factors.capacity_factor
        * (1.0 - factors.model_uncertainty)
    )

    insufficient = factors.evidence_sample_size < min_evidence_sample
    if insufficient:
        raw = min(raw, insufficient_evidence_ceiling)

    value = release.approved_bounds.clamp_applicability(raw)

    if insufficient:
        label = ApplicabilityLabel.INSUFFICIENT_EVIDENCE
        diagnostics.append(
            make_diagnostic(
                DiagnosticCode.INSUFFICIENT_EVIDENCE,
                component_id=_COMPONENT_ID,
                message=(
                    f"{release.strategy_id}: evidence sample size {factors.evidence_sample_size} "
                    f"below minimum {min_evidence_sample}; capped at {insufficient_evidence_ceiling}"
                ),
            )
        )
    elif value <= 0.0:
        label = ApplicabilityLabel.ZERO
        diagnostics.append(
            make_diagnostic(
                DiagnosticCode.APPLICABILITY_ZERO,
                component_id=_COMPONENT_ID,
                message=f"{release.strategy_id}: applicability is zero",
            )
        )
    elif value >= full_threshold:
        label = ApplicabilityLabel.FULL
    else:
        label = ApplicabilityLabel.REDUCED
        diagnostics.append(
            make_diagnostic(
                DiagnosticCode.APPLICABILITY_REDUCED,
                component_id=_COMPONENT_ID,
                severity=Severity.INFO,
                message=f"{release.strategy_id}: applicability reduced to {value:.4f} (raw {raw:.4f})",
            )
        )

    return ApplicabilityResult(
        strategy_id=release.strategy_id,
        value=value,
        label=label,
        factors=factors,
        diagnostics=tuple(diagnostics),
    )
