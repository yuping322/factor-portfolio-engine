from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from fpe.kernel.contracts import Diagnostic
from fpe.kernel.diagnostics import DiagnosticCode, DiagnosticSeverityOverrides, make_diagnostic
from fpe.kernel.errors import ContractError

_COMPONENT_ID = "execution.reconciliation"


@dataclass(frozen=True)
class LayerDivergence:
    """One symbol's difference between two adjacent layers of
    target -> feasible -> filled -> actual (ADR-0001 section 5). Producing
    this never mutates or overwrites either layer — reconciliation is
    read-only comparison, and ``feasible`` in particular must never be
    treated as having overwritten ``target``."""

    symbol: str
    from_layer: str
    to_layer: str
    delta_weight: float
    reason_code: str


def reconcile_layers(
    *,
    target: Mapping[str, float],
    feasible: Mapping[str, float],
    filled: Mapping[str, float],
    actual: Mapping[str, float],
    feasible_reasons: Mapping[str, str] | None = None,
    filled_reasons: Mapping[str, str] | None = None,
    actual_reasons: Mapping[str, str] | None = None,
    tolerance: float = 1e-6,
) -> tuple[LayerDivergence, ...]:
    """Computes every symbol-level divergence across the four holding
    layers. A divergence with no caller-supplied reason is recorded with
    reason_code "UNEXPLAINED_DIVERGENCE" rather than silently dropped —
    every difference must be attributable to *something*, even if that
    something is "not yet explained"."""
    feasible_reasons = feasible_reasons or {}
    filled_reasons = filled_reasons or {}
    actual_reasons = actual_reasons or {}
    symbols = sorted(set(target) | set(feasible) | set(filled) | set(actual))

    layer_pairs: tuple[tuple[str, str, Mapping[str, float], Mapping[str, float], Mapping[str, str]], ...] = (
        ("target", "feasible", target, feasible, feasible_reasons),
        ("feasible", "filled", feasible, filled, filled_reasons),
        ("filled", "actual", filled, actual, actual_reasons),
    )
    divergences: list[LayerDivergence] = []
    for layer_name, layer_map in (
        ("target", target),
        ("feasible", feasible),
        ("filled", filled),
        ("actual", actual),
    ):
        for symbol, weight in layer_map.items():
            if not math.isfinite(weight):
                raise ContractError(f"non-finite weight in reconciliation layer '{layer_name}' for {symbol}")

    for from_name, to_name, from_map, to_map, reasons in layer_pairs:
        for symbol in symbols:
            delta = to_map.get(symbol, 0.0) - from_map.get(symbol, 0.0)
            if abs(delta) > tolerance:
                divergences.append(
                    LayerDivergence(
                        symbol=symbol,
                        from_layer=from_name,
                        to_layer=to_name,
                        delta_weight=delta,
                        reason_code=reasons.get(symbol, "UNEXPLAINED_DIVERGENCE"),
                    )
                )
    return tuple(divergences)


def diagnostics_for_unexplained_divergences(
    divergences: tuple[LayerDivergence, ...],
    *,
    overrides: DiagnosticSeverityOverrides | None = None,
) -> tuple[Diagnostic, ...]:
    """Every UNEXPLAINED_DIVERGENCE becomes an EXECUTION_DIVERGED
    diagnostic; explained divergences (a real reason_code was supplied)
    do not — an attributed difference is expected operational noise, not
    an anomaly to alert on."""
    return tuple(
        make_diagnostic(
            DiagnosticCode.EXECUTION_DIVERGED,
            component_id=_COMPONENT_ID,
            message=(
                f"{item.symbol}: unexplained {item.from_layer}->{item.to_layer} "
                f"divergence of {item.delta_weight:+.6f}"
            ),
            evidence_refs=(item.symbol,),
            overrides=overrides,
        )
        for item in divergences
        if item.reason_code == "UNEXPLAINED_DIVERGENCE"
    )
