from __future__ import annotations

from dataclasses import dataclass

from fpe.kernel.contracts import Diagnostic, Severity
from fpe.kernel.diagnostics import DiagnosticCode, make_diagnostic

_COMPONENT_ID = "monitoring.auto_derisk"


@dataclass(frozen=True)
class DerisikTriggerDecision:
    triggered: bool
    reasons: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]


def evaluate_derisk_trigger(
    *,
    audit_failure_rate: float,
    replay_failure_rate: float,
    risk_bias_ratio: float,
    audit_failure_threshold: float = 0.1,
    replay_failure_threshold: float = 0.0,
    risk_bias_threshold: float = 1.5,
) -> DerisikTriggerDecision:
    """Decides whether observed anomalies warrant automatically entering
    the fallback ladder's de-risking stages (implementation-plan.md
    W-P5-5). This function only *decides* — it does not itself modify a
    Policy or force a run into a fallback stage; a caller wires its
    ``triggered`` result into orchestration (e.g. by starting the ladder
    at a TIGHTEN/DERISK_ONLY stage rather than PRIMARY). Every trigger
    produces a diagnostic explaining exactly which threshold fired and by
    how much, so a later review can tell a real anomaly from a false
    positive rather than trusting a bare boolean."""
    reasons: list[str] = []
    if audit_failure_rate > audit_failure_threshold:
        reasons.append(
            f"audit_failure_rate {audit_failure_rate:.4f} exceeds threshold {audit_failure_threshold}"
        )
    if replay_failure_rate > replay_failure_threshold:
        reasons.append(
            f"replay_failure_rate {replay_failure_rate:.4f} exceeds threshold {replay_failure_threshold}"
        )
    if risk_bias_ratio > risk_bias_threshold:
        reasons.append(f"risk_bias_ratio {risk_bias_ratio:.4f} exceeds threshold {risk_bias_threshold}")

    diagnostics = tuple(
        make_diagnostic(
            DiagnosticCode.FALLBACK_STAGE_ENTERED,
            component_id=_COMPONENT_ID,
            message=f"auto de-risk trigger fired: {reason}",
            severity=Severity.WARNING,
        )
        for reason in reasons
    )
    return DerisikTriggerDecision(triggered=bool(reasons), reasons=tuple(reasons), diagnostics=diagnostics)
