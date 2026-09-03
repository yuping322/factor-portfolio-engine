from __future__ import annotations

import numpy as np

from fpe.kernel.contracts import AuditResult, Severity
from fpe.kernel.diagnostics import DiagnosticCode, DiagnosticSeverityOverrides, make_diagnostic
from fpe.packs.strategy_budget_v1.types import StrategyDataset

_MIN_OBSERVATIONS_FOR_WARNING = 60
_ZERO_VARIANCE_THRESHOLD = 1e-12


def audit_strategy_dataset_quality(
    dataset: StrategyDataset, overrides: DiagnosticSeverityOverrides | None = None
) -> AuditResult:
    """Soft data-quality checks over an already-loaded StrategyDataset.

    The loader (providers/strategy/short_alpha_bundle.py) already fails
    closed (DataBlocked) on hard problems — missing columns, NaNs, future
    dates, duplicate rows. This pass catches quality issues the loader
    tolerates but a decision run should still be able to flag: degenerate
    (zero-variance) return series and short observation windows that make
    the risk estimate unreliable even though every value is technically
    finite and present.
    """
    component_id = "audit.data_quality"
    diagnostics = []
    returns = np.asarray(dataset.returns, dtype=float)

    if not np.isfinite(returns).all():
        diagnostics.append(
            make_diagnostic(
                DiagnosticCode.DATA_QUALITY_BLOCKED,
                component_id=component_id,
                message="strategy return matrix contains non-finite values",
                severity=Severity.BLOCK,
                overrides=overrides,
            )
        )

    zero_variance = [
        sid
        for index, sid in enumerate(dataset.strategy_ids)
        if returns.shape[0] > 1 and float(np.std(returns[:, index])) < _ZERO_VARIANCE_THRESHOLD
    ]
    if zero_variance:
        diagnostics.append(
            make_diagnostic(
                DiagnosticCode.DATA_QUALITY_WARNING,
                component_id=component_id,
                message=f"zero-variance return series (likely a data pipeline artifact): {zero_variance}",
                evidence_refs=tuple(zero_variance),
                overrides=overrides,
            )
        )

    n_obs = len(dataset.dates)
    if n_obs < _MIN_OBSERVATIONS_FOR_WARNING:
        diagnostics.append(
            make_diagnostic(
                DiagnosticCode.DATA_QUALITY_WARNING,
                component_id=component_id,
                message=f"short observation window ({n_obs} obs) makes the risk estimate unreliable",
                overrides=overrides,
            )
        )

    violations = tuple(d.code for d in diagnostics if d.severity is Severity.BLOCK)
    return AuditResult(
        status="AUDIT_FAILED" if violations else "PASS",
        violations=violations,
        detail={
            "schema_version": "data_quality/1.0",
            "observation_count": n_obs,
            "strategy_count": len(dataset.strategy_ids),
            "diagnostics": [d.to_dict() for d in diagnostics],
        },
    )
