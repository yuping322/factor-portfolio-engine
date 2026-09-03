from __future__ import annotations

import pytest

from fpe.kernel.contracts import Severity
from fpe.kernel.diagnostics import DiagnosticCode, compile_severity_overrides, make_diagnostic
from fpe.kernel.errors import PolicyError


def test_make_diagnostic_uses_floor_by_default() -> None:
    diag = make_diagnostic(DiagnosticCode.STALE_INPUT, component_id="c", message="m")
    assert diag.severity is Severity.WARNING
    assert diag.remediation


def test_make_diagnostic_can_raise_above_floor() -> None:
    diag = make_diagnostic(DiagnosticCode.STALE_INPUT, component_id="c", message="m", severity=Severity.BLOCK)
    assert diag.severity is Severity.BLOCK


def test_make_diagnostic_cannot_lower_below_floor() -> None:
    with pytest.raises(PolicyError):
        make_diagnostic(
            DiagnosticCode.FUTURE_DATA_REJECTED, component_id="c", message="m", severity=Severity.INFO
        )


def test_compile_severity_overrides_rejects_unknown_code() -> None:
    with pytest.raises(PolicyError):
        compile_severity_overrides({"NOT_A_CODE": "BLOCK"})


def test_compile_severity_overrides_rejects_lowering_floor() -> None:
    with pytest.raises(PolicyError):
        compile_severity_overrides({"FUTURE_DATA_REJECTED": "INFO"})


def test_compile_severity_overrides_allows_raising() -> None:
    overrides = compile_severity_overrides({"STALE_INPUT": "BLOCK"})
    assert overrides.resolve(DiagnosticCode.STALE_INPUT) is Severity.BLOCK
    assert overrides.resolve(DiagnosticCode.APPROVAL_REQUIRED) is Severity.WARNING


def test_make_diagnostic_consults_policy_overrides_end_to_end() -> None:
    """A compiled Policy's diagnostic_severity_overrides must actually change
    what make_diagnostic() emits, not just validate at compile time — this is
    the wiring, not just the compiler."""
    overrides = compile_severity_overrides({"DATA_QUALITY_WARNING": "BLOCK"})
    diag = make_diagnostic(
        DiagnosticCode.DATA_QUALITY_WARNING, component_id="c", message="m", overrides=overrides
    )
    assert diag.severity is Severity.BLOCK

    # Without the override, the same code keeps its ordinary floor.
    unaffected = make_diagnostic(DiagnosticCode.DATA_QUALITY_WARNING, component_id="c", message="m")
    assert unaffected.severity is Severity.WARNING
