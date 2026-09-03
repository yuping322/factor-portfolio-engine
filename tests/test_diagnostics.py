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
