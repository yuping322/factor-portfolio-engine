from __future__ import annotations

import pytest

from fpe.core.errors import ContractError
from fpe.live.alpha.calibration import apply_calibration, fit_linear_calibration


def test_fit_linear_calibration_recovers_known_relationship() -> None:
    raw = [0.0, 1.0, 2.0, 3.0, 4.0]
    realized = [0.5 + 2.0 * x for x in raw]  # y = 0.5 + 2x, no noise
    fit = fit_linear_calibration("a", "5D", raw, realized)
    assert fit.intercept == pytest.approx(0.5, abs=1e-9)
    assert fit.slope == pytest.approx(2.0, abs=1e-9)
    assert fit.fit_min == 0.0
    assert fit.fit_max == 4.0


def test_fit_linear_calibration_rejects_mismatched_lengths() -> None:
    with pytest.raises(ContractError):
        fit_linear_calibration("a", "5D", [0.0, 1.0], [0.0])


def test_fit_linear_calibration_rejects_zero_variance_input() -> None:
    with pytest.raises(ContractError):
        fit_linear_calibration("a", "5D", [1.0, 1.0, 1.0], [0.1, 0.2, 0.3])


def test_apply_calibration_in_range_is_not_extrapolated() -> None:
    fit = fit_linear_calibration("a", "5D", [0.0, 1.0, 2.0], [0.0, 2.0, 4.0])
    result = apply_calibration(1.0, fit)
    assert not result.extrapolated
    assert result.calibrated_return == pytest.approx(2.0, abs=1e-9)


def test_apply_calibration_out_of_range_is_flagged_extrapolated() -> None:
    fit = fit_linear_calibration("a", "5D", [0.0, 1.0, 2.0], [0.0, 2.0, 4.0])
    result = apply_calibration(10.0, fit)
    assert result.extrapolated
