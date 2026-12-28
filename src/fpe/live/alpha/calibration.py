from __future__ import annotations

import math
from dataclasses import dataclass

from fpe.core.errors import ContractError


@dataclass(frozen=True)
class CalibrationFit:
    """A single-strategy, single-horizon linear calibration fit:

        calibrated_alpha = intercept + slope * raw_alpha

    fit offline from historical (raw_score, realized_return) pairs — this
    class only applies an already-fit transform, it does not fit one.
    ``fit_min``/``fit_max`` bound the raw_score range the fit was trained
    on; applying it outside that range is extrapolation and must be
    flagged (see apply_calibration below), never silently trusted the same
    as an in-range point.
    """

    strategy_id: str
    horizon: str
    intercept: float
    slope: float
    fit_min: float
    fit_max: float
    sample_count: int

    def __post_init__(self) -> None:
        for fname, val in (
            ("intercept", self.intercept),
            ("slope", self.slope),
            ("fit_min", self.fit_min),
            ("fit_max", self.fit_max),
        ):
            if not math.isfinite(val):
                raise ContractError(f"CalibrationFit.{fname} must be finite")
        if self.fit_max < self.fit_min:
            raise ContractError("CalibrationFit.fit_max must be >= fit_min")
        if self.sample_count < 1:
            raise ContractError("CalibrationFit.sample_count must be positive")


@dataclass(frozen=True)
class CalibratedAlpha:
    calibrated_return: float
    extrapolated: bool


def apply_calibration(raw_score: float, fit: CalibrationFit) -> CalibratedAlpha:
    if not math.isfinite(raw_score):
        raise ContractError(f"raw_score must be finite, got {raw_score!r}")
    calibrated = fit.intercept + fit.slope * raw_score
    extrapolated = raw_score < fit.fit_min or raw_score > fit.fit_max
    return CalibratedAlpha(calibrated_return=calibrated, extrapolated=extrapolated)


def fit_linear_calibration(
    strategy_id: str,
    horizon: str,
    raw_scores: list[float],
    realized_returns: list[float],
) -> CalibrationFit:
    """Ordinary least squares fit of realized_returns on raw_scores. This is
    the reference/offline fitting routine (target-system.md section 5.2,
    "校准是离线产物，不在运行时拟合"); production calibration is expected to
    run as a separate offline job and publish a versioned CalibrationFit,
    not be invoked from inside a decision run.
    """
    if len(raw_scores) != len(realized_returns):
        raise ContractError("raw_scores and realized_returns must be the same length")
    n = len(raw_scores)
    if n < 2:
        raise ContractError("at least two observations are required to fit a calibration")
    if not all(math.isfinite(x) for x in raw_scores) or not all(math.isfinite(y) for y in realized_returns):
        raise ContractError("raw_scores and realized_returns must contain only finite values")
    mean_x = sum(raw_scores) / n
    mean_y = sum(realized_returns) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(raw_scores, realized_returns))
    variance = sum((x - mean_x) ** 2 for x in raw_scores)
    if variance <= 1e-15:
        raise ContractError("raw_scores have no variance; cannot fit a calibration slope")
    slope = covariance / variance
    intercept = mean_y - slope * mean_x
    return CalibrationFit(
        strategy_id=strategy_id,
        horizon=horizon,
        intercept=intercept,
        slope=slope,
        fit_min=min(raw_scores),
        fit_max=max(raw_scores),
        sample_count=n,
    )
