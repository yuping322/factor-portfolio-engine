from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fpe.live.solver import StockTargetProblemData


@dataclass(frozen=True)
class BaselineMetrics:
    name: str
    expected_alpha: float
    predicted_risk: float
    predicted_cost: float


def _metrics(name: str, weights: np.ndarray, data: StockTargetProblemData) -> BaselineMetrics:
    factor_exposure = data.exposures.T @ weights
    risk_variance = float(
        factor_exposure @ data.factor_covariance @ factor_exposure
        + np.sum(data.specific_variance * weights**2)
    )
    turnover = np.abs(weights - data.current)
    impact_exp = np.asarray(data.impact_exponent, dtype=float)
    cost = float(
        data.linear_cost @ turnover
        + data.sell_tax * np.clip(data.current - weights, 0.0, None).sum()
        + data.buy_tax * np.clip(weights - data.current, 0.0, None).sum()
        + data.quad_cost @ np.power(turnover, impact_exp)
    )
    return BaselineMetrics(
        name=name,
        expected_alpha=float(data.alpha @ weights),
        predicted_risk=math.sqrt(max(risk_variance, 0.0)),
        predicted_cost=cost,
    )


def compare_stock_target_baselines(
    data: StockTargetProblemData, solved_weights: np.ndarray
) -> tuple[BaselineMetrics, ...]:
    """Compares the solved target against HOLD_CURRENT, CASH, and an
    EQUAL_WEIGHT allocation across positive-Alpha symbols
    (implementation-plan.md W-P3-13). These baselines never solve — they
    are a fixed reference computed under the same risk/cost model as the
    real solution, meant for audit/review, not as an alternative decision
    path."""
    n = len(data.symbols)
    positive = data.alpha > 0
    equal_weight = np.zeros(n)
    if positive.any():
        equal_weight[positive] = data.max_total_allocation / int(positive.sum())
        equal_weight = np.minimum(equal_weight, data.caps)

    return (
        _metrics("SOLVED", solved_weights, data),
        _metrics("HOLD_CURRENT", data.current.copy(), data),
        _metrics("CASH", np.zeros(n), data),
        _metrics("EQUAL_WEIGHT", equal_weight, data),
    )
