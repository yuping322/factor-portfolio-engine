from __future__ import annotations

from typing import Any

import numpy as np

from fpe.core.policy import StockTargetPolicy
from fpe.live.solver import StockTargetProblemData


def decompose_stock_target_objective(
    data: StockTargetProblemData, weights: np.ndarray, policy: StockTargetPolicy
) -> dict[str, Any]:
    """Objective-function decomposition (implementation-plan.md W-X-8 /
    target-system.md section 6.2): how much of the objective's value came
    from expected Alpha versus each penalty term, so "why is this weight
    zero" has a traceable answer (Alpha insufficient / risk penalty /
    cost / constraint) rather than only a final number.
    """
    factor_exposure = data.exposures.T @ weights
    factor_risk = float(factor_exposure @ data.factor_covariance @ factor_exposure)
    specific_risk = float(np.sum(data.specific_variance * weights**2))
    turnover = np.abs(weights - data.current)
    linear_cost = float(data.linear_cost @ turnover)
    sell_tax_cost = float(data.sell_tax * np.clip(data.current - weights, 0.0, None).sum())
    buy_tax_cost = float(data.buy_tax * np.clip(weights - data.current, 0.0, None).sum())
    impact_exp = np.asarray(data.impact_exponent, dtype=float)
    quadratic_impact_cost = float(data.quad_cost @ np.power(turnover, impact_exp))
    uncertainty = float(data.composite_variance @ weights**2)
    alpha_term = float(data.alpha @ weights)

    return {
        "schema_version": "decision_explanation/1.0",
        "expected_alpha": alpha_term,
        "risk_penalty": -(policy.risk_aversion / 2.0) * (factor_risk + specific_risk),
        "factor_risk": factor_risk,
        "specific_risk": specific_risk,
        "linear_cost": -linear_cost,
        "sell_tax_cost": -sell_tax_cost,
        "buy_tax_cost": -buy_tax_cost,
        "quadratic_impact_cost": -quadratic_impact_cost,
        "uncertainty_penalty": -policy.uncertainty_penalty * uncertainty,
        "turnover_penalty": -policy.turnover_penalty * float(turnover.sum()),
    }
