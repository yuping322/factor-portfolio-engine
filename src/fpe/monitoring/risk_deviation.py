from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from fpe.kernel.errors import ContractError


@dataclass(frozen=True)
class RiskDeviationSummary:
    sample_size: int
    mean_predicted_risk: float
    realized_volatility: float
    bias_ratio: float


def summarize_risk_deviation(
    predicted_risks: Sequence[float], realized_returns: Sequence[float]
) -> RiskDeviationSummary:
    """Compares a history of published predicted_risk values (per-run
    StockTargetSolution.predicted_risk) against the realized volatility of
    the account's actual returns over the same period. bias_ratio close to
    1.0 means the risk model is well-calibrated; > 1.0 means realized risk
    exceeded what was predicted — the risk model is understating risk, the
    condition target-system.md section 5.4 says must never be silently
    tolerated as if it meant zero risk."""
    if len(predicted_risks) == 0 or len(realized_returns) < 2:
        raise ContractError(
            "risk deviation summary requires at least one predicted_risk and two realized_returns"
        )
    mean_predicted = sum(predicted_risks) / len(predicted_risks)
    mean_realized_return = sum(realized_returns) / len(realized_returns)
    variance = sum((r - mean_realized_return) ** 2 for r in realized_returns) / (len(realized_returns) - 1)
    realized_volatility = math.sqrt(max(variance, 0.0))
    bias_ratio = realized_volatility / mean_predicted if mean_predicted > 0 else float("inf")
    return RiskDeviationSummary(
        sample_size=len(realized_returns),
        mean_predicted_risk=mean_predicted,
        realized_volatility=realized_volatility,
        bias_ratio=bias_ratio,
    )
