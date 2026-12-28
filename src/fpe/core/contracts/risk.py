from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

import numpy as np

from fpe.core.errors import ContractError


@dataclass(frozen=True)
class RiskModelSnapshot:
    """A factor risk model: Sigma = B F B' + D. Deliberately kept in factor
    form (never materialized as a dense n x n covariance) — see
    implementation-plan.md W-P3-2."""

    as_of: datetime
    known_at: datetime
    symbols: tuple[str, ...]
    factor_names: tuple[str, ...]
    exposures: Any  # np.ndarray [n_symbols, n_factors] (B)
    factor_covariance: Any  # np.ndarray [n_factors, n_factors] (F)
    specific_variance: Any  # np.ndarray [n_symbols] (diag(D))
    covered_symbols: tuple[str, ...] = ()
    factor_categories: tuple[str, ...] = ()
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None or self.known_at.tzinfo is None:
            raise ContractError("RiskModelSnapshot.as_of and known_at must include a timezone")
        exposures = np.asarray(self.exposures, dtype=float)
        factor_covariance = np.asarray(self.factor_covariance, dtype=float)
        specific_variance = np.asarray(self.specific_variance, dtype=float)
        n_symbols, n_factors = len(self.symbols), len(self.factor_names)
        if len(set(self.symbols)) != n_symbols:
            raise ContractError("RiskModelSnapshot.symbols must not contain duplicates")
        if len(set(self.factor_names)) != n_factors:
            raise ContractError("RiskModelSnapshot.factor_names must not contain duplicates")
        if exposures.shape != (n_symbols, n_factors):
            raise ContractError(
                f"exposures shape {exposures.shape} does not match "
                f"(len(symbols)={n_symbols}, len(factor_names)={n_factors})"
            )
        if factor_covariance.shape != (n_factors, n_factors):
            raise ContractError(f"factor_covariance must be ({n_factors}, {n_factors})")
        if specific_variance.shape != (n_symbols,):
            raise ContractError(f"specific_variance must have shape ({n_symbols},)")
        if not np.isfinite(exposures).all():
            raise ContractError("exposures must contain only finite values")
        if not np.isfinite(factor_covariance).all():
            raise ContractError("factor_covariance must contain only finite values")
        if not np.isfinite(specific_variance).all():
            raise ContractError("specific_variance must contain only finite values")
        if np.any(specific_variance < 0):
            raise ContractError("specific_variance must be non-negative")
        if self.factor_categories and len(self.factor_categories) != n_factors:
            raise ContractError(
                f"factor_categories length {len(self.factor_categories)} must match factor_names ({n_factors})"
            )

    @property
    def coverage_ratio(self) -> float:
        if not self.symbols:
            return 0.0
        return len(set(self.covered_symbols) & set(self.symbols)) / len(self.symbols)

    def index_of(self, symbol: str) -> int | None:
        try:
            return self.symbols.index(symbol)
        except ValueError:
            return None
