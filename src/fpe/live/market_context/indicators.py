from __future__ import annotations

import math

import numpy as np

from fpe.core.contracts import IndicatorEstimate
from fpe.core.errors import ContractError


def _require_1d(array: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    if values.ndim != 1:
        raise ContractError(f"{name} must be one-dimensional")
    if values.shape[0] == 0:
        raise ContractError(f"{name} must not be empty")
    return values


def trend_strength(returns: np.ndarray) -> IndicatorEstimate:
    """Momentum t-statistic: mean return over its own standard error,
    clipped to [-3, 3]. A value near zero means no confidently identifiable
    trend, which is the correct "shrink, don't guess" outcome."""
    values = _require_1d(returns, "returns")
    if not np.isfinite(values).all():
        raise ContractError("returns must contain only finite values")
    n = values.shape[0]
    if n < 2:
        return IndicatorEstimate(value=0.0, uncertainty=1.0, sample_size=n)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    standard_error = std / np.sqrt(n) if std > 0 else 1e-12
    t_stat = mean / standard_error if standard_error > 0 else 0.0
    return IndicatorEstimate(
        value=float(np.clip(t_stat, -3.0, 3.0)),
        uncertainty=float(1.0 / np.sqrt(n)),
        sample_size=n,
    )


def realized_volatility(returns: np.ndarray, *, halflife: float) -> IndicatorEstimate:
    """EWMA realized volatility (annualization left to the caller — this
    returns the per-observation-period value) with an effective-sample-size
    based uncertainty: a short or fast-decaying window is less certain."""
    values = _require_1d(returns, "returns")
    if not np.isfinite(values).all():
        raise ContractError("returns must contain only finite values")
    n = values.shape[0]
    if not math.isfinite(halflife) or halflife <= 0:
        raise ContractError("halflife must be finite and positive")
    lam = 0.5 ** (1.0 / halflife)
    weights = lam ** np.arange(n - 1, -1, -1)
    weights = weights / weights.sum()
    weighted_mean = float(np.sum(weights * values))
    weighted_var = float(np.sum(weights * (values - weighted_mean) ** 2))
    effective_n = 1.0 / float(np.sum(weights**2))
    return IndicatorEstimate(
        value=float(np.sqrt(max(weighted_var, 0.0))),
        uncertainty=float(1.0 / np.sqrt(max(effective_n, 1.0))),
        sample_size=n,
    )


def liquidity_score(turnover: np.ndarray, adv_reference: np.ndarray) -> IndicatorEstimate:
    """Median turnover-to-ADV-reference ratio across the panel; higher
    means more liquid relative to the reference baseline."""
    turnover_values = _require_1d(turnover, "turnover")
    reference_values = _require_1d(adv_reference, "adv_reference")
    if turnover_values.shape != reference_values.shape:
        raise ContractError("turnover and adv_reference must have the same shape")
    safe_reference = np.where(reference_values > 0, reference_values, np.nan)
    ratios = turnover_values / safe_reference
    finite = ratios[np.isfinite(ratios)]
    n = finite.shape[0]
    if n == 0:
        return IndicatorEstimate(value=0.0, uncertainty=1.0, sample_size=0)
    return IndicatorEstimate(
        value=float(np.median(finite)),
        uncertainty=float(1.0 / np.sqrt(n)),
        sample_size=n,
    )


def correlation_concentration(returns_panel: np.ndarray) -> IndicatorEstimate:
    """Share of total variance explained by the first principal component
    of the cross-sectional correlation matrix — a simple, bounded [0, 1]
    proxy for "is risk currently concentrated in one common factor"."""
    panel = np.asarray(returns_panel, dtype=float)
    if panel.ndim != 2:
        raise ContractError("returns_panel must be two-dimensional (observations x assets)")
    n_obs, n_assets = panel.shape
    if n_assets < 2:
        return IndicatorEstimate(value=1.0, uncertainty=1.0, sample_size=n_obs)
    if not np.isfinite(panel).all():
        raise ContractError("returns_panel must contain only finite values")
    if n_obs < 3:
        return IndicatorEstimate(value=0.0, uncertainty=1.0, sample_size=n_obs)
    centered = panel - panel.mean(axis=0, keepdims=True)
    stds = centered.std(axis=0, ddof=1)
    nonzero = stds > 1e-15
    correlation = np.zeros((n_assets, n_assets), dtype=float)
    if np.any(nonzero):
        normed = centered[:, nonzero] / stds[nonzero]
        sub_corr = (normed.T @ normed) / float(n_obs - 1)
        sub_corr = np.clip(0.5 * (sub_corr + sub_corr.T), -1.0, 1.0)
        idx = np.where(nonzero)[0]
        correlation[np.ix_(idx, idx)] = sub_corr
    eigenvalues = np.linalg.eigvalsh(correlation)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = eigenvalues.sum()
    concentration = float(eigenvalues.max() / total) if total > 0 else 0.0
    return IndicatorEstimate(
        value=float(np.clip(concentration, 0.0, 1.0)),
        uncertainty=float(1.0 / np.sqrt(n_obs)),
        sample_size=n_obs,
    )


def breadth(advances: np.ndarray, declines: np.ndarray) -> IndicatorEstimate:
    """(advances - declines) / (advances + declines) per period, averaged;
    +1 means everything advanced, -1 means everything declined."""
    advance_values = _require_1d(advances, "advances")
    decline_values = _require_1d(declines, "declines")
    if advance_values.shape != decline_values.shape:
        raise ContractError("advances and declines must have the same shape")
    totals = advance_values + decline_values
    safe_totals = np.where(totals > 0, totals, np.nan)
    ratios = (advance_values - decline_values) / safe_totals
    finite = ratios[np.isfinite(ratios)]
    n = finite.shape[0]
    if n == 0:
        return IndicatorEstimate(value=0.0, uncertainty=1.0, sample_size=0)
    return IndicatorEstimate(
        value=float(np.mean(finite)),
        uncertainty=float(np.std(finite, ddof=1) / np.sqrt(n)) if n > 1 else 1.0,
        sample_size=n,
    )


def crowding(position_overlap: np.ndarray) -> IndicatorEstimate:
    """Mean pairwise overlap (e.g. Jaccard or correlation of holdings,
    caller's choice of metric, values expected in [0, 1] or [-1, 1]) across
    a strategy x strategy matrix's off-diagonal entries; higher means more
    crowded/redundant positioning across strategies."""
    matrix = np.asarray(position_overlap, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ContractError("position_overlap must be a square matrix")
    n = matrix.shape[0]
    if n < 2:
        return IndicatorEstimate(value=0.0, uncertainty=1.0, sample_size=0)
    off_diagonal = matrix[~np.eye(n, dtype=bool)]
    finite = off_diagonal[np.isfinite(off_diagonal)]
    count = finite.shape[0]
    if count == 0:
        return IndicatorEstimate(value=0.0, uncertainty=1.0, sample_size=0)
    return IndicatorEstimate(
        value=float(np.mean(finite)),
        uncertainty=float(1.0 / np.sqrt(count)),
        sample_size=count,
    )
