from __future__ import annotations

import numpy as np
import pytest

from fpe.kernel.errors import ContractError
from fpe.packs.market_context_v1.indicators import (
    breadth,
    correlation_concentration,
    crowding,
    liquidity_score,
    realized_volatility,
    trend_strength,
)


def test_trend_strength_is_bounded_and_carries_uncertainty() -> None:
    rng = np.random.default_rng(0)
    result = trend_strength(rng.normal(0.001, 0.01, 200))
    assert -3.0 <= result.value <= 3.0
    assert result.uncertainty > 0
    assert result.sample_size == 200


def test_trend_strength_near_zero_for_pure_noise() -> None:
    rng = np.random.default_rng(1)
    result = trend_strength(rng.normal(0.0, 0.01, 500))
    assert abs(result.value) < 1.0  # not a guaranteed bound, but should usually hold for zero-mean noise


def test_realized_volatility_matches_plain_std_for_uniform_weights() -> None:
    rng = np.random.default_rng(2)
    returns = rng.normal(0.0, 0.02, 300)
    result = realized_volatility(returns, halflife=1e6)  # effectively no decay
    assert result.value == pytest.approx(float(np.std(returns)), rel=0.05)


def test_realized_volatility_rejects_non_positive_halflife() -> None:
    with pytest.raises(ContractError):
        realized_volatility(np.array([0.01, 0.02]), halflife=0.0)


def test_liquidity_score_in_expected_range() -> None:
    turnover = np.array([1.0, 2.0, 3.0])
    adv = np.array([2.0, 2.0, 2.0])
    result = liquidity_score(turnover, adv)
    assert result.value == pytest.approx(1.0)  # median of [0.5, 1.0, 1.5]


def test_correlation_concentration_is_one_for_perfectly_correlated_assets() -> None:
    rng = np.random.default_rng(3)
    base = rng.normal(0.0, 0.01, 100)
    panel = np.column_stack([base, base, base])
    result = correlation_concentration(panel)
    assert result.value == pytest.approx(1.0, abs=1e-6)


def test_correlation_concentration_is_bounded() -> None:
    rng = np.random.default_rng(4)
    panel = rng.normal(0.0, 0.01, size=(200, 10))
    result = correlation_concentration(panel)
    assert 0.0 <= result.value <= 1.0


def test_breadth_extremes() -> None:
    all_up = breadth(np.array([10.0, 20.0]), np.array([0.0, 0.0]))
    assert all_up.value == pytest.approx(1.0)
    all_down = breadth(np.array([0.0, 0.0]), np.array([10.0, 20.0]))
    assert all_down.value == pytest.approx(-1.0)


def test_crowding_zero_for_uncorrelated_positions() -> None:
    matrix = np.eye(4)
    result = crowding(matrix)
    assert result.value == pytest.approx(0.0)


def test_crowding_high_for_fully_overlapping_positions() -> None:
    matrix = np.ones((3, 3))
    result = crowding(matrix)
    assert result.value == pytest.approx(1.0)
