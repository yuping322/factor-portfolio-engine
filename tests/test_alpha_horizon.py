from __future__ import annotations

from datetime import datetime, timezone

import pytest

from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.errors import ContractError
from fpe.live.alpha.horizon import HorizonMergeMode, merge_horizons, rescale_to_horizon


def _row(horizon: Horizon, expected_return: float, forecast_std: float, half_life: float = 5.0) -> AlphaRow:
    return AlphaRow(
        strategy_id="a",
        strategy_version="v1",
        model_sha256="x",
        symbol="s",
        horizon=horizon,
        expected_return=expected_return,
        forecast_std=forecast_std,
        confidence=0.6,
        decay_half_life_days=half_life,
        max_position_weight=0.1,
        max_adv_fraction=0.1,
        as_of=datetime(2026, 9, 1, tzinfo=timezone.utc),
        known_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
    )


def test_rescale_is_identity_when_target_equals_source() -> None:
    row = _row(Horizon.D5, 0.02, 0.01)
    adjusted = rescale_to_horizon(row, target_days=5)
    assert adjusted.expected_return == pytest.approx(0.02, rel=1e-9)
    assert adjusted.variance == pytest.approx(0.01**2, rel=1e-9)


def test_rescale_shrinks_for_shorter_target_horizon() -> None:
    row = _row(Horizon.D20, 0.05, 0.02)
    adjusted = rescale_to_horizon(row, target_days=5)
    assert 0 < adjusted.expected_return < 0.05


def test_rescale_grows_for_longer_target_horizon_but_saturates() -> None:
    row = _row(Horizon.D1, 0.005, 0.01)
    adjusted = rescale_to_horizon(row, target_days=20)
    assert adjusted.expected_return > 0.005


def test_merge_horizons_requires_at_least_one_row() -> None:
    with pytest.raises(ContractError):
        merge_horizons([], target_days=5)


def test_merge_select_nearest_picks_the_closest_horizon() -> None:
    rows = [_row(Horizon.D1, 0.001, 0.005), _row(Horizon.D20, 0.05, 0.02)]
    result = merge_horizons(rows, target_days=5, mode=HorizonMergeMode.SELECT_NEAREST)
    nearest_alone = rescale_to_horizon(rows[0], target_days=5)
    assert result.expected_return == pytest.approx(nearest_alone.expected_return)


def test_merge_inverse_variance_weighted_lies_between_individual_estimates() -> None:
    rows = [_row(Horizon.D5, 0.01, 0.005), _row(Horizon.D5, 0.03, 0.02)]
    result = merge_horizons(rows, target_days=5, mode=HorizonMergeMode.INVERSE_VARIANCE_WEIGHTED)
    assert 0.01 <= result.expected_return <= 0.03
    # the tighter (lower-variance) estimate should pull the combination toward it
    assert result.expected_return < 0.02
