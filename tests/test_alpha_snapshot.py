from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from fpe.kernel.contracts.alpha import AlphaRow, Horizon
from fpe.kernel.errors import ContractError, DataBlocked
from fpe.providers.alpha.parquet_long import load_alpha_rows


def _row(**overrides) -> dict:
    values = dict(
        strategy_id="alpha_a",
        strategy_version="v1",
        model_sha256="x",
        symbol="000001.SZ",
        horizon="5D",
        expected_return=0.01,
        forecast_std=0.02,
        confidence=0.6,
        decay_half_life_days=5.0,
        max_position_weight=0.05,
        max_adv_fraction=0.03,
        as_of=pd.Timestamp("2026-09-01T00:00:00Z"),
        known_at=pd.Timestamp("2026-09-01T02:00:00Z"),
    )
    values.update(overrides)
    return values


def test_alpha_row_rejects_implausible_expected_return() -> None:
    with pytest.raises(ContractError):
        AlphaRow(
            strategy_id="a",
            strategy_version="v1",
            model_sha256="x",
            symbol="s",
            horizon=Horizon.D5,
            expected_return=1.5,
            forecast_std=0.01,
            confidence=0.5,
            decay_half_life_days=5.0,
            max_position_weight=0.1,
            max_adv_fraction=0.1,
            as_of=datetime(2026, 9, 1, tzinfo=timezone.utc),
            known_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
        )


def test_alpha_row_rejects_confidence_out_of_range() -> None:
    with pytest.raises(ContractError):
        AlphaRow(
            strategy_id="a",
            strategy_version="v1",
            model_sha256="x",
            symbol="s",
            horizon=Horizon.D5,
            expected_return=0.01,
            forecast_std=0.01,
            confidence=1.5,
            decay_half_life_days=5.0,
            max_position_weight=0.1,
            max_adv_fraction=0.1,
            as_of=datetime(2026, 9, 1, tzinfo=timezone.utc),
            known_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
        )


def test_load_alpha_rows_from_parquet(tmp_path: Path) -> None:
    path = tmp_path / "alpha.parquet"
    pd.DataFrame([_row(), _row(symbol="000002.SZ", horizon="1D")]).to_parquet(path, index=False)
    rows = load_alpha_rows(path, known_at_cutoff=datetime(2026, 9, 1, 6, tzinfo=timezone.utc))
    assert len(rows) == 2
    assert rows[0].horizon in (Horizon.D5, Horizon.D1)
    assert all(r.raw_score is None for r in rows)


def test_load_alpha_rows_rejects_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "alpha.parquet"
    pd.DataFrame([{"strategy_id": "a"}]).to_parquet(path, index=False)
    with pytest.raises(DataBlocked):
        load_alpha_rows(path, known_at_cutoff=datetime(2026, 9, 1, tzinfo=timezone.utc))


def test_load_alpha_rows_fails_closed_on_future_known_at(tmp_path: Path) -> None:
    path = tmp_path / "alpha.parquet"
    pd.DataFrame([_row(known_at=pd.Timestamp("2026-09-05T00:00:00Z"))]).to_parquet(path, index=False)
    with pytest.raises(DataBlocked, match="known_at_cutoff"):
        load_alpha_rows(path, known_at_cutoff=datetime(2026, 9, 1, tzinfo=timezone.utc))


def test_load_alpha_rows_rejects_unsupported_horizon(tmp_path: Path) -> None:
    path = tmp_path / "alpha.parquet"
    pd.DataFrame([_row(horizon="3D")]).to_parquet(path, index=False)
    with pytest.raises(ContractError):
        load_alpha_rows(path, known_at_cutoff=datetime(2026, 9, 1, 6, tzinfo=timezone.utc))
