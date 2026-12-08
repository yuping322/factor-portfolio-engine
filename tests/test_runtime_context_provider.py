from __future__ import annotations

from pathlib import Path
import json
import pytest

from fpe.kernel.errors import ContractError
from fpe.providers.strategy.runtime_context import (
    SCHEMA_RUNTIME_CONTEXT,
    load_strategy_runtime_context,
)


def _sample_payload() -> dict:
    return {
        "schema_version": SCHEMA_RUNTIME_CONTEXT,
        "source_id": "short_alpha_admission",
        "source_version": "1.0.0",
        "as_of": "2026-12-04T20:00:00+08:00",
        "known_at": "2026-12-04T20:00:00+08:00",
        "valid_until": "2026-12-31T23:59:59+08:00",
        "market_regime": {"regime_id": "HIGH_VOL_BEAR", "confidence": 0.906},
        "strategies": [
            {
                "strategy_id": "val_lowvol_liquid_20d_v1",
                "regime_multiplier": 1.0,
                "degradation_score": 0.0,
                "reason_codes": [],
            },
            {
                "strategy_id": "sue_pead_v1",
                "regime_multiplier": 0.70,
                "degradation_score": 0.20,
                "reason_codes": ["ACTIVATION_REDUCED", "DEGRADATION_REDUCED"],
            },
            {
                "strategy_id": "killed_strat",
                "regime_multiplier": 0.80,
                "degradation_score": 1.0,
                "reason_codes": ["DEGRADATION_KILLED"],
            },
        ],
    }


def test_load_runtime_context_from_json_and_tightens_monotonically(tmp_path: Path) -> None:
    p = tmp_path / "runtime_context.json"
    p.write_text(json.dumps(_sample_payload()), encoding="utf-8")
    ctx = load_strategy_runtime_context(p, as_of="2026-12-07T09:00:00+08:00")
    assert ctx.regime_id == "HIGH_VOL_BEAR"
    assert ctx.effective_multiplier("val_lowvol_liquid_20d_v1") == pytest.approx(1.0)
    # 0.70 * (1 - 0.20) = 0.56
    assert ctx.effective_multiplier("sue_pead_v1") == pytest.approx(0.56)
    assert ctx.effective_multiplier("killed_strat") == pytest.approx(0.0)


def test_load_runtime_context_rejects_lookahead_and_expiry() -> None:
    payload = _sample_payload()
    with pytest.raises(ContractError, match="lookahead"):
        load_strategy_runtime_context(payload, as_of="2026-12-04T15:00:00+08:00")
    with pytest.raises(ContractError, match="expired"):
        load_strategy_runtime_context(payload, as_of="2027-01-05T09:00:00+08:00")
