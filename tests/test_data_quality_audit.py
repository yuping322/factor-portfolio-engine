"""W-X-7: soft data-quality checks over an already-loaded StrategyDataset."""

from __future__ import annotations

import numpy as np

from fpe.audit.data_quality import audit_strategy_dataset_quality
from fpe.packs.strategy_budget_v1.types import RoleEvidence, StrategyDataset, StrategyMetadata


def _role() -> RoleEvidence:
    return RoleEvidence(
        strategy_id="a",
        eligibility_state="ELIGIBLE",
        intended_functions=("RETURN",),
        qualified_functions=("RETURN",),
        implementation_form="STANDALONE",
        return_sources=("independent_oos",),
        evidence_id="e1",
        logic_status="PASS",
        empirical_status="PASS",
    )


def _dataset(returns: np.ndarray, strategy_ids: tuple[str, ...]) -> StrategyDataset:
    metadata = {
        sid: StrategyMetadata(
            strategy_id=sid,
            version="v1",
            family_id=None,
            max_weight=0.3,
            card_sha256="x",
            current_weight=0.0,
            role=_role(),
        )
        for sid in strategy_ids
    }
    return StrategyDataset(
        strategy_ids=strategy_ids,
        dates=tuple(f"2026-01-{i + 1:02d}" for i in range(returns.shape[0])),
        returns=returns,
        metadata=metadata,
        source_hashes={},
        scenario_id="s1",
    )


def test_long_clean_window_passes_with_no_diagnostics() -> None:
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0005, 0.001, size=(120, 2))
    result = audit_strategy_dataset_quality(_dataset(returns, ("a", "b")))
    assert result.passed
    assert result.detail["diagnostics"] == []


def test_short_window_produces_warning_but_still_passes() -> None:
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0005, 0.001, size=(40, 1))
    result = audit_strategy_dataset_quality(_dataset(returns, ("a",)))
    assert result.passed  # WARNING severity does not fail the audit
    codes = [d["code"] for d in result.detail["diagnostics"]]
    assert "DATA_QUALITY_WARNING" in codes


def test_zero_variance_series_is_flagged() -> None:
    returns = np.zeros((80, 2))
    returns[:, 1] = np.random.default_rng(1).normal(0.0005, 0.001, 80)
    result = audit_strategy_dataset_quality(_dataset(returns, ("flat", "normal")))
    warnings = [d for d in result.detail["diagnostics"] if d["code"] == "DATA_QUALITY_WARNING"]
    assert any("flat" in d["message"] for d in warnings)


def test_non_finite_values_block_the_audit() -> None:
    returns = np.full((80, 1), np.nan)
    result = audit_strategy_dataset_quality(_dataset(returns, ("a",)))
    assert not result.passed
    assert "DATA_QUALITY_BLOCKED" in result.violations
