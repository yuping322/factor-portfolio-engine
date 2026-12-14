from __future__ import annotations

from pathlib import Path

import pytest

from fpe.core.contracts import DecisionLevel
from fpe.core.errors import ModelBlocked
from fpe.core.registry import CapabilityManifest, CapabilityRegistry


def test_registry_is_version_pinned_and_frozen() -> None:
    registry = CapabilityRegistry()
    manifest = CapabilityManifest("x", "1.2.3", "1.0", "DECISION_MODEL", True, DecisionLevel.STRATEGY_BUDGET)
    registry.register(manifest, lambda: object())
    registry.freeze()
    resolved, instance = registry.resolve(DecisionLevel.STRATEGY_BUDGET, "x", "1.2.3")
    assert resolved == manifest
    assert instance is not None


def test_registry_rejects_decision_level_mismatch() -> None:
    registry = CapabilityRegistry()
    manifest = CapabilityManifest("x", "1.2.3", "1.0", "DECISION_MODEL", True, DecisionLevel.STRATEGY_BUDGET)
    registry.register(manifest, lambda: object())
    registry.freeze()
    with pytest.raises(ModelBlocked):
        registry.resolve(DecisionLevel.STOCK_TARGET, "x", "1.2.3")


def test_core_contracts_carry_no_mode_specific_types() -> None:
    """Core contracts must stay decision-model agnostic."""
    contracts = Path(__file__).parents[1] / "src" / "fpe" / "core" / "contracts"
    text = "\n".join(path.read_text(encoding="utf-8") for path in contracts.rglob("*.py"))
    forbidden = (
        "StrategyDataset",
        "StrategyBudgetSolution",
        "AllocationRow",
        "StrategyMetadata",
        "RoleEvidence",
    )
    for name in forbidden:
        assert name not in text, f"{name} is mode-specific and must not live in core/contracts"
