from __future__ import annotations

from pathlib import Path

from fpe.kernel.contracts import DecisionLevel
from fpe.kernel.registry import CapabilityManifest, CapabilityRegistry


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
    import pytest

    from fpe.kernel.errors import ModelBlocked

    with pytest.raises(ModelBlocked):
        registry.resolve(DecisionLevel.STOCK_TARGET, "x", "1.2.3")


def test_kernel_has_no_adapter_or_pack_imports() -> None:
    kernel = Path(__file__).parents[1] / "src" / "fpe" / "kernel"
    text = "\n".join(path.read_text(encoding="utf-8") for path in kernel.rglob("*.py"))
    assert "fpe.adapters" not in text
    assert "fpe.packs" not in text
    assert "fpe.providers" not in text


def test_kernel_contracts_carry_no_mode_specific_types() -> None:
    """The kernel must stay decision-model agnostic: no STRATEGY_BUDGET- or
    STOCK_TARGET-specific data shapes may live under kernel/contracts."""
    contracts = Path(__file__).parents[1] / "src" / "fpe" / "kernel" / "contracts"
    text = "\n".join(path.read_text(encoding="utf-8") for path in contracts.rglob("*.py"))
    forbidden = (
        "StrategyDataset",
        "StrategyBudgetSolution",
        "AllocationRow",
        "StrategyMetadata",
        "RoleEvidence",
    )
    for name in forbidden:
        assert name not in text, f"{name} is mode-specific and must not live in kernel/contracts"
