from __future__ import annotations

from fpe.kernel.registry import CapabilityManifest, CapabilityRegistry


def test_registry_is_version_pinned_and_frozen() -> None:
    registry = CapabilityRegistry()
    manifest = CapabilityManifest("x", "1.2.3", "1.0", "DECISION_MODEL", True)
    registry.register(manifest, lambda: object())
    registry.freeze()
    resolved, instance = registry.resolve("x", "1.2.3")
    assert resolved == manifest
    assert instance is not None


def test_kernel_has_no_adapter_or_pack_imports() -> None:
    from pathlib import Path

    kernel = Path(__file__).parents[1] / "src" / "fpe" / "kernel"
    text = "\n".join(path.read_text(encoding="utf-8") for path in kernel.glob("*.py"))
    assert "fpe.adapters" not in text
    assert "fpe.packs" not in text
