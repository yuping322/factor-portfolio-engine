from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from fpe.core.contracts import DecisionLevel
from fpe.core.errors import ModelBlocked


@dataclass(frozen=True)
class CapabilityManifest:
    plugin_id: str
    plugin_version: str
    spi_version: str
    capability: str
    deterministic: bool
    decision_level: DecisionLevel


class CapabilityRegistry:
    def __init__(self) -> None:
        self._items: dict[tuple[str, str], tuple[CapabilityManifest, Callable[[], Any]]] = {}
        self._frozen = False

    def register(self, manifest: CapabilityManifest, factory: Callable[[], Any]) -> None:
        if self._frozen:
            raise RuntimeError("capability registry is frozen")
        if not manifest.spi_version.startswith(("1.", "2.")):
            raise ModelBlocked(f"unsupported SPI version: {manifest.spi_version}")
        key = (manifest.plugin_id, manifest.plugin_version)
        if key in self._items:
            raise ValueError(f"duplicate capability registration: {key}")
        self._items[key] = (manifest, factory)

    def freeze(self) -> None:
        self._frozen = True

    def resolve(
        self, decision_level: DecisionLevel, plugin_id: str, plugin_version: str
    ) -> tuple[CapabilityManifest, Any]:
        try:
            manifest, factory = self._items[(plugin_id, plugin_version)]
        except KeyError as exc:
            raise ModelBlocked(f"capability not registered: {plugin_id}@{plugin_version}") from exc
        if manifest.decision_level is not decision_level:
            raise ModelBlocked(
                f"{plugin_id}@{plugin_version} serves {manifest.decision_level.value}, "
                f"not {decision_level.value}"
            )
        return manifest, factory()

    def load_entry_points(self, group: str = "models") -> int:
        from fpe.spi.discovery import discover_plugins

        loaded = 0
        for _name, plugin_obj in sorted(discover_plugins(group).items()):
            resolved: Any = plugin_obj() if callable(plugin_obj) else plugin_obj
            manifest, factory = resolved
            key = (manifest.plugin_id, manifest.plugin_version)
            if key not in self._items:
                self.register(manifest, factory)
                loaded += 1
        return loaded

    def manifests(self) -> tuple[CapabilityManifest, ...]:
        return tuple(
            item[0]
            for item in sorted(
                self._items.values(), key=lambda item: (item[0].plugin_id, item[0].plugin_version)
            )
        )
