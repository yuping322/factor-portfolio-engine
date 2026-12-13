from __future__ import annotations

from importlib import metadata
from typing import Any

ENTRY_POINT_GROUPS: dict[str, str] = {
    "providers": "fpe.providers",
    "models": "fpe.models",
    "solvers": "fpe.solvers",
    "adapters": "fpe.adapters",
    "stores": "fpe.stores",
}


def discover_plugins(kind: str) -> dict[str, Any]:
    """Discover third-party plugins registered via pyproject.toml entry_points.

    External repositories (e.g. analysis_v2, SAA, QMT adapters, Rust solvers)
    can register plugins without modifying FPE core source code.
    """
    if kind not in ENTRY_POINT_GROUPS:
        raise ValueError(f"unsupported plugin kind '{kind}'; expected one of {sorted(ENTRY_POINT_GROUPS)}")
    group = ENTRY_POINT_GROUPS[kind]
    eps = metadata.entry_points().select(group=group)
    loaded: dict[str, Any] = {}
    for ep in eps:
        loaded[ep.name] = ep.load()
    return loaded
