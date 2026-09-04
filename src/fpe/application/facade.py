from __future__ import annotations

from pathlib import Path
from typing import Any

from fpe.application.orchestrator import RunResult
from fpe.application.orchestrator import optimize as _optimize
from fpe.application.orchestrator import validate as _validate
from fpe.application.replay import replay as _replay

__all__ = ["PortfolioEngine", "RunResult"]


class PortfolioEngine:
    """Stable, decision-mode-agnostic facade over application/orchestrator.py.

    This class intentionally carries no business logic of its own — see
    orchestrator.py (prepare/validate/optimize/_publish) and replay.py.
    Adapters and Business Packs remain replaceable behind this API.
    """

    def validate(self, run_spec: str | Path) -> dict[str, Any]:
        return _validate(Path(run_spec))

    def optimize(self, run_spec: str | Path, *, publish: bool = True) -> RunResult:
        return _optimize(Path(run_spec), publish=publish)

    def replay(self, run_id: str, publish_root: str | Path) -> dict[str, Any]:
        return _replay(run_id, publish_root)
