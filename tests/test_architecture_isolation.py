from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).parents[1] / "src" / "fpe"


def _imported_modules(directory: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for py_file in sorted(directory.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
        result[str(py_file.relative_to(SRC))] = imports
    return result


def test_paper_and_live_pipelines_are_strictly_isolated() -> None:
    paper_imports = _imported_modules(SRC / "paper")
    for rel, modules in paper_imports.items():
        forbidden = [m for m in modules if m == "fpe.live" or m.startswith("fpe.live.")]
        assert not forbidden, f"{rel} must not import from fpe.live: {forbidden}"

    live_imports = _imported_modules(SRC / "live")
    for rel, modules in live_imports.items():
        forbidden = [m for m in modules if m == "fpe.paper" or m.startswith("fpe.paper.")]
        assert not forbidden, f"{rel} must not import from fpe.paper: {forbidden}"


def test_only_two_decision_models_are_registered() -> None:
    from fpe.registry import default_registry

    plugin_ids = {m.plugin_id for m in default_registry().manifests()}
    assert plugin_ids == {
        "fpe.decision.strategy_budget",
        "fpe.decision.stock_target",
    }
