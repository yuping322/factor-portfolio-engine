from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from fpe.core.errors import ContractError
from fpe.core.json_io import atomic_write_text


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ContractError(f"YAML file does not exist: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ContractError(f"YAML root must be a mapping: {path}")
    return dict(raw)


def write_yaml(path: Path, value: Mapping[str, Any]) -> None:
    atomic_write_text(
        path,
        yaml.safe_dump(dict(value), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def resolved_from(base_file: Path, value: str) -> Path:
    text = str(value)
    if text.startswith("file://"):
        text = text[7:]
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = base_file.parent / path
    return path.resolve()


def parse_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ContractError(f"{field_name} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError(f"{field_name} must be a number") from exc
