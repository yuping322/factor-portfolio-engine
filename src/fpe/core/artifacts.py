from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fpe.core.errors import InfrastructureError
from fpe.core.hashing import sha256_file


@dataclass
class RunWriter:
    root: Path
    run_id: str
    staging: Path
    final: Path

    def write_json(self, relative: str, value: Any) -> Path:
        path = self.staging / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return path

    def copy_file(self, source: Path, relative: str) -> Path:
        path = self.staging / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, path)
        return path

    def artifact_hashes(self) -> dict[str, str]:
        return {
            str(path.relative_to(self.staging)): sha256_file(path)
            for path in sorted(self.staging.rglob("*"))
            if path.is_file() and path != self.staging / "manifest.json"
        }

    def publish(self, manifest: dict[str, Any]) -> Path:
        if self.final.exists():
            raise InfrastructureError(f"run directory already exists: {self.final}")
        manifest = dict(manifest)
        manifest["artifacts"] = self.artifact_hashes()
        self.write_json("manifest.json", manifest)
        self.root.mkdir(parents=True, exist_ok=True)
        os.replace(self.staging, self.final)
        return self.final

    def abort(self) -> None:
        shutil.rmtree(self.staging, ignore_errors=True)


class LocalRunStore:
    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    def start(self, run_id: str) -> RunWriter:
        self.root.mkdir(parents=True, exist_ok=True)
        final = self.root / run_id
        if final.exists():
            raise InfrastructureError(f"run directory already exists: {final}")
        staging = self.root / f".staging-{run_id}-{uuid.uuid4().hex}"
        staging.mkdir(parents=True, exist_ok=False)
        return RunWriter(root=self.root, run_id=run_id, staging=staging, final=final)

    def run_path(self, run_id: str) -> Path:
        return self.root / run_id
