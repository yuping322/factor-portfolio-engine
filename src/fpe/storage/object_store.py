from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from fpe.kernel.errors import InfrastructureError
from fpe.kernel.hashing import sha256_bytes


@runtime_checkable
class ObjectStoreBackend(Protocol):
    """The minimal surface object_store.py needs. A real S3/MinIO client
    implements this against a bucket; LocalFilesystemBackend implements it
    against a local directory tree for development and testing."""

    def put_bytes(self, key: str, data: bytes) -> None: ...

    def get_bytes(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...

    def list_keys(self, prefix: str) -> tuple[str, ...]: ...


class LocalFilesystemBackend:
    """Reference ObjectStoreBackend implementation. Not itself the storage
    strategy under test — object_store.py's manifest-last commit protocol
    is what's being validated; this backend just needs to honor put/get/
    exists/list faithfully, which a local filesystem does trivially."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    def _path(self, key: str) -> Path:
        if ".." in Path(key).parts:
            raise InfrastructureError(f"invalid object key: {key}")
        return self.root / key

    def put_bytes(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get_bytes(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise InfrastructureError(f"object not found: {key}")
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list_keys(self, prefix: str) -> tuple[str, ...]:
        base = self._path(prefix)
        if not base.exists():
            return ()
        return tuple(sorted(str(path.relative_to(self.root)) for path in base.rglob("*") if path.is_file()))


@dataclass
class ObjectRunWriter:
    backend: ObjectStoreBackend
    run_id: str
    prefix: str
    _staged_hashes: dict[str, str]

    def write_json(self, relative: str, value: Any) -> None:
        data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        self._put(relative, data)

    def copy_bytes(self, relative: str, data: bytes) -> None:
        self._put(relative, data)

    def _put(self, relative: str, data: bytes) -> None:
        key = f"{self.prefix}/{relative}"
        self.backend.put_bytes(key, data)
        self._staged_hashes[relative] = sha256_bytes(data)

    def publish(self, manifest: dict[str, Any]) -> str:
        """Writes manifest.json *last* — the object store equivalent of
        os.replace()'s atomic directory rename. A reader must check for
        manifest.json's existence before treating this run_id as complete;
        every other object may already be visible under the prefix before
        that point, and that is fine — an incomplete run is only unsafe if
        a reader mistakes it for a complete one."""
        manifest = dict(manifest)
        manifest["artifacts"] = dict(self._staged_hashes)
        self.write_json("manifest.json", manifest)
        return f"{self.prefix}/manifest.json"


class ObjectRunStore:
    def __init__(self, backend: ObjectStoreBackend, *, run_root: str = "runs") -> None:
        self.backend = backend
        self.run_root = run_root.strip("/")

    def start(self, run_id: str) -> ObjectRunWriter:
        prefix = f"{self.run_root}/{run_id}"
        if self.backend.exists(f"{prefix}/manifest.json"):
            raise InfrastructureError(f"run already published: {run_id}")
        return ObjectRunWriter(backend=self.backend, run_id=run_id, prefix=prefix, _staged_hashes={})

    def is_complete(self, run_id: str) -> bool:
        return self.backend.exists(f"{self.run_root}/{run_id}/manifest.json")

    def read_manifest(self, run_id: str) -> dict[str, Any]:
        if not self.is_complete(run_id):
            raise InfrastructureError(
                f"run {run_id} has no manifest.json — treat as incomplete, not partially valid"
            )
        return json.loads(self.backend.get_bytes(f"{self.run_root}/{run_id}/manifest.json").decode("utf-8"))

    def read_bytes(self, run_id: str, relative: str) -> bytes:
        return self.backend.get_bytes(f"{self.run_root}/{run_id}/{relative}")


def new_local_object_store(root: Path) -> ObjectRunStore:
    return ObjectRunStore(LocalFilesystemBackend(root))
