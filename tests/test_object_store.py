from __future__ import annotations

from pathlib import Path

import pytest

from fpe.kernel.errors import InfrastructureError
from fpe.storage.object_store import LocalFilesystemBackend, ObjectRunStore


def test_local_backend_put_get_exists_roundtrip(tmp_path: Path) -> None:
    backend = LocalFilesystemBackend(tmp_path)
    backend.put_bytes("a/b.txt", b"hello")
    assert backend.exists("a/b.txt")
    assert backend.get_bytes("a/b.txt") == b"hello"
    assert not backend.exists("a/missing.txt")


def test_local_backend_rejects_path_traversal(tmp_path: Path) -> None:
    backend = LocalFilesystemBackend(tmp_path)
    with pytest.raises(InfrastructureError):
        backend.put_bytes("../escape.txt", b"nope")


def test_run_not_complete_until_manifest_written(tmp_path: Path) -> None:
    store = ObjectRunStore(LocalFilesystemBackend(tmp_path))
    writer = store.start("run1")
    writer.write_json("output/portfolio_release.json", {"status": "OPTIMAL"})
    # Other objects are already visible, but the run is not yet complete:
    assert not store.is_complete("run1")
    with pytest.raises(InfrastructureError, match="incomplete"):
        store.read_manifest("run1")

    writer.publish({"schema_version": "fpe_run_manifest/1.0", "run_id": "run1"})
    assert store.is_complete("run1")
    manifest = store.read_manifest("run1")
    assert manifest["run_id"] == "run1"
    assert "output/portfolio_release.json" in manifest["artifacts"]


def test_cannot_start_a_run_id_that_is_already_published(tmp_path: Path) -> None:
    store = ObjectRunStore(LocalFilesystemBackend(tmp_path))
    writer = store.start("run1")
    writer.publish({"schema_version": "fpe_run_manifest/1.0", "run_id": "run1"})
    with pytest.raises(InfrastructureError, match="already published"):
        store.start("run1")


def test_manifest_artifact_hashes_match_written_content(tmp_path: Path) -> None:
    from fpe.kernel.hashing import sha256_bytes

    store = ObjectRunStore(LocalFilesystemBackend(tmp_path))
    writer = store.start("run1")
    payload = b"some raw bytes"
    writer.copy_bytes("input/data.bin", payload)
    writer.publish({"schema_version": "fpe_run_manifest/1.0", "run_id": "run1"})
    manifest = store.read_manifest("run1")
    assert manifest["artifacts"]["input/data.bin"] == sha256_bytes(payload)
