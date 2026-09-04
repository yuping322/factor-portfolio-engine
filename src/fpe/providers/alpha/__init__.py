from __future__ import annotations

from fpe.providers.alpha.parquet_long import AlphaSnapshotProvider
from fpe.providers.base import register_provider

register_provider(AlphaSnapshotProvider())

__all__ = ["AlphaSnapshotProvider"]
