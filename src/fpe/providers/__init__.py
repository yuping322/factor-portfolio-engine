"""Input providers: pluggable loaders for RunSpec-declared named inputs.

Importing this package registers every built-in provider and freezes the
registry, mirroring how packs/__init__.py registers decision models.
"""

from __future__ import annotations

from fpe.providers import (  # noqa: F401  (registers built-in providers)
    alpha,
    cost,
    portfolio,
    restrictions,
    risk,
    strategy,
)
from fpe.providers.base import freeze_providers, load_provider_entry_points

load_provider_entry_points()
freeze_providers()
