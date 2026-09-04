from __future__ import annotations

from fpe.providers.base import register_provider
from fpe.providers.cost.linear_model import CostModelProvider

register_provider(CostModelProvider())

__all__ = ["CostModelProvider"]
