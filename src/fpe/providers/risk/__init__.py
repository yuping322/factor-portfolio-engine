from __future__ import annotations

from fpe.providers.base import register_provider
from fpe.providers.risk.factor_model import RiskModelProvider

register_provider(RiskModelProvider())

__all__ = ["RiskModelProvider"]
