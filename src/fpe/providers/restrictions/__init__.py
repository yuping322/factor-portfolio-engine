from __future__ import annotations

from fpe.providers.base import register_provider
from fpe.providers.restrictions.loader import TradingRestrictionsProvider

register_provider(TradingRestrictionsProvider())

__all__ = ["TradingRestrictionsProvider"]
