from __future__ import annotations

from fpe.providers.base import register_provider
from fpe.providers.strategy.short_alpha_bundle import ShortAlphaStrategyInputsProvider

register_provider(ShortAlphaStrategyInputsProvider())

__all__ = ["ShortAlphaStrategyInputsProvider"]
