from __future__ import annotations

from fpe.providers.base import register_provider
from fpe.providers.strategy.runtime_context import StrategyRuntimeContextProvider
from fpe.providers.strategy.short_alpha_bundle import ShortAlphaStrategyInputsProvider
from fpe.providers.strategy.strategy_release import StrategyReleaseProvider

register_provider(ShortAlphaStrategyInputsProvider())
register_provider(StrategyReleaseProvider())
register_provider(StrategyRuntimeContextProvider())

__all__ = [
    "ShortAlphaStrategyInputsProvider",
    "StrategyReleaseProvider",
    "StrategyRuntimeContextProvider",
]

