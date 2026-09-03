from __future__ import annotations

from fpe.providers.base import register_provider
from fpe.providers.portfolio.state import PortfolioStateProvider

register_provider(PortfolioStateProvider())

__all__ = ["PortfolioStateProvider"]
