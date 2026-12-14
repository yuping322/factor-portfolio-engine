"""Small supported public API; internal components are intentionally not re-exported."""

from fpe import spi
from fpe.core.facade import PortfolioEngine, RunResult

__all__ = ["PortfolioEngine", "RunResult", "spi"]
