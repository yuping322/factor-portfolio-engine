"""Market state indicators (P2, target-system.md section 4.3), strategy
applicability, and deterministic macro-regime allocation scaling."""

from fpe.packs.market_context_v1.macro_controller import (
    MacroControllerConfig,
    MacroRegimeLabel,
    MacroRegimeSnapshot,
    StrategyRegimeArchetype,
    archetype_regime_match,
    compute_macro_applicability_map,
    effective_strategy_caps,
    evaluate_macro_regime,
)

__all__ = [
    "MacroControllerConfig",
    "MacroRegimeLabel",
    "MacroRegimeSnapshot",
    "StrategyRegimeArchetype",
    "archetype_regime_match",
    "compute_macro_applicability_map",
    "effective_strategy_caps",
    "evaluate_macro_regime",
]
