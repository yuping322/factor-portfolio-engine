"""Kernel contracts: types shared by every decision mode.

Mode-specific data shapes live in their owning pack, not here — the kernel
must stay decision-model agnostic. See docs/architecture/target-system.md
section 9 and implementation-plan.md W-P0-1 (packs/strategy_budget_v1/types.py
holds that mode's own dataset and solution types).
"""

from __future__ import annotations

from fpe.kernel.contracts.common import (
    AuditResult,
    DecisionLevel,
    DecisionSolution,
    Diagnostic,
    FileReference,
    RunContext,
    RunStatus,
    Severity,
    ValidationResult,
)

__all__ = [
    "AuditResult",
    "DecisionLevel",
    "DecisionSolution",
    "Diagnostic",
    "FileReference",
    "RunContext",
    "RunStatus",
    "Severity",
    "ValidationResult",
]
