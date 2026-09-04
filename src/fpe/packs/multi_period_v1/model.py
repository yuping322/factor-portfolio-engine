from __future__ import annotations

from fpe.kernel.contracts import AuditResult, DecisionLevel, RunContext, ValidationResult
from fpe.kernel.decision_spi import DecisionInputs
from fpe.kernel.errors import NotImplementedMode
from fpe.kernel.evidence_gate import require_sufficient_evidence
from fpe.kernel.policy import CompiledPolicy
from fpe.packs.stock_target_v1.types import StockTargetSolution


class MultiPeriodStockTargetModel:
    """P6 scaffold (implementation-plan.md W-P6-1): rolling-horizon /
    MPC-style stock decisions. Registered under a distinct plugin_id so a
    RunSpec must explicitly opt in — no existing STOCK_TARGET RunSpec in
    this repository names it, so it never activates in normal operation.

    Every entry point calls require_sufficient_evidence() first and lets
    EvidenceInsufficient propagate uncaught. Evidence sufficient enough to
    pass that gate does not exist in this repository or session — no
    Paper/production history has been run — so this Pack cannot reach its
    own optimize() logic today, only prove that the gate correctly blocks
    it. The multi-period optimization itself is intentionally not
    implemented even past the gate: writing that logic without the
    evidence that is supposed to justify it would defeat the point of
    having a gate at all.
    """

    plugin_id = "fpe.decision.stock_target_multi_period"
    plugin_version = "0.1.0"
    decision_level = DecisionLevel.STOCK_TARGET

    def validate_inputs(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> ValidationResult:
        require_sufficient_evidence(inputs, self.plugin_id)
        return ValidationResult(ok=True)

    def optimize(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> StockTargetSolution:
        require_sufficient_evidence(inputs, self.plugin_id)
        raise NotImplementedMode(
            f"{self.plugin_id}: the evidence gate passed, but multi-period optimization "
            f"is not implemented — see implementation-plan.md P6"
        )

    def audit(
        self, solution: StockTargetSolution, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> AuditResult:
        require_sufficient_evidence(inputs, self.plugin_id)
        raise NotImplementedMode(f"{self.plugin_id}: audit is not implemented")

    def fallback_solution(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy, stage: object
    ) -> StockTargetSolution:
        require_sufficient_evidence(inputs, self.plugin_id)
        raise NotImplementedMode(f"{self.plugin_id}: fallback_solution is not implemented")

    def apply_stage_overrides(self, policy: CompiledPolicy, overrides: object) -> object:
        raise NotImplementedMode(f"{self.plugin_id}: apply_stage_overrides is not implemented")
