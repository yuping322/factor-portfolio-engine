"""Execution feedback (P4): ExecutionBundle event replay, four-layer
(target/feasible/filled/actual) reconciliation, the feasibility-projection
interface contract, order dedup, and slippage capture.

None of this reads or writes a live broker or OMS — FPE does not own
execution infrastructure (README, ADR-0001). It defines the *contracts* and
*reconciliation logic* SAA's real execution system is expected to satisfy,
and operates on ExecutionEvent streams supplied by the caller."""
