"""Standard, fixed solver-parameter guidance for STOCK_TARGET (batch 9
follow-up to W-P3-7 / kernel/policy.py's StockTargetSolverPolicy).

This is deliberately NOT an auto-tuning or retry mechanism: it is a
static lookup, keyed only by a property known before a policy is ever
compiled (the expected size of the strategy's investable universe), that
a human names explicitly in a policy.yaml's `solver.max_iterations`. No
run re-solves itself with different parameters after failing — a
compiled policy's solver parameters are fixed for the life of that
policy version, which is what keeps `policy_sha256` an honest record of
what actually ran. See tests/test_stock_target_adversarial.py for the
empirical scenario matrix this table is validated against (up to 2000
symbols).

Why a single global constant is not enough: OSQP's ADMM needs more
iterations to certify optimality as the number of decision variables
(3 * num_symbols here: target, buy, sell) grows. A budget generous
enough for a 20-symbol demo (a few thousand iterations) reliably fails
closed with `SolverFailure` — never a silently wrong answer, since
solver.py only accepts OPTIMAL/OPTIMAL_INACCURATE — on a 500+ symbol
universe with the same policy. Raising the global default to cover the
largest expected case wastes headroom on every small run (harmless: OSQP
still exits early on convergence, so this only inflates the untested
worst case, not typical wall-clock time). A small table keyed by
universe size avoids both problems while staying fully static.

If a real deployment later finds scenarios this table's largest bucket
genuinely cannot solve — not "someone forgot to widen a bucket" but a
class of problem that needs different numerics (a different solver
backend, warm-starting, problem decomposition) — that is the trigger to
design automatic retry/relaxation. Not before, and not as a substitute
for validating a wider bucket here first.

This table has already been revised once by exactly that process, not
speculation: tests/test_p6_evidence_simulation.py's 65-day simulated
history first ran with a ``num_symbols <= 50 -> 4000`` bucket and hit a
genuine ``user_limit`` failure on one simulated day at only 10 symbols —
not a scale problem, an instance-hardness one (a specific
alpha/holdings/covariance combination that a "small universe" bucket had
not been generous enough for). 4000 was retired for exactly that reason;
every bucket now starts at 20000, which resolved it. This is the
intended failure mode for a static table — an adversarial/simulated
scenario finds a gap, the table gets a wider bucket, the scenario that
found the gap becomes a regression test — as distinct from building a
runtime retry loop to paper over gaps as they're found.
"""

from __future__ import annotations

_TABLE: tuple[tuple[int, int], ...] = (
    (200, 20000),
    (750, 60000),
    (2000, 150000),
)


def recommended_max_iterations(num_symbols: int) -> int:
    """The smallest validated OSQP ``max_iterations`` budget for a
    universe of this size, from the fixed table above. A universe larger
    than the biggest bucket (2000 symbols) gets that bucket's value back
    with no claim it is sufficient — that scale is not exercised by
    tests/test_stock_target_adversarial.py; extend the table and the test
    matrix together before relying on this function beyond 2000 symbols.
    """
    if num_symbols <= 0:
        raise ValueError("num_symbols must be positive")
    for ceiling, iterations in _TABLE:
        if num_symbols <= ceiling:
            return iterations
    return _TABLE[-1][1]


def recommended_solver_config(num_symbols: int) -> dict[str, object]:
    """Static, reproducible solver recommendation by universe size.

    Empirically validated against OSQP vs CLARABEL up to 2000 symbols:
    - <= 200 symbols: OSQP with 20000 max_iterations (preserves v1 default behavior)
    - > 200 symbols: CLARABEL interior-point solver (19.4x faster at N=2000 with 1e-7 tolerances)
    """
    if num_symbols <= 0:
        raise ValueError("num_symbols must be positive")
    if num_symbols <= 200:
        return {
            "backend": "OSQP",
            "max_iterations": recommended_max_iterations(num_symbols),
            "eps_abs": 1e-6,
            "eps_rel": 1e-6,
        }
    return {
        "backend": "CLARABEL",
        "max_iterations": 200,
        "eps_abs": 1e-7,
        "eps_rel": 1e-7,
    }
