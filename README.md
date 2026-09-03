# factor-portfolio-engine

Auditable, state-aware portfolio decision control plane for medium- and low-frequency systematic
investing. FPE consumes approved strategy releases and point-in-time portfolio, market, risk and cost
snapshots, then publishes one authoritative portfolio-decision candidate that can be reproduced and
independently reviewed.

FPE is the sole owner of cross-strategy numerical portfolio optimization. SAA owns strategy
admission, approval, execution feasibility, orders and accounting; it must not re-optimize an FPE
release. See [ADR-0001: portfolio decision ownership](docs/decisions/0001-portfolio-decision-ownership.md).

The target production path is stock-level decision making: approved strategies expose versioned,
multi-horizon stock forecasts; FPE evaluates their current applicability and optimizes the account-level
stock target under risk, cost and trading constraints. `STRATEGY_BUDGET` remains a supported governance,
benchmark, compatibility and fallback mode, but it is not a mandatory hard stage before `STOCK_TARGET`.
See [target system architecture](docs/architecture/target-system.md) and
[ADR-0002: state-aware stock decision control plane](docs/decisions/0002-state-aware-stock-decision-control-plane.md).

Implemented in the first milestone:

- stable run, policy, status, capability and artifact contracts;
- immutable atomic Run Bundles and deterministic replay;
- `STRATEGY_BUDGET` optimization with robust return, shrinkage covariance, empirical CVaR,
  weight-change penalty, strategy/role caps and family exclusivity;
- `short-alpha-admission` RunBundle input and `admission_config/1.1` output;
- explicit `STOCK_TARGET` contract with fail-closed `NOT_IMPLEMENTED` behavior.

The optimizer never approves its own output. It emits a loadable SAA profile and a non-authoritative
decision candidate; the existing admission/Paper governance remains authoritative.

Economic function is part of the solve, not a report-only label. A strategy becomes eligible only when
both `logic_status` and `empirical_status` pass. `qualified_functions` can then be used as hard allocation
floors/caps for `RETURN`, `PROTECTION`, `DIVERSIFICATION`, and `EXECUTION`. The implementation form
(`STANDALONE`, `OVERLAY`, or `TIMING`) remains a separate dimension.

## Quick start

```bash
uv sync --extra dev
uv run python scripts/create_demo_inputs.py
uv run fpe validate --run-spec examples/demo/run_spec.yaml
uv run fpe optimize --run-spec examples/demo/run_spec.yaml
uv run fpe replay --run-id demo_strategy_budget --publish-root examples/demo/runs
```

Paths in a RunSpec are resolved relative to that RunSpec. The SAA output adapter requires an approved
base profile and preserves its execution, period, data and portfolio settings.

Each successful run atomically publishes a self-contained immutable bundle:

```text
runs/<run_id>/
  manifest.json
  request/{run_spec.yaml,resolved_run_spec.yaml,compiled_policy.json}
  input/{policy.yaml,role_evidence.yaml,base_profile.yaml,short_alpha_run_bundle/...}
  output/{portfolio_release.json,optimizer_receipt.json}
  solver/{solver_metadata.json,post_solve_audit.json}
  adapters/{short_alpha_profile.yaml,formal_promotion_decision_candidate.yaml}
```

`replay` verifies every artifact hash and recomputes the decision from the snapshotted inputs. A changed
artifact or changed decision fails closed. Release 0.1.0 implements `STRATEGY_BUDGET`; `STOCK_TARGET` is
reserved in the stable contract and returns `NOT_IMPLEMENTED_MODE`.

## Current scope and target scope

Release 0.1.0 is deliberately a strategy-budget milestone. It consumes historical strategy PnL and
approved role evidence, chooses at most one version per strategy family, and emits strategy allocations.
It does not yet ingest stock Alpha, holdings, a stock risk model, a transaction-cost model or execution
feedback.

The planned system remains an offline/nearline decision engine rather than an order-management system:

- offline research and SAA governance approve strategy logic, versions and permitted operating bounds;
- nearline FPE runs use immutable current snapshots to produce strategy budgets or stock targets;
- online SAA execution applies only deterministic feasibility projection and hard risk controls, records
  target/feasible/filled/actual positions separately, and returns execution feedback;
- model and parameter changes are validated offline; nearline adaptation is limited to approved bounds.

## Architecture documentation

- [Target system architecture and delivery roadmap](docs/architecture/target-system.md)
- [Implementation backlog and technical plan](docs/architecture/implementation-plan.md)
- [ADR-0001: portfolio decision ownership](docs/decisions/0001-portfolio-decision-ownership.md)
- [ADR-0002: state-aware stock decision control plane](docs/decisions/0002-state-aware-stock-decision-control-plane.md)
