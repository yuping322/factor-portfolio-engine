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

Implemented:

- a decision-mode-agnostic kernel: generic named RunSpec inputs (`run_spec/2.0`, with `run_spec/1.0`
  translated into the same shape), a `DecisionModel` SPI, and a capability registry dispatched by
  `decision_level + plugin_id + plugin_version`;
- immutable atomic Run Bundles, deterministic replay, and a decision hash that covers only the quantized
  authoritative target, never solver internals;
- a Policy-declared fallback ladder (tighten -> hold current -> de-risk -> cash) that can only ever
  tighten a stage's constraints, enforced at compile time;
- an independent, publish-gating auditor per decision level that re-parses raw input files rather than
  trusting a Pack's own loaded objects;
- `STRATEGY_BUDGET`: robust return, shrinkage covariance, empirical CVaR, weight-change penalty,
  strategy/role caps and family exclusivity over `short-alpha-admission` RunBundle input, with
  `admission_config/1.1` SAA output;
- `STOCK_TARGET`: a convex (CVXPY/OSQP) stock-level optimizer over `StrategyRelease`, `AlphaSnapshot`,
  `PortfolioState`, a factor `RiskModelSnapshot`, a linear+impact `CostModelSnapshot` and
  `TradingRestrictions`, with pending-order-aware position sizing, cancel-suggestion netting, an
  objective-decomposition attribution, and equal-weight/hold-current/cash baseline comparison.

`STRATEGY_BUDGET` and `STOCK_TARGET` are mutually exclusive per Portfolio Release per
[ADR-0001](docs/decisions/0001-portfolio-decision-ownership.md); `STOCK_TARGET` is the target production
path, `STRATEGY_BUDGET` remains a supported governance/benchmark/fallback mode (ADR-0002).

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

A `STOCK_TARGET` demo (six named inputs: `strategy_release`, `alpha`, `portfolio_state`, `risk_model`,
`cost_model`, `restrictions`) follows the same shape:

```bash
uv run python scripts/create_stock_target_demo_inputs.py
uv run fpe optimize --run-spec examples/demo_stock_target/run_spec.yaml
uv run fpe replay --run-id demo_stock_target --publish-root examples/demo_stock_target/runs
```

Paths in a RunSpec are resolved relative to that RunSpec. The SAA output adapter (`STRATEGY_BUDGET` only)
requires an approved base profile and preserves its execution, period, data and portfolio settings.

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
artifact or changed decision fails closed.

`STOCK_TARGET`'s bundle additionally carries `audit/{temporal_audit.json,data_quality.json,
constraint_audit.json}` alongside the shape above; `derived/` and full `solver/{problem_summary,
sensitivity}.json` are not yet populated (see the implementation plan's P3/P4 notes).

## Current scope and target scope

For `STOCK_TARGET`, a runnable strategy's approval must be known by the release timestamp,
the data cutoff and the decision. Gross capacities on release bounds and Alpha rows are
amounts. `max_gross_capacity_cny` uses CNY and `max_gross_capacity` uses the declared
`base_currency` (default CNY). A currency mismatch blocks the run. Each strategy's
tightest amount applies to the sum of absolute target weights on its distinct Alpha
symbols times account NAV. Shared symbols count in full for each strategy because
the net portfolio has no strategy lots. The independent audit reads the raw files
again and records the binding amount, source and realized gross in
`audit/constraint_audit.json`. The same limits apply to fallbacks and replay.

`STOCK_TARGET` has no measured evidence sample feed. It records zero observations and
reports `INSUFFICIENT_EVIDENCE` for runnable strategies. The existing 0.3 ceiling applies
before clamping to the release's approved bounds. Neutral regime and evidence multipliers
are placeholders. The compositor applies per-row confidence once. The macro controller
requires an explicit sample count to clear the sample-size check. Sector and style limits
require valid risk inputs. Lot rounding belongs to the execution layer.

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
