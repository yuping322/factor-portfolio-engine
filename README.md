# factor-portfolio-engine

Independent, auditable portfolio-decision engine for `short-alpha-admission`.

FPE is the sole owner of cross-strategy numerical portfolio optimization. SAA owns strategy
admission, approval, execution feasibility, orders and accounting; it must not re-optimize an FPE
release. See [ADR-0001: portfolio decision ownership](docs/decisions/0001-portfolio-decision-ownership.md).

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
