# AGENTS.md — factor-portfolio-engine (FPE)

## Maintenance / Bug-Only Freeze

`factor-portfolio-engine` is **feature-frozen (Bug-only maintenance mode)** as the authoritative portfolio-decision control plane (`ADR-0001`, `ADR-0002`, `ADR-0003`).

## Hard Boundaries

- **Sole owner** of cross-strategy and stock-level numerical portfolio optimization (`STRATEGY_BUDGET` / `STOCK_TARGET`), publishing versioned `PortfolioRelease` artifacts.
- **Zero reverse/sibling runtime imports**: `src/fpe/` must never import `short_alpha_admission`, `strategy_evaluation`, `strategy_builder`, `analysis_v2`, or `qsearch`. All cross-repo integration goes through immutable contract files (`role_evidence_set/1.0`, `runtime_specs/1.0`, `strategy_runtime_context/1.0`, `portfolio_release/1.0`).
- **Allowed changes**: bug fixes, numerical/solver safety hardening, and contract compatibility fixes only. No strategy definitions, admission gates, or order/execution routing logic.
- **Pinned `quant-core`**: keep `pyproject.toml` and `uv.lock` pinned to a tagged `quant-core` release commit SHA.

## Required Checks Before Push

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -q
```
