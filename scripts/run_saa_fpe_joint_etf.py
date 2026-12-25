#!/usr/bin/env python3
"""Joint SAA Stock + Official No-Equity ETF Defense FPE Allocation, Causal Walk-Forward,
and End-to-End 2026-12-04 Stock + ETF Unified Execution Dry-Run.

Combines:
- 10 active + 3 shadow A-share stock sleeves from SAA `live_low_turnover_v1`
- 2 official `b96d34e` no-equity ETF defense sleeves (`etf_defense_momentum_no_equity`
  and `etf_defense_risk_parity_no_equity` at `next_open_monthly_10bp`), both placed in
  `family_id="cross_asset_etf_defense"` so FPE's native family exclusivity selects the
  single better member without duplication.

Runs:
1. Official 6Y & 3Y no-equity ETF verification and real correlation vs SAA's 10 active stock engines.
2. Formal 2026-12-04 FPE `strategy_budget_v1` + `market_context_v1` joint release (cap=20% primary
   and cap=15% sensitivity).
3. Strictly causal 3-year Monthly Rolling Walk-Forward (2024-06..2026-12, 15bp switching cost)
   comparing FPE Joint vs FPE Stock-Only vs Static `live_low_turnover_v1` vs CSI1000, including
   2026 H2 bear crash breakdown.
4. End-to-end 2026-12-04 Stock + ETF Unified Execution Dry-Run calling SAA's fail-closed
   `short_alpha_admission.etf.execution` pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow importing both sibling script helpers and SAA's etf.execution module.
SCRIPT_DIR = Path(__file__).resolve().parent
SAA_SRC_DIR = Path("/home/antigravity/yuping322/short-alpha-admission/src")
for extra_path in (SCRIPT_DIR, SAA_SRC_DIR):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from run_saa_fpe_allocation import (  # noqa: E402
    ACTIVE_10_SIDS,
    ALL_SIDS,
    SAA_STRATEGIES,
    SHANGHAI_TZ,
    SPECS_BY_ID,
    StrategySpec,
    _portfolio_stats,
    build_realistic_netted_returns,
    build_strategy_releases,
    compute_daily_market_breadth,
    make_policy_dict,
)
from short_alpha_admission.etf.defense import load_market  # noqa: E402
from short_alpha_admission.etf.execution import (  # noqa: E402
    combine_stock_and_etf_portfolio_summary,
    plan_etf_netted_delta_orders,
    project_etf_feasibility,
    scale_etf_targets_by_budget,
)

from fpe.api import PortfolioEngine  # noqa: E402
from fpe.core.contracts import DecisionLevel, RunContext  # noqa: E402
from fpe.core.decision_spi import DecisionInputs  # noqa: E402
from fpe.core.policy import compile_policy  # noqa: E402
from fpe.core.yaml_io import write_yaml  # noqa: E402
from fpe.live.market_context.macro_controller import (  # noqa: E402
    MacroControllerConfig,
    MacroRegimeSnapshot,
    StrategyRegimeArchetype,
    compute_macro_applicability_map,
    effective_strategy_caps,
    evaluate_macro_regime,
)
from fpe.paper.model import StrategyBudgetModel  # noqa: E402
from fpe.paper.types import (  # noqa: E402
    RoleEvidence,
    ShortAlphaStrategyInputs,
    StrategyDataset,
    StrategyMetadata,
)

ETF_SCENARIO_ID = "next_open_monthly_10bp"
ETF_FAMILY_ID = "cross_asset_etf_defense"
OFFICIAL_NO_EQUITY_ETF_IDS: tuple[str, ...] = (
    "etf_defense_momentum_no_equity",
    "etf_defense_risk_parity_no_equity",
)


def build_etf_specs(etf_cap: float) -> tuple[StrategySpec, ...]:
    """Build StrategySpecs for the two official no-equity ETF defense sleeves."""
    return (
        StrategySpec(
            strategy_id="etf_defense_momentum_no_equity",
            version="1.0.0",
            family_id=ETF_FAMILY_ID,
            card_max_weight=float(etf_cap),
            current_weight=0.0,
            hold_days=21,
            archetype=StrategyRegimeArchetype.MACRO_TIMING,
            qualified_functions=("PROTECTION", "DIVERSIFICATION", "RETURN"),
            initial_state="ACTIVE",
        ),
        StrategySpec(
            strategy_id="etf_defense_risk_parity_no_equity",
            version="1.0.0",
            family_id=ETF_FAMILY_ID,
            card_max_weight=float(etf_cap),
            current_weight=0.0,
            hold_days=21,
            archetype=StrategyRegimeArchetype.DEFENSIVE_LOWVOL,
            qualified_functions=("PROTECTION", "DIVERSIFICATION", "RETURN"),
            initial_state="ACTIVE",
        ),
    )


def load_official_no_equity_etf_pnl(etf_run_dir: Path) -> pd.DataFrame:
    """Load official b96d34e no-equity ETF daily net returns (next_open_monthly_10bp)."""
    pnl_path = etf_run_dir / "standalone_strategy_daily_pnl.parquet"
    df = pd.read_parquet(pnl_path)
    sub = df[
        df["scenario_id"].eq(ETF_SCENARIO_ID) & df["strategy_id"].isin(OFFICIAL_NO_EQUITY_ETF_IDS)
    ].copy()
    if sub.empty:
        raise ValueError(f"no {ETF_SCENARIO_ID} no-equity ETF PnL found in {pnl_path}")
    sub["trade_date"] = pd.to_datetime(sub["trade_date"])
    wide = sub.pivot(index="trade_date", columns="strategy_id", values="net_return").sort_index()
    missing = [sid for sid in OFFICIAL_NO_EQUITY_ETF_IDS if sid not in wide.columns]
    if missing:
        raise ValueError(f"missing official no-equity ETF strategies: {missing}")
    return wide[list(OFFICIAL_NO_EQUITY_ETF_IDS)].astype(float)


def compute_etf_verification_and_correlations(
    *,
    etf_run_dir: Path,
    etf_daily_6y: pd.DataFrame,
    stock_raw_3y: pd.DataFrame,
    stock_netted_3y: pd.DataFrame,
    bench_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verify official 6Y & 3Y no-equity ETF metrics and real correlations vs SAA stock engines."""
    perf_csv = pd.read_csv(etf_run_dir / "performance.csv")
    perf_sub = perf_csv[
        perf_csv["scenario"].eq(ETF_SCENARIO_ID)
        & perf_csv["strategy"].isin(OFFICIAL_NO_EQUITY_ETF_IDS)
        & perf_csv["window"].isin(
            [
                "full",
                "6y",
                "3y",
                "2022",
                "2024",
                "2025",
                "2026_pre_may",
                "2026_may_dec",
                "2026_csi1000_peak_trough",
            ]
        )
    ].copy()

    official_metrics: dict[str, dict[str, Any]] = {}
    for sid in OFFICIAL_NO_EQUITY_ETF_IDS:
        sid_rows = perf_sub[perf_sub["strategy"] == sid]
        official_metrics[sid] = {}
        for _, r in sid_rows.iterrows():
            official_metrics[sid][str(r["window"])] = {
                "sessions": int(r["sessions"]),
                "from": str(r["from"]),
                "through": str(r["through"]),
                "total_return": round(float(r["total"]), 6),
                "cagr252": round(float(r["cagr252"]), 6),
                "sharpe": round(float(r["sharpe"]), 4),
                "max_drawdown": round(float(r["max_drawdown"]), 6),
                "fee_sum": round(float(r["fee_sum"]), 6),
                "avg_equity_weight": round(float(r["avg_equity"]), 6),
                "max_adv_per_million": round(float(r["max_adv_per_million"]), 6),
            }

    # Exact common trading-day overlap with SAA 3Y master PnL (2024-03-01 .. 2026-12-04)
    common_dates = stock_raw_3y.index.intersection(etf_daily_6y.index).sort_values()
    etf_3y = etf_daily_6y.loc[common_dates]
    raw_3y = stock_raw_3y.loc[common_dates, list(ACTIVE_10_SIDS)]
    net_3y = stock_netted_3y.loc[common_dates, list(ACTIVE_10_SIDS)]

    w_live = np.asarray([SPECS_BY_ID[s].current_weight for s in ACTIVE_10_SIDS], dtype=float)
    live_comp_raw = pd.Series(raw_3y.to_numpy() @ w_live, index=common_dates, name="live_low_turnover_v1_raw")
    live_comp_net = pd.Series(
        net_3y.to_numpy() @ w_live, index=common_dates, name="live_low_turnover_v1_netted"
    )
    bench_s = bench_df.set_index("trade_date")["daily_return"].reindex(common_dates).fillna(0.0).astype(float)

    def _pair_stats(etf_s: pd.Series, ref_s: pd.Series) -> dict[str, float]:
        pair = pd.concat([etf_s.rename("etf"), ref_s.rename("ref")], axis=1).dropna()
        weekly = (1.0 + pair).groupby(pair.index.to_period("W-FRI")).prod() - 1.0
        weekly = weekly.iloc[1:-1] if len(weekly) > 2 else weekly
        down = pair.loc[pair["ref"] < 0.0]
        down_var = float(down["ref"].var()) if len(down) > 1 else 0.0
        down_beta = float(down["etf"].cov(down["ref"]) / down_var) if down_var > 1e-12 else 0.0
        return {
            "daily_corr": round(float(pair["etf"].corr(pair["ref"])), 4),
            "weekly_corr": round(float(weekly["etf"].corr(weekly["ref"])) if len(weekly) > 1 else 0.0, 4),
            "down_day_beta": round(down_beta, 4),
        }

    correlations: dict[str, Any] = {
        "common_window": {
            "start_date": common_dates[0].strftime("%Y-%m-%d"),
            "end_date": common_dates[-1].strftime("%Y-%m-%d"),
            "trading_days": int(len(common_dates)),
        },
        "etf_common_3y_stats": {
            sid: _portfolio_stats(etf_3y[sid], bench_s) for sid in OFFICIAL_NO_EQUITY_ETF_IDS
        },
        "by_etf": {},
    }
    for etf_sid in OFFICIAL_NO_EQUITY_ETF_IDS:
        per_engine_raw = {stk: _pair_stats(etf_3y[etf_sid], raw_3y[stk]) for stk in ACTIVE_10_SIDS}
        per_engine_net = {stk: _pair_stats(etf_3y[etf_sid], net_3y[stk]) for stk in ACTIVE_10_SIDS}
        daily_vals = [v["daily_corr"] for v in per_engine_net.values()]
        weekly_vals = [v["weekly_corr"] for v in per_engine_net.values()]
        correlations["by_etf"][etf_sid] = {
            "vs_live_low_turnover_v1_netted": _pair_stats(etf_3y[etf_sid], live_comp_net),
            "vs_live_low_turnover_v1_raw": _pair_stats(etf_3y[etf_sid], live_comp_raw),
            "vs_csi1000": _pair_stats(etf_3y[etf_sid], bench_s),
            "avg_daily_corr_vs_10_active_engines": round(float(np.mean(daily_vals)), 4),
            "max_abs_daily_corr_vs_10_active_engines": round(float(np.max(np.abs(daily_vals))), 4),
            "avg_weekly_corr_vs_10_active_engines": round(float(np.mean(weekly_vals)), 4),
            "per_active_engine_netted": per_engine_net,
            "per_active_engine_raw": per_engine_raw,
        }

    return {
        "official_performance_csv": official_metrics,
        "correlations_vs_saa_stocks": correlations,
    }


def evaluate_joint_macro_and_caps(
    *,
    as_of_dt: datetime,
    bench_df: pd.DataFrame,
    breadth_df: pd.DataFrame,
    specs: tuple[StrategySpec, ...],
    releases: dict[str, Any],
    cfg: MacroControllerConfig,
    stock_dispersion_cap: float = 0.10,
    etf_cap: float = 0.20,
) -> tuple[MacroRegimeSnapshot, dict[str, Any], dict[str, float]]:
    """Compute causal market_context_v1 regime, applicability map, and per-sleeve effective caps.

    Stock sleeves preserve the strict `stock_dispersion_cap` (10%), while cross-asset ETF
    defense sleeves use their card cap (`etf_cap`, e.g. 20% or 15%) scaled by applicability.
    """
    cutoff_date = pd.Timestamp(as_of_dt.date())
    b_sub = bench_df[bench_df["trade_date"] <= cutoff_date]
    br_sub = breadth_df[breadth_df.index <= cutoff_date]

    adv = br_sub["advances"].to_numpy(dtype=float) if len(br_sub) >= 5 else None
    dec = br_sub["declines"].to_numpy(dtype=float) if len(br_sub) >= 5 else None

    regime = evaluate_macro_regime(
        as_of=as_of_dt,
        benchmark_returns=b_sub["daily_return"].to_numpy(dtype=float),
        benchmark_closes=b_sub["close"].to_numpy(dtype=float),
        advances=adv,
        declines=dec,
        config=cfg,
    )
    archetypes = {s.strategy_id: s.archetype for s in specs}
    evidence_strengths = {s.strategy_id: (1.0 if s.initial_state == "ACTIVE" else 0.35) for s in specs}
    app_map = compute_macro_applicability_map(
        regime=regime,
        releases=releases,
        archetypes=archetypes,
        evidence_strengths=evidence_strengths,
    )

    stock_card_caps = {s.strategy_id: s.card_max_weight for s in specs if s.family_id != ETF_FAMILY_ID}
    etf_card_caps = {s.strategy_id: s.card_max_weight for s in specs if s.family_id == ETF_FAMILY_ID}

    eff_caps = effective_strategy_caps(
        card_max_weights=stock_card_caps,
        applicability_map=app_map,
        dispersion_cap=stock_dispersion_cap,
    )
    if etf_card_caps:
        eff_caps.update(
            effective_strategy_caps(
                card_max_weights=etf_card_caps,
                applicability_map=app_map,
                dispersion_cap=etf_cap,
            )
        )
    return regime, app_map, eff_caps


def run_formal_joint_orchestrator_2026_12_04(
    *,
    returns_df: pd.DataFrame,
    specs: tuple[StrategySpec, ...],
    regime: MacroRegimeSnapshot,
    app_map: dict[str, Any],
    eff_caps: dict[str, float],
    etf_cap: float,
    output_dir: Path,
    tag: str,
    write_top_level: bool = False,
) -> dict[str, Any]:
    """Run FPE's genuine PortfolioEngine orchestrator (validate + optimize + audit + publish)
    for the joint Stock + Official No-Equity ETF pool on 2026-12-04."""
    input_dir = output_dir / f"input_{tag}"
    bundle_dir = input_dir / "short_alpha_run_bundle"
    if input_dir.exists():
        shutil.rmtree(input_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    as_of_iso = "2026-12-04T20:00:00+08:00"
    scenario_id = "joint_stock_netted_etf_10bp"

    # 1) standalone_strategy_daily_pnl.parquet
    long_rows: list[dict[str, Any]] = []
    for dt, row in returns_df.iterrows():
        dt_ts = pd.Timestamp(dt)
        known_ts = pd.Timestamp(f"{dt_ts.strftime('%Y-%m-%d')}T20:00:00+08:00")
        for spec in specs:
            long_rows.append(
                {
                    "strategy_id": spec.strategy_id,
                    "strategy_version": spec.version,
                    "scenario_id": scenario_id,
                    "trade_date": dt_ts,
                    "net_return": float(row[spec.strategy_id]),
                    "known_at": known_ts,
                }
            )
    pd.DataFrame(long_rows).to_parquet(bundle_dir / "standalone_strategy_daily_pnl.parquet", index=False)

    # 2) runtime_specs.json
    specs_payload = {
        "schema_version": "runtime_specs/1.0",
        "specs": {
            spec.strategy_id: {
                "strategy_version": spec.version,
                "family_id": spec.family_id,
                "max_portfolio_weight": spec.card_max_weight,
                "execution_contract": (
                    "saa_etf_target/1.0" if spec.family_id == ETF_FAMILY_ID else "saa_stock_signal/1.0"
                ),
                "card_sha256": hashlib.sha256(
                    f"saa_joint_card:{spec.strategy_id}:{spec.version}:{spec.card_max_weight}".encode()
                ).hexdigest(),
            }
            for spec in specs
        },
    }
    (bundle_dir / "runtime_specs.json").write_text(
        json.dumps(specs_payload, indent=2, sort_keys=True), encoding="utf-8"
    )

    # 3) role_evidence.yaml
    role_evidence_payload = {
        "schema_version": "role_evidence_set/1.0",
        "known_at": as_of_iso,
        "strategies": [
            {
                "strategy_id": spec.strategy_id,
                "eligibility_state": "ELIGIBLE",
                "intended_functions": list(spec.qualified_functions),
                "qualified_functions": list(spec.qualified_functions),
                "implementation_form": "STANDALONE",
                "return_sources": (
                    ["ETF_TARGET_WEIGHT", "official_b96d34e_6y"]
                    if spec.family_id == ETF_FAMILY_ID
                    else ["independent_oos_3y"]
                ),
                "evidence_id": f"saa-joint-{spec.strategy_id}",
                "logic_status": "PASS",
                "empirical_status": "PASS",
                "limits": {
                    "max_role_budget": float(eff_caps[spec.strategy_id]),
                },
            }
            for spec in specs
        ],
    }
    role_evidence_path = input_dir / "role_evidence.yaml"
    write_yaml(role_evidence_path, role_evidence_payload)

    # 4) base_profile.yaml
    base_profile_payload = {
        "schema_version": "runtime_config/2.0",
        "mode": "paper_daily",
        "config_id": f"live_low_turnover_joint_etf_{tag}",
        "run": {"run_id": f"live_low_turnover_joint_etf_{tag}_20261204"},
        "strategies": [
            {
                "strategy_id": spec.strategy_id,
                "version": spec.version,
                "allocation": spec.current_weight,
                "enabled": True,
                "run_state": spec.initial_state,
                "observe_when_zero": True,
                "family_id": spec.family_id,
            }
            for spec in specs
        ],
    }
    base_profile_path = input_dir / "base_profile.yaml"
    write_yaml(base_profile_path, base_profile_payload)

    # 5) policy.yaml: set default_max_strategy_weight = max(0.10, etf_cap) so stock sleeves stay
    #    bound by their <= 0.10 max_role_budget while ETF defense can reach up to etf_cap * applicability.
    policy_payload = make_policy_dict(
        max_total_allocation=regime.max_total_allocation,
        dispersion_cap=max(0.10, float(etf_cap)),
        scenario_id=scenario_id,
        stress_score=regime.stress_score,
    )
    policy_path = input_dir / "policy.yaml"
    write_yaml(policy_path, policy_payload)

    # 6) run_spec.yaml
    runs_dir = output_dir / f"runs_{tag}"
    if runs_dir.exists():
        shutil.rmtree(runs_dir)
    run_spec_payload = {
        "schema_version": "run_spec/2.0",
        "run_id": f"saa_fpe_joint_etf_{tag}_2026_12_04",
        "decision_at": as_of_iso,
        "known_at_cutoff": as_of_iso,
        "valid_from": "2026-12-07",
        "decision_level": "STRATEGY_BUDGET",
        "seed": 20261204,
        "publish_root": str(runs_dir),
        "policy": str(policy_path),
        "inputs": [
            {
                "name": "strategy_returns",
                "kind": "STRATEGY_RETURNS_BUNDLE",
                "provider": "fpe.providers.strategy.short_alpha_bundle",
                "paths": {
                    "bundle": str(bundle_dir),
                    "role_evidence": str(role_evidence_path),
                    "base_profile": str(base_profile_path),
                },
            }
        ],
        "components": {
            "decision_model": {
                "plugin_id": "fpe.decision.strategy_budget",
                "plugin_version": "1.0.0",
            }
        },
    }
    run_spec_path = input_dir / "run_spec.yaml"
    write_yaml(run_spec_path, run_spec_payload)

    engine = PortfolioEngine()
    engine.validate(run_spec_path)
    result = engine.optimize(run_spec_path, publish=True)

    if write_top_level:
        (output_dir / "joint_portfolio_release.json").write_text(
            json.dumps(result.portfolio_release, indent=2, sort_keys=True), encoding="utf-8"
        )
        write_yaml(output_dir / "joint_promotion_candidate.yaml", result.decision_candidate)
        write_yaml(output_dir / "joint_short_alpha_profile.yaml", result.profile)

    allocs_by_id = {
        row["strategy_id"]: float(row["allocation"]) for row in result.portfolio_release["allocations"]
    }
    etf_budget = sum(allocs_by_id.get(sid, 0.0) for sid in OFFICIAL_NO_EQUITY_ETF_IDS)
    stock_budget = sum(allocs_by_id.get(sid, 0.0) for sid in ALL_SIDS)
    selected_etfs = [sid for sid in OFFICIAL_NO_EQUITY_ETF_IDS if allocs_by_id.get(sid, 0.0) > 1e-6]

    specs_map = {s.strategy_id: s for s in specs}
    return {
        "result": result,
        "summary": {
            "tag": tag,
            "etf_card_cap": float(etf_cap),
            "status": result.status,
            "decision_sha256": result.decision_sha256,
            "run_path": str(result.run_path),
            "regime_label": regime.regime_label.value,
            "health_score": round(regime.health_score, 4),
            "stress_score": round(regime.stress_score, 4),
            "macro_max_total_allocation": regime.max_total_allocation,
            "stock_budget": round(stock_budget, 6),
            "etf_budget": round(etf_budget, 6),
            "total_invested_budget": round(stock_budget + etf_budget, 6),
            "cash_ratio": round(float(result.portfolio_release["cash_weight"]), 6),
            "selected_etf_sleeves": selected_etfs,
            "etf_family_exclusivity_verified": len(selected_etfs) <= 1,
            "allocations": [
                {
                    "strategy_id": row["strategy_id"],
                    "asset_class": "ETF_DEFENSE"
                    if row["strategy_id"] in OFFICIAL_NO_EQUITY_ETF_IDS
                    else "STOCK",
                    "family_id": specs_map[row["strategy_id"]].family_id,
                    "allocation": round(float(row["allocation"]), 6),
                    "effective_cap": eff_caps[row["strategy_id"]],
                    "applicability": round(float(app_map[row["strategy_id"]].value), 4),
                    "selected": bool(row["selected"]),
                    "reason": row["reason"],
                }
                for row in sorted(
                    result.portfolio_release["allocations"], key=lambda r: -float(r["allocation"])
                )
            ],
        },
    }


def _solve_walkforward(
    *,
    netted_df: pd.DataFrame,
    strict_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    breadth_df: pd.DataFrame,
    specs: tuple[StrategySpec, ...],
    cfg: MacroControllerConfig,
    output_dir: Path,
    etf_cap: float,
    rebalance_cost_bps: float = 15.0,
    run_prefix: str = "wf",
) -> dict[str, Any]:
    """Strictly causal expanding-window Monthly Walk-Forward (2024-06..2026-12)."""
    sids = tuple(s.strategy_id for s in specs)
    etf_sid_set = set(OFFICIAL_NO_EQUITY_ETF_IDS) & set(sids)
    releases = build_strategy_releases(specs)
    model = StrategyBudgetModel()

    all_dates = netted_df.index
    ym_series = pd.Series(all_dates.to_period("M"), index=all_dates)
    target_months = [m for m in sorted(ym_series.unique()) if str(m) >= "2024-06"]

    prev_weights: dict[str, float] = {s.strategy_id: s.current_weight for s in specs}
    net_daily: list[tuple[pd.Timestamp, float]] = []
    str_daily: list[tuple[pd.Timestamp, float]] = []
    monthly_records: list[dict[str, Any]] = []
    turnovers: list[float] = []

    for m in target_months:
        m_dates = all_dates[ym_series == m]
        prior_dates = all_dates[all_dates < m_dates[0]]
        rebal_date = prior_dates[-1]
        as_of_dt = datetime(rebal_date.year, rebal_date.month, rebal_date.day, 20, 0, tzinfo=SHANGHAI_TZ)

        regime, _, eff_caps = evaluate_joint_macro_and_caps(
            as_of_dt=as_of_dt,
            bench_df=bench_df,
            breadth_df=breadth_df,
            specs=specs,
            releases=releases,
            cfg=cfg,
            stock_dispersion_cap=0.10,
            etf_cap=etf_cap,
        )
        hist = netted_df.loc[prior_dates, list(sids)]
        policy_raw = make_policy_dict(
            max_total_allocation=regime.max_total_allocation,
            dispersion_cap=max(0.10, float(etf_cap)) if etf_sid_set else 0.10,
            stress_score=regime.stress_score,
        )
        compiled = compile_policy(policy_raw)
        metadata: dict[str, StrategyMetadata] = {}
        for spec in specs:
            role = RoleEvidence(
                strategy_id=spec.strategy_id,
                eligibility_state="ELIGIBLE",
                intended_functions=spec.qualified_functions,
                qualified_functions=spec.qualified_functions,
                implementation_form="STANDALONE",
                return_sources=("independent_oos_causal",),
                evidence_id=f"{run_prefix}-{rebal_date.strftime('%Y%m%d')}-{spec.strategy_id}",
                logic_status="PASS",
                empirical_status="PASS",
                limits={"max_role_budget": eff_caps[spec.strategy_id]},
            )
            metadata[spec.strategy_id] = StrategyMetadata(
                strategy_id=spec.strategy_id,
                version=spec.version,
                family_id=spec.family_id,
                max_weight=eff_caps[spec.strategy_id],
                card_sha256="causal",
                current_weight=prev_weights.get(spec.strategy_id, 0.0),
                role=role,
            )
        dataset = StrategyDataset(
            strategy_ids=sids,
            dates=tuple(d.strftime("%Y-%m-%d") for d in hist.index),
            returns=hist.to_numpy(dtype=float),
            metadata=metadata,
            source_hashes={},
            scenario_id=f"{run_prefix}_causal",
        )
        ctx = RunContext(
            run_id=f"{run_prefix}_{m}",
            decision_at=as_of_dt,
            known_at_cutoff=as_of_dt,
            decision_level=DecisionLevel.STRATEGY_BUDGET,
            policy_sha256=compiled.sha256,
            seed=42,
            publish_root=output_dir / f"{run_prefix}_runs",
        )
        inputs = DecisionInputs(
            values={"strategy_returns": ShortAlphaStrategyInputs(dataset=dataset, base_profile={})},
            input_headers={},
        )
        sol = model.optimize(ctx, inputs, compiled)
        new_weights = {row.strategy_id: float(row.allocation) for row in sol.allocations}
        one_way_to = 0.5 * sum(abs(new_weights[s] - prev_weights[s]) for s in sids)
        turnovers.append(one_way_to)
        rebal_drag = one_way_to * (rebalance_cost_bps / 1e4)

        w_vec = np.asarray([new_weights[s] for s in sids], dtype=float)
        oos_net = netted_df.loc[m_dates, list(sids)].to_numpy(dtype=float) @ w_vec
        oos_str = strict_df.loc[m_dates, list(sids)].to_numpy(dtype=float) @ w_vec
        if len(oos_net) > 0:
            oos_net[0] -= rebal_drag
            oos_str[0] -= rebal_drag
        for d, r_n, r_s in zip(m_dates, oos_net, oos_str, strict=True):
            net_daily.append((d, float(r_n)))
            str_daily.append((d, float(r_s)))

        etf_w = sum(new_weights.get(s, 0.0) for s in etf_sid_set)
        stock_w = sum(new_weights.get(s, 0.0) for s in sids if s not in etf_sid_set)
        chosen_etf = [s for s in sorted(etf_sid_set) if new_weights.get(s, 0.0) > 1e-6]
        monthly_records.append(
            {
                "oos_month": str(m),
                "rebalance_date": rebal_date.strftime("%Y-%m-%d"),
                "regime_label": regime.regime_label.value,
                "health_score": round(regime.health_score, 4),
                "stock_weight": round(stock_w, 4),
                "etf_weight": round(etf_w, 4),
                "chosen_etf": chosen_etf[0] if chosen_etf else None,
                "cash_weight": round(float(sol.cash_weight), 4),
                "one_way_turnover": round(one_way_to, 4),
                "oos_month_return_netted": round(float(np.prod(1.0 + oos_net) - 1.0), 6),
                "oos_month_return_strict": round(float(np.prod(1.0 + oos_str) - 1.0), 6),
            }
        )
        prev_weights = new_weights

    net_s = pd.Series(dict(net_daily)).sort_index()
    str_s = pd.Series(dict(str_daily)).sort_index()
    etf_counts: dict[str, int] = {}
    for rec in monthly_records:
        key = rec["chosen_etf"] or "NONE"
        etf_counts[key] = etf_counts.get(key, 0) + 1

    return {
        "netted_series": net_s,
        "strict_series": str_s,
        "diagnostics": {
            "avg_stock_weight": round(float(np.mean([r["stock_weight"] for r in monthly_records])), 4),
            "avg_etf_weight": round(float(np.mean([r["etf_weight"] for r in monthly_records])), 4),
            "avg_total_invested": round(
                float(np.mean([r["stock_weight"] + r["etf_weight"] for r in monthly_records])), 4
            ),
            "avg_cash_weight": round(float(np.mean([r["cash_weight"] for r in monthly_records])), 4),
            "avg_monthly_one_way_turnover": round(float(np.mean(turnovers)), 4),
            "etf_selection_month_counts": etf_counts,
        },
        "monthly_schedule": monthly_records,
    }


def run_unified_execution_dry_run_2026_12_04(
    *,
    joint_summary: dict[str, Any],
    etf_run_dir: Path,
    etf_snapshot_dir: Path,
    rehearsal_targets_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """End-to-end 2026-12-04 Stock + ETF unified execution dry-run calling SAA's
    fail-closed `short_alpha_admission.etf.execution` pipeline."""
    eff_date = "2026-12-04"
    stock_budget = float(joint_summary["stock_budget"])
    etf_budget = float(joint_summary["etf_budget"])
    etf_allocations = {
        row["strategy_id"]: float(row["allocation"])
        for row in joint_summary["allocations"]
        if row["asset_class"] == "ETF_DEFENSE" and float(row["allocation"]) > 1e-6
    }

    # 1) Load official b96d34e ETF targets, Market snapshot, and raw unadjusted 2026-12-04 closes
    etf_targets_df = pd.read_parquet(etf_run_dir / "etf_targets.parquet")
    market = load_market(etf_snapshot_dir)
    fund_daily = pd.read_parquet(etf_snapshot_dir / "fund_daily.parquet")
    fund_daily["trade_date"] = pd.to_datetime(fund_daily["trade_date"], format="%Y%m%d")
    fund_daily["close"] = pd.to_numeric(fund_daily["close"], errors="coerce")
    raw_px_df = fund_daily[fund_daily["trade_date"] <= pd.Timestamp(eff_date)].sort_values("trade_date")
    raw_close_map = (
        raw_px_df.dropna(subset=["close"]).groupby("ts_code")["close"].last().astype(float).to_dict()
    )

    # 2) Scale ETF targets by FPE budget
    scaled = scale_etf_targets_by_budget(
        etf_targets_df,
        etf_allocations,
        effective_date=eff_date,
        cadence="monthly",
    )

    # 3) Project ETF feasibility against real Tushare Market snapshot (ADV20 >= 50M, premium <= 3%, ADV part <= 5%)
    capital_10m = 10_000_000.0
    feasible = project_etf_feasibility(
        scaled,
        market,
        max_adv_participation=0.05,
        min_adv20_cny=50_000_000.0,
        max_premium=0.03,
        capital_base_cny=capital_10m,
        reference_prices=raw_close_map,
        effective_date=eff_date,
    )

    # 4) Unified 100-share board-lot netted delta ETF orders (fresh account: current_etf_holdings=None)
    orders_10m = plan_etf_netted_delta_orders(
        feasible,
        current_etf_holdings=None,
        capital_base_cny=capital_10m,
        reference_prices=raw_close_map,
        lot_size=100,
        effective_date=eff_date,
    )
    orders_1m = plan_etf_netted_delta_orders(
        feasible,
        current_etf_holdings=None,
        capital_base_cny=1_000_000.0,
        reference_prices=raw_close_map,
        lot_size=100,
        effective_date=eff_date,
    )

    # 5) Scale 2026-12-04 207-stock rehearsal book proportionally from live_low_turnover_v1 (0.70 budget)
    #    to FPE's joint stock_budget so stock_invested strictly obeys FPE's stock_budget.
    stock_pt = pd.read_parquet(rehearsal_targets_path).copy()
    live_stock_budget = 0.70
    scale_factor = stock_budget / live_stock_budget
    stock_pt["requested_weight"] = stock_pt["requested_weight"].astype(float) * scale_factor
    stock_pt["feasible_weight"] = stock_pt["feasible_weight"].astype(float) * scale_factor

    # 6) Reconcile unified Stock + ETF + Cash portfolio ledger (verifies sum == 1.0 within 1e-6)
    ledger = combine_stock_and_etf_portfolio_summary(
        stock_pt,
        feasible,
        stock_budget=stock_budget,
        etf_budget=etf_budget,
        tolerance=1e-6,
    )

    def _serialize_df(df: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for _, r in df.iterrows():
            rec: dict[str, Any] = {}
            for k, v in r.items():
                if isinstance(v, pd.Timestamp):
                    rec[k] = v.strftime("%Y-%m-%d") if pd.notna(v) else None
                elif isinstance(v, (np.floating, float)):
                    rec[k] = None if not np.isfinite(float(v)) else round(float(v), 6)
                elif isinstance(v, (np.integer, int)):
                    rec[k] = int(v)
                else:
                    rec[k] = v
            out.append(rec)
        return out

    demo = {
        "as_of": eff_date,
        "fpe_allocations_used": {
            "stock_budget": round(stock_budget, 6),
            "etf_budget": round(etf_budget, 6),
            "unassigned_macro_cash": round(1.0 - stock_budget - etf_budget, 6),
            "etf_strategy_allocations": {k: round(v, 6) for k, v in etf_allocations.items()},
        },
        "etf_sleeve_snapshot": _serialize_df(scaled.sleeve_targets),
        "etf_feasible_targets": {
            "invested_weight": round(feasible.invested_weight, 6),
            "explicit_cash_weight": round(feasible.explicit_cash_weight, 6),
            "fallback_cash_weight": round(feasible.fallback_cash_weight, 6),
            "total_cash_weight": round(feasible.total_cash_weight, 6),
            "blocked_count": feasible.blocked_count,
            "capped_count": feasible.capped_count,
            "rows": _serialize_df(feasible.targets),
        },
        "etf_netted_delta_orders_10m_cny": {
            "capital_base_cny": capital_10m,
            "lot_size": 100,
            "total_order_notional": round(float(orders_10m["order_notional"].sum()), 2),
            "total_rounding_residual_cny": round(float(orders_10m["rounding_residual_notional"].sum()), 2),
            "orders": _serialize_df(orders_10m),
        },
        "etf_netted_delta_orders_1m_cny": {
            "capital_base_cny": 1_000_000.0,
            "lot_size": 100,
            "total_order_notional": round(float(orders_1m["order_notional"].sum()), 2),
            "total_rounding_residual_cny": round(float(orders_1m["rounding_residual_notional"].sum()), 2),
            "orders": _serialize_df(orders_1m),
        },
        "stock_book_scaling": {
            "source_rehearsal_targets": str(rehearsal_targets_path),
            "live_reference_stock_budget": live_stock_budget,
            "fpe_stock_budget": round(stock_budget, 6),
            "scale_factor": round(scale_factor, 6),
            "stock_position_count": int(len(stock_pt)),
            "top_5_stocks": _serialize_df(
                stock_pt.sort_values("feasible_weight", ascending=False).head(5)[
                    ["stock_code", "industry", "feasible_weight", "contributing_strategy_count"]
                ]
            ),
        },
        "combined_portfolio_ledger": ledger,
    }
    (output_dir / "joint_execution_demo_2026_12_04.json").write_text(
        json.dumps(demo, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return demo


def main() -> None:
    default_scratch = Path(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
        "59f5d120-1038-4c1b-85d1-bfb3116fd5a5/scratch"
    )
    default_saa_root = Path("/home/antigravity/yuping322/short-alpha-admission")
    parser = argparse.ArgumentParser(
        description="Run FPE Joint Stock + Official No-Equity ETF Allocation, Walk-Forward & Execution Dry-Run."
    )
    parser.add_argument("--scratch-dir", type=Path, default=default_scratch)
    parser.add_argument("--output-dir", type=Path, default=default_scratch / "fpe_joint_etf")
    parser.add_argument("--etf-run-dir", type=Path, default=default_saa_root / "var/etf_defense/run-20261207")
    parser.add_argument(
        "--etf-snapshot-dir", type=Path, default=default_saa_root / "var/etf_defense/tushare-snapshot"
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load SAA 3Y stock returns, CSI1000 benchmark, market breadth, and official 6Y no-equity ETF PnL
    raw_stock = pd.read_parquet(args.scratch_dir / "master_all_strategies_3y_daily.parquet").sort_index()
    raw_stock.index = pd.to_datetime(raw_stock.index)
    netted_stock = build_realistic_netted_returns(raw_stock)

    etf_daily_6y = load_official_no_equity_etf_pnl(args.etf_run_dir)
    bench = (
        pd.read_parquet(args.scratch_dir / "bench_3y.parquet")
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    bench["trade_date"] = pd.to_datetime(bench["trade_date"])
    breadth_df = compute_daily_market_breadth(args.scratch_dir / "panel_3y_adj.parquet")

    # 2) Verify official 6Y & 3Y no-equity ETF metrics and real correlation vs SAA 10 active stock engines
    etf_verification = compute_etf_verification_and_correlations(
        etf_run_dir=args.etf_run_dir,
        etf_daily_6y=etf_daily_6y,
        stock_raw_3y=raw_stock,
        stock_netted_3y=netted_stock,
        bench_df=bench,
    )

    # Align joint daily return panel strictly on common trading dates (no synthetic fill!)
    common_dates = netted_stock.index.intersection(etf_daily_6y.index).sort_values()
    joint_netted = pd.concat(
        [netted_stock.loc[common_dates, list(ALL_SIDS)], etf_daily_6y.loc[common_dates]],
        axis=1,
    )
    joint_strict = pd.concat(
        [raw_stock.loc[common_dates, list(ALL_SIDS)], etf_daily_6y.loc[common_dates]],
        axis=1,
    )

    cfg = MacroControllerConfig(min_total_allocation=0.56, max_total_allocation=0.90)
    as_of_20261204 = datetime(2026, 12, 4, 20, 0, tzinfo=SHANGHAI_TZ)

    # 3) Formal 2026-12-04 Joint FPE Allocation for cap=20% (primary) and cap=15% (sensitivity)
    formal_results: dict[str, Any] = {}
    for etf_cap, tag, is_primary in ((0.20, "cap20", True), (0.15, "cap15", False)):
        joint_specs = SAA_STRATEGIES + build_etf_specs(etf_cap)
        joint_releases = build_strategy_releases(joint_specs)
        regime, app_map, eff_caps = evaluate_joint_macro_and_caps(
            as_of_dt=as_of_20261204,
            bench_df=bench,
            breadth_df=breadth_df,
            specs=joint_specs,
            releases=joint_releases,
            cfg=cfg,
            stock_dispersion_cap=0.10,
            etf_cap=etf_cap,
        )
        formal_results[tag] = run_formal_joint_orchestrator_2026_12_04(
            returns_df=joint_netted,
            specs=joint_specs,
            regime=regime,
            app_map=app_map,
            eff_caps=eff_caps,
            etf_cap=etf_cap,
            output_dir=args.output_dir,
            tag=tag,
            write_top_level=is_primary,
        )

    # 4) Strictly Causal 3-Year Monthly Rolling Walk-Forward (2024-06 .. 2026-12, 15bp switching cost)
    wf_joint_cap20 = _solve_walkforward(
        netted_df=joint_netted,
        strict_df=joint_strict,
        bench_df=bench,
        breadth_df=breadth_df,
        specs=SAA_STRATEGIES + build_etf_specs(0.20),
        cfg=cfg,
        output_dir=args.output_dir,
        etf_cap=0.20,
        rebalance_cost_bps=15.0,
        run_prefix="wf_joint_cap20",
    )
    wf_joint_cap15 = _solve_walkforward(
        netted_df=joint_netted,
        strict_df=joint_strict,
        bench_df=bench,
        breadth_df=breadth_df,
        specs=SAA_STRATEGIES + build_etf_specs(0.15),
        cfg=cfg,
        output_dir=args.output_dir,
        etf_cap=0.15,
        rebalance_cost_bps=15.0,
        run_prefix="wf_joint_cap15",
    )
    wf_stock_only = _solve_walkforward(
        netted_df=joint_netted[list(ALL_SIDS)],
        strict_df=joint_strict[list(ALL_SIDS)],
        bench_df=bench,
        breadth_df=breadth_df,
        specs=SAA_STRATEGIES,
        cfg=cfg,
        output_dir=args.output_dir,
        etf_cap=0.10,
        rebalance_cost_bps=15.0,
        run_prefix="wf_stock_only",
    )

    wf_dates = wf_joint_cap20["netted_series"].index
    bench_s = bench.set_index("trade_date")["daily_return"].reindex(wf_dates).fillna(0.0).astype(float)
    w_live = np.asarray([SPECS_BY_ID[s].current_weight for s in ALL_SIDS], dtype=float)
    live_net_s = pd.Series(joint_netted.loc[wf_dates, list(ALL_SIDS)].to_numpy() @ w_live, index=wf_dates)
    live_str_s = pd.Series(joint_strict.loc[wf_dates, list(ALL_SIDS)].to_numpy() @ w_live, index=wf_dates)

    bear_h2_mask = wf_dates >= pd.Timestamp("2026-07-01")
    bear_may_mask = wf_dates >= pd.Timestamp("2026-05-01")

    def _compare_block(series_map: dict[str, pd.Series], mask: np.ndarray | None = None) -> dict[str, Any]:
        out = {}
        b_use = bench_s if mask is None else bench_s[mask]
        for label, ser in series_map.items():
            s_use = ser if mask is None else ser[mask]
            out[label] = _portfolio_stats(s_use, None if label == "csi1000_benchmark" else b_use)
        return out

    netted_series_map = {
        "fpe_joint_etf_cap20": wf_joint_cap20["netted_series"],
        "fpe_joint_etf_cap15": wf_joint_cap15["netted_series"],
        "fpe_stock_only_10_plus_3": wf_stock_only["netted_series"],
        "static_live_low_turnover_v1": live_net_s,
        "csi1000_benchmark": bench_s,
    }
    strict_series_map = {
        "fpe_joint_etf_cap20": wf_joint_cap20["strict_series"],
        "fpe_joint_etf_cap15": wf_joint_cap15["strict_series"],
        "fpe_stock_only_10_plus_3": wf_stock_only["strict_series"],
        "static_live_low_turnover_v1": live_str_s,
        "csi1000_benchmark": bench_s,
    }

    summary_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "etf_source_run": str(args.etf_run_dir),
        "etf_scenario_id": ETF_SCENARIO_ID,
        "etf_policy": "NO_EQUITY_ONLY (all-asset equity-bearing ETF rotation excluded)",
        "official_etf_verification": etf_verification,
        "formal_allocation_2026_12_04": {
            "primary_cap20": formal_results["cap20"]["summary"],
            "sensitivity_cap15": formal_results["cap15"]["summary"],
        },
        "monthly_walkforward": {
            "window": {
                "start_date": wf_dates[0].strftime("%Y-%m-%d"),
                "end_date": wf_dates[-1].strftime("%Y-%m-%d"),
                "trading_days": int(len(wf_dates)),
                "rebalance_months": int(len(wf_joint_cap20["monthly_schedule"])),
                "rebalance_cost_bps": 15.0,
            },
            "diagnostics": {
                "fpe_joint_etf_cap20": wf_joint_cap20["diagnostics"],
                "fpe_joint_etf_cap15": wf_joint_cap15["diagnostics"],
                "fpe_stock_only_10_plus_3": wf_stock_only["diagnostics"],
            },
            "full_3y_realistic_netted": _compare_block(netted_series_map),
            "full_3y_strict_raw": _compare_block(strict_series_map),
            "bear_2026_h2_realistic_netted": _compare_block(netted_series_map, bear_h2_mask),
            "bear_2026_h2_strict_raw": _compare_block(strict_series_map, bear_h2_mask),
            "bear_2026_may_dec_realistic_netted": _compare_block(netted_series_map, bear_may_mask),
            "monthly_schedule_cap20": wf_joint_cap20["monthly_schedule"],
        },
    }
    (args.output_dir / "joint_allocation_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5) End-to-end 2026-12-04 Stock + ETF Unified Execution Dry-Run
    rehearsal_targets_path = (
        args.scratch_dir
        / "rehearsal_post_p0/live_10eng_rehearsal/sessions/trade_date=2026-12-04/portfolio_targets.parquet"
    )
    exec_demo = run_unified_execution_dry_run_2026_12_04(
        joint_summary=formal_results["cap20"]["summary"],
        etf_run_dir=args.etf_run_dir,
        etf_snapshot_dir=args.etf_snapshot_dir,
        rehearsal_targets_path=rehearsal_targets_path,
        output_dir=args.output_dir,
    )

    # Concise console report
    print("=== 1. Official b96d34e No-Equity ETF Defense Verification (next_open_monthly_10bp) ===")
    for sid in OFFICIAL_NO_EQUITY_ETF_IDS:
        m6 = etf_verification["official_performance_csv"][sid].get("6y", {})
        m3 = etf_verification["official_performance_csv"][sid].get("3y", {})
        mb = etf_verification["official_performance_csv"][sid].get("2026_may_dec", {})
        c = etf_verification["correlations_vs_saa_stocks"]["by_etf"][sid]
        print(
            f"  {sid:36s} | 6Y: CAGR={m6.get('cagr252', 0):+6.2%}, Sh={m6.get('sharpe', 0):.2f}, MDD={m6.get('max_drawdown', 0):+6.2%} | "
            f"3Y: CAGR={m3.get('cagr252', 0):+6.2%}, Sh={m3.get('sharpe', 0):.2f}, MDD={m3.get('max_drawdown', 0):+6.2%} | "
            f"26May-Dec: {mb.get('total_return', 0):+6.2%}"
        )
        print(
            f"    Corr vs live_10eng: daily={c['vs_live_low_turnover_v1_netted']['daily_corr']:+.4f}, "
            f"weekly={c['vs_live_low_turnover_v1_netted']['weekly_corr']:+.4f}, "
            f"downBeta={c['vs_live_low_turnover_v1_netted']['down_day_beta']:+.4f} | "
            f"Avg daily vs 10 engines={c['avg_daily_corr_vs_10_active_engines']:+.4f}"
        )

    print("\n=== 2. 2026-12-04 Formal Joint FPE Allocation ===")
    for tag in ("cap20", "cap15"):
        s = formal_results[tag]["summary"]
        print(
            f"  [{tag}] Status={s['status']} | Stock={s['stock_budget']:.2%} | ETF={s['etf_budget']:.2%} "
            f"({s['selected_etf_sleeves']}) | Cash={s['cash_ratio']:.2%} | SHA={s['decision_sha256'][:12]}"
        )
        for row in s["allocations"]:
            if row["allocation"] > 1e-6:
                print(
                    f"    {row['strategy_id']:36s} [{row['asset_class']:11s}] | "
                    f"{row['allocation']:7.4%} (cap={row['effective_cap']:6.4%}, app={row['applicability']:.3f})"
                )

    print("\n=== 3. Monthly Rolling Walk-Forward (2024-06..2026-12, Strictly Causal, 15bp Cost) ===")
    print("Full 3Y (Realistic Netted Stock + Official 10bp ETF):")
    for k, v in summary_payload["monthly_walkforward"]["full_3y_realistic_netted"].items():
        print(
            f"  {k:30s} | Tot={v['total_return']:+7.2%} | Ann={v['annualized_return']:+7.2%} | "
            f"Vol={v['annualized_volatility']:6.2%} | Sh={v['sharpe']:+6.2f} | MDD={v['max_drawdown']:+7.2%}"
        )
    print("2026 H2 Bear Crash (2026-07-01..2026-12-04, Realistic Netted):")
    for k, v in summary_payload["monthly_walkforward"]["bear_2026_h2_realistic_netted"].items():
        print(
            f"  {k:30s} | Tot={v['total_return']:+7.2%} | Vol={v['annualized_volatility']:6.2%} | "
            f"MDD={v['max_drawdown']:+7.2%}"
        )
    print(
        "Diagnostics (cap20):", summary_payload["monthly_walkforward"]["diagnostics"]["fpe_joint_etf_cap20"]
    )

    print("\n=== 4. 2026-12-04 Unified Stock + ETF Execution Dry-Run ===")
    led = exec_demo["combined_portfolio_ledger"]
    print(
        f"  Ledger Balanced={led['ledger_balanced']} | StockInv={led['stock_invested']:.4%} "
        f"({led['stock_position_count']} stocks) | ETFInv={led['etf_invested']:.4%} "
        f"({led['etf_position_count']} ETFs) | TotalCash={led['total_cash']:.4%} | Sum={led['total_weight']:.6f}"
    )
    print("  Cash Decomposition:", led["cash_decomposition"])
    print("  ETF 100-Share Orders (10M CNY):")
    for o in exec_demo["etf_netted_delta_orders_10m_cny"]["orders"]:
        print(
            f"    {o['security_code']} | {o['action']:13s} | tgtW={o['target_weight']:7.4%} | "
            f"px={o['reference_price']:7.3f} | sh={o['order_shares']:8.0f} | notional={o['order_notional']:10.2f} CNY"
        )


if __name__ == "__main__":
    main()
