from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest

from fpe import api, spi
from fpe.core.contracts.alpha import AlphaRow, Horizon
from fpe.core.contracts.cost import CostModelSnapshot, SymbolCostParams
from fpe.core.contracts.execution import ExecutionEvent, ExecutionEventType
from fpe.core.contracts.portfolio import Holding, PendingOrder, PortfolioState
from fpe.core.contracts.restrictions import SymbolRestriction, TradingRestrictions
from fpe.core.contracts.risk import RiskModelSnapshot
from fpe.core.contracts.strategy import ApprovedBounds
from fpe.core.errors import ContractError


class _DummySolverBackend:
    backend_id = "dummy.clarabel"
    supports_power_cone = True
    supports_integer = False

    def solve(self, problem: spi.CanonicalProblem, config: Any) -> dict[str, Any]:
        return {"problem_id": problem.problem_id, "status": "optimal"}


class _DummyOutputAdapter:
    adapter_id = "dummy.qmt"
    supported_levels = frozenset({"STOCK_TARGET"})

    def emit(
        self,
        release: Mapping[str, Any],
        bundle_dir: Path,
        config: Mapping[str, Any],
    ) -> spi.EmittedArtifacts:
        return spi.EmittedArtifacts(adapter_id=self.adapter_id)


class _DummyRunStore:
    store_id = "dummy.s3"

    def publish_atomic(self, run_id: str, staging_dir: Path) -> str:
        return f"s3://bucket/{run_id}"

    def read_bundle(self, run_id: str) -> Mapping[str, Any]:
        return {"run_id": run_id}


def test_spi_protocols_and_discovery_groups_exposed() -> None:
    assert api.spi is spi
    assert isinstance(_DummySolverBackend(), spi.SolverBackend)
    assert isinstance(_DummyOutputAdapter(), spi.OutputAdapter)
    assert isinstance(_DummyRunStore(), spi.RunStore)
    assert set(spi.ENTRY_POINT_GROUPS) == {"providers", "models", "solvers", "adapters", "stores"}
    for kind in spi.ENTRY_POINT_GROUPS:
        assert isinstance(spi.discover_plugins(kind), dict)
    with pytest.raises(ValueError, match="unsupported plugin kind"):
        spi.discover_plugins("unknown")


def test_v2_additive_contract_fields_backward_compatible() -> None:
    now = datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc)

    # AlphaRow: continuous horizon_trading_days + extensions
    row_default = AlphaRow(
        strategy_id="s1",
        strategy_version="1.0",
        model_sha256="abc",
        symbol="600519.SH",
        horizon=Horizon.D5,
        expected_return=0.01,
        forecast_std=0.02,
        confidence=0.8,
        decay_half_life_days=3.0,
        max_position_weight=0.1,
        max_adv_fraction=0.05,
        as_of=now,
        known_at=now,
    )
    assert row_default.effective_horizon_days == 5.0

    row_custom = AlphaRow(
        strategy_id="s1",
        strategy_version="1.0",
        model_sha256="abc",
        symbol="600519.SH",
        horizon=Horizon.D1,
        expected_return=0.003,
        forecast_std=0.01,
        confidence=0.9,
        decay_half_life_days=1.5,
        max_position_weight=0.1,
        max_adv_fraction=0.05,
        as_of=now,
        known_at=now,
        horizon_trading_days=2.5,
        extensions={"source_repo": "analysis_v2"},
    )
    assert row_custom.effective_horizon_days == 2.5
    assert row_custom.extensions["source_repo"] == "analysis_v2"

    # Holding: short opt-in + multi-currency + multiplier
    with pytest.raises(ContractError):
        Holding("IF2612", -1.0, 0.0, 4000.0)
    short_fut = Holding(
        "IF2612",
        -2.0,
        0.0,
        4000.0,
        asset_class="FUTURE",
        currency="CNY",
        multiplier=300.0,
        allow_short=True,
    )
    assert short_fut.quantity == -2.0 and short_fut.multiplier == 300.0

    ps = PortfolioState(
        as_of=now,
        known_at=now,
        nav=10_000_000.0,
        cash=2_000_000.0,
        account_id="prod_csi500_01",
        base_currency="CNY",
        pending_orders=(PendingOrder("000001.SZ", "BUY", 1000.0, order_id="ord-1", reference_price=15.0),),
    )
    assert ps.account_id == "prod_csi500_01"
    assert ps.effective_weight("000001.SZ") == pytest.approx(0.0015)

    # CostModelSnapshot: 3/2 power-cone exponent + buy_tax_rate + borrow_rate_bps
    params = SymbolCostParams(
        spread_bps=5.0,
        impact_coefficient=0.1,
        daily_volatility=0.02,
        adv_currency=1e8,
        impact_exponent=1.5,
        borrow_rate_bps=80.0,
        min_commission=5.0,
    )
    cost = CostModelSnapshot(
        as_of=now,
        known_at=now,
        commission_rate=0.0002,
        sell_tax_rate=0.0005,
        buy_tax_rate=0.001,
        per_symbol={"0700.HK": params},
    )
    assert cost.buy_tax_rate == 0.001
    assert cost.params_for("0700.HK").impact_exponent == 1.5

    # TradingRestrictions + RiskModelSnapshot + ExecutionEvent + ApprovedBounds
    restr = TradingRestrictions(
        as_of=now,
        known_at=now,
        min_net=-0.2,
        per_symbol={"000001.SZ": SymbolRestriction("000001.SZ", short_allowed=True, lot_size=100.0)},
    )
    assert restr.min_net == -0.2
    assert restr.for_symbol("000001.SZ").lot_size == 100.0

    risk = RiskModelSnapshot(
        as_of=now,
        known_at=now,
        symbols=("A", "B"),
        factor_names=("size", "bank"),
        factor_categories=("style", "industry"),
        exposures=np.zeros((2, 2)),
        factor_covariance=np.eye(2) * 0.01,
        specific_variance=np.array([0.04, 0.04]),
    )
    assert risk.factor_categories == ("style", "industry")

    ev = ExecutionEvent(
        event_id="e1",
        order_id="o1",
        portfolio_release_id="r1",
        symbol="600519.SH",
        side="BUY",
        event_type=ExecutionEventType.FILLED,
        quantity=100.0,
        price=1502.0,
        timestamp=now,
        account_id="prod_csi500_01",
        arrival_price=1500.0,
        fees=30.0,
        currency="CNY",
    )
    assert ev.arrival_price == 1500.0 and ev.fees == 30.0

    bounds = ApprovedBounds(max_gross_capacity=5e8, base_currency="USD")
    assert bounds.max_gross_capacity == 5e8 and bounds.base_currency == "USD"


def test_yaml_providers_round_trip_v2_fields(tmp_path: Path) -> None:
    from fpe.core.provider_base import InputRef
    from fpe.live.providers.portfolio_state import PortfolioStateProvider, load_portfolio_state
    from fpe.live.providers.strategy_release import (
        StrategyReleaseProvider,
        load_strategy_release_set,
    )

    ps_file = tmp_path / "portfolio_v2.yaml"
    ps_file.write_text(
        """schema_version: portfolio_state/2.0
as_of: "2026-06-01T09:30:00+08:00"
known_at: "2026-06-01T09:30:00+08:00"
nav: 10000000.0
cash: 5000000.0
account_id: futures_01
base_currency: USD
mark_prices:
  "000001.SZ": 12.5
holdings:
  - symbol: IF2606
    quantity: -1.0
    sellable_quantity: 0.0
    price: 4000.0
    asset_class: FUTURES
    currency: CNY
    multiplier: 300.0
    allow_short: true
pending_orders:
  - symbol: "000001.SZ"
    side: BUY
    remaining_quantity: 1000.0
    order_id: ord_42
    reference_price: 12.4
extensions:
  broker: sim
""",
        encoding="utf-8",
    )
    ps = load_portfolio_state(ps_file)
    assert ps.account_id == "futures_01"
    assert ps.base_currency == "USD"
    assert ps.mark_prices["000001.SZ"] == 12.5
    assert ps.holdings["IF2606"].multiplier == 300.0
    assert ps.holdings["IF2606"].allow_short is True
    assert ps.pending_orders[0].order_id == "ord_42"
    assert ps.pending_orders[0].reference_price == 12.4
    assert ps.extensions["broker"] == "sim"
    ps_hdr = PortfolioStateProvider().header(
        InputRef(
            name="ps",
            kind="portfolio_state",
            provider_id="fpe.providers.portfolio.state",
            paths={"primary": ps_file},
        ),
        None,
        None,  # type: ignore[arg-type]
    )
    assert ps_hdr.schema_version == "portfolio_state/2.0"

    sr_file = tmp_path / "strategy_release_v2.yaml"
    sr_file.write_text(
        """schema_version: strategy_release/2.0
source_id: gov_v2
source_version: "2.0"
known_at: "2026-06-01T09:00:00+08:00"
releases:
  - strategy_id: strat_global
    strategy_version: "2.1.0"
    model_sha256: "deadbeef"
    approval_state: ACTIVE
    approved_at: "2026-05-01T00:00:00+08:00"
    approved_horizons: ["5D"]
    qualified_functions: ["alpha"]
    implementation_form: "systematic"
    approved_bounds:
      max_portfolio_weight: 0.4
      max_gross_capacity: 50000000.0
      base_currency: USD
""",
        encoding="utf-8",
    )
    sr = load_strategy_release_set(sr_file)
    assert sr.schema_version == "strategy_release/2.0"
    bounds = sr.releases["strat_global"].approved_bounds
    assert bounds.max_gross_capacity == 50_000_000.0
    assert bounds.base_currency == "USD"
    sr_hdr = StrategyReleaseProvider().header(
        InputRef(
            name="sr",
            kind="strategy_release",
            provider_id="fpe.providers.strategy.strategy_release",
            paths={"primary": sr_file},
        ),
        None,
        None,  # type: ignore[arg-type]
    )
    assert sr_hdr.schema_version == "strategy_release/2.0"


def test_remaining_providers_round_trip_v2_fields(tmp_path: Path) -> None:
    import json

    import pandas as pd

    from fpe.core.provider_base import InputRef
    from fpe.live.providers.alpha_parquet import load_alpha_rows
    from fpe.live.providers.cost_linear import CostModelProvider, load_cost_model
    from fpe.live.providers.restrictions import TradingRestrictionsProvider, load_trading_restrictions
    from fpe.live.providers.risk_factor import RiskModelProvider, load_risk_model

    cost_file = tmp_path / "cost_v2.yaml"
    cost_file.write_text(
        """schema_version: cost_model/2.0
as_of: "2026-06-01T09:30:00+08:00"
known_at: "2026-06-01T09:30:00+08:00"
commission_rate: 0.0003
sell_tax_rate: 0.0005
buy_tax_rate: 0.0001
per_symbol:
  - symbol: "000001.SZ"
    spread_bps: 5.0
    impact_coefficient: 0.1
    daily_volatility: 0.02
    adv_currency: 100000000.0
    impact_exponent: 1.5
    borrow_rate_bps: 25.0
    min_commission: 5.0
extensions:
  venue: SZSE
""",
        encoding="utf-8",
    )
    cm = load_cost_model(cost_file)
    assert cm.buy_tax_rate == 0.0001
    assert cm.per_symbol["000001.SZ"].impact_exponent == 1.5
    assert cm.per_symbol["000001.SZ"].borrow_rate_bps == 25.0
    assert cm.per_symbol["000001.SZ"].min_commission == 5.0
    assert cm.extensions["venue"] == "SZSE"
    assert (
        CostModelProvider()
        .header(
            InputRef(
                name="cm",
                kind="cost_model",
                provider_id="fpe.providers.cost.linear_model",
                paths={"primary": cost_file},
            ),
            None,  # type: ignore[arg-type]
            None,
        )
        .schema_version
        == "cost_model/2.0"
    )

    rest_file = tmp_path / "restrictions_v2.yaml"
    rest_file.write_text(
        """schema_version: trading_restrictions/2.0
as_of: "2026-06-01T09:30:00+08:00"
known_at: "2026-06-01T09:30:00+08:00"
account:
  max_gross: 1.5
  max_net: 1.0
  min_net: -0.2
per_symbol:
  - symbol: "000001.SZ"
    short_allowed: true
    borrow_rate_annual: 0.03
    lot_size: 100.0
    min_trade_notional: 5000.0
extensions:
  desk: cn_eq
""",
        encoding="utf-8",
    )
    tr = load_trading_restrictions(rest_file)
    assert tr.min_net == -0.2
    assert tr.per_symbol["000001.SZ"].short_allowed is True
    assert tr.per_symbol["000001.SZ"].lot_size == 100.0
    assert tr.per_symbol["000001.SZ"].min_trade_notional == 5000.0
    assert (
        TradingRestrictionsProvider()
        .header(
            InputRef(
                name="tr",
                kind="trading_restrictions",
                provider_id="fpe.providers.restrictions.loader",
                paths={"primary": rest_file},
            ),
            None,  # type: ignore[arg-type]
            None,
        )
        .schema_version
        == "trading_restrictions/2.0"
    )

    risk_file = tmp_path / "risk_v2.json"
    risk_file.write_text(
        json.dumps(
            {
                "schema_version": "risk_model/2.0",
                "as_of": "2026-06-01T09:30:00+08:00",
                "known_at": "2026-06-01T09:30:00+08:00",
                "symbols": ["A", "B"],
                "factor_names": ["size", "bank"],
                "factor_categories": ["style", "industry"],
                "exposures": [[0.1, 1.0], [-0.1, 0.0]],
                "factor_covariance": [[0.01, 0.0], [0.0, 0.02]],
                "specific_variance": [0.04, 0.04],
                "extensions": {"vendor": "cne6"},
            }
        ),
        encoding="utf-8",
    )
    rm = load_risk_model(risk_file)
    assert rm.factor_categories == ("style", "industry")
    assert rm.extensions["vendor"] == "cne6"
    assert (
        RiskModelProvider()
        .header(
            InputRef(
                name="rm",
                kind="risk_model",
                provider_id="fpe.providers.risk.factor_model",
                paths={"primary": risk_file},
            ),
            None,  # type: ignore[arg-type]
            None,
        )
        .schema_version
        == "risk_model/2.0"
    )

    alpha_pq = tmp_path / "alpha_v2.parquet"
    now = datetime(2026, 6, 1, 9, 30, tzinfo=timezone.utc)
    pd.DataFrame(
        [
            {
                "strategy_id": "s1",
                "strategy_version": "2.0",
                "model_sha256": "abc",
                "symbol": "000001.SZ",
                "horizon": "5D",
                "expected_return": 0.01,
                "forecast_std": 0.02,
                "confidence": 0.8,
                "decay_half_life_days": 5.0,
                "max_position_weight": 0.1,
                "max_adv_fraction": 0.05,
                "as_of": now,
                "known_at": now,
                "horizon_trading_days": 3.5,
            }
        ]
    ).to_parquet(alpha_pq)
    rows = load_alpha_rows(alpha_pq, known_at_cutoff=now)
    assert rows[0].effective_horizon_days == 3.5


def test_phase2_spi_registry_v2_and_cvxpy_backend() -> None:
    from fpe.core.contracts import DecisionLevel
    from fpe.core.policy import StockTargetPolicy, StockTargetSolverPolicy
    from fpe.core.registry import CapabilityManifest, CapabilityRegistry
    from fpe.core.solver_tuning import recommended_solver_config
    from fpe.live.solver import (
        CvxpyStockTargetBackend,
        StockTargetProblemData,
    )
    from fpe.spi import CanonicalProblem, SolverBackend

    reg = CapabilityRegistry()
    m = CapabilityManifest(
        plugin_id="ext.demo.model",
        plugin_version="2.0.0",
        spi_version="2.0",
        capability="stock_target",
        deterministic=True,
        decision_level=DecisionLevel.STOCK_TARGET,
    )
    reg.register(m, lambda: object())
    assert reg.resolve(DecisionLevel.STOCK_TARGET, "ext.demo.model", "2.0.0")[0] == m
    assert reg.load_entry_points("models") == 0

    backend = CvxpyStockTargetBackend()
    assert isinstance(backend, SolverBackend)
    prob = CanonicalProblem(
        problem_id="p1",
        problem_type="stock_target_qp",
        data=StockTargetProblemData(
            symbols=tuple(f"S{i}" for i in range(5)),
            alpha=np.full(5, 0.01),
            composite_variance=np.full(5, 0.0004),
            current=np.zeros(5),
            sellable=np.zeros(5),
            caps=np.full(5, 0.5),
            participation_cap=np.full(5, 0.5),
            buy_allowed=np.ones(5, dtype=bool),
            sell_allowed=np.ones(5, dtype=bool),
            exposures=np.zeros((5, 2)),
            factor_covariance=np.eye(2) * 0.01,
            specific_variance=np.full(5, 0.04),
            linear_cost=np.full(5, 0.0005),
            sell_tax=0.001,
            quad_cost=np.full(5, 0.0002),
            max_total_allocation=1.0,
            max_turnover=1.0,
        ),
    )
    policy = StockTargetPolicy(
        schema_version="stock_target_policy/1.0",
        decision_level=DecisionLevel.STOCK_TARGET,
        decision_horizon_days=5,
        risk_aversion=1.0,
        uncertainty_penalty=1.0,
        turnover_penalty=0.0,
        correlation_inflation=1.0,
        min_cash=0.0,
        default_max_position_weight=0.5,
        horizon_merge_mode="single",
        solver=StockTargetSolverPolicy(backend="CLARABEL", max_iterations=200),
    )
    res = backend.solve(prob, policy)
    assert res.status in ("optimal", "optimal_inaccurate")

    assert recommended_solver_config(100)["backend"] == "OSQP"
    assert recommended_solver_config(1000)["backend"] == "CLARABEL"
