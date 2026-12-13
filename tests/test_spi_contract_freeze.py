from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest

from fpe import api, spi
from fpe.kernel.contracts.alpha import AlphaRow, Horizon
from fpe.kernel.contracts.cost import CostModelSnapshot, SymbolCostParams
from fpe.kernel.contracts.execution import ExecutionEvent, ExecutionEventType
from fpe.kernel.contracts.portfolio import Holding, PendingOrder, PortfolioState
from fpe.kernel.contracts.restrictions import SymbolRestriction, TradingRestrictions
from fpe.kernel.contracts.risk import RiskModelSnapshot
from fpe.kernel.contracts.strategy import ApprovedBounds
from fpe.kernel.errors import ContractError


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
    from fpe.providers.base import InputRef
    from fpe.providers.portfolio.state import PortfolioStateProvider, load_portfolio_state
    from fpe.providers.strategy.strategy_release import (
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
        InputRef(name="ps", kind="portfolio_state", provider_id="fpe.providers.portfolio.state", paths={"primary": ps_file}), None, None  # type: ignore[arg-type]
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
        InputRef(name="sr", kind="strategy_release", provider_id="fpe.providers.strategy.strategy_release", paths={"primary": sr_file}), None, None  # type: ignore[arg-type]
    )
    assert sr_hdr.schema_version == "strategy_release/2.0"
