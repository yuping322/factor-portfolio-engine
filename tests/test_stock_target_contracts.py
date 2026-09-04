from __future__ import annotations

from datetime import datetime

import pytest

from fpe.kernel.contracts import (
    CostModelSnapshot,
    Holding,
    PendingOrder,
    PortfolioState,
    RiskModelSnapshot,
    SymbolCostParams,
    SymbolRestriction,
    TradingRestrictions,
)
from fpe.kernel.errors import ContractError


def _dt(text: str) -> datetime:
    return datetime.fromisoformat(text)


def test_holding_rejects_sellable_greater_than_quantity() -> None:
    with pytest.raises(ContractError):
        Holding(symbol="a", quantity=10.0, sellable_quantity=20.0, price=1.0)


def test_portfolio_state_effective_weight_includes_pending_orders() -> None:
    state = PortfolioState(
        as_of=_dt("2026-09-01T00:00:00+00:00"),
        known_at=_dt("2026-09-01T00:00:00+00:00"),
        nav=1000.0,
        cash=500.0,
        holdings={"a": Holding(symbol="a", quantity=100.0, sellable_quantity=100.0, price=1.0)},
        pending_orders=(PendingOrder(symbol="a", side="BUY", remaining_quantity=50.0),),
    )
    assert state.actual_weight("a") == pytest.approx(0.1)
    assert state.effective_weight("a") == pytest.approx(0.15)  # (100+50)*1/1000


def test_portfolio_state_frozen_weight_is_unsellable_portion() -> None:
    state = PortfolioState(
        as_of=_dt("2026-09-01T00:00:00+00:00"),
        known_at=_dt("2026-09-01T00:00:00+00:00"),
        nav=1000.0,
        cash=500.0,
        holdings={"a": Holding(symbol="a", quantity=100.0, sellable_quantity=40.0, price=1.0)},
    )
    assert state.sellable_weight("a") == pytest.approx(0.04)
    assert state.frozen_weight("a") == pytest.approx(0.06)


def test_portfolio_state_zero_nav_rejected() -> None:
    with pytest.raises(ContractError):
        PortfolioState(
            as_of=_dt("2026-09-01T00:00:00+00:00"),
            known_at=_dt("2026-09-01T00:00:00+00:00"),
            nav=0.0,
            cash=0.0,
        )


def test_risk_model_shape_mismatch_rejected() -> None:
    with pytest.raises(ContractError):
        RiskModelSnapshot(
            as_of=_dt("2026-09-01T00:00:00+00:00"),
            known_at=_dt("2026-09-01T00:00:00+00:00"),
            symbols=("a", "b"),
            factor_names=("f1",),
            exposures=[[1.0], [1.0], [1.0]],  # wrong shape: 3 rows for 2 symbols
            factor_covariance=[[1.0]],
            specific_variance=[0.1, 0.1],
        )


def test_risk_model_coverage_ratio() -> None:
    model = RiskModelSnapshot(
        as_of=_dt("2026-09-01T00:00:00+00:00"),
        known_at=_dt("2026-09-01T00:00:00+00:00"),
        symbols=("a", "b", "c"),
        factor_names=("f1",),
        exposures=[[1.0], [1.0], [1.0]],
        factor_covariance=[[1.0]],
        specific_variance=[0.1, 0.1, 0.1],
        covered_symbols=("a", "b"),
    )
    assert model.coverage_ratio == pytest.approx(2 / 3)
    assert model.index_of("c") == 2
    assert model.index_of("nope") is None


def test_cost_model_params_for_falls_back_to_default() -> None:
    default = SymbolCostParams(
        spread_bps=5.0, impact_coefficient=0.1, daily_volatility=0.02, adv_currency=1e6
    )
    model = CostModelSnapshot(
        as_of=_dt("2026-09-01T00:00:00+00:00"),
        known_at=_dt("2026-09-01T00:00:00+00:00"),
        commission_rate=0.0003,
        sell_tax_rate=0.001,
        default_params=default,
    )
    assert model.params_for("anything") is default


def test_cost_model_params_for_raises_without_default_or_entry() -> None:
    model = CostModelSnapshot(
        as_of=_dt("2026-09-01T00:00:00+00:00"),
        known_at=_dt("2026-09-01T00:00:00+00:00"),
        commission_rate=0.0,
        sell_tax_rate=0.0,
    )
    with pytest.raises(ContractError):
        model.params_for("a")


def test_trading_restrictions_buy_sell_allowed_flags() -> None:
    restriction = SymbolRestriction(symbol="a", no_buy=True, halted=False)
    assert not restriction.buy_allowed
    assert restriction.sell_allowed
    halted = SymbolRestriction(symbol="b", halted=True)
    assert not halted.buy_allowed
    assert not halted.sell_allowed


def test_trading_restrictions_for_symbol_defaults_to_unrestricted() -> None:
    restrictions = TradingRestrictions(
        as_of=_dt("2026-09-01T00:00:00+00:00"), known_at=_dt("2026-09-01T00:00:00+00:00")
    )
    default = restrictions.for_symbol("anything")
    assert default.buy_allowed and default.sell_allowed
