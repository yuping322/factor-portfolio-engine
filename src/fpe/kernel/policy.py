from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from fpe.kernel.contracts import DecisionLevel
from fpe.kernel.errors import PolicyError
from fpe.kernel.hashing import sha256_json


@dataclass(frozen=True)
class SolverPolicy:
    method: str = "SLSQP"
    max_iterations: int = 1000
    tolerance: float = 1e-10


@dataclass(frozen=True)
class StrategyBudgetPolicy:
    schema_version: str
    decision_level: DecisionLevel
    return_column: str
    scenario_id: str | None
    annualization: int
    risk_aversion: float
    tail_aversion: float
    weight_change_penalty: float
    uncertainty_penalty: float
    covariance_shrinkage: float
    cvar_alpha: float
    max_total_allocation: float
    min_cash: float
    default_max_strategy_weight: float
    role_min_allocations: Mapping[str, float] = field(default_factory=dict)
    role_max_allocations: Mapping[str, float] = field(default_factory=dict)
    max_family_combinations: int = 256
    max_versions_per_family: int = 4
    selection_epsilon: float = 1e-6
    solver: SolverPolicy = field(default_factory=SolverPolicy)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)
    sha256: str = ""


def compile_strategy_budget_policy(raw: Mapping[str, Any]) -> StrategyBudgetPolicy:
    if str(raw.get("schema_version")) != "portfolio_policy/1.0":
        raise PolicyError("unsupported policy schema; expected portfolio_policy/1.0")
    try:
        decision_level = DecisionLevel(str(raw.get("decision_level")))
    except ValueError as exc:
        raise PolicyError("decision_level must be STRATEGY_BUDGET or STOCK_TARGET") from exc
    if decision_level is not DecisionLevel.STRATEGY_BUDGET:
        raise PolicyError("this compiler only supports STRATEGY_BUDGET")

    objective = dict(raw.get("objective") or {})
    constraints = dict(raw.get("constraints") or {})
    family = dict(raw.get("family_selection") or {})
    solver_raw = dict(raw.get("solver") or {})
    min_cash = float(constraints.get("min_cash", 0.0))
    max_total = float(constraints.get("max_total_allocation", 1.0 - min_cash))
    if abs(max_total - (1.0 - min_cash)) > 1e-9:
        raise PolicyError("max_total_allocation must equal 1 - min_cash")
    role_floors = {
        str(k): float(v) for k, v in dict(constraints.get("role_min_allocations") or {}).items()
    }
    role_caps = {str(k): float(v) for k, v in dict(constraints.get("role_max_allocations") or {}).items()}
    allowed_roles = {"RETURN", "PROTECTION", "DIVERSIFICATION", "EXECUTION"}
    invalid_roles = sorted((set(role_floors) | set(role_caps)) - allowed_roles)
    if invalid_roles:
        raise PolicyError(f"unsupported economic functions in role constraints: {invalid_roles}")
    values = {
        "annualization": int(raw.get("annualization", 252)),
        "risk_aversion": float(objective.get("risk_aversion", 4.0)),
        "tail_aversion": float(objective.get("tail_aversion", 1.0)),
        "weight_change_penalty": float(objective.get("weight_change_penalty", 0.0)),
        "uncertainty_penalty": float(objective.get("uncertainty_penalty", 1.645)),
        "covariance_shrinkage": float(objective.get("covariance_shrinkage", 0.25)),
        "cvar_alpha": float(objective.get("cvar_alpha", 0.95)),
        "max_total_allocation": max_total,
        "min_cash": min_cash,
        "default_max_strategy_weight": float(constraints.get("default_max_strategy_weight", 0.10)),
        "max_family_combinations": int(family.get("max_combinations", 256)),
        "max_versions_per_family": int(family.get("max_versions_per_family", 4)),
        "selection_epsilon": float(raw.get("selection_epsilon", 1e-6)),
    }
    if values["annualization"] <= 0:
        raise PolicyError("annualization must be positive")
    for name in ("risk_aversion", "tail_aversion", "weight_change_penalty", "uncertainty_penalty"):
        if values[name] < 0:
            raise PolicyError(f"{name} must be non-negative")
    if not 0 <= values["covariance_shrinkage"] <= 1:
        raise PolicyError("covariance_shrinkage must be in [0, 1]")
    if not 0.5 < values["cvar_alpha"] < 1:
        raise PolicyError("cvar_alpha must be in (0.5, 1)")
    for name in ("max_total_allocation", "min_cash", "default_max_strategy_weight", "selection_epsilon"):
        if not 0 <= values[name] <= 1:
            raise PolicyError(f"{name} must be in [0, 1]")
    if values["max_family_combinations"] <= 0 or values["max_versions_per_family"] <= 0:
        raise PolicyError("family selection limits must be positive")
    if any(cap < 0 or cap > 1 for cap in role_caps.values()):
        raise PolicyError("role_max_allocations values must be in [0, 1]")
    if any(floor < 0 or floor > 1 for floor in role_floors.values()):
        raise PolicyError("role_min_allocations values must be in [0, 1]")
    for role, floor in role_floors.items():
        if floor > role_caps.get(role, 1.0):
            raise PolicyError(f"role allocation floor exceeds cap for {role}")

    normalized = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": decision_level.value,
        "return_column": str(raw.get("return_column", "net_return")),
        "scenario_id": raw.get("scenario_id"),
        **values,
        "role_max_allocations": role_caps,
        "role_min_allocations": role_floors,
        "solver": {
            "method": str(solver_raw.get("method", "SLSQP")),
            "max_iterations": int(solver_raw.get("max_iterations", 1000)),
            "tolerance": float(solver_raw.get("tolerance", 1e-10)),
        },
    }
    if normalized["solver"]["method"] != "SLSQP":
        raise PolicyError("the MVP supports only the SLSQP solver adapter")
    return StrategyBudgetPolicy(
        schema_version="portfolio_policy/1.0",
        decision_level=decision_level,
        return_column=normalized["return_column"],
        scenario_id=str(normalized["scenario_id"]) if normalized["scenario_id"] is not None else None,
        annualization=values["annualization"],
        risk_aversion=values["risk_aversion"],
        tail_aversion=values["tail_aversion"],
        weight_change_penalty=values["weight_change_penalty"],
        uncertainty_penalty=values["uncertainty_penalty"],
        covariance_shrinkage=values["covariance_shrinkage"],
        cvar_alpha=values["cvar_alpha"],
        max_total_allocation=values["max_total_allocation"],
        min_cash=values["min_cash"],
        default_max_strategy_weight=values["default_max_strategy_weight"],
        role_min_allocations=role_floors,
        role_max_allocations=role_caps,
        max_family_combinations=values["max_family_combinations"],
        max_versions_per_family=values["max_versions_per_family"],
        selection_epsilon=values["selection_epsilon"],
        solver=SolverPolicy(**normalized["solver"]),
        raw=normalized,
        sha256=sha256_json(normalized),
    )
