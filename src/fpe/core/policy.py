from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from fpe.core.contracts import DecisionLevel, RunStatus, Severity
from fpe.core.diagnostics import DiagnosticSeverityOverrides, compile_severity_overrides
from fpe.core.errors import PolicyError
from fpe.core.hashing import sha256_json
from fpe.core.numerics import is_bool_like, require_finite_float, require_strict_bool, require_strict_int

# --------------------------------------------------------------------------
# Common policy sections (W-P0-4): every decision level shares these.
# --------------------------------------------------------------------------

_ALLOWED_FALLBACK_OBJECTIVES = frozenset(
    {"PRIMARY", "MINIMIZE_DEVIATION_FROM_CURRENT", "RISK_REDUCING_ONLY_TRADES", "CASH"}
)

# Each tightening override key has a fixed allowed direction: "min_1" means the
# multiplier must be >= 1 (it can only increase a penalty), "max_1" means it must
# be <= 1 (it can only shrink an allowance). This is what makes "the ladder may
# only tighten, never relax a hard constraint" a compile-time-enforced property
# instead of a code-review convention (W-X-3).
_TIGHTEN_DIRECTION: Mapping[str, str] = {
    "risk_aversion_multiplier": "min_1",
    "tail_aversion_multiplier": "min_1",
    "uncertainty_penalty_multiplier": "min_1",
    "weight_change_penalty_multiplier": "min_1",
    "max_turnover_multiplier": "max_1",
    "max_total_allocation_multiplier": "max_1",
    "derisk_factor": "max_1",
}


@dataclass(frozen=True)
class FallbackStage:
    stage: str
    status_on_success: RunStatus
    objective: str = "PRIMARY"
    overrides: Mapping[str, float] = field(default_factory=dict)
    trade_direction: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status_on_success": self.status_on_success.value,
            "objective": self.objective,
            "overrides": dict(self.overrides),
            "trade_direction": self.trade_direction,
        }


@dataclass(frozen=True)
class StalenessPolicy:
    default_severity: Severity = Severity.BLOCK


@dataclass(frozen=True)
class AuditTolerance:
    absolute: float = 1e-7


@dataclass(frozen=True)
class DecisionPrecision:
    weight: float = 1e-8
    money: float = 1e-6


@dataclass(frozen=True)
class CompiledPolicy:
    """The common envelope around every decision level's mode-specific policy.

    ``extension`` holds the compiled mode-specific policy (e.g.
    StrategyBudgetPolicy). Application and orchestration code depends only
    on this common envelope; a Pack reaches into ``extension`` for its own
    fields.
    """

    schema_version: str
    decision_level: DecisionLevel
    raw: Mapping[str, Any]
    sha256: str
    fallback_ladder: tuple[FallbackStage, ...]
    staleness: StalenessPolicy
    audit_tolerance: AuditTolerance
    decision_precision: DecisionPrecision
    diagnostic_severity_overrides: DiagnosticSeverityOverrides
    extension: Any


def _compile_fallback_ladder(raw: Any) -> tuple[FallbackStage, ...]:
    if raw is not None and not isinstance(raw, list):
        raise PolicyError("fallback_ladder must be a list")
    items = raw if isinstance(raw, list) else []
    if not items:
        # No ladder declared: preserve current strict behavior (solve once, fail
        # closed on any error) as a single PRIMARY stage.
        return (FallbackStage(stage="PRIMARY", status_on_success=RunStatus.OPTIMAL, objective="PRIMARY"),)
    stages: list[FallbackStage] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise PolicyError("fallback_ladder entries must be mappings")
        stage_name = str(item.get("stage", ""))
        if not stage_name:
            raise PolicyError("fallback_ladder entry requires 'stage'")
        if index == 0 and stage_name != "PRIMARY":
            raise PolicyError("fallback_ladder must start with stage PRIMARY")
        objective = str(item.get("objective", "PRIMARY"))
        if objective not in _ALLOWED_FALLBACK_OBJECTIVES:
            raise PolicyError(f"unsupported fallback objective: {objective}")
        raw_status = str(item.get("status_on_success", "OPTIMAL"))
        try:
            status_on_success = RunStatus(raw_status)
        except ValueError as exc:
            raise PolicyError(f"invalid status_on_success in fallback_ladder: {raw_status}") from exc
        overrides: dict[str, float] = {}
        for key, value in dict(item.get("overrides") or {}).items():
            direction = _TIGHTEN_DIRECTION.get(str(key))
            if direction is None:
                raise PolicyError(f"unsupported fallback override key: {key}")
            if is_bool_like(value) or value is None:
                raise PolicyError(f"fallback override {key} must be a finite number")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise PolicyError(f"fallback override {key} must be finite, got {numeric}")
            if direction == "min_1" and numeric < 1.0:
                raise PolicyError(f"fallback override {key} must tighten (>= 1.0), got {numeric}")
            if direction == "max_1" and not (0.0 <= numeric <= 1.0):
                raise PolicyError(f"fallback override {key} must tighten in [0.0, 1.0], got {numeric}")
            overrides[str(key)] = numeric
        trade_direction = item.get("trade_direction")
        if trade_direction is not None and trade_direction != "RISK_REDUCING_ONLY":
            raise PolicyError(f"unsupported trade_direction: {trade_direction}")
        stages.append(
            FallbackStage(
                stage=stage_name,
                status_on_success=status_on_success,
                objective=objective,
                overrides=overrides,
                trade_direction=trade_direction,
            )
        )
    if stages[0].stage != "PRIMARY":
        raise PolicyError("fallback_ladder must start with stage PRIMARY")
    return tuple(stages)


def _compile_staleness(raw: Mapping[str, Any]) -> StalenessPolicy:
    value = str(raw.get("default_severity", "BLOCK"))
    try:
        severity = Severity(value)
    except ValueError as exc:
        raise PolicyError(f"invalid staleness.default_severity: {value}") from exc
    if severity is Severity.INFO:
        raise PolicyError("staleness.default_severity may not be below WARNING")
    return StalenessPolicy(default_severity=severity)


def _compile_audit_tolerance(raw: Mapping[str, Any], solver_eps: float | None) -> AuditTolerance:
    # 1e-5 by default: an order of magnitude looser than a typical solver's own
    # convergence tolerance (SLSQP ~1e-10, OSQP ~1e-6), so solver noise never
    # reads as an audit violation while still catching real constraint breaches.
    absolute = require_finite_float(
        raw.get("absolute", 1e-5), field="audit_tolerance.absolute", error_cls=PolicyError
    )
    if not math.isfinite(absolute) or absolute <= 0:
        raise PolicyError("audit_tolerance.absolute must be finite and positive")
    if solver_eps is not None and absolute <= solver_eps:
        raise PolicyError(
            f"audit_tolerance.absolute ({absolute}) must exceed the solver's own tolerance "
            f"({solver_eps}), or solver convergence noise will be flagged as a violation"
        )
    return AuditTolerance(absolute=absolute)


def _compile_decision_precision(raw: Mapping[str, Any]) -> DecisionPrecision:
    weight = require_finite_float(
        raw.get("weight", 1e-8), field="decision_precision.weight", error_cls=PolicyError
    )
    money = require_finite_float(
        raw.get("money", 1e-6), field="decision_precision.money", error_cls=PolicyError
    )
    if not math.isfinite(weight) or not math.isfinite(money) or weight <= 0 or money <= 0:
        raise PolicyError("decision_precision values must be finite and positive")
    return DecisionPrecision(weight=weight, money=money)


ExtensionCompiler = Callable[[Mapping[str, Any]], Any]
_EXTENSION_COMPILERS: dict[DecisionLevel, ExtensionCompiler] = {}


def register_policy_compiler(level: DecisionLevel, compiler: ExtensionCompiler) -> None:
    if level in _EXTENSION_COMPILERS:
        raise ValueError(f"policy compiler already registered for {level.value}")
    _EXTENSION_COMPILERS[level] = compiler


def compile_policy(raw: Mapping[str, Any]) -> CompiledPolicy:
    if str(raw.get("schema_version")) != "portfolio_policy/1.0":
        raise PolicyError("unsupported policy schema; expected portfolio_policy/1.0")
    try:
        decision_level = DecisionLevel(str(raw.get("decision_level")))
    except ValueError as exc:
        raise PolicyError("decision_level must be STRATEGY_BUDGET or STOCK_TARGET") from exc
    compiler = _EXTENSION_COMPILERS.get(decision_level)
    if compiler is None:
        raise PolicyError(f"no policy compiler registered for decision_level {decision_level.value}")
    extension = compiler(raw)

    common_raw = dict(raw.get("common") or {})
    fallback_ladder = _compile_fallback_ladder(common_raw.get("fallback_ladder"))
    staleness = _compile_staleness(dict(common_raw.get("staleness") or {}))
    solver_eps = getattr(getattr(extension, "solver", None), "tolerance", None)
    audit_tolerance = _compile_audit_tolerance(dict(common_raw.get("audit_tolerance") or {}), solver_eps)
    decision_precision = _compile_decision_precision(dict(common_raw.get("decision_precision") or {}))
    severity_overrides = compile_severity_overrides(
        {str(k): str(v) for k, v in dict(common_raw.get("diagnostic_severity_overrides") or {}).items()}
    )

    normalized = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": decision_level.value,
        "extension": dict(getattr(extension, "raw", {})),
        "common": {
            "fallback_ladder": [stage.to_dict() for stage in fallback_ladder],
            "staleness": {"default_severity": staleness.default_severity.value},
            "audit_tolerance": {"absolute": audit_tolerance.absolute},
            "decision_precision": {"weight": decision_precision.weight, "money": decision_precision.money},
            "diagnostic_severity_overrides": {
                code.value: severity.value for code, severity in severity_overrides.overrides.items()
            },
        },
    }
    return CompiledPolicy(
        schema_version="portfolio_policy/1.0",
        decision_level=decision_level,
        raw=normalized,
        sha256=sha256_json(normalized),
        fallback_ladder=fallback_ladder,
        staleness=staleness,
        audit_tolerance=audit_tolerance,
        decision_precision=decision_precision,
        diagnostic_severity_overrides=severity_overrides,
        extension=extension,
    )


# --------------------------------------------------------------------------
# STRATEGY_BUDGET extension (unchanged optimization semantics from 0.1.0,
# now registered as this decision level's policy compiler).
# --------------------------------------------------------------------------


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
    style_group_max_allocations: Mapping[str, float] = field(default_factory=dict)
    regime_scaling_enabled: bool = False
    dynamic_feedback_enabled: bool = False
    max_family_combinations: int = 256
    max_versions_per_family: int = 4
    selection_epsilon: float = 1e-6
    max_strategy_annual_vol_budget: float | None = None
    max_strategy_risk_contribution: float | None = None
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
    min_cash = require_finite_float(
        constraints.get("min_cash", 0.0), field="constraints.min_cash", error_cls=PolicyError
    )
    max_total = require_finite_float(
        constraints.get("max_total_allocation", 1.0 - min_cash),
        field="constraints.max_total_allocation",
        error_cls=PolicyError,
    )
    if abs(max_total - (1.0 - min_cash)) > 1e-9:
        raise PolicyError("max_total_allocation must equal 1 - min_cash")
    role_floors = {
        str(k): require_finite_float(v, field=f"role_min_allocations[{k}]", error_cls=PolicyError)
        for k, v in dict(constraints.get("role_min_allocations") or {}).items()
    }
    role_caps = {
        str(k): require_finite_float(v, field=f"role_max_allocations[{k}]", error_cls=PolicyError)
        for k, v in dict(constraints.get("role_max_allocations") or {}).items()
    }
    allowed_roles = {"RETURN", "PROTECTION", "DIVERSIFICATION", "EXECUTION"}
    invalid_roles = sorted((set(role_floors) | set(role_caps)) - allowed_roles)
    if invalid_roles:
        raise PolicyError(f"unsupported economic functions in role constraints: {invalid_roles}")
    raw_style_caps = constraints.get("style_group_max_allocations") or {}
    if not isinstance(raw_style_caps, Mapping):
        raise PolicyError("style_group_max_allocations must be a mapping")
    style_group_caps: dict[str, float] = {}
    for raw_key, raw_val in raw_style_caps.items():
        key = str(raw_key).strip()
        if not key:
            raise PolicyError("style_group_max_allocations keys must be non-empty strings")
        if key in style_group_caps:
            raise PolicyError(f"duplicate style_group_max_allocations key: {key!r}")
        if isinstance(raw_val, bool) or raw_val is None:
            raise PolicyError(f"style_group_max_allocations[{key!r}] must be a number in [0, 1]")
        try:
            cap_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise PolicyError(f"style_group_max_allocations[{key!r}] must be a number in [0, 1]") from exc
        if not (0.0 <= cap_val <= 1.0):
            raise PolicyError("style_group_max_allocations values must be in [0, 1]")
        style_group_caps[key] = cap_val
    regime_scaling_enabled = require_strict_bool(
        raw.get("regime_scaling_enabled", False), field="regime_scaling_enabled", error_cls=PolicyError
    )
    dynamic_feedback_enabled = require_strict_bool(
        raw.get("dynamic_feedback_enabled", False), field="dynamic_feedback_enabled", error_cls=PolicyError
    )
    annualization = require_strict_int(
        raw.get("annualization", 252), field="annualization", error_cls=PolicyError
    )
    max_family_combinations = require_strict_int(
        family.get("max_combinations", 256), field="family_selection.max_combinations", error_cls=PolicyError
    )
    max_versions_per_family = require_strict_int(
        family.get("max_versions_per_family", 4),
        field="family_selection.max_versions_per_family",
        error_cls=PolicyError,
    )
    values: dict[str, Any] = {
        "annualization": annualization,
        "risk_aversion": require_finite_float(
            objective.get("risk_aversion", 4.0), field="objective.risk_aversion", error_cls=PolicyError
        ),
        "tail_aversion": require_finite_float(
            objective.get("tail_aversion", 1.0), field="objective.tail_aversion", error_cls=PolicyError
        ),
        "weight_change_penalty": require_finite_float(
            objective.get("weight_change_penalty", 0.0),
            field="objective.weight_change_penalty",
            error_cls=PolicyError,
        ),
        "uncertainty_penalty": require_finite_float(
            objective.get("uncertainty_penalty", 1.645),
            field="objective.uncertainty_penalty",
            error_cls=PolicyError,
        ),
        "covariance_shrinkage": require_finite_float(
            objective.get("covariance_shrinkage", 0.25),
            field="objective.covariance_shrinkage",
            error_cls=PolicyError,
        ),
        "cvar_alpha": require_finite_float(
            objective.get("cvar_alpha", 0.95), field="objective.cvar_alpha", error_cls=PolicyError
        ),
        "max_total_allocation": max_total,
        "min_cash": min_cash,
        "default_max_strategy_weight": require_finite_float(
            constraints.get("default_max_strategy_weight", 0.10),
            field="constraints.default_max_strategy_weight",
            error_cls=PolicyError,
        ),
        "max_family_combinations": max_family_combinations,
        "max_versions_per_family": max_versions_per_family,
        "selection_epsilon": require_finite_float(
            raw.get("selection_epsilon", 1e-6), field="selection_epsilon", error_cls=PolicyError
        ),
    }
    if values["annualization"] <= 0:
        raise PolicyError("annualization must be positive")
    for name in ("risk_aversion", "tail_aversion", "weight_change_penalty", "uncertainty_penalty"):
        if not math.isfinite(values[name]) or values[name] < 0:
            raise PolicyError(f"{name} must be finite and non-negative")
    if not 0 <= values["covariance_shrinkage"] <= 1:
        raise PolicyError("covariance_shrinkage must be in [0, 1]")
    if not 0.5 < values["cvar_alpha"] < 1:
        raise PolicyError("cvar_alpha must be in (0.5, 1)")
    for name in ("max_total_allocation", "min_cash", "default_max_strategy_weight", "selection_epsilon"):
        if not 0 <= values[name] <= 1:
            raise PolicyError(f"{name} must be in [0, 1]")
    if values["max_family_combinations"] <= 0 or values["max_versions_per_family"] <= 0:
        raise PolicyError("family selection limits must be positive")
    if any(not math.isfinite(cap) or cap < 0 or cap > 1 for cap in role_caps.values()):
        raise PolicyError("role_max_allocations values must be finite and in [0, 1]")
    if any(not math.isfinite(floor) or floor < 0 or floor > 1 for floor in role_floors.values()):
        raise PolicyError("role_min_allocations values must be finite and in [0, 1]")
    for role, floor in role_floors.items():
        if floor > role_caps.get(role, 1.0):
            raise PolicyError(f"role allocation floor exceeds cap for {role}")

    raw_vol_budget = constraints.get("max_strategy_annual_vol_budget")
    max_vol_budget: float | None = None
    if raw_vol_budget is not None:
        if isinstance(raw_vol_budget, bool):
            raise PolicyError("max_strategy_annual_vol_budget must be a number in (0, 1]")
        max_vol_budget = float(raw_vol_budget)
        if not (0.0 < max_vol_budget <= 1.0):
            raise PolicyError("max_strategy_annual_vol_budget must be in (0, 1]")

    raw_rc_cap = constraints.get("max_strategy_risk_contribution")
    max_rc_cap: float | None = None
    if raw_rc_cap is not None:
        if isinstance(raw_rc_cap, bool):
            raise PolicyError("max_strategy_risk_contribution must be a number in (0, 1]")
        max_rc_cap = float(raw_rc_cap)
        if not (0.0 < max_rc_cap <= 1.0):
            raise PolicyError("max_strategy_risk_contribution must be in (0, 1]")

    normalized: dict[str, Any] = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": decision_level.value,
        "return_column": str(raw.get("return_column", "net_return")),
        "scenario_id": raw.get("scenario_id"),
        **values,
        "role_max_allocations": role_caps,
        "role_min_allocations": role_floors,
        "solver": {
            "method": str(solver_raw.get("method", "SLSQP")),
            "max_iterations": require_strict_int(
                solver_raw.get("max_iterations", 1000), field="solver.max_iterations", error_cls=PolicyError
            ),
            "tolerance": require_finite_float(
                solver_raw.get("tolerance", 1e-10), field="solver.tolerance", error_cls=PolicyError
            ),
        },
    }
    # Preserve 0.1.0 policy_sha256 when Scheme A or risk-cap extensions are left at their defaults.
    if style_group_caps:
        normalized["style_group_max_allocations"] = style_group_caps
    if regime_scaling_enabled:
        normalized["regime_scaling_enabled"] = True
    if dynamic_feedback_enabled:
        normalized["dynamic_feedback_enabled"] = True
    if max_vol_budget is not None:
        normalized["max_strategy_annual_vol_budget"] = max_vol_budget
    if max_rc_cap is not None:
        normalized["max_strategy_risk_contribution"] = max_rc_cap
    if normalized["solver"]["method"] not in {"SLSQP", "CLARABEL"}:
        raise PolicyError("strategy_budget supports only SLSQP or CLARABEL solver adapters")
    if normalized["solver"]["max_iterations"] <= 0:
        raise PolicyError("solver.max_iterations must be positive")
    if not math.isfinite(normalized["solver"]["tolerance"]) or normalized["solver"]["tolerance"] <= 0:
        raise PolicyError("solver.tolerance must be finite and positive")
    return StrategyBudgetPolicy(
        schema_version="portfolio_policy/1.0",
        decision_level=decision_level,
        return_column=normalized["return_column"],
        scenario_id=str(normalized["scenario_id"]) if normalized["scenario_id"] is not None else None,
        annualization=annualization,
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
        style_group_max_allocations=style_group_caps,
        regime_scaling_enabled=regime_scaling_enabled,
        dynamic_feedback_enabled=dynamic_feedback_enabled,
        max_family_combinations=max_family_combinations,
        max_versions_per_family=max_versions_per_family,
        selection_epsilon=values["selection_epsilon"],
        max_strategy_annual_vol_budget=max_vol_budget,
        max_strategy_risk_contribution=max_rc_cap,
        solver=SolverPolicy(**normalized["solver"]),
        raw=normalized,
        sha256=sha256_json(normalized),
    )


register_policy_compiler(DecisionLevel.STRATEGY_BUDGET, compile_strategy_budget_policy)


# --------------------------------------------------------------------------
# STOCK_TARGET extension (P3, implementation-plan.md W-P3-14).
# --------------------------------------------------------------------------

_ALLOWED_HORIZON_MERGE_MODES = ("SELECT_NEAREST", "INVERSE_VARIANCE_WEIGHTED")
_ALLOWED_SOLVER_BACKENDS = ("OSQP", "CLARABEL")


@dataclass(frozen=True)
class StockTargetSolverPolicy:
    """The standard solver parameter set (W-P5-x follow-up, "batch 9"):
    one fixed, reasonable configuration used uniformly across scenarios,
    not tuned per-fixture. ``max_iterations=20000`` was raised from
    OSQP's library default of 4000 because a near-degenerate problem
    (e.g. Alpha driven to ~zero for a whole strategy) needs more ADMM
    iterations to certify optimality at ``eps_abs=eps_rel=1e-6`` than a
    typical well-signaled problem does — see
    tests/test_stock_target_adversarial.py for the scenario matrix this
    default is validated against. If a real deployment later finds
    scenarios this standard genuinely cannot solve (not "someone forgot
    to raise a test fixture's iteration count" but a class of problem
    that needs different numerics), that is the trigger to design
    automatic retry/relaxation — not before."""

    backend: str = "CLARABEL"
    max_iterations: int = 20000
    eps_abs: float = 1e-6
    eps_rel: float = 1e-6

    @property
    def tolerance(self) -> float:
        # Alias so the common section's audit-tolerance-vs-solver-eps cross
        # check (compile_policy) engages the same way it does for
        # STRATEGY_BUDGET's SolverPolicy.tolerance.
        return self.eps_abs


@dataclass(frozen=True)
class StockTargetPolicy:
    schema_version: str
    decision_level: DecisionLevel
    decision_horizon_days: int
    risk_aversion: float
    uncertainty_penalty: float
    turnover_penalty: float
    correlation_inflation: float
    min_cash: float
    default_max_position_weight: float
    horizon_merge_mode: str
    dynamic_feedback_enabled: bool = False
    max_sector_weight: float | None = None
    max_sector_deviation: float | None = None
    style_exposure_limit: float | None = None
    solver: StockTargetSolverPolicy = field(default_factory=StockTargetSolverPolicy)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)
    sha256: str = ""


def compile_stock_target_policy(raw: Mapping[str, Any]) -> StockTargetPolicy:
    if str(raw.get("schema_version")) != "portfolio_policy/1.0":
        raise PolicyError("unsupported policy schema; expected portfolio_policy/1.0")
    try:
        decision_level = DecisionLevel(str(raw.get("decision_level")))
    except ValueError as exc:
        raise PolicyError("decision_level must be STRATEGY_BUDGET or STOCK_TARGET") from exc
    if decision_level is not DecisionLevel.STOCK_TARGET:
        raise PolicyError("this compiler only supports STOCK_TARGET")

    objective = dict(raw.get("objective") or {})
    constraints = dict(raw.get("constraints") or {})
    solver_raw = dict(raw.get("solver") or {})

    decision_horizon_days = require_strict_int(
        raw.get("decision_horizon_days", 5), field="decision_horizon_days", error_cls=PolicyError
    )
    if decision_horizon_days <= 0:
        raise PolicyError("decision_horizon_days must be positive")
    risk_aversion = require_finite_float(
        objective.get("risk_aversion", 4.0), field="objective.risk_aversion", error_cls=PolicyError
    )
    uncertainty_penalty = require_finite_float(
        objective.get("uncertainty_penalty", 1.0),
        field="objective.uncertainty_penalty",
        error_cls=PolicyError,
    )
    turnover_penalty = require_finite_float(
        objective.get("turnover_penalty", 0.0), field="objective.turnover_penalty", error_cls=PolicyError
    )
    correlation_inflation = require_finite_float(
        objective.get("correlation_inflation", 1.0),
        field="objective.correlation_inflation",
        error_cls=PolicyError,
    )
    for name, value in (
        ("risk_aversion", risk_aversion),
        ("uncertainty_penalty", uncertainty_penalty),
        ("turnover_penalty", turnover_penalty),
    ):
        if not math.isfinite(value) or value < 0:
            raise PolicyError(f"{name} must be finite and non-negative")
    if not math.isfinite(correlation_inflation) or correlation_inflation < 1.0:
        raise PolicyError(
            "correlation_inflation must be finite and >= 1.0 (it can only widen, never narrow, uncertainty)"
        )

    min_cash = require_finite_float(
        constraints.get("min_cash", 0.2), field="constraints.min_cash", error_cls=PolicyError
    )
    default_max_position_weight = require_finite_float(
        constraints.get("default_max_position_weight", 0.05),
        field="constraints.default_max_position_weight",
        error_cls=PolicyError,
    )
    if not 0.0 <= min_cash <= 1.0:
        raise PolicyError("min_cash must be in [0, 1]")
    if not 0.0 < default_max_position_weight <= 1.0:
        raise PolicyError("default_max_position_weight must be in (0, 1]")

    raw_max_sector = constraints.get("max_sector_weight")
    max_sector_weight = (
        require_finite_float(raw_max_sector, field="constraints.max_sector_weight", error_cls=PolicyError)
        if raw_max_sector is not None
        else None
    )
    if max_sector_weight is not None and not 0.0 < max_sector_weight <= 1.0:
        raise PolicyError("max_sector_weight must be in (0, 1]")

    raw_max_sector_dev = constraints.get("max_sector_deviation")
    max_sector_deviation = (
        require_finite_float(
            raw_max_sector_dev, field="constraints.max_sector_deviation", error_cls=PolicyError
        )
        if raw_max_sector_dev is not None
        else None
    )
    if max_sector_deviation is not None and not 0.0 <= max_sector_deviation <= 1.0:
        raise PolicyError("max_sector_deviation must be in [0, 1]")

    raw_style_limit = constraints.get("style_exposure_limit")
    style_exposure_limit = (
        require_finite_float(raw_style_limit, field="constraints.style_exposure_limit", error_cls=PolicyError)
        if raw_style_limit is not None
        else None
    )
    if style_exposure_limit is not None and (
        not math.isfinite(style_exposure_limit) or style_exposure_limit < 0.0
    ):
        raise PolicyError("style_exposure_limit must be finite and non-negative")

    horizon_merge_mode = str(raw.get("horizon_merge_mode", "SELECT_NEAREST"))
    if horizon_merge_mode not in _ALLOWED_HORIZON_MERGE_MODES:
        raise PolicyError(f"unsupported horizon_merge_mode: {horizon_merge_mode}")

    # P5 (implementation-plan.md W-P5-4): whether this run's applicability
    # computation may be adjusted by monitoring/degradation.py's realized-
    # performance signals. Off by default — a policy that never sets this
    # gets exactly P3's static behavior, and the same run replayed with
    # this flag toggled either way must still replay deterministically
    # given the same inputs (the flag is itself part of the hashed policy).
    dynamic_feedback_enabled = require_strict_bool(
        raw.get("dynamic_feedback_enabled", False), field="dynamic_feedback_enabled", error_cls=PolicyError
    )

    backend = str(solver_raw.get("backend", "CLARABEL"))
    if backend not in _ALLOWED_SOLVER_BACKENDS:
        raise PolicyError(f"unsupported solver backend: {backend}")
    st_max_iter = require_strict_int(
        solver_raw.get("max_iterations", 20000), field="solver.max_iterations", error_cls=PolicyError
    )
    st_eps_abs = require_finite_float(
        solver_raw.get("eps_abs", 1e-6), field="solver.eps_abs", error_cls=PolicyError
    )
    st_eps_rel = require_finite_float(
        solver_raw.get("eps_rel", 1e-6), field="solver.eps_rel", error_cls=PolicyError
    )
    if st_max_iter <= 0:
        raise PolicyError("solver.max_iterations must be positive")
    if not math.isfinite(st_eps_abs) or st_eps_abs <= 0:
        raise PolicyError("solver.eps_abs must be finite and positive")
    if not math.isfinite(st_eps_rel) or st_eps_rel <= 0:
        raise PolicyError("solver.eps_rel must be finite and positive")
    solver = StockTargetSolverPolicy(
        backend=backend,
        max_iterations=st_max_iter,
        eps_abs=st_eps_abs,
        eps_rel=st_eps_rel,
    )

    normalized: dict[str, Any] = {
        "schema_version": "portfolio_policy/1.0",
        "decision_level": decision_level.value,
        "decision_horizon_days": decision_horizon_days,
        "risk_aversion": risk_aversion,
        "uncertainty_penalty": uncertainty_penalty,
        "turnover_penalty": turnover_penalty,
        "correlation_inflation": correlation_inflation,
        "min_cash": min_cash,
        "default_max_position_weight": default_max_position_weight,
        "horizon_merge_mode": horizon_merge_mode,
        "dynamic_feedback_enabled": dynamic_feedback_enabled,
        "solver": {
            "backend": solver.backend,
            "max_iterations": solver.max_iterations,
            "eps_abs": solver.eps_abs,
            "eps_rel": solver.eps_rel,
        },
    }
    if max_sector_weight is not None:
        normalized["max_sector_weight"] = max_sector_weight
    if max_sector_deviation is not None:
        normalized["max_sector_deviation"] = max_sector_deviation
    if style_exposure_limit is not None:
        normalized["style_exposure_limit"] = style_exposure_limit

    return StockTargetPolicy(
        schema_version="portfolio_policy/1.0",
        decision_level=decision_level,
        decision_horizon_days=decision_horizon_days,
        risk_aversion=risk_aversion,
        uncertainty_penalty=uncertainty_penalty,
        turnover_penalty=turnover_penalty,
        correlation_inflation=correlation_inflation,
        min_cash=min_cash,
        default_max_position_weight=default_max_position_weight,
        horizon_merge_mode=horizon_merge_mode,
        dynamic_feedback_enabled=dynamic_feedback_enabled,
        max_sector_weight=max_sector_weight,
        max_sector_deviation=max_sector_deviation,
        style_exposure_limit=style_exposure_limit,
        solver=solver,
        raw=normalized,
        sha256=sha256_json(normalized),
    )


register_policy_compiler(DecisionLevel.STOCK_TARGET, compile_stock_target_policy)
