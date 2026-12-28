from __future__ import annotations

import math
from typing import Any

from fpe.core.errors import ContractError


def is_bool_like(value: Any) -> bool:
    """Return True for Python bool and NumPy 1.x/2.x bool_ scalars."""
    return isinstance(value, bool) or (
        type(value).__name__ in ("bool", "bool_") and getattr(type(value), "__module__", "") == "numpy"
    )


def require_finite_float(
    value: Any,
    *,
    field: str,
    error_cls: type[Exception] = ContractError,
) -> float:
    """Parse and validate a finite float, rejecting booleans, None, NaN, and +/-Inf."""
    if is_bool_like(value) or value is None:
        raise error_cls(f"{field} must be a finite number, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise error_cls(f"{field} must be a finite number, got {value!r}") from exc
    if not math.isfinite(parsed):
        raise error_cls(f"{field} must be finite, got {value!r}")
    return parsed


def require_strict_int(
    value: Any,
    *,
    field: str,
    error_cls: type[Exception] = ContractError,
) -> int:
    """Validate a strict integer, rejecting booleans and floats."""
    if is_bool_like(value) or not isinstance(value, int):
        raise error_cls(f"{field} must be an integer, got {value!r}")
    return value


def require_strict_bool(
    value: Any,
    *,
    field: str,
    error_cls: type[Exception] = ContractError,
) -> bool:
    """Validate a strict boolean, rejecting strings like 'false' that bool() coerces to True."""
    if not isinstance(value, bool):
        raise error_cls(f"{field} must be a boolean, got {value!r}")
    return value
