from __future__ import annotations

import hashlib
import math
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from fpe.core.json_io import dumps_strict_json
from fpe.core.numerics import is_bool_like


def quantize_float(value: float, precision: float) -> float:
    """Round ``value`` to the nearest multiple of ``precision`` using round-half-even,
    via Decimal so the result is stable across platforms and numpy/scipy versions.

    Quantization is part of the published decision, not a display concern: what gets
    hashed and what gets published are the same quantized number.
    """
    if is_bool_like(precision) or not math.isfinite(precision) or precision <= 0:
        raise ValueError("precision must be finite and positive")
    if is_bool_like(value) or not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    quantum = Decimal(repr(precision))
    quantized = (Decimal(repr(value)) / quantum).quantize(Decimal(1), rounding=ROUND_HALF_EVEN) * quantum
    result = float(quantized)
    return 0.0 if result == 0.0 else result  # normalize -0.0 to 0.0


def quantize_tree(value: Any, precision: float) -> Any:
    """Recursively quantize every float found in a JSON-like structure."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return quantize_float(value, precision)
    if isinstance(value, Mapping):
        return {key: quantize_tree(item, precision) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
        return [quantize_tree(item, precision) for item in value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [quantize_tree(item, precision) for item in value]
    return value


def canonical_json_bytes(value: Any) -> bytes:
    return dumps_strict_json(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
