from __future__ import annotations

import pytest

from fpe.kernel.hashing import quantize_float, quantize_tree, sha256_json


def test_quantize_float_collapses_floating_point_noise() -> None:
    a = quantize_float(0.1 + 0.2, 1e-8)
    b = quantize_float(0.3, 1e-8)
    assert a == b


def test_quantize_float_rounds_half_even() -> None:
    # 0.125 / 0.01 = 12.5 -> rounds to the nearest even integer 12 -> 0.12
    assert quantize_float(0.125, 0.01) == 0.12
    assert quantize_float(0.125, 0.01) == quantize_float(0.125, 0.01)


def test_quantize_float_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        quantize_float(float("nan"), 1e-8)


def test_quantize_float_normalizes_negative_zero() -> None:
    value = quantize_float(-1e-15, 1e-8)
    assert value == 0.0
    assert str(value) == "0.0"


def test_quantize_tree_is_order_independent_for_dicts() -> None:
    a = quantize_tree({"b": 1.0000000001, "a": 2.0}, 1e-6)
    b = quantize_tree({"a": 2.0000000001, "b": 1.0}, 1e-6)
    assert sha256_json(a) == sha256_json(b)


def test_quantize_tree_handles_nested_lists() -> None:
    tree = {"weights": [0.1 + 0.2, 0.30000000001], "status": "OK", "flag": True}
    quantized = quantize_tree(tree, 1e-8)
    assert quantized["weights"][0] == quantized["weights"][1]
    assert quantized["flag"] is True
    assert quantized["status"] == "OK"
