"""Tests for test_ops_tensor."""

from __future__ import annotations

from ml_switcheroo_compiler.core.errors import describe_type_name

# ruff: noqa: E501
from ml_switcheroo_compiler.ops.tensor import allclose, take_along_axis


def test_tensor_exports() -> None:
    """Test function test_tensor_exports."""
    assert describe_type_name(allclose) == "Allclose"
    assert describe_type_name(take_along_axis) == "function"
