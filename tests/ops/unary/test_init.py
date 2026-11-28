"""Tests for test_init."""

from __future__ import annotations

from ml_switcheroo_compiler.core.errors import describe_type_name


def test_unary_init() -> None:
    """Test function test_unary_init."""
    import ml_switcheroo_compiler.ops.unary as unary

    assert describe_type_name(unary.abs) == "Abs"
