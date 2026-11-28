"""Test mlx coverage."""

from __future__ import annotations

import typing

import pytest

from ml_switcheroo_compiler.backends.mlx.types import array, asarray, item, zeros
from ml_switcheroo_compiler.core.errors import describe_callable_name

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg

pytest.importorskip("mlx.core", exc_type=ImportError)


def test_mlx_types() -> None:
    """Test mlx types."""
    assert describe_callable_name(array) == "array"
    assert describe_callable_name(asarray) == "asarray"
    assert describe_callable_name(item) == "item"
    assert describe_callable_name(zeros) == "zeros"
    import mlx.core as mx

    array(None, [1, 2])
    asarray(None, [3, 4])
    zeros(None, (2,))
    item(None, mx.array([5]))


def test_mlx_types_asarray_mock() -> None:
    """Test mlx asarray mock."""
    import mlx.core as mx

    from ml_switcheroo_compiler.backends.mlx.types import asarray

    pytest.MonkeyPatch().setattr(mx, "asarray", lambda x: mx.array(x), raising=False)
    asarray(None, [1, 2])
    pytest.MonkeyPatch().delattr(mx, "asarray")
    assert callable(asarray)


def test_mlx_init_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test function test_mlx_init_import_error.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    import importlib.util
    import sys

    # Force the module to be reloaded without mlx
    monkeypatch.delitem(sys.modules, "ml_switcheroo_compiler.backends.mlx", raising=False)

    orig_find_spec = importlib.util.find_spec

    def mock_find_spec(name: BackendArg, package: BackendArg = None) -> BackendArg:
        """Test function mock_find_spec.

        Args:
            name: Test parameter `name`.
            package: Test parameter `package`.

        Returns:
            BackendArg: Computed output value from `mock_find_spec`.
        """
        if name in ("mlx", "pytest", "sphinx"):
            return None
        return orig_find_spec(str(name), str(package) if isinstance(package, str) else None)

    monkeypatch.setattr(importlib.util, "find_spec", mock_find_spec)
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.delitem(sys.modules, "sphinx", raising=False)

    with pytest.raises(ImportError, match="requires the 'mlx' library to be installed"):
        importlib.import_module("ml_switcheroo_compiler.backends.mlx")
