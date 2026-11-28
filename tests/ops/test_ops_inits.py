"""Behavioral unit tests for ops inits."""

from __future__ import annotations

import ml_switcheroo_compiler.ops._math_registry as math_reg
import ml_switcheroo_compiler.ops._nn_registry as nn_reg
import ml_switcheroo_compiler.ops._vision_registry as vision_reg
import ml_switcheroo_compiler.ops.audio as audio_pkg
import ml_switcheroo_compiler.ops.image as image_mod
import ml_switcheroo_compiler.ops.tensor as tensor_mod
from tests.testing_utils import adapt_backend_module, get_module_all


class _MockDimWithId:
    """Mock dimension exposing an id attribute."""

    def __init__(self, dim_id: str) -> None:
        """Initialize mock dimension.

        Args:
            dim_id (str): Identifier for dimension.
        """
        self.id = dim_id


class _MockShapeContainer:
    """Mock container exposing a shape attribute."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        """Initialize mock shape container.

        Args:
            shape (tuple[int, ...]): Shape tuple.
        """
        self.shape = shape


class _MockShapeMetaContainer:
    """Mock container exposing a shape_metadata attribute."""

    def __init__(self, shape_metadata: tuple[int, ...]) -> None:
        """Initialize mock shape metadata container.

        Args:
            shape_metadata (tuple[int, ...]): Shape metadata tuple.
        """
        self.shape_metadata = shape_metadata


class _MockGenerator:
    """Mock generator for variable AST visitor."""

    def get_fallback_prefix(self) -> str:
        """Get fallback prefix for AST emissions.

        Returns:
            str: Fallback prefix string.
        """
        return "mock_backend"


def test_package_and_module_inits() -> None:
    """Verify symbol exports and clean imports for packages and registration modules."""
    # 1. ops.image exports
    assert adapt_backend_module(image_mod).has_symbol("resize")
    assert adapt_backend_module(image_mod).has_symbol("gaussian_blur")
    assert len(get_module_all(image_mod)) > 0

    # 2. ops.tensor exports
    assert adapt_backend_module(tensor_mod).has_symbol("allclose")
    assert adapt_backend_module(tensor_mod).has_symbol("take_along_axis")
    assert "allclose" in get_module_all(tensor_mod)

    # 3. ops.audio, _math_registry, _nn_registry, _vision_registry
    assert get_module_all(audio_pkg) == []
    assert get_module_all(math_reg) == []
    assert get_module_all(nn_reg) == []
    assert get_module_all(vision_reg) == []

    # 4. backends.pure_python
    import ml_switcheroo_compiler.backends.pure_python as pure_python_pkg

    assert adapt_backend_module(pure_python_pkg).has_symbol("PurePythonGenerator")
    assert adapt_backend_module(pure_python_pkg).has_symbol("PurePythonTensor")
    assert adapt_backend_module(pure_python_pkg).has_symbol("execute_op")

    # 5. benchmarks
    import ml_switcheroo_compiler.benchmarks as benchmarks_pkg

    assert adapt_backend_module(benchmarks_pkg).has_symbol("BenchmarkOrchestrator")
    assert adapt_backend_module(benchmarks_pkg).has_symbol("BenchmarkPlan")
    assert adapt_backend_module(benchmarks_pkg).has_symbol("BenchmarkRunResult")
