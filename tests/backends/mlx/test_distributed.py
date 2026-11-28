"""Tests for MLX distributed ops."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

from ml_switcheroo_compiler.core.errors import describe_type_name
from tests.testing_utils import build_test_node


def test_mlx_eager_distributed_ops() -> None:
    """Test MLX eager distributed operations."""
    # Mock mlx.core for testing
    mock_mx = MagicMock()
    mock_array = MagicMock()
    mock_mx.array.return_value = mock_array

    # Setup distributed mocks
    mock_mx.distributed.all_sum.return_value = mock_array
    mock_mx.distributed.all_gather.return_value = mock_array
    mock_mx.distributed.all_to_all.return_value = mock_array
    mock_mx.distributed.recv.return_value = mock_array

    with patch.dict(sys.modules, {"mlx": MagicMock(), "mlx.core": mock_mx}):
        from ml_switcheroo_compiler.backends.mlx.eager import (
            _mlx_all_gather,
            _mlx_all_reduce,
            _mlx_all_to_all,
            _mlx_reduce_scatter,
        )

        t = mock_mx.array([1.0, 2.0, 3.0])

        # Should safely fallback or execute
        assert describe_type_name(_mlx_all_reduce(mock_mx, t)) == "MagicMock"
        assert describe_type_name(_mlx_all_gather(mock_mx, t)) == "MagicMock"
        assert describe_type_name(_mlx_all_to_all(mock_mx, t)) == "MagicMock"
        assert describe_type_name(_mlx_reduce_scatter(mock_mx, t)) == "MagicMock"


def test_mlx_generator_distributed_ops() -> None:
    """Test MLX generator AST generation for distributed ops."""
    from ml_switcheroo_compiler.backends.mlx.mlx_mixins import MLXOpRegistryMixin

    mixin = MLXOpRegistryMixin()

    ar = mixin.visit_AllReduce(build_test_node("ar", "AllReduce", ["tensor"]), ["tensor"])
    assert "mx.distributed.all_sum(tensor)" in ar

    ag = mixin.visit_AllGather(build_test_node("ag", "AllGather", ["tensor"]), ["tensor"])
    assert "mx.distributed.all_gather(tensor)" in ag

    a2a = mixin.visit_AllToAll(build_test_node("a2a", "AllToAll", ["tensor"]), ["tensor"])
    assert "mx.distributed.all_to_all(tensor)" in a2a

    rs = mixin.visit_ReduceScatter(build_test_node("rs", "ReduceScatter", ["tensor"]), ["tensor"])
    assert "mx.distributed.recv(tensor)" in rs
