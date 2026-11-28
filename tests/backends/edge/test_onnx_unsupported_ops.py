"""Tests for test_onnx_unsupported_ops."""

from __future__ import annotations

import typing

import pytest
from ml_switcheroo_ir import IRGraph, IRNode

from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator
from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

if typing.TYPE_CHECKING:
    pass


def test_onnx_backend_not_supported_error() -> None:
    """Test function test_onnx_backend_not_supported_error."""
    graph = IRGraph()
    # Mock node with an op_type definitely not in ONNX schema
    node = IRNode("unsupported_op_1", "SomeNonExistentOp", inputs=["in1"], shape_metadata=(2, 2))
    graph.nodes["unsupported_op_1"] = node
    graph.sorted_nodes = [node]
    graph.inputs = ["in1"]
    graph.outputs = ["unsupported_op_1"]

    generator = ONNXCodeGenerator(graph, [])
    # Set schema to empty to trigger error
    generator.schema = {}

    import importlib.util
    import sys
    from contextlib import nullcontext
    from unittest.mock import MagicMock, patch

    from tests.testing_utils import make_package_stub

    mock_onnx = make_package_stub("onnx", is_package=True)
    mock_helper = MagicMock()
    mock_tp = MagicMock()
    mock_tp.FLOAT = 1
    mp = pytest.MonkeyPatch()
    mp.setattr(mock_onnx, "helper", mock_helper, raising=False)
    mp.setattr(mock_onnx, "TensorProto", mock_tp, raising=False)
    ctx = (
        patch.dict(sys.modules, {"onnx": mock_onnx, "onnx.helper": mock_helper})
        if importlib.util.find_spec("onnx") is None
        else nullcontext()
    )
    with ctx:
        with pytest.raises(BackendNotSupportedError) as exc_info:
            generator.generate()

    assert "Operation 'SomeNonExistentOp' not supported in ONNX schema" in str(exc_info.value)
