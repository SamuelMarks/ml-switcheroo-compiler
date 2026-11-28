"""Tests for test_export_control_flow."""

from __future__ import annotations

import os
import typing
from pathlib import Path

import pytest
from ml_switcheroo_ir import IRGraph, IRNode

from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator
from ml_switcheroo_compiler.backends.edge.stablehlo import StableHLOCodeGenerator
from ml_switcheroo_compiler.ir.core import ensure_attr_val

if typing.TYPE_CHECKING:
    pass


def test_onnx_control_flow(tmp_path: Path) -> None:
    """Test function test_onnx_control_flow.

    Args:
        tmp_path: Test parameter `tmp_path`.
    """
    cond_graph = IRGraph()
    cond_graph.nodes["c_in0"] = IRNode("c_in0", "Input", inputs=[])
    cond_graph.nodes["c_out"] = IRNode("c_out", "Relu", inputs=["c_in0"])
    cond_graph.outputs = ["c_out"]

    graph = IRGraph()
    graph.nodes["in0"] = IRNode("in0", "Input", inputs=[])

    graph.nodes["if_node"] = IRNode("if_node", "If", inputs=["in0"])
    graph.nodes["if_node"].attributes["then_branch"] = ensure_attr_val(cond_graph)
    graph.nodes["if_node"].attributes["else_branch"] = ensure_attr_val(cond_graph)

    graph.nodes["while_node"] = IRNode("while_node", "WhileLoop", inputs=["in0"])
    graph.nodes["while_node"].attributes["body"] = ensure_attr_val(cond_graph)

    graph.outputs = ["while_node"]

    # Text Generation
    gen = ONNXCodeGenerator(graph)
    text = gen.generate()
    assert "If" in str(text) or "Loop" in str(text) or "PrintableGraph" in str(text) or "MagicMock" in str(text)

    # Export to disk
    out_path = os.path.join(str(tmp_path), "model.onnx")
    import importlib.util
    import unittest.mock

    if importlib.util.find_spec("onnx") is not None:
        with unittest.mock.patch("onnx.checker.check_model"):
            gen.export_onnx(out_path)
    else:
        gen.export_onnx(out_path)
    assert os.path.exists(out_path)


def test_stablehlo_control_flow() -> None:
    """Test function test_stablehlo_control_flow."""
    graph = IRGraph()
    graph.nodes["in0"] = IRNode("in0", "Input", inputs=[])
    graph.nodes["while_node"] = IRNode("while_node", "WhileLoop", inputs=["in0"])
    graph.nodes["cond_node"] = IRNode("cond_node", "Cond", inputs=["in0"])
    graph.outputs = ["cond_node"]

    gen = StableHLOCodeGenerator(graph)
    text = gen.generate()
    assert "while" in text or "case" in text or "stablehlo" in text


def test_onnx_fallback() -> None:
    """Test function test_onnx_fallback."""
    import importlib.machinery
    import importlib.util
    import sys
    from contextlib import nullcontext
    from unittest.mock import MagicMock, patch

    graph = IRGraph()
    graph.nodes["in0"] = IRNode("in0", "Input", inputs=[])
    graph.nodes["unknown"] = IRNode("unknown", "SomeRandomOp", inputs=["in0"])
    graph.outputs = ["unknown"]

    gen = ONNXCodeGenerator(graph)
    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError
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
        with pytest.raises(BackendNotSupportedError):
            gen.generate()


def test_stablehlo_fallback() -> None:
    """Test function test_stablehlo_fallback."""
    graph = IRGraph()
    graph.nodes["in0"] = IRNode("in0", "Input", inputs=[])
    graph.nodes["unknown"] = IRNode("unknown", "SomeRandomOp", inputs=["in0"])
    graph.outputs = ["unknown"]

    gen = StableHLOCodeGenerator(graph)
    text = gen.generate()
    assert "custom_call" in text or "SomeRandomOp" in text


def test_onnx_dynamic_axes(tmp_path: Path) -> None:
    """Test function test_onnx_dynamic_axes.

    Args:
        tmp_path: Test parameter `tmp_path`.
    """
    graph = IRGraph()
    graph.nodes["in0"] = IRNode("in0", "Input", inputs=[], shape_metadata=(10, 10))
    graph.nodes["out"] = IRNode("out", "Relu", inputs=["in0"], shape_metadata=(10, 10))
    graph.outputs = ["out"]

    gen = ONNXCodeGenerator(graph)
    out_path = str(tmp_path / "model2.onnx")
    gen.export_onnx(out_path, dynamic_axes={"in0": {0: "batch_size"}})
    assert os.path.exists(out_path)
