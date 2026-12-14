"""Tests for ``DecomposeCompositeNNOpsPass`` and ``CanonicalizeOpNamesPass``."""

from __future__ import annotations

from ml_switcheroo_ir import LogicalGraph, LogicalNode, Ok, prove_acyclic_sorted, prove_fully_verified

from ml_switcheroo_compiler.transforms.passes import (
    CANONICALIZE_OP_NAMES_TYPED_PASS,
    DECOMPOSE_COMPOSITE_NN_TYPED_PASS,
    REGISTERED_TYPED_PASSES,
    CanonicalizeOpNamesPass,
    DecomposeCompositeNNOpsPass,
    canonicalize_op_names_pass,
    decompose_composite_nn_ops_pass,
)
from ml_switcheroo_compiler.transforms.passes._decompose_composite_nn_lowerings import (
    _attr_float,
    _attr_int,
    _norm_shape_tuple,
)


class _DummyCapability:
    """Minimal capability bundle matching ``TargetCapabilityProtocol``."""

    def __init__(self, backend_name: str) -> None:
        """Initialize capability stub.

        Args:
            backend_name (str): Target backend identifier.
        """
        self.backend_name = backend_name


def test_canonicalize_op_names_aliases_conv_and_reduce_window() -> None:
    """Verify alias normalization, NHWC/HWIO Conv transpose insertion, and ReduceWindow pooling lowering."""
    g = LogicalGraph(name="CanonTest", inputs=["x", "w", "img", "filt"], outputs=["out_p2"])
    g.nodes["m1"] = LogicalNode(id="m1", op_type="Matmul", inputs=["x", "w"])
    g.nodes["s1"] = LogicalNode(id="s1", op_type="Subtract", inputs=["m1", "x"])
    g.nodes["u1"] = LogicalNode(id="u1", op_type="CustomUnregisteredOp", inputs=["s1"])
    g.nodes["c_nhwc"] = LogicalNode(
        id="c_nhwc",
        op_type="ConvGeneralDilated",
        inputs=["img", "filt"],
        attributes={
            "window_strides": [1, 1],
            "rhs_dilation": [1, 1],
            "feature_group_count": 1,
            "padding": "SAME",
            "dimension_numbers": ["NHWC", "HWIO", "NHWC"],
        },
        shape_metadata=(1, 8, 8, 4),
    )
    g.nodes["c_tup"] = LogicalNode(
        id="c_tup",
        op_type="ConvGeneralDilated",
        inputs=["img", "filt"],
        attributes={
            "window_strides": [2, 2],
            "padding": [[1, 1], [1, 1]],
            "dimension_numbers": [[0, 3, 1, 2], [3, 2, 0, 1], [0, 3, 1, 2]],
        },
    )
    g.nodes["c_nchw"] = LogicalNode(
        id="c_nchw",
        op_type="ConvGeneralDilated",
        inputs=["img", "filt"],
        attributes={"padding": "VALID", "dimension_numbers": ["NCHW", "OIHW", "NCHW"]},
    )
    g.nodes["c_bare"] = LogicalNode(
        id="c_bare",
        op_type="ConvGeneralDilated",
        inputs=["img", "filt"],
        attributes={"padding": [[1]], "config": "NCHW"},
    )
    g.nodes["c_nopad"] = LogicalNode(
        id="c_nopad",
        op_type="ConvGeneralDilated",
        inputs=["img", "filt"],
        attributes={"config": "NCHW"},
    )
    g.nodes["p_max"] = LogicalNode(
        id="p_max",
        op_type="ReduceWindow",
        inputs=["c_nhwc"],
        attributes={"computation": "max", "window_dimensions": [1, 1, 2, 2], "window_strides": [1, 1, 2, 2]},
    )
    g.nodes["p_bare"] = LogicalNode(id="p_bare", op_type="ReduceWindow", inputs=["c_bare"])
    g.nodes["out_p2"] = LogicalNode(
        id="out_p2",
        op_type="ReduceWindow",
        inputs=["p_max"],
        attributes={"computation": "avg", "window_dimensions": [2, 2], "window_strides": [2, 2]},
    )

    out_onnx = CanonicalizeOpNamesPass(_DummyCapability("edge_onnx"))(g)
    assert out_onnx.nodes["m1"].op_type == "MatMul" and out_onnx.nodes["m1"].domain == "ai.onnx"
    assert out_onnx.nodes["s1"].op_type == "Sub"
    assert out_onnx.nodes["u1"].op_type == "CustomUnregisteredOp"
    assert out_onnx.nodes["c_nhwc"].op_type == "Transpose"
    assert "c_nhwc_to_nchw" in out_onnx.nodes
    assert "c_nhwc_to_oihw" in out_onnx.nodes
    assert out_onnx.nodes["c_nhwc_nchw_conv"].op_type == "Conv"
    assert out_onnx.nodes["c_tup_nchw_conv"].attributes["pads"] == [1, 1, 1, 1]
    assert out_onnx.nodes["c_nchw"].op_type == "Conv"
    assert out_onnx.nodes["p_max"].op_type == "MaxPool"
    assert out_onnx.nodes["out_p2"].op_type == "AveragePool"

    # Non-NCHW backend skips NHWC transpose wrapping
    out_jax = canonicalize_op_names_pass(g, target_backend="jax")
    assert out_jax.nodes["c_nhwc"].op_type == "Conv"
    assert "c_nhwc_to_nchw" not in out_jax.nodes

    # Check registered typed passes
    assert "canonicalize_op_names" in REGISTERED_TYPED_PASSES
    assert "decompose_composite_nn" in REGISTERED_TYPED_PASSES
    _ = (CANONICALIZE_OP_NAMES_TYPED_PASS, DECOMPOSE_COMPOSITE_NN_TYPED_PASS)


def test_decompose_all_composite_nn_ops_and_capability_filtering() -> None:
    """Verify decomposition of all 14 composite NN op families and capability-driven native retention."""
    assert _attr_float({}, "eps", 1e-5) == 1e-5
    assert _attr_float({"eps": 1e-6}, "eps", 1e-5) == 1e-6
    assert _attr_int({}, "axis", -1) == -1
    assert _attr_int({"axis": 2}, "axis", -1) == 2
    assert _norm_shape_tuple(LogicalNode(id="ns", op_type="Relu", shape_metadata=None)) is None

    g = LogicalGraph(
        name="FullCompositeZoo",
        inputs=["x", "w", "b", "rm", "rv", "q", "k", "v", "mask", "cos", "sin", "idx"],
        outputs=["final_out"],
    )
    g.nodes["rms1"] = LogicalNode(id="rms1", op_type="RMSNorm", inputs=["x"], shape_metadata=(2, 4))
    g.nodes["rms2"] = LogicalNode(id="rms2", op_type="RMSNorm", inputs=["rms1", "w"], shape_metadata=(2, 4))
    g.nodes["ln1"] = LogicalNode(id="ln1", op_type="LayerNormalization", inputs=["rms2"], shape_metadata=(2, 4))
    g.nodes["ln3"] = LogicalNode(
        id="ln3", op_type="LayerNormalization", inputs=["ln1", "w", "b"], shape_metadata=(2, 4)
    )
    g.nodes["bn1"] = LogicalNode(id="bn1", op_type="BatchNormalization", inputs=["ln3"], shape_metadata=(2, 4))
    g.nodes["bn5"] = LogicalNode(
        id="bn5",
        op_type="BatchNormalization",
        inputs=["bn1", "w", "b", "rm", "rv"],
        shape_metadata=(2, 4),
    )
    g.nodes["gelu"] = LogicalNode(id="gelu", op_type="Gelu", inputs=["bn5"], shape_metadata=(2, 4))
    g.nodes["silu"] = LogicalNode(id="silu", op_type="Silu", inputs=["gelu"], shape_metadata=(2, 4))
    g.nodes["swiglu1"] = LogicalNode(id="swiglu1", op_type="SwiGLU", inputs=["silu"], shape_metadata=(2, 2))
    g.nodes["swiglu2"] = LogicalNode(id="swiglu2", op_type="SwiGLU", inputs=["silu", "w"], shape_metadata=(2, 4))
    g.nodes["geglu2"] = LogicalNode(id="geglu2", op_type="GeGLU", inputs=["swiglu2", "w"], shape_metadata=(2, 4))
    g.nodes["sm"] = LogicalNode(id="sm", op_type="Softmax", inputs=["geglu2"], attributes={"axis": -1})
    g.nodes["lsm"] = LogicalNode(id="lsm", op_type="LogSoftmax", inputs=["sm"], attributes={"axis": -1})
    g.nodes["rope1"] = LogicalNode(id="rope1", op_type="RoPE", inputs=["q"], attributes={"offset": 1})
    g.nodes["rope3"] = LogicalNode(id="rope3", op_type="RoPE", inputs=["rope1", "cos", "sin"])
    g.nodes["gqa"] = LogicalNode(
        id="gqa",
        op_type="GroupedQueryAttention",
        inputs=["rope3", "k", "v", "mask"],
        attributes={"num_heads": 4, "num_kv_heads": 2, "scale": 0.25, "soft_cap": 30.0},
        shape_metadata=(1, 4, 2, 4),
    )
    g.nodes["mha"] = LogicalNode(id="mha", op_type="MultiHeadAttention", inputs=["q", "k", "v"])
    g.nodes["oh"] = LogicalNode(id="oh", op_type="OneHot", inputs=["idx"], attributes={"depth": 4})
    g.nodes["final_out"] = LogicalNode(id="final_out", op_type="Add", inputs=["lsm", "gqa"])

    # Full decomposition (no native composite support, e.g. pure_python / llvm_cpp / metal)
    lowered = DecomposeCompositeNNOpsPass()(g)
    banned_composites = {
        "RMSNorm",
        "LayerNormalization",
        "BatchNormalization",
        "Gelu",
        "Silu",
        "SwiGLU",
        "GeGLU",
        "Softmax",
        "LogSoftmax",
        "RoPE",
        "GroupedQueryAttention",
        "MultiHeadAttention",
        "OneHot",
    }
    emitted_ops = {n.op_type for n in lowered.nodes.values()}
    assert emitted_ops.isdisjoint(banned_composites)
    assert isinstance(prove_acyclic_sorted(lowered), Ok)
    assert isinstance(prove_fully_verified(lowered), Ok)

    # Capability-driven retention for edge_onnx keeps native ONNX ops (Softmax, LayerNormalization, etc.)
    lowered_onnx = decompose_composite_nn_ops_pass(g, capability_bundle=_DummyCapability("edge_onnx"))
    onnx_ops = {n.op_type for n in lowered_onnx.nodes.values()}
    assert "Softmax" in onnx_ops
    assert "LayerNormalization" in onnx_ops
    assert "RMSNorm" not in onnx_ops
    assert "GroupedQueryAttention" not in onnx_ops

    # String backend name & explicit native_ops override
    lowered_str = decompose_composite_nn_ops_pass(g, capability_bundle="mlx")
    assert "RoPE" in {n.op_type for n in lowered_str.nodes.values()}
    lowered_custom = decompose_composite_nn_ops_pass(g, native_ops=frozenset({"RMSNorm"}))
    assert "RMSNorm" in {n.op_type for n in lowered_custom.nodes.values()}
