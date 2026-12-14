"""Tests for Workstream 3: VJP/JVP rules, zero-grad ops, multi-output Split AD, and zoo grad_proven."""

from __future__ import annotations

from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import LogicalGraph, LogicalNode, Ok, TensorSpec

from ml_switcheroo_compiler.transforms._autodiff_grad_api import grad_proven
from ml_switcheroo_compiler.transforms.autodiff_rules import custom_rules as _custom_rules
from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_composite_nn import (
    _tangent_at,
    batch_norm_jvp,
    batch_normalization_jvp,
    batch_normalization_vjp,
    geglu_jvp,
    geglu_vjp,
    gqa_jvp,
    gqa_vjp,
    layer_norm_jvp,
    layer_normalization_jvp,
    layer_normalization_vjp,
    mha_jvp,
    mha_vjp,
    rms_norm_alias_jvp,
    rms_norm_alias_vjp,
    rms_norm_jvp,
    rope_alias_jvp,
    rope_alias_vjp,
    rope_jvp,
    rope_vjp,
    sdpa_jvp,
    sdpa_vjp,
    silu_caps_jvp,
    silu_caps_vjp,
    silu_jvp,
    silu_vjp,
    swiglu_jvp,
    swiglu_vjp,
)
from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_shape_window import (
    _first_tangent,
    _window_volume,
    broadcast_in_dim_jvp,
    broadcast_in_dim_vjp,
    broadcast_to_jvp,
    broadcast_to_vjp,
    gather_jvp,
    gather_vjp,
    reduce_window_jvp,
    reduce_window_vjp,
    repeat_jvp,
    repeat_vjp,
    slice_vjp,
    split_jvp,
    split_vjp,
    squeeze_vjp,
    take_along_axis_jvp,
    take_along_axis_vjp,
    take_jvp,
    take_vjp,
    tile_jvp,
    tile_vjp,
    tril_jvp,
    tril_vjp,
    triu_jvp,
    triu_vjp,
    unsqueeze_jvp,
    unsqueeze_vjp,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.common import UnconnectedGradients
from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import _JVP_REGISTRY
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import _VJP_REGISTRY


def _base_graph() -> LogicalGraph:
    """Create a small graph with typed inputs ``x``, ``w``, ``idx``, ``k``, ``v``, ``c``, ``s``.

    Returns:
        LogicalGraph: Seed graph for unit testing VJP/JVP rules.
    """
    g = LogicalGraph(name="AdTest")
    specs: dict[str, tuple[int, ...]] = {
        "x": (2, 4),
        "w": (4,),
        "b": (4,),
        "idx": (2, 2),
        "k": (2, 4),
        "v": (2, 4),
        "m": (2, 2),
        "c": (2, 4),
        "s": (2, 4),
        "cot": (2, 4),
        "dx": (2, 4),
        "dk": (2, 4),
        "dv": (2, 4),
    }
    for nid, shp in specs.items():
        g.nodes[nid] = LogicalNode(id=nid, op_type="Input", domain="ai.onnx", inputs=[], shape_metadata=shp)
    return g


def test_zero_grad_creation_ops_registered() -> None:
    """Verify all Workstream 3 creation/shape ops have explicit VJP and JVP zero-gradient rules."""
    _ = _custom_rules.CUSTOM_OP_DICTIONARIES
    for op in ("FullLike", "ZerosLike", "OnesLike", "Zeros", "Ones", "Arange", "OneHot"):
        assert op in _VJP_REGISTRY, f"Missing VJP for {op}"
        assert op in _JVP_REGISTRY, f"Missing JVP for {op}"
        g = _base_graph()
        n = LogicalNode(id="z_op", op_type=op, inputs=["x"], shape_metadata=(2, 4))
        g.nodes["z_op"] = n
        adjs = _VJP_REGISTRY[op](g, n, "cot")
        assert adjs == (UnconnectedGradients.ZERO,)


def test_shape_window_and_indexing_vjp_jvp_rules() -> None:
    """Verify VJP and JVP rules for ReduceWindow, TakeAlongAxis, Take, Gather, Broadcast, Repeat, Tile, Tril, Triu."""
    g = _base_graph()
    assert _first_tangent("dx") == "dx"
    assert _first_tangent(["dx", "dk"]) == "dx"
    assert _first_tangent([]) == ""
    assert _window_volume({}) == 1.0
    assert _window_volume({"window_dimensions": [2, 2, -1]}) == 4.0

    # ReduceWindow: max, avg, sum
    for comp in ("max", "avg", "sum"):
        n_rw = LogicalNode(
            id=f"rw_{comp}",
            op_type="ReduceWindow",
            inputs=["x", "c"],
            attributes={"computation": comp, "window_dimensions": [2, 2]},
            shape_metadata=(1, 2),
        )
        g.nodes[n_rw.id] = n_rw
        adjs_rw = reduce_window_vjp(g, n_rw, "cot")
        assert len(adjs_rw) == 2 and adjs_rw[1] is UnconnectedGradients.ZERO
        assert reduce_window_jvp(g, n_rw, ["dx", "c"]) in g.nodes

    # TakeAlongAxis, Take, Gather
    n_taa = LogicalNode(
        id="taa", op_type="TakeAlongAxis", inputs=["x", "idx"], attributes={"axis": 1}, shape_metadata=(2, 2)
    )
    n_take = LogicalNode(id="tk", op_type="Take", inputs=["x", "idx"], attributes={"axis": 0}, shape_metadata=(2, 2))
    n_gat = LogicalNode(id="gt", op_type="Gather", inputs=["x", "idx"], attributes={"axis": 0}, shape_metadata=(2, 2))
    for node_i, vjp_fn, jvp_fn in (
        (n_taa, take_along_axis_vjp, take_along_axis_jvp),
        (n_take, take_vjp, take_jvp),
        (n_gat, gather_vjp, gather_jvp),
    ):
        g.nodes[node_i.id] = node_i
        adjs = vjp_fn(g, node_i, "cot")
        assert len(adjs) == 2 and adjs[1] is UnconnectedGradients.ZERO
        assert jvp_fn(g, node_i, ["dx", "idx"]) in g.nodes

    # BroadcastTo (with shape reduction & fallback without shape metadata) + BroadcastInDim
    g.nodes["x1"] = LogicalNode(id="x1", op_type="Input", inputs=[], shape_metadata=(1, 4))
    n_bto = LogicalNode(id="bto", op_type="BroadcastTo", inputs=["x1"], shape_metadata=(3, 2, 4))
    g.nodes["bto"] = n_bto
    assert len(broadcast_to_vjp(g, n_bto, "cot")) == 1
    assert broadcast_to_jvp(g, n_bto, ["dx"]) in g.nodes

    n_bid = LogicalNode(id="bid", op_type="BroadcastInDim", inputs=["x"], shape_metadata=(2, 4))
    g.nodes["bid"] = n_bid
    assert len(broadcast_in_dim_vjp(g, n_bid, "cot")) == 1
    assert broadcast_in_dim_jvp(g, n_bid, ["dx"]) in g.nodes

    g.nodes["x_empty"] = LogicalNode(id="x_empty", op_type="Input", inputs=[], shape_metadata=None)
    n_bto_empty = LogicalNode(id="bto_e", op_type="BroadcastTo", inputs=["x_empty"], shape_metadata=None)
    g.nodes["bto_e"] = n_bto_empty
    assert len(broadcast_to_vjp(g, n_bto_empty, "cot")) == 1


def test_repeat_tile_triangular_split_unsqueeze_vjp_jvp() -> None:
    """Verify VJP and JVP rules for Repeat, Tile, Tril, Triu, Split, and Unsqueeze."""
    g = _base_graph()
    n_rep = LogicalNode(
        id="rep", op_type="Repeat", inputs=["x"], attributes={"axis": -1, "repeats": 2}, shape_metadata=(2, 8)
    )
    g.nodes["rep"] = n_rep
    assert len(repeat_vjp(g, n_rep, "cot")) == 1
    assert repeat_jvp(g, n_rep, ["dx"]) in g.nodes

    n_tile = LogicalNode(id="tl", op_type="Tile", inputs=["x", "idx"], shape_metadata=(4, 8))
    g.nodes["tl"] = n_tile
    assert len(tile_vjp(g, n_tile, "cot")) == 2
    assert tile_jvp(g, n_tile, ["dx", "idx"]) in g.nodes

    # Tile with missing input shape hits no-Reshape branch
    g.nodes["x_noshape"] = LogicalNode(id="x_noshape", op_type="Input", inputs=[], shape_metadata=None)
    n_tile_ns = LogicalNode(id="tl_ns", op_type="Tile", inputs=["x_noshape"], shape_metadata=None)
    g.nodes["tl_ns"] = n_tile_ns
    assert len(tile_vjp(g, n_tile_ns, "cot")) == 1

    for op_name, vfn, jfn in (
        ("Tril", tril_vjp, tril_jvp),
        ("Triu", triu_vjp, triu_jvp),
        ("Split", split_vjp, split_jvp),
        ("Unsqueeze", unsqueeze_vjp, unsqueeze_jvp),
    ):
        node_op = LogicalNode(
            id=op_name.lower(),
            op_type=op_name,
            inputs=["x"],
            attributes={"axis": 0, "axes": [0]},
            shape_metadata=(2, 4),
        )
        g.nodes[node_op.id] = node_op
        assert len(vfn(g, node_op, "cot")) == 1
        assert jfn(g, node_op, ["dx"]) in g.nodes

    n_sq = LogicalNode(id="sq", op_type="Squeeze", inputs=["x"], attributes={"axes": [0]}, shape_metadata=(4,))
    n_sl = LogicalNode(
        id="sl",
        op_type="Slice",
        inputs=["x"],
        attributes={"starts": [0], "ends": [1], "axes": [0], "steps": [1]},
        shape_metadata=(1, 4),
    )
    g.nodes["sq"] = n_sq
    g.nodes["sl"] = n_sl
    assert len(squeeze_vjp(g, n_sq, "cot")) == 1
    assert len(slice_vjp(g, n_sl, "cot")) == 1


def test_composite_nn_vjp_and_jvp_rules() -> None:
    """Verify VJP and JVP rules for norms, Silu, SwiGLU, GeGLU, RoPE, SDPA, MHA, and GQA."""
    g = _base_graph()
    assert _tangent_at("dx", 0) == "dx"
    assert _tangent_at("dx", 1) == ""
    assert _tangent_at(["dx", "dk"], 1) == "dk"
    assert _tangent_at(["dx"], 2) == ""

    # Norms (1-input and 2/3-input)
    n_rms = LogicalNode(id="rms", op_type="RmsNorm", inputs=["x", "w"], shape_metadata=(2, 4))
    n_rms_1 = LogicalNode(id="rms1", op_type="RMSNorm", inputs=["x"], shape_metadata=(2, 4))
    n_bn = LogicalNode(id="bn", op_type="BatchNormalization", inputs=["x", "w", "b"], shape_metadata=(2, 4))
    n_ln = LogicalNode(id="ln", op_type="LayerNormalization", inputs=["x", "w", "b"], shape_metadata=(2, 4))
    for n in (n_rms, n_rms_1, n_bn, n_ln):
        g.nodes[n.id] = n

    assert len(rms_norm_alias_vjp(g, n_rms, "cot")) == 2
    assert rms_norm_jvp(g, n_rms_1, ["dx"]) in g.nodes
    assert rms_norm_alias_jvp(g, n_rms, ["dx", "w"]) in g.nodes
    assert len(batch_normalization_vjp(g, n_bn, "cot")) == 3
    assert batch_normalization_jvp(g, n_bn, ["dx", "w", "b"]) in g.nodes
    assert batch_norm_jvp(g, n_bn, ["dx", "w", "b"]) in g.nodes
    assert len(layer_normalization_vjp(g, n_ln, "cot")) == 3
    assert layer_normalization_jvp(g, n_ln, ["dx", "w", "b"]) in g.nodes
    assert layer_norm_jvp(g, n_ln, ["dx", "w", "b"]) in g.nodes

    # Silu / SiLU
    n_silu = LogicalNode(id="silu", op_type="Silu", inputs=["x"], shape_metadata=(2, 4))
    g.nodes["silu"] = n_silu
    assert len(silu_vjp(g, n_silu, "cot")) == 1
    assert silu_jvp(g, n_silu, ["dx"]) in g.nodes
    assert len(silu_caps_vjp(g, n_silu, "cot")) == 1
    assert silu_caps_jvp(g, n_silu, ["dx"]) in g.nodes

    # SwiGLU & GeGLU (both 1-input and 2-input forms)
    for op_name, vfn, jfn in (("SwiGLU", swiglu_vjp, swiglu_jvp), ("GeGLU", geglu_vjp, geglu_jvp)):
        n1 = LogicalNode(id=f"{op_name}_1", op_type=op_name, inputs=["x"], shape_metadata=(2, 2))
        n2 = LogicalNode(id=f"{op_name}_2", op_type=op_name, inputs=["x", "k"], shape_metadata=(2, 4))
        g.nodes[n1.id] = n1
        g.nodes[n2.id] = n2
        assert len(vfn(g, n1, "cot")) == 1
        assert len(vfn(g, n2, "cot")) == 2
        assert jfn(g, n1, ["dx"]) in g.nodes
        assert jfn(g, n2, ["dx", "dk"]) in g.nodes

    # RoPE / Rope (1-input and 3-input forms)
    n_rope1 = LogicalNode(id="rp1", op_type="RoPE", inputs=["x"], shape_metadata=(2, 4))
    n_rope3 = LogicalNode(id="rp3", op_type="Rope", inputs=["x", "c", "s"], shape_metadata=(2, 4))
    g.nodes["rp1"] = n_rope1
    g.nodes["rp3"] = n_rope3
    assert len(rope_vjp(g, n_rope1, "cot")) == 1
    assert len(rope_alias_vjp(g, n_rope3, "cot")) == 3
    assert rope_jvp(g, n_rope1, ["dx"]) in g.nodes
    assert rope_alias_jvp(g, n_rope3, ["dx", "c", "s"]) in g.nodes

    # Attention: SDPA, MHA, GQA (3-input and 4-input with mask)
    for op_name, vfn, jfn in (
        ("ScaledDotProductAttention", sdpa_vjp, sdpa_jvp),
        ("MultiHeadAttention", mha_vjp, mha_jvp),
        ("GroupedQueryAttention", gqa_vjp, gqa_jvp),
    ):
        n_a = LogicalNode(id=f"{op_name}_a", op_type=op_name, inputs=["x", "k", "v", "m"], shape_metadata=(2, 4))
        g.nodes[n_a.id] = n_a
        adjs = vfn(g, n_a, "cot")
        assert len(adjs) == 4 and adjs[3] is UnconnectedGradients.ZERO
        assert jfn(g, n_a, ["dx", "dk", "dv", "m"]) in g.nodes


def test_grad_proven_on_multi_output_split_and_zoo_subgraphs() -> None:
    """Verify ``grad_proven`` differentiates multi-output Split plus CNN, NanoGPT, Gemma 4, and Qwen 3 subgraphs."""
    # 1. Multi-output Split + GroupedQueryAttention + RMSNorm + RoPE + SwiGLU + FullLike (Qwen 3 / Gemma 4)
    g = LogicalGraph(name="TransformerBlock", inputs=["x", "w_norm", "unused_in"])
    g.input_specs["x"] = TensorSpec(shape=(2, 4, 12), dtype=IRDType("float32"))
    g.input_specs["w_norm"] = TensorSpec(shape=(12,), dtype=IRDType("float32"))
    g.input_specs["unused_in"] = TensorSpec(shape=(2,), dtype=IRDType("float32"))
    g.nodes["fl"] = LogicalNode(
        id="fl", op_type="FullLike", domain="ml.switcheroo.custom", inputs=["x"], shape_metadata=(2, 4, 12)
    )
    g.nodes["norm"] = LogicalNode(
        id="norm", op_type="RMSNorm", domain="ml.switcheroo.custom", inputs=["x", "w_norm"], shape_metadata=(2, 4, 12)
    )
    g.nodes["qkv_split"] = LogicalNode(
        id="qkv_split",
        op_type="Split",
        domain="ai.onnx",
        inputs=["norm"],
        outputs=["qkv_q", "qkv_k", "qkv_v", "qkv_unused"],
        attributes={"axis": -1, "num_outputs": 4},
        shape_metadata=(2, 4, 3),
    )
    g.nodes["q_rot"] = LogicalNode(
        id="q_rot", op_type="RoPE", domain="ml.switcheroo.custom", inputs=["qkv_q"], shape_metadata=(2, 4, 3)
    )
    g.nodes["attn"] = LogicalNode(
        id="attn",
        op_type="GroupedQueryAttention",
        domain="ml.switcheroo.custom",
        inputs=["q_rot", "qkv_k", "qkv_v"],
        shape_metadata=(2, 4, 3),
    )
    g.nodes["mlp"] = LogicalNode(
        id="mlp", op_type="SwiGLU", domain="ml.switcheroo.custom", inputs=["attn", "qkv_v"], shape_metadata=(2, 4, 3)
    )
    g.nodes["loss"] = LogicalNode(id="loss", op_type="ReduceSum", domain="ai.onnx", inputs=["mlp"], shape_metadata=())
    g.outputs = ["loss"]

    res = grad_proven(g, wrt=["x", "w_norm", "unused_in"], output_id="loss")
    assert isinstance(res, Ok), f"Expected Ok, got {res}"
    grad_graph = res.value.graph
    assert any(n.op_type == "Concat" for n in grad_graph.nodes.values())

    # 2. CNN + ReduceWindow + BatchNormalization + TakeAlongAxis loss
    g_cnn = LogicalGraph(name="CnnBlock", inputs=["img", "scale", "bias", "targets"])
    g_cnn.nodes["bn"] = LogicalNode(
        id="bn",
        op_type="BatchNormalization",
        domain="ai.onnx",
        inputs=["img", "scale", "bias"],
        shape_metadata=(2, 4, 4, 3),
    )
    g_cnn.nodes["pool"] = LogicalNode(
        id="pool",
        op_type="ReduceWindow",
        domain="ml.switcheroo.custom",
        inputs=["bn"],
        attributes={"computation": "max", "window_dimensions": [1, 2, 2, 1]},
        shape_metadata=(2, 2, 2, 3),
    )
    g_cnn.nodes["nll"] = LogicalNode(
        id="nll",
        op_type="TakeAlongAxis",
        domain="ml.switcheroo.custom",
        inputs=["pool", "targets"],
        attributes={"axis": -1},
        shape_metadata=(2, 2, 2, 1),
    )
    g_cnn.nodes["loss"] = LogicalNode(
        id="loss", op_type="ReduceSum", domain="ai.onnx", inputs=["nll"], shape_metadata=()
    )
    g_cnn.outputs = ["loss"]

    res_cnn = grad_proven(g_cnn, wrt=["img", "scale", "bias"], output_id="loss")
    assert isinstance(res_cnn, Ok), f"Expected Ok, got {res_cnn}"

    # 3. Residual Split graph (exercises adjoint accumulation when input already has an adjoint)
    g_res_split = LogicalGraph(name="ResSplit", inputs=["x"])
    g_res_split.nodes["sp"] = LogicalNode(
        id="sp",
        op_type="Split",
        domain="ai.onnx",
        inputs=["x"],
        outputs=["sp_0", "sp_1"],
        attributes={"axis": -1, "num_outputs": 2},
        shape_metadata=(2, 2),
    )
    g_res_split.nodes["cat_back"] = LogicalNode(
        id="cat_back",
        op_type="Concat",
        domain="ai.onnx",
        inputs=["sp_0", "sp_1"],
        attributes={"axis": -1},
        shape_metadata=(2, 4),
    )
    g_res_split.nodes["res"] = LogicalNode(
        id="res",
        op_type="Add",
        domain="ai.onnx",
        inputs=["x", "cat_back"],
        shape_metadata=(2, 4),
    )
    g_res_split.nodes["loss"] = LogicalNode(
        id="loss", op_type="ReduceSum", domain="ai.onnx", inputs=["res"], shape_metadata=()
    )
    g_res_split.outputs = ["loss"]
    res_split = grad_proven(g_res_split, wrt=["x"], output_id="loss")
    assert isinstance(res_split, Ok), f"Expected Ok for residual split, got {res_split}"
