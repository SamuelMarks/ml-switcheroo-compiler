"""Unit and finite-difference gradcheck tests for v0.0.6 autodiff rules and pre/post-AD canonicalization."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Err, LogicalGraph, LogicalNode, Ok, TensorSpec

from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.grad.api import RegisterGradient
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.transforms._autodiff_pre_post_norm import (
    canonicalize_post_autodiff_graph,
    normalize_primal_for_autodiff,
)
from ml_switcheroo_compiler.transforms.autodiff import grad_proven
from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_indexing_loss import (
    where_lower_vjp,
    where_vjp,
)
from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_layout_conv import (
    cast_vjp,
    concat_vjp,
    concatenate_vjp,
    constant_of_shape_vjp,
    conv_general_dilated_vjp,
    permute_vjp,
    transpose_vjp,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.common import UnconnectedGradients
from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import (
    _JVP_REGISTRY,
    freeze_canonical_builtin_jvps,
    get_jvp,
    get_jvp_dictionary,
    has_jvp,
    register_jvp,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import (
    _VJP_REGISTRY,
    freeze_canonical_builtin_vjps,
    get_vjp,
    get_vjp_dictionary,
    has_vjp,
    register_vjp,
)
from ml_switcheroo_compiler.verification import (
    build_float_tensor,
    check_tensor_equivalence,
    coerce_interpreter_value_to_tensor,
    extract_tensor_floats,
    generate_seeded_tensor,
)


def test_idempotent_and_strict_vjp_jvp_registries() -> None:
    """Verify idempotent canonical VJP/JVP preservation, strict duplicate rejection, and cleared fallback."""
    freeze_canonical_builtin_vjps()
    freeze_canonical_builtin_jvps()
    orig_transpose_vjp = get_vjp("Transpose")

    @register_vjp("Transpose")
    def _ignored_override(
        graph: LogicalGraph,
        node: LogicalNode,
        cotangent: str,
    ) -> Sequence[str | UnconnectedGradients | None]:
        """Attempted non-strict duplicate Transpose VJP override.

        Args:
            graph (LogicalGraph): Target graph.
            node (LogicalNode): Forward node.
            cotangent (str): Cotangent ID.

        Returns:
            Sequence[str | UnconnectedGradients | None]: Dummy empty list.
        """
        _ = (graph, node, cotangent)
        return [None]

    assert get_vjp("Transpose") is orig_transpose_vjp

    with pytest.raises(ValueError, match="already registered"):

        @register_vjp("Transpose", strict=True)
        def _strict_clash(
            graph: LogicalGraph,
            node: LogicalNode,
            cotangent: str,
        ) -> Sequence[str | UnconnectedGradients | None]:
            """Attempted strict duplicate Transpose VJP override.

            Args:
                graph (LogicalGraph): Target graph.
                node (LogicalNode): Forward node.
                cotangent (str): Cotangent ID.

            Returns:
                Sequence[str | UnconnectedGradients | None]: Dummy list.
            """
            _ = (graph, node, cotangent)
            return [None]

    saved_vjp = dict(_VJP_REGISTRY)
    try:
        _VJP_REGISTRY.clear()
        assert isinstance(get_vjp_dictionary("Transpose"), Ok)
        assert has_vjp("Transpose") is True
        assert get_vjp("Transpose") is orig_transpose_vjp
    finally:
        _VJP_REGISTRY.update(saved_vjp)

    orig_add_jvp = get_jvp("Add")

    @register_jvp("Add")
    def _ignored_jvp(
        graph: LogicalGraph,
        node: LogicalNode,
        tangents: Sequence[str] | str,
    ) -> str:
        """Attempted non-strict duplicate Add JVP override.

        Args:
            graph (LogicalGraph): Target graph.
            node (LogicalNode): Forward node.
            tangents (Sequence[str] | str): Tangent IDs.

        Returns:
            str: Dummy ID.
        """
        _ = (graph, node, tangents)
        return "noop"

    assert get_jvp("Add") is orig_add_jvp

    with pytest.raises(ValueError, match="already registered"):

        @register_jvp("Add", strict=True)
        def _strict_jvp_clash(
            graph: LogicalGraph,
            node: LogicalNode,
            tangents: Sequence[str] | str,
        ) -> str:
            """Attempted strict duplicate Add JVP override.

            Args:
                graph (LogicalGraph): Target graph.
                node (LogicalNode): Forward node.
                tangents (Sequence[str] | str): Tangent IDs.

            Returns:
                str: Dummy ID.
            """
            _ = (graph, node, tangents)
            return "noop"

    saved_jvp = dict(_JVP_REGISTRY)
    try:
        _JVP_REGISTRY.clear()
        assert isinstance(get_jvp_dictionary("Add"), Ok)
        assert has_jvp("Add") is True
        assert get_jvp("Add") is orig_add_jvp
    finally:
        _JVP_REGISTRY.update(saved_jvp)

    orig_where_vjp = get_vjp("Where")

    @RegisterGradient("Where")
    def _non_strict_reg_grad(
        graph: LogicalGraph,
        node: LogicalNode,
        cotangent: str,
    ) -> Sequence[str | UnconnectedGradients | None]:
        """Attempted non-strict RegisterGradient override.

        Args:
            graph (LogicalGraph): Target graph.
            node (LogicalNode): Forward node.
            cotangent (str): Cotangent ID.

        Returns:
            Sequence[str | UnconnectedGradients | None]: Dummy list.
        """
        _ = (graph, node, cotangent)
        return [None]

    assert get_vjp("Where") is orig_where_vjp
    with pytest.raises(ValueError, match="already registered"):

        @RegisterGradient("Where", strict=True)
        def _strict_reg_grad(
            graph: LogicalGraph,
            node: LogicalNode,
            cotangent: str,
        ) -> Sequence[str | UnconnectedGradients | None]:
            """Attempted strict duplicate RegisterGradient override.

            Args:
                graph (LogicalGraph): Target graph.
                node (LogicalNode): Forward node.
                cotangent (str): Cotangent ID.

            Returns:
                Sequence[str | UnconnectedGradients | None]: Dummy list.
            """
            _ = (graph, node, cotangent)
            return [None]


def test_direct_layout_cast_concat_constshape_where_vjp_branches() -> None:
    """Exercise all direct analytical VJP helper branches in _custom_rules_layout_conv and indexing_loss."""
    g_tp = LogicalGraph(
        input_specs={"x4": TensorSpec(shape=(1, 2, 3, 4), dtype=IRDType("float32"))},
        nodes=[
            LogicalNode(id="x_unk", op_type="Input"),
            LogicalNode(id="x3", op_type="Input", shape_metadata=(2, 3, 4)),
        ],
    )
    res_inv = transpose_vjp(
        g_tp,
        LogicalNode(id="tp4", op_type="Transpose", inputs=["x4"], attributes={"perm": [0, 3, 1, 2]}),
        "dy",
    )
    assert isinstance(res_inv[0], str) and g_tp.nodes[res_inv[0]].attributes["perm"] == [0, 2, 3, 1]

    res_rev = permute_vjp(g_tp, LogicalNode(id="pm3", op_type="Permute", inputs=["x3"]), "dy")
    assert isinstance(res_rev[0], str) and g_tp.nodes[res_rev[0]].attributes["perm"] == [2, 1, 0]

    res_unk = transpose_vjp(g_tp, LogicalNode(id="tp_u", op_type="Transpose", inputs=["x_unk"]), "dy")
    assert isinstance(res_unk[0], str) and g_tp.nodes[res_unk[0]].attributes == {}

    assert cast_vjp(LogicalGraph(), LogicalNode(id="c0", op_type="Cast"), "dy") == ()
    g_cast = LogicalGraph(
        input_specs={
            "xf64": TensorSpec(shape=(2,), dtype=IRDType("float64")),
            "xi32": TensorSpec(shape=(2,), dtype=IRDType("int32")),
        },
        nodes=[
            LogicalNode(id="nf16", op_type="Input", dtype=IRDType("float16")),
            LogicalNode(id="nbf16", op_type="Input", dtype=IRDType("bfloat16")),
            LogicalNode(id="nstr", op_type="Input", attributes={"dtype": "float32"}),
            LogicalNode(id="ndef", op_type="Input"),
        ],
    )
    c_f64 = cast_vjp(g_cast, LogicalNode(id="c1", op_type="Cast", inputs=["xf64"]), "dy")
    assert isinstance(c_f64[0], str) and g_cast.nodes[c_f64[0]].attributes["to"] == 11
    c_i32 = cast_vjp(g_cast, LogicalNode(id="c2", op_type="Cast", inputs=["xi32"]), "dy")
    assert c_i32 == (UnconnectedGradients.ZERO,)
    c_f16 = cast_vjp(g_cast, LogicalNode(id="c3", op_type="Cast", inputs=["nf16"]), "dy")
    assert isinstance(c_f16[0], str) and g_cast.nodes[c_f16[0]].attributes["to"] == 10
    c_bf16 = cast_vjp(g_cast, LogicalNode(id="c4", op_type="Cast", inputs=["nbf16"]), "dy")
    assert isinstance(c_bf16[0], str) and g_cast.nodes[c_bf16[0]].attributes["to"] == 16
    c_str = cast_vjp(g_cast, LogicalNode(id="c5", op_type="Cast", inputs=["nstr"]), "dy")
    assert isinstance(c_str[0], str) and g_cast.nodes[c_str[0]].attributes["to"] == 1
    c_def = cast_vjp(g_cast, LogicalNode(id="c6", op_type="Cast", inputs=["ndef"]), "dy")
    assert c_def == ("dy",)

    assert concat_vjp(LogicalGraph(), LogicalNode(id="cc0", op_type="Concat"), "dy") == ()
    g_cc = LogicalGraph(
        input_specs={
            "a": TensorSpec(shape=(2, 3), dtype=IRDType("float32")),
            "b": TensorSpec(shape=(2, 1), dtype=IRDType("float32")),
            "c": TensorSpec(shape=(2, 2), dtype=IRDType("float32")),
        }
    )
    cc_outs = concatenate_vjp(
        g_cc,
        LogicalNode(id="cc3", op_type="Concatenate", inputs=["a", "b", "c"], attributes={"axis": -1}),
        "dy",
    )
    assert len(cc_outs) == 3 and all(s_id in g_cc.nodes for s_id in cc_outs)
    g_cc_unk = LogicalGraph()
    cc_unk = concat_vjp(g_cc_unk, LogicalNode(id="cc_u", op_type="Concat", inputs=["u1", "u2"]), "dy")
    assert len(cc_unk) == 2

    cos_out = constant_of_shape_vjp(
        LogicalGraph(),
        LogicalNode(id="cos1", op_type="ConstantOfShape", inputs=["shp"]),
        "dy",
    )
    assert cos_out == (UnconnectedGradients.NONE,)

    assert where_vjp(LogicalGraph(), LogicalNode(id="w0", op_type="Where", inputs=["c_only"]), "dy") == (
        UnconnectedGradients.NONE,
    )
    g_w = LogicalGraph()
    w_outs = where_lower_vjp(g_w, LogicalNode(id="w1", op_type="where", inputs=["cond", "x", "y"]), "dy")
    assert w_outs[0] is UnconnectedGradients.NONE
    assert isinstance(w_outs[1], str) and isinstance(w_outs[2], str)
    w_upper = where_vjp(g_w, LogicalNode(id="w2", op_type="Where", inputs=["cond", "x", "y"]), "dy")
    assert w_upper[0] is UnconnectedGradients.NONE


def test_conv_general_dilated_vjp_layouts_and_fd_gradcheck() -> None:
    """Verify ConvGeneralDilated analytical VJP across NHWC/HWIO, NCHW/OIHW, OHWI, strides, and bias."""
    g_unk = LogicalGraph()
    unk_res = conv_general_dilated_vjp(
        g_unk,
        LogicalNode(id="cv_unk", op_type="ConvGeneralDilated", inputs=["lx", "rx"]),
        "dy",
    )
    assert len(unk_res) == 2

    # Dict dimension_numbers with OHWI kernel layout and explicit tuple padding
    g_ohwi = LogicalGraph(
        input_specs={
            "x": TensorSpec(shape=(1, 4, 4, 2), dtype=IRDType("float32")),
            "w": TensorSpec(shape=(3, 2, 2, 2), dtype=IRDType("float32")),
            "b": TensorSpec(shape=(3,), dtype=IRDType("float32")),
        }
    )
    cv_ohwi = LogicalNode(
        id="cv_ohwi",
        op_type="ConvGeneralDilated",
        inputs=["x", "w", "b"],
        shape_metadata=(1, 3, 3, 3),
        attributes={
            "dimension_numbers": {"lhs_spec": "NHWC", "rhs_spec": "OHWI", "out_spec": "NHWC"},
            "window_strides": [2, 2],
            "padding": [[1, 1], [1, 1]],
        },
    )
    ohwi_grads = conv_general_dilated_vjp(g_ohwi, cv_ohwi, "dy")
    assert len(ohwi_grads) == 3 and all(isinstance(g_id, str) for g_id in ohwi_grads)

    # Tuple integer dimension_numbers with VALID padding
    g_tup = LogicalGraph(
        input_specs={
            "x": TensorSpec(shape=(1, 2, 4, 4), dtype=IRDType("float32")),
            "w": TensorSpec(shape=(3, 2, 2, 2), dtype=IRDType("float32")),
        }
    )
    cv_tup = LogicalNode(
        id="cv_tup",
        op_type="ConvGeneralDilated",
        inputs=["x", "w"],
        shape_metadata=(1, 3, 3, 3),
        attributes={
            "config": {
                "dimension_numbers": [(0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3)],
                "window_strides": (1, 1),
                "padding": "VALID",
            }
        },
    )
    tup_grads = conv_general_dilated_vjp(g_tup, cv_tup, "dy")
    assert len(tup_grads) == 2 and all(isinstance(g_id, str) for g_id in tup_grads)

    # End-to-end grad_proven + central finite-difference gradcheck on NHWC/HWIO ConvGeneralDilated
    fwd = LogicalGraph(
        name="conv_nhwc_grad",
        inputs=["x", "w"],
        outputs=["loss"],
        input_specs={
            "x": TensorSpec(shape=(1, 3, 3, 1), dtype=IRDType("float32")),
            "w": TensorSpec(shape=(2, 2, 1, 2), dtype=IRDType("float32")),
        },
        nodes=[
            LogicalNode(id="x", op_type="Input", domain="ai.onnx", shape_metadata=(1, 3, 3, 1)),
            LogicalNode(id="w", op_type="Input", domain="ai.onnx", shape_metadata=(2, 2, 1, 2)),
            LogicalNode(
                id="conv",
                op_type="ConvGeneralDilated",
                domain="ml.switcheroo.custom",
                inputs=["x", "w"],
                outputs=["conv"],
                shape_metadata=(1, 2, 2, 2),
                attributes={
                    "dimension_numbers": ("NHWC", "HWIO", "NHWC"),
                    "window_strides": [1, 1],
                    "padding": "VALID",
                },
            ),
            LogicalNode(
                id="loss",
                op_type="ReduceSum",
                domain="ai.onnx",
                inputs=["conv"],
                outputs=["loss"],
                shape_metadata=(),
                attributes={"keepdims": 0},
            ),
        ],
    )
    grad_res = grad_proven(fwd, ["x", "w"], "loss")
    assert isinstance(grad_res, Ok)

    x_t = generate_seeded_tensor((1, 3, 3, 1), seed=11, scale=0.5)
    w_t = generate_seeded_tensor((2, 2, 1, 2), seed=22, scale=0.5)
    with EagerExecutionScope(True):
        bwd_map = evaluate_graph(grad_res.value, {"x": x_t, "w": w_t})
        dw_ana = coerce_interpreter_value_to_tensor(bwd_map[grad_res.value.graph.outputs[1]], (2, 2, 1, 2))
        assert isinstance(dw_ana, Ok)

        eps = 1e-3
        w_vals = list(extract_tensor_floats(w_t))
        fd_w: list[float] = []
        for idx, base_v in enumerate(w_vals):
            vp = list(w_vals)
            vp[idx] = base_v + eps
            vm = list(w_vals)
            vm[idx] = base_v - eps
            lp = coerce_interpreter_value_to_tensor(
                evaluate_graph(fwd, {"x": x_t, "w": build_float_tensor(vp, (2, 2, 1, 2))})["loss"], ()
            )
            lm = coerce_interpreter_value_to_tensor(
                evaluate_graph(fwd, {"x": x_t, "w": build_float_tensor(vm, (2, 2, 1, 2))})["loss"], ()
            )
            assert isinstance(lp, Ok) and isinstance(lm, Ok)
            fd_w.append((extract_tensor_floats(lp.value)[0] - extract_tensor_floats(lm.value)[0]) / (2.0 * eps))
        eq_w = check_tensor_equivalence(dw_ana.value, build_float_tensor(fd_w, (2, 2, 1, 2)), rtol=1e-2, atol=1e-2)
        assert isinstance(eq_w, Ok) and eq_w.value.matched


def test_pre_and_post_ad_canonicalization_batched_matmul_reshape_slice_chex() -> None:
    """Verify pre/post-AD canonicalization for 4D batched MatMul, reshaped broadcast weights, Slice, and chex."""
    primal = LogicalGraph(
        name="batched_attn_and_bcast",
        inputs=["q", "k", "w_ker"],
        outputs=["loss"],
        input_specs={
            "q": TensorSpec(shape=(1, 2, 3, 4), dtype=IRDType("float32")),
            "k": TensorSpec(shape=(1, 2, 4, 3), dtype=IRDType("float32")),
            "w_ker": TensorSpec(shape=(2, 2, 1), dtype=IRDType("float32")),
        },
        nodes=[
            LogicalNode(id="q", op_type="Input", shape_metadata=(1, 2, 3, 4)),
            LogicalNode(id="k", op_type="Input", shape_metadata=(1, 2, 4, 3)),
            LogicalNode(id="w_ker", op_type="Input", shape_metadata=(2, 2, 1)),
            LogicalNode(id="chex_chk", op_type="assert_shape", domain="chex", inputs=["q"]),
            LogicalNode(
                id="q_perm",
                op_type="Permute",
                inputs=["q"],
                outputs=["q_perm"],
                attributes={"dims": [0, 1, 2, 3]},
                shape_metadata=(1, 2, 3, 4),
            ),
            LogicalNode(
                id="scores",
                op_type="MatMul",
                domain="ai.onnx",
                inputs=["q_perm", "k"],
                outputs=["scores"],
                shape_metadata=(1, 2, 3, 3),
            ),
            LogicalNode(
                id="s_const",
                op_type="Constant",
                domain="ai.onnx",
                attributes={"value": [4]},
                shape_metadata=(1,),
            ),
            LogicalNode(
                id="w_flat",
                op_type="Reshape",
                domain="ai.onnx",
                inputs=["w_ker", "s_const"],
                outputs=["w_flat"],
                shape_metadata=(4,),
            ),
            LogicalNode(
                id="sl",
                op_type="Slice",
                domain="ai.onnx",
                inputs=["w_flat"],
                outputs=["sl"],
                attributes={"starts": [0], "ends": [3], "axes": [0], "steps": [1]},
                shape_metadata=(3,),
            ),
            LogicalNode(
                id="added",
                op_type="Add",
                domain="ai.onnx",
                inputs=["scores", "sl"],
                outputs=["added"],
                shape_metadata=(1, 2, 3, 3),
            ),
            LogicalNode(
                id="maxed",
                op_type="Max",
                inputs=["added", "scores"],
                outputs=["maxed"],
                shape_metadata=(1, 2, 3, 3),
            ),
            LogicalNode(
                id="minned",
                op_type="Min",
                inputs=["maxed", "added"],
                outputs=["minned"],
                shape_metadata=(1, 2, 3, 3),
            ),
            LogicalNode(
                id="loss",
                op_type="ReduceSum",
                domain="ai.onnx",
                inputs=["minned"],
                outputs=["loss"],
                attributes={"keepdims": 0},
                shape_metadata=(),
            ),
        ],
    )
    norm_p = normalize_primal_for_autodiff(primal)
    assert "chex_chk" not in norm_p.nodes
    assert norm_p.nodes["q_perm"].op_type == "Transpose"
    assert norm_p.nodes["maxed"].op_type == "Maximum"
    assert norm_p.nodes["minned"].op_type == "Minimum"
    assert len(norm_p.nodes["w_flat"].inputs) == 1

    grad_res = grad_proven(primal, ["q", "k", "w_ker"], "loss")
    assert isinstance(grad_res, Ok)

    q_t = generate_seeded_tensor((1, 2, 3, 4), seed=1)
    k_t = generate_seeded_tensor((1, 2, 4, 3), seed=2)
    w_t = generate_seeded_tensor((2, 2, 1), seed=3)
    with EagerExecutionScope(True):
        g_map = evaluate_graph(grad_res.value, {"q": q_t, "k": k_t, "w_ker": w_t})
        dq = coerce_interpreter_value_to_tensor(g_map[grad_res.value.graph.outputs[0]], (1, 2, 3, 4))
        dk = coerce_interpreter_value_to_tensor(g_map[grad_res.value.graph.outputs[1]], (1, 2, 4, 3))
        dw = coerce_interpreter_value_to_tensor(g_map[grad_res.value.graph.outputs[2]], (2, 2, 1))
        assert isinstance(dq, Ok) and isinstance(dk, Ok) and isinstance(dw, Ok)


def test_post_ad_synthetic_broadcast_squeeze_unsqueeze_and_cycle_branches() -> None:
    """Cover BroadcastReduce, BroadcastLike, Squeeze/Unsqueeze/Transpose unbroadcast, and cyclic passthrough."""
    raw = LogicalGraph(
        name="synthetic_bwd",
        inputs=["p_scalar", "p_vec", "p_mat"],
        outputs=["br_same", "usq", "tp_short"],
        input_specs={
            "p_scalar": TensorSpec(shape=(), dtype=IRDType("float32")),
            "p_vec": TensorSpec(shape=(3,), dtype=IRDType("float32")),
            "p_mat": TensorSpec(shape=(2, 3), dtype=IRDType("float32")),
        },
        nodes=[
            LogicalNode(id="g_mat", op_type="Input", domain="custom", shape_metadata=(2, 3), attributes={"bad": 1}),
            LogicalNode(id="g_4d", op_type="Input", shape_metadata=(4, 2, 3)),
            LogicalNode(id="br_sc", op_type="BroadcastReduce", inputs=["g_mat", "p_scalar"]),
            LogicalNode(id="br_same", op_type="BroadcastReduce", inputs=["g_mat", "p_mat"]),
            LogicalNode(id="br_lead", op_type="BroadcastReduce", inputs=["g_mat", "p_vec"]),
            LogicalNode(id="bl_1", op_type="BroadcastLike", inputs=["br_sc", "p_mat"]),
            LogicalNode(
                id="sq",
                op_type="Squeeze",
                inputs=["bl_1"],
                attributes={"axes": [0]},
                shape_metadata=(3,),
            ),
            LogicalNode(
                id="sq_all",
                op_type="Squeeze",
                inputs=["bl_1"],
            ),
            LogicalNode(
                id="usq",
                op_type="Unsqueeze",
                inputs=["sq"],
                attributes={"axes": [0, -1]},
            ),
            LogicalNode(
                id="red_keep",
                op_type="ReduceSum",
                inputs=["g_mat"],
                attributes={"keepdims": 1},
            ),
            LogicalNode(
                id="red_ax_keep",
                op_type="ReduceSum",
                inputs=["g_mat"],
                attributes={"axes": [0], "keepdims": 1},
            ),
            LogicalNode(
                id="tp_short",
                op_type="Transpose",
                inputs=["g_4d"],
                attributes={"perm": [1, 0]},
            ),
            LogicalNode(
                id="r_same_cnt",
                op_type="Reshape",
                inputs=["g_4d"],
                shape_metadata=(6, 1),
            ),
        ],
    )
    canon = canonicalize_post_autodiff_graph(raw, wrt_ids=["p_vec", "p_vec", "p_mat"])
    assert canon.nodes["g_mat"].domain == "ai.onnx"
    assert "bad" not in canon.nodes["g_mat"].attributes
    assert len(canon.outputs) == 3

    # Cyclic graph passthrough in canonicalize_post_autodiff_graph and grad_proven Err
    cyc = LogicalGraph(
        name="cyc",
        inputs=["a"],
        outputs=["b"],
        nodes=[
            LogicalNode(id="a", op_type="Add", inputs=["b", "b"]),
            LogicalNode(id="b", op_type="Add", inputs=["a", "a"]),
        ],
    )
    assert len(canonicalize_post_autodiff_graph(cyc).nodes) == 2
    assert isinstance(grad_proven(cyc, ["a"], "b"), Err)


def test_autodiff_registry_layout_and_norm_remaining_branches() -> None:
    """Cover remaining defensive branches in registries, _custom_rules_layout_conv, and _autodiff_pre_post_norm."""
    from unittest.mock import patch

    from ml_switcheroo_compiler.transforms._autodiff_pre_post_norm import (
        _align_bwd_outputs_to_wrt_shapes,
        _compute_expected_index_put_slice_shape,
        _compute_unbroadcast_kept_axes,
        _emit_unbroadcast_to_target_shape,
        _infer_squeeze_or_unsqueeze_shape,
        _lookup_primal_shape,
        _normalize_single_primal_node,
        _repair_bwd_node_shapes,
    )
    from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_layout_conv import (
        _conv_layout_to_perm,
        _extract_concrete_shape,
        _invert_permutation,
        _parse_int_list,
        _resolve_conv_2d_pads,
    )
    from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import _CANONICAL_BUILTIN_JVPS
    from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import _CANONICAL_BUILTIN_VJPS

    # Cover data_fn is None branches in freeze_canonical_builtin_vjps / jvps
    saved_cv = dict(_CANONICAL_BUILTIN_VJPS)
    saved_cj = dict(_CANONICAL_BUILTIN_JVPS)
    try:
        _CANONICAL_BUILTIN_VJPS.clear()
        with patch(
            "ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry.get_vjp_from_data", return_value=None
        ):
            freeze_canonical_builtin_vjps()
        _CANONICAL_BUILTIN_JVPS.clear()
        with patch(
            "ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry.get_jvp_from_data", return_value=None
        ):
            freeze_canonical_builtin_jvps()
    finally:
        _CANONICAL_BUILTIN_VJPS.update(saved_cv)
        _CANONICAL_BUILTIN_JVPS.update(saved_cj)

    # Symbolic shapes & layout edge branches in _custom_rules_layout_conv
    g_sym = LogicalGraph(
        input_specs={"xs": TensorSpec(shape=("N", 2), dtype=IRDType("float32"))},
        nodes=[LogicalNode(id="ns", op_type="Input", shape_metadata=("N", 2))],
    )
    assert _extract_concrete_shape(g_sym, "ns") == ()
    assert _extract_concrete_shape(g_sym, "xs") == ()
    assert _invert_permutation([0, 99]) == [0, 0]
    assert _parse_int_list(["not_int"]) is None
    assert _conv_layout_to_perm("ABCD", "NCHW") == [0, 1, 2, 3]
    assert _resolve_conv_2d_pads({"padding": [[1], [1]]}, 3, 3) == (1, 1, 1, 1)

    # Remaining branches in _autodiff_pre_post_norm
    assert _lookup_primal_shape(LogicalGraph(), "unknown_ref") == ()
    r_unk = LogicalNode(id="ru", op_type="Reshape", inputs=["a", "s"])
    _normalize_single_primal_node(r_unk)
    assert len(r_unk.inputs) == 2
    r_has_s = LogicalNode(id="rh", op_type="Reshape", inputs=["a", "s"], attributes={"shape": [2]}, shape_metadata=(2,))
    _normalize_single_primal_node(r_has_s)
    assert r_has_s.inputs == ["a"] and r_has_s.attributes["shape"] == [2]

    assert _compute_unbroadcast_kept_axes((2, 3), (5,)) == set()
    tmp_nodes: dict[str, LogicalNode] = {}
    assert _emit_unbroadcast_to_target_shape(tmp_nodes, "src", (), (2,), "t0") == "src"
    res_no_red = _emit_unbroadcast_to_target_shape(tmp_nodes, "src", (1,), (1, 1), "t1")
    assert res_no_red in tmp_nodes
    with patch(
        "ml_switcheroo_compiler.transforms._autodiff_pre_post_norm._compute_unbroadcast_kept_axes",
        return_value={0, 1},
    ):
        res_skip_red = _emit_unbroadcast_to_target_shape(tmp_nodes, "src", (2, 3), (5,), "t2")
        assert res_skip_red in tmp_nodes

    usq_dup = LogicalNode(id="ud", op_type="Unsqueeze", attributes={"axes": [0, 0]})
    assert _infer_squeeze_or_unsqueeze_shape(usq_dup, (2,)) == (1, 2)
    assert _compute_expected_index_put_slice_shape((2, 3), {"axes": [9], "starts": [0], "ends": [1]}) == (2, 3)

    ip_unk = LogicalNode(id="ip", op_type="IndexPut", inputs=["z", "c"], attributes={"starts": [0]})
    assert _repair_bwd_node_shapes(ip_unk, tmp_nodes, {"z": (2,)}, set(), 0) == 0
    g_mis = LogicalGraph(outputs=["o1"])
    _align_bwd_outputs_to_wrt_shapes(g_mis, ["w1", "w2"], tmp_nodes, {}, 0)
    assert g_mis.outputs == ["o1"]


def test_canonicalize_reshape_without_concrete_shape_metadata() -> None:
    """Verify backward Reshape canonicalization omits shape attribute when shape_metadata is symbolic."""
    from ml_switcheroo_compiler.transforms._autodiff_pre_post_norm import (
        _canonicalize_node_mnemonic_and_domain,
    )

    r_bwd_sym = LogicalNode(id="rbs", op_type="Reshape", inputs=["a"], shape_metadata=("N", 2))
    _canonicalize_node_mnemonic_and_domain(r_bwd_sym)
    assert "shape" not in r_bwd_sym.attributes
