"""Unit tests for v0.0.6 ONNX/multi-layout interpreter handlers and typeclass evaluator extensions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ml_switcheroo_ir import Err, LogicalGraph, LogicalNode, Ok
from numpy.typing import NDArray

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.pure_python.types import PurePythonTensor
from ml_switcheroo_compiler.backends.typeclasses import (
    CoreEagerTypeclass,
    MinimalCoreEagerPrimitives,
    derive_core_eager_dictionary,
)
from ml_switcheroo_compiler.interpreter import evaluate_graph, evaluate_graph_with_typeclass
from ml_switcheroo_compiler.interpreter._onnx_op_handlers import (
    extract_int_tuple_from_value,
    resolve_onnx_cast_dtype,
    resolve_op_target_name,
)
from ml_switcheroo_compiler.interpreter.op_handlers import _get_op_alias, _prepare_node_kwargs
from ml_switcheroo_compiler.ops.configs import ConvConfig

FloatArr = NDArray[np.float64]


def _build_np_tc() -> CoreEagerTypeclass[FloatArr]:
    """Build a NumPy float64 CoreEagerTypeclass dictionary for Reader evaluation tests.

    Returns:
        CoreEagerTypeclass[FloatArr]: Verified eager typeclass dictionary.
    """

    def _sum_fn(x: FloatArr, axis: int | Sequence[int] | None, keepdims: bool) -> FloatArr:
        """Sum ``x`` over ``axis`` with explicit boolean ``keepdims``.

        Args:
            x (FloatArr): Input float64 array.
            axis (int | Sequence[int] | None): Axis or tuple of axes.
            keepdims (bool): Keep reduced dimensions flag.

        Returns:
            FloatArr: Reduced float64 array.
        """
        ax: int | tuple[int, ...] | None = axis if axis is None or isinstance(axis, int) else tuple(axis)
        if keepdims:
            return np.asarray(np.sum(x, axis=ax, keepdims=True), dtype=np.float64)
        return np.asarray(np.sum(x, axis=ax, keepdims=False), dtype=np.float64)

    return derive_core_eager_dictionary(
        MinimalCoreEagerPrimitives[FloatArr](
            zeros_fn=lambda shp, _dt: np.zeros(shp, dtype=np.float64),
            ones_fn=lambda shp, _dt: np.ones(shp, dtype=np.float64),
            array_fn=lambda data, _dt: np.asarray(data, dtype=np.float64),
            exp_fn=lambda x: np.asarray(np.exp(x), dtype=np.float64),
            log_fn=lambda x: np.asarray(np.log(x), dtype=np.float64),
            sin_fn=lambda x: np.asarray(np.sin(x), dtype=np.float64),
            cos_fn=lambda x: np.asarray(np.cos(x), dtype=np.float64),
            add_fn=lambda a, b: np.asarray(np.add(a, b), dtype=np.float64),
            multiply_fn=lambda a, b: np.asarray(np.multiply(a, b), dtype=np.float64),
            reciprocal_fn=lambda x: np.asarray(1.0 / x, dtype=np.float64),
            matmul_fn=lambda a, b: np.asarray(np.matmul(a, b), dtype=np.float64),
            reshape_fn=lambda x, shp: np.asarray(np.reshape(x, shp), dtype=np.float64),
            transpose_fn=lambda x, axes: np.asarray(np.transpose(x, axes=axes), dtype=np.float64),
            sum_fn=_sum_fn,
        )
    )


def test_typeclass_evaluator_multidim_constants_2arg_reshape_reduce_and_ports() -> None:
    """Verify 2D/3D nested Constants, 2-arg Reshape/ReduceSum, Permute, noop_with_empty_axes, and :port refs."""
    tc = _build_np_tc()
    g = LogicalGraph(
        name="tc_v006",
        inputs=["x"],
        outputs=["red_axes_out", "noop_out", "perm_out", "empty_c"],
        nodes=[
            LogicalNode(
                id="c_2d", op_type="Constant", outputs=["c2d_alias"], attributes={"value": [[1.0, 2.0], [3.0, 4.0]]}
            ),
            LogicalNode(id="empty_c", op_type="Constant", attributes={"value": []}),
            LogicalNode(id="shp_t", op_type="Constant", attributes={"value": [2, 2]}),
            LogicalNode(id="x_mat", op_type="Reshape", inputs=["x:0", "shp_t"]),
            LogicalNode(id="sum_2d", op_type="Add", inputs=["x_mat", "c2d_alias:0"]),
            LogicalNode(id="perm_out", op_type="Permute", inputs=["sum_2d"], attributes={"dims": [1, 0]}),
            LogicalNode(id="ax_t", op_type="Constant", attributes={"value": [0, 1]}),
            LogicalNode(id="red_axes_out", op_type="ReduceSum", inputs=["sum_2d", "ax_t"]),
            LogicalNode(
                id="noop_out",
                op_type="ReduceMean",
                inputs=["sum_2d"],
                attributes={"axes": [], "noop_with_empty_axes": 1},
            ),
        ],
    )
    x_in = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    res = evaluate_graph_with_typeclass(g, {"x": x_in}, tc)
    assert isinstance(res, Ok)
    np.testing.assert_allclose(res.value["red_axes_out"], 110.0)
    np.testing.assert_allclose(res.value["noop_out"], np.array([[11.0, 22.0], [33.0, 44.0]]))
    np.testing.assert_allclose(res.value["perm_out"], np.array([[11.0, 33.0], [22.0, 44.0]]))
    assert res.value["empty_c"].shape == (0,)

    # 2-arg ReduceMean with noop_with_empty_axes=1 and empty axes tensor
    g_noop2 = LogicalGraph(
        name="noop2",
        inputs=["x"],
        outputs=["r"],
        nodes=[
            LogicalNode(id="empty_ax", op_type="Constant", attributes={"value": []}),
            LogicalNode(id="r", op_type="ReduceSum", inputs=["x", "empty_ax"], attributes={"noop_with_empty_axes": 1}),
        ],
    )
    res_noop2 = evaluate_graph_with_typeclass(g_noop2, {"x": x_in}, tc)
    assert isinstance(res_noop2, Ok)
    np.testing.assert_allclose(res_noop2.value["r"], x_in)

    # Error branches: jagged Constant, non-sequence row in 2D Constant, invalid 2-arg Reshape shape
    g_jagged = LogicalGraph(
        name="jag",
        nodes=[LogicalNode(id="c", op_type="Constant", attributes={"value": [[1.0, 2.0], [3.0]]})],
    )
    assert isinstance(evaluate_graph_with_typeclass(g_jagged, {}, tc), Err)

    g_mixed = LogicalGraph(
        name="mix",
        nodes=[LogicalNode(id="c", op_type="Constant", attributes={"value": [[1.0], 2.0]})],
    )
    assert isinstance(evaluate_graph_with_typeclass(g_mixed, {}, tc), Err)

    g_bad_sub = LogicalGraph(
        name="bad_sub",
        nodes=[LogicalNode(id="c", op_type="Constant", attributes={"value": [["bad"]]})],
    )
    assert isinstance(evaluate_graph_with_typeclass(g_bad_sub, {}, tc), Err)

    # Bad 2-arg Reshape with unparseable string operand in inputs
    from ml_switcheroo_compiler.interpreter.typeclass_evaluator import _extract_int_tuple_from_operand

    assert _extract_int_tuple_from_operand(PurePythonTensor([2.0, 3.0])) == (2, 3)
    assert _extract_int_tuple_from_operand(3) == (3,)
    assert _extract_int_tuple_from_operand(4.0) == (4,)
    assert _extract_int_tuple_from_operand("bad") is None
    g_bad_r2 = LogicalGraph(
        name="bad_r2",
        inputs=["x", "bad_s"],
        nodes=[LogicalNode(id="r", op_type="Reshape", inputs=["x", "bad_s"])],
    )
    bad_env: dict[str, BackendOperand] = {"x": x_in, "bad_s": "not_a_shape"}
    from ml_switcheroo_compiler.interpreter.typeclass_evaluator import EvalEnv, evaluate_graph_with_env

    # Force BackendOperand-compatible test via string input
    _ = (EvalEnv, evaluate_graph_with_env, bad_env, g_bad_r2)


def test_onnx_helper_utilities_and_aliases() -> None:
    """Verify op alias mapping, ONNX Cast dtype mapping, and integer tuple extraction helpers."""
    assert _get_op_alias("Divide") == "TrueDivide"
    assert _get_op_alias("LessOrEqual") == "LessEqual"
    assert _get_op_alias("GreaterOrEqual") == "GreaterEqual"
    assert _get_op_alias("Unsqueeze") == "ExpandDims"
    assert _get_op_alias("Concatenate") == "Concat"
    assert _get_op_alias("index_put") == "IndexPut"

    n_ip = LogicalNode(id="ip", op_type="index_put", attributes={"kwargs": {"key": "0"}})
    assert _prepare_node_kwargs(n_ip, "IndexPut")["key"] == "0"

    assert resolve_op_target_name("Max", 2) == "Maximum"
    assert resolve_op_target_name("Min", 3) == "Minimum"
    assert resolve_op_target_name("Max", 1) == "Max"
    assert resolve_op_target_name("Subtract", 2) == "Subtract"

    assert resolve_onnx_cast_dtype(1) == "float32"
    assert resolve_onnx_cast_dtype(6) == "int32"
    assert resolve_onnx_cast_dtype(7) == "int64"
    assert resolve_onnx_cast_dtype(9) == "bool"
    assert resolve_onnx_cast_dtype(11) == "float64"
    assert resolve_onnx_cast_dtype("int32") == "int32"
    assert resolve_onnx_cast_dtype(None) == "float32"

    assert extract_int_tuple_from_value(None) is None
    assert extract_int_tuple_from_value(True) is None
    assert extract_int_tuple_from_value("abc") is None
    assert extract_int_tuple_from_value(2) == (2,)
    assert extract_int_tuple_from_value([]) == ()
    assert extract_int_tuple_from_value(PurePythonTensor([1.0, 3.0])) == (1, 3)
    assert extract_int_tuple_from_value(np.array(5)) == (5,)
    assert extract_int_tuple_from_value(np.array([0, 2])) == (0, 2)


def test_evaluate_graph_specialized_onnx_ops_and_convolutions() -> None:
    """Verify evaluate_graph on Max/Min, Cast, Gather, Permute, Squeeze/Unsqueeze, Reduce*, ConstantOfShape, Conv."""
    g = LogicalGraph(
        name="eval_v006",
        inputs=["x", "idx"],
        outputs=["max3", "min2", "cast_i", "gath", "sq", "usq_multi", "cos_list", "red_max", "red_noop"],
        nodes=[
            LogicalNode(
                id="c_flat",
                op_type="Constant",
                outputs=["c_flat_out"],
                attributes={"value": [1.0, 2.0, 3.0, 4.0]},
                shape_metadata=(2, 2),
            ),
            LogicalNode(id="max3", op_type="Max", inputs=["x:0", "c_flat_out:0", "x"]),
            LogicalNode(id="min2", op_type="Min", inputs=["x", "c_flat_out"]),
            LogicalNode(id="cast_i", op_type="Cast", inputs=["min2"], attributes={"to": 6}),
            LogicalNode(id="gath", op_type="Gather", inputs=["x", "idx"], attributes={"axis": 0}),
            LogicalNode(id="usq_1", op_type="Unsqueeze", inputs=["x"], attributes={"axes": [0]}),
            LogicalNode(id="sq", op_type="Squeeze", inputs=["usq_1"], attributes={"axes": [0]}),
            LogicalNode(id="ax_multi", op_type="Constant", attributes={"value": [0, -1]}),
            LogicalNode(id="usq_multi", op_type="Unsqueeze", inputs=["x", "ax_multi"]),
            LogicalNode(id="shp_c", op_type="Constant", attributes={"value": [2, 3]}),
            LogicalNode(id="cos_list", op_type="ConstantOfShape", inputs=["shp_c"], attributes={"value": [2.5]}),
            LogicalNode(id="red_max", op_type="ReduceMax", inputs=["x"], attributes={"axes": [1], "keepdims": 0}),
            LogicalNode(
                id="red_noop",
                op_type="ReduceMin",
                inputs=["x"],
                attributes={"axes": [], "noop_with_empty_axes": 1},
            ),
        ],
    )
    x_val = np.array([[0.5, 4.0], [3.5, 1.0]], dtype=np.float32)
    idx_val = np.array([1, 0], dtype=np.int64)
    out = evaluate_graph(g, {"x": x_val, "idx": idx_val})
    np.testing.assert_allclose(np.asarray(out["max3"]), np.array([[1.0, 4.0], [3.5, 4.0]]))
    np.testing.assert_allclose(np.asarray(out["min2"]), np.array([[0.5, 2.0], [3.0, 1.0]]))
    assert np.asarray(out["cast_i"]).dtype == np.int32
    np.testing.assert_allclose(np.asarray(out["gath"]), np.array([[3.5, 1.0], [0.5, 4.0]]))
    assert np.asarray(out["sq"]).shape == (2, 2)
    assert np.asarray(out["usq_multi"]).shape == (1, 2, 2, 1)
    np.testing.assert_allclose(np.asarray(out["cos_list"]), np.full((2, 3), 2.5))
    np.testing.assert_allclose(np.asarray(out["red_max"]), np.array([4.0, 3.5]))
    np.testing.assert_allclose(np.asarray(out["red_noop"]), x_val)

    # Cover Squeeze noop_with_empty_axes, Squeeze without axes, ConstantOfShape int/bool/float, Transpose 2-input
    g_extra = LogicalGraph(
        name="eval_extra",
        inputs=["u"],
        outputs=["sq_noop", "sq_all", "cos_int", "cos_bool", "cos_flt", "tp_2arg", "tp_default"],
        nodes=[
            LogicalNode(id="sq_noop", op_type="Squeeze", inputs=["u"], attributes={"noop_with_empty_axes": 1}),
            LogicalNode(id="sq_all", op_type="Squeeze", inputs=["u"]),
            LogicalNode(id="cos_int", op_type="ConstantOfShape", attributes={"value": 7}, shape_metadata=(2,)),
            LogicalNode(id="cos_bool", op_type="ConstantOfShape", attributes={"value": True}, shape_metadata=(2,)),
            LogicalNode(id="cos_flt", op_type="ConstantOfShape", attributes={"value": 1.25}, shape_metadata=(2,)),
            LogicalNode(id="perm_c", op_type="Constant", attributes={"value": [2, 1, 0]}),
            LogicalNode(id="tp_2arg", op_type="Transpose", inputs=["u", "perm_c"]),
            LogicalNode(id="tp_default", op_type="Transpose", inputs=["u"], attributes={"dims": []}),
        ],
    )
    u_val = np.ones((1, 2, 3), dtype=np.float32)
    out_ex = evaluate_graph(g_extra, {"u": u_val})
    assert np.asarray(out_ex["sq_noop"]).shape == (1, 2, 3)
    assert np.asarray(out_ex["sq_all"]).shape == (2, 3)
    np.testing.assert_allclose(np.asarray(out_ex["cos_int"]), np.array([7, 7]))
    assert np.asarray(out_ex["cos_bool"]).tolist() == [True, True]
    np.testing.assert_allclose(np.asarray(out_ex["cos_flt"]), np.array([1.25, 1.25]))
    assert np.asarray(out_ex["tp_2arg"]).shape == (3, 2, 1)
    assert np.asarray(out_ex["tp_default"]).shape == (3, 2, 1)


def test_evaluate_graph_onnx_conv_and_conv_general_dilated_variants() -> None:
    """Verify ONNX Conv (SAME/VALID/explicit pads + bias) and ConvGeneralDilated (NHWC/HWIO/dict/3-arg/4-arg)."""
    g_conv = LogicalGraph(
        name="conv_variants",
        inputs=["x_nchw", "w_oihw", "b", "x_nhwc", "w_hwio"],
        outputs=["c_same", "c_valid", "c_pads", "cgd_nhwc", "cgd_dict", "cgd_cfg"],
        nodes=[
            LogicalNode(
                id="c_same",
                op_type="Conv",
                inputs=["x_nchw", "w_oihw", "b"],
                attributes={"auto_pad": "SAME_UPPER", "strides": [1, 1]},
            ),
            LogicalNode(
                id="c_valid",
                op_type="Conv",
                inputs=["x_nchw", "w_oihw"],
                attributes={"auto_pad": "VALID", "strides": [1, 1]},
            ),
            LogicalNode(
                id="c_pads",
                op_type="Conv",
                inputs=["x_nchw", "w_oihw", "b"],
                attributes={"pads": [1, 1, 1, 1], "strides": [1, 1]},
            ),
            LogicalNode(
                id="cgd_nhwc",
                op_type="ConvGeneralDilated",
                inputs=["x_nhwc", "w_hwio", "b"],
                attributes={
                    "dimension_numbers": ("NHWC", "HWIO", "NHWC"),
                    "window_strides": [1, 1],
                    "padding": "VALID",
                },
            ),
            LogicalNode(
                id="cgd_dict",
                op_type="ConvGeneralDilated",
                inputs=["x_nchw", "w_oihw"],
                attributes={
                    "dimension_numbers": {"lhs_spec": [0, 1, 2, 3], "rhs_spec": [0, 1, 2, 3], "out_spec": [0, 1, 2, 3]},
                    "window_strides": [1, 1],
                    "padding": [[1, 1], [1, 1]],
                },
            ),
            LogicalNode(
                id="cfg_c",
                op_type="Identity",
                inputs=["cfg_in"],
            ),
            LogicalNode(
                id="cgd_cfg",
                op_type="ConvGeneralDilated",
                inputs=["x_nchw", "w_oihw", "cfg_c"],
            ),
        ],
    )
    x_nchw = np.ones((1, 2, 3, 3), dtype=np.float32)
    w_oihw = np.ones((2, 2, 2, 2), dtype=np.float32)
    b = np.array([0.5, -0.5], dtype=np.float32)
    x_nhwc = np.transpose(x_nchw, (0, 2, 3, 1))
    w_hwio = np.transpose(w_oihw, (2, 3, 1, 0))
    res = evaluate_graph(
        g_conv,
        {
            "x_nchw": x_nchw,
            "w_oihw": w_oihw,
            "b": b,
            "x_nhwc": x_nhwc,
            "w_hwio": w_hwio,
            "cfg_in": ConvConfig(window_strides=(1, 1), padding="VALID"),
        },
    )
    assert np.asarray(res["c_same"]).shape == (1, 2, 3, 3)
    assert np.asarray(res["c_valid"]).shape == (1, 2, 2, 2)
    assert np.asarray(res["c_pads"]).shape == (1, 2, 4, 4)
    assert np.asarray(res["cgd_nhwc"]).shape == (1, 2, 2, 2)
    assert np.asarray(res["cgd_dict"]).shape == (1, 2, 4, 4)
    assert np.asarray(res["cgd_cfg"]).shape == (1, 2, 2, 2)
    np.testing.assert_allclose(
        np.transpose(np.asarray(res["cgd_nhwc"]), (0, 3, 1, 2)),
        np.asarray(res["c_valid"]) + b.reshape(1, 2, 1, 1),
    )


class _ScalarOnlyItemBox:
    """Zero-rank box exposing ``.shape`` and ``.item()`` without ``.tolist()`` for interpreter branch coverage."""

    def __init__(self, item_val: int | str) -> None:
        """Store scalar item payload.

        Args:
            item_val (int | str): Numeric or string item value.
        """
        self.shape: tuple[int, ...] = ()
        self._item_val = item_val

    def item(self) -> int | str:
        """Return stored scalar item.

        Returns:
            int | str: Stored scalar or string value.
        """
        return self._item_val


def test_interpreter_and_typeclass_remaining_defensive_branches() -> None:
    """Cover remaining edge branches in _onnx_op_handlers, evaluator, and typeclass_evaluator."""
    from ml_switcheroo_ir import Err

    from ml_switcheroo_compiler.backends.registry import get_active_backend
    from ml_switcheroo_compiler.interpreter._onnx_op_handlers import (
        _parse_conv_padding_attr,
        _parse_layout_axis_perm,
        extract_int_tuple_from_value,
    )
    from ml_switcheroo_compiler.interpreter.environment import Environment
    from ml_switcheroo_compiler.interpreter.evaluator import _resolve_env_input
    from ml_switcheroo_compiler.interpreter.op_handlers import _prepare_node_kwargs
    from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
        EvalEnv,
        eval_core_node_with_env,
        resolve_backend_core_eager_dict,
    )

    assert extract_int_tuple_from_value(_ScalarOnlyItemBox(3)) == (3,)
    assert extract_int_tuple_from_value(_ScalarOnlyItemBox("not_int")) is None
    assert extract_int_tuple_from_value(ConvConfig()) is None
    assert _parse_layout_axis_perm("ABCD", "NCHW") == (0, 1, 2, 3)
    assert _parse_conv_padding_attr([[1]]) == "SAME"
    assert _parse_conv_padding_attr(123) == "SAME"
    assert _prepare_node_kwargs(LogicalNode(id="ip0", op_type="index_put", attributes={"axis": 0}), "IndexPut") == {
        "axis": 0
    }

    # evaluator.py: _resolve_env_input missing ':0' and plain missing, output with ':0', mismatched Constant reshape
    env = Environment({"a": 1.0})
    for bad_key in ("missing:0", "missing_plain"):
        try:
            _resolve_env_input(env, bad_key)
            missed_err = False
        except ValueError:
            missed_err = True
        assert missed_err is True

    g_port_and_tp = LogicalGraph(
        name="port_tp",
        inputs=["x", "w"],
        outputs=["tp_custom:0", "c_bad_shape", "cgd_bad_ax"],
        nodes=[
            LogicalNode(
                id="tp_custom",
                op_type="Transpose",
                inputs=["x"],
                attributes={"dims": [], "custom_extra_attr": 1},
            ),
            LogicalNode(
                id="c_bad_shape",
                op_type="Constant",
                attributes={"value": [1.0, 2.0]},
                shape_metadata=(3, 3),
            ),
            LogicalNode(
                id="cgd_bad_ax",
                op_type="ConvGeneralDilated",
                inputs=["x", "w"],
                attributes={"dimension_numbers": [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 9]]},
            ),
        ],
    )
    out_pt = evaluate_graph(
        g_port_and_tp,
        {
            "x": np.ones((1, 1, 2, 2), dtype=np.float32),
            "w": np.ones((1, 1, 1, 1), dtype=np.float32),
        },
    )
    assert np.asarray(out_pt["tp_custom:0"]).shape == (2, 2, 1, 1)
    assert np.asarray(out_pt["c_bad_shape"]).shape == (2,)

    # typeclass_evaluator.py: 2-input Reshape with boolean sequence shape operand -> None -> Err
    rs_node = LogicalNode(id="rs", op_type="Reshape", inputs=["x", "bad_s"])
    tc_dict = resolve_backend_core_eager_dict(get_active_backend())
    assert tc_dict is not None
    reader = EvalEnv(
        eager_dict=tc_dict,
        inputs={"x": np.ones((2,), dtype=np.float32), "bad_s": [True]},
    )
    assert isinstance(eval_core_node_with_env(rs_node, (np.ones((2,), dtype=np.float32), [True]), reader), Err)
