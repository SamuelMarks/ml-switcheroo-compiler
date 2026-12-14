"""Comprehensive numerical and branch-coverage tests for Pure Python backend kernels and AOT runner."""

from __future__ import annotations

import math

import pytest
from ml_switcheroo_ir import IRGraph, IRNode

from ml_switcheroo_compiler.backends.protocols import StaticEagerBackendAdapter
from ml_switcheroo_compiler.backends.pure_python._ops_kernels import (
    _broadcast_shapes_pp,
    _nest_from_flat,
    _strides,
    pp_binary_broadcast,
    pp_concat,
    pp_conv2d,
    pp_gather,
    pp_matmul,
    pp_reduce,
    pp_reshape,
    pp_slice,
    pp_transpose,
    pp_where,
)
from ml_switcheroo_compiler.backends.pure_python.eager import _coerce_nested, _int_seq, _opt_int_seq, execute_op
from ml_switcheroo_compiler.backends.pure_python.generator import (
    PurePythonGenerator,
    _coerce_const_seq,
    _extract_attr_kwargs,
    _materialize_const,
)
from ml_switcheroo_compiler.backends.pure_python.types import NestedList, PurePythonTensor
from ml_switcheroo_compiler.backends.typeclasses import CoreEagerDictionary


class _FakeArrayPayload:
    """Minimal array-like test double implementing ``tolist()`` without NumPy."""

    def __init__(self, payload: NestedList) -> None:
        """Initialize payload container.

        Args:
            payload (NestedList): Nested numeric payload.
        """
        self._payload = payload

    def tolist(self) -> NestedList:
        """Return nested numeric list payload.

        Returns:
            NestedList: Stored nested list.
        """
        return self._payload


def test_matmul_1d_2d_and_batched_nd() -> None:
    """Verify 1-D dot, 2-D matrix multiply, batched broadcast matmul, and shape errors."""
    v1 = PurePythonTensor([1.0, 2.0, 3.0])
    v2 = PurePythonTensor([4.0, 5.0, 6.0])
    dot = pp_matmul(v1, v2)
    assert dot.shape == ()
    assert math.isclose(dot.to_flat_list()[0], 32.0)

    a = PurePythonTensor([[1.0, 2.0], [3.0, 4.0]])
    b = PurePythonTensor([[5.0, 6.0], [7.0, 8.0]])
    ab = pp_matmul(a, b)
    assert ab.shape == (2, 2)
    assert ab.to_flat_list() == [19.0, 22.0, 43.0, 50.0]

    # 1-D x 2-D and 2-D x 1-D
    vec = PurePythonTensor([1.0, 2.0])
    assert pp_matmul(vec, b).to_flat_list() == [19.0, 22.0]
    assert pp_matmul(a, vec).to_flat_list() == [5.0, 11.0]

    # 3-D batched broadcast (2, 1, 2) @ (1, 2, 2) -> (2, 1, 2)
    ba = PurePythonTensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    bb = PurePythonTensor([[[2.0, 0.0], [0.0, 3.0]]])
    res_b = pp_matmul(ba, bb)
    assert res_b.shape == (2, 1, 2)
    assert res_b.to_flat_list() == [2.0, 6.0, 6.0, 12.0]

    with pytest.raises(ValueError, match="inner dim mismatch"):
        pp_matmul(PurePythonTensor([1.0, 2.0]), PurePythonTensor([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="contraction dimension mismatch"):
        pp_matmul(PurePythonTensor([[1.0, 2.0]]), PurePythonTensor([[1.0], [2.0], [3.0]]))


def test_transpose_reshape_conv_and_gather() -> None:
    """Verify exact N-D data permutation, reshape, conv2d, and gather."""
    assert _strides(()) == ()
    assert _nest_from_flat([], ()) == 0.0
    assert _broadcast_shapes_pp((1, 3), (2, 1)) == (2, 3)
    with pytest.raises(ValueError, match="Incompatible broadcast shapes"):
        _broadcast_shapes_pp((2, 3), (2, 4))

    t1d = PurePythonTensor([1.0, 2.0])
    assert pp_transpose(t1d).to_flat_list() == [1.0, 2.0]
    t2d = PurePythonTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t2d_t = pp_transpose(t2d)
    assert t2d_t.shape == (3, 2)
    assert t2d_t.to_flat_list() == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    t3d = pp_reshape(PurePythonTensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), (1, -1, 3))
    assert t3d.shape == (1, 2, 3)
    assert pp_transpose(t3d, (0, 2, 1)).shape == (1, 3, 2)

    x = PurePythonTensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    w = PurePythonTensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    conv_valid = pp_conv2d(x, w)
    assert conv_valid.shape == (1, 1, 1, 1)
    assert conv_valid.to_flat_list() == [5.0]
    conv_pad = pp_conv2d(x, w, strides=(), pads=(1, 1, 1, 1))
    assert conv_pad.shape == (1, 1, 3, 3)
    assert conv_pad.to_flat_list()[0] == 1.0
    assert pp_conv2d(x, w, strides=(1,), pads=()).shape == (1, 1, 1, 1)

    table = PurePythonTensor([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    g0 = pp_gather(table, PurePythonTensor([2, -3]), axis=0)
    assert g0.shape == (2, 2)
    assert g0.to_flat_list() == [30.0, 31.0, 10.0, 11.0]
    g_neg_ax = pp_gather(table, PurePythonTensor([1]), axis=-1)
    assert g_neg_ax.shape == (3, 1)
    assert g_neg_ax.to_flat_list() == [11.0, 21.0, 31.0]


def test_where_broadcast_concat_slice_and_reduce() -> None:
    """Verify where, binary broadcast modes, concat, slice, and N-D reductions."""
    t2d = PurePythonTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    cond = PurePythonTensor([[1.0, 0.0]])
    wt = pp_where(cond, PurePythonTensor([[5.0, 6.0]]), PurePythonTensor([[7.0, 8.0]]))
    assert wt.to_flat_list() == [5.0, 8.0]
    assert pp_binary_broadcast(PurePythonTensor([2.0, 3.0]), PurePythonTensor(2.0), "pow").to_flat_list() == [4.0, 9.0]
    assert pp_binary_broadcast(PurePythonTensor([1.0, 5.0]), PurePythonTensor([3.0, 2.0]), "max").to_flat_list() == [
        3.0,
        5.0,
    ]
    assert pp_binary_broadcast(PurePythonTensor([1.0, 2.0]), PurePythonTensor([1.0, 3.0]), "eq").to_flat_list() == [
        1.0,
        0.0,
    ]

    c1 = PurePythonTensor([[1.0], [2.0]])
    c2 = PurePythonTensor([[3.0], [4.0]])
    cat = pp_concat([c1, c2], axis=-1)
    assert cat.shape == (2, 2)
    assert cat.to_flat_list() == [1.0, 3.0, 2.0, 4.0]
    assert pp_concat([c1, c2], axis=0).shape == (4, 1)

    sl = pp_slice(t2d, starts=(0, 1), ends=(2, 2147483647))
    assert sl.shape == (2, 2)
    assert sl.to_flat_list() == [2.0, 3.0, 5.0, 6.0]
    sl2 = pp_slice(t2d, starts=(0,), ends=(3,), axes=(-1,), steps=(2,))
    assert sl2.to_flat_list() == [1.0, 3.0, 4.0, 6.0]

    assert pp_reduce(t2d, "sum", axes=1, keepdims=True).shape == (2, 1)
    assert pp_reduce(t2d, "sum", axes=1, keepdims=False).to_flat_list() == [6.0, 15.0]
    assert pp_reduce(t2d, "mean", axes=(0,), keepdims=False).to_flat_list() == [2.5, 3.5, 4.5]
    assert pp_reduce(t2d, "max", axes=None, keepdims=False).to_flat_list() == [6.0]
    assert pp_reduce(PurePythonTensor(4.0), "sum", axes=0).to_flat_list() == [4.0]
    assert pp_reduce(PurePythonTensor(4.0), "mean", axes=(0,)).to_flat_list() == [4.0]


def test_eager_dispatch_ops() -> None:
    """Verify eager dispatch helpers and extended Pure Python ops."""
    assert _coerce_nested(PurePythonTensor([1.0])) == [1.0]
    assert _coerce_nested([[1.0, 2.0]]) == [[1.0, 2.0]]
    assert _int_seq(3) == (3,)
    assert _int_seq("bad", (9,)) == (9,)
    assert _opt_int_seq(None) is None
    assert _opt_int_seq(()) is None
    assert _opt_int_seq([1, 2]) == (1, 2)

    a = PurePythonTensor([[1.0, 2.0], [3.0, 4.0]])
    b = PurePythonTensor([[1.0, 0.0], [0.0, 1.0]])
    assert isinstance(execute_op("MatMul", None, a, b), PurePythonTensor)
    assert isinstance(execute_op("Reshape", None, a, [4]), PurePythonTensor)
    assert isinstance(execute_op("Reshape", None, a, shape=[4]), PurePythonTensor)
    assert isinstance(execute_op("Transpose", None, a, [1, 0]), PurePythonTensor)
    assert isinstance(execute_op("Transpose", None, a, axes=[1, 0]), PurePythonTensor)
    assert isinstance(execute_op("Transpose", None, a), PurePythonTensor)
    assert isinstance(
        execute_op(
            "Conv",
            None,
            PurePythonTensor([[[[1.0]]]]),
            PurePythonTensor([[[[2.0]]]]),
            strides=[1, 1],
            pads=[0, 0, 0, 0],
        ),
        PurePythonTensor,
    )
    assert isinstance(execute_op("Gather", None, a, [1, 0], axis=0), PurePythonTensor)
    assert isinstance(execute_op("Gather", None, a, [1], axis=True), PurePythonTensor)
    assert isinstance(execute_op("Where", None, [1.0, 0.0], [5.0, 6.0], [7.0, 8.0]), PurePythonTensor)
    assert isinstance(execute_op("Concat", None, a, b, axis=0), PurePythonTensor)
    assert isinstance(execute_op("Concat", None, a, b, axis=False), PurePythonTensor)
    assert isinstance(execute_op("Slice", None, a, starts=[0], ends=[1], axes=[0], steps=[1]), PurePythonTensor)
    assert isinstance(execute_op("ReduceSum", None, a, axes=[1], keepdims=True), PurePythonTensor)
    assert isinstance(execute_op("ReduceMean", None, a), PurePythonTensor)
    assert isinstance(execute_op("ReduceMax", None, a, axes=1), PurePythonTensor)
    assert isinstance(execute_op("Pow", None, [2.0, 3.0], 2.0), PurePythonTensor)
    assert isinstance(execute_op("Max", None, [1.0, 4.0], [3.0, 2.0]), PurePythonTensor)
    assert isinstance(execute_op("Equal", None, [1.0, 2.0], [1.0, 3.0]), PurePythonTensor)
    assert isinstance(execute_op("Rsqrt", None, [4.0]), PurePythonTensor)
    assert isinstance(execute_op("Abs", None, [-2.0]), PurePythonTensor)
    assert isinstance(execute_op("Cast", None, [1.0]), PurePythonTensor)
    assert isinstance(execute_op("Identity", None, [1.0]), PurePythonTensor)


def test_generator_aot_constants_and_decomposition() -> None:
    """Verify AOT constant/initializer materialization and composite NN lowering."""
    assert _materialize_const(PurePythonTensor([1.0])).to_flat_list() == [1.0]
    assert _materialize_const(_FakeArrayPayload([2.0, 3.0])).to_flat_list() == [2.0, 3.0]
    assert _materialize_const(5.0).to_flat_list() == [5.0]
    assert _materialize_const([[1.0, "bad"]]).to_flat_list() == [1.0, 0.0]
    assert _materialize_const("unsupported").to_flat_list() == [0.0]
    assert _coerce_const_seq([1, [2.0], "x"]) == [1.0, [2.0], 0.0]
    narrowed = _extract_attr_kwargs({"i": 1, "li": [1, 2], "lf": [1.5, 2.5], "ls": ["a", "b"], "d": {"k": 1}})
    assert narrowed == {"i": 1, "li": [1, 2], "lf": [1.5, 2.5]}

    g = IRGraph(
        name="mlp_rmsnorm",
        inputs=["x", "w"],
        outputs=["y"],
        initializers={"w": [[2.0, 0.0], [0.0, 3.0]]},
    )
    g.add_node(IRNode(id="b", op_type="Constant", attributes={"value": [1.0, -1.0]}))
    g.add_node(IRNode(id="p_init", op_type="Parameter"))
    g.initializers["p_init"] = [0.0, 0.0]
    g.add_node(IRNode(id="mm", op_type="Matmul", inputs=["x", "w"], outputs=["mm"]))
    g.add_node(IRNode(id="add_b", op_type="Add", inputs=["mm", "b"], outputs=["add_b"]))
    g.add_node(IRNode(id="act", op_type="Silu", inputs=["add_b"], outputs=["y"]))

    gen = PurePythonGenerator(g)
    runner = gen.compile_aot(g)
    assert callable(runner)
    out = runner(PurePythonTensor([[1.0, 2.0]]))
    assert isinstance(out, PurePythonTensor)
    expected = [3.0 / (1.0 + math.exp(-3.0)), 5.0 / (1.0 + math.exp(-5.0))]
    for actual, exp_v in zip(out.to_flat_list(), expected):
        assert math.isclose(actual, exp_v, rel_tol=1e-5)

    g_empty = IRGraph(name="empty_args", inputs=["x"])
    g_empty.add_node(IRNode(id="i0", op_type="Input"))
    g_empty.add_node(IRNode(id="id0", op_type="Identity", inputs=["i0"]))
    r_empty = PurePythonGenerator(g_empty).compile_aot(g_empty)
    assert callable(r_empty)
    assert isinstance(r_empty(), PurePythonTensor)


def test_pure_python_eager_adapter_typeclasses() -> None:
    """Verify PurePythonGenerator.get_eager_adapter typeclass dictionary methods."""
    adapter = PurePythonGenerator.get_eager_adapter()
    assert isinstance(adapter, StaticEagerBackendAdapter)
    tc = adapter.typeclass_dict
    assert isinstance(tc, CoreEagerDictionary)
    assert isinstance(tc.creation.zeros_fn((2, 2), "float32"), PurePythonTensor)
    assert isinstance(tc.creation.ones_fn((), None), PurePythonTensor)
    assert isinstance(tc.creation.array_fn(PurePythonTensor([1.0]), None), PurePythonTensor)
    assert isinstance(tc.creation.array_fn(2.0, None), PurePythonTensor)
    assert isinstance(tc.creation.array_fn([1.0, 2.0], None), PurePythonTensor)
    assert isinstance(tc.creation.array_fn("fallback", None), PurePythonTensor)
    assert tc.unary.abs_fn(-3.0) == 3.0
    assert isinstance(tc.unary.abs_fn(PurePythonTensor([-3.0])), PurePythonTensor)
    assert math.isclose(float(str(tc.unary.exp_fn(0.0))), 1.0)
    assert isinstance(tc.unary.exp_fn(PurePythonTensor([0.0])), PurePythonTensor)
    assert math.isclose(float(str(tc.unary.log_fn(1.0))), 0.0)
    assert isinstance(tc.unary.log_fn(PurePythonTensor([1.0])), PurePythonTensor)
    assert math.isclose(float(str(tc.unary.sqrt_fn(4.0))), 2.0)
    assert isinstance(tc.unary.sqrt_fn(PurePythonTensor([4.0])), PurePythonTensor)
    assert math.isclose(float(str(tc.unary.sin_fn(0.0))), 0.0)
    assert isinstance(tc.unary.sin_fn(PurePythonTensor([0.0])), PurePythonTensor)
    assert math.isclose(float(str(tc.unary.cos_fn(0.0))), 1.0)
    assert isinstance(tc.unary.cos_fn(PurePythonTensor([0.0])), PurePythonTensor)
    assert math.isclose(float(str(tc.unary.tanh_fn(0.0))), 0.0)
    assert isinstance(tc.unary.tanh_fn(PurePythonTensor([0.0])), PurePythonTensor)
    assert isinstance(tc.binary.add_fn(1.0, 2.0), PurePythonTensor)
    assert isinstance(tc.binary.subtract_fn(3.0, 1.0), PurePythonTensor)
    assert isinstance(tc.binary.multiply_fn(2.0, 3.0), PurePythonTensor)
    assert isinstance(tc.binary.divide_fn(6.0, 2.0), PurePythonTensor)
    mm_res = tc.linalg.matmul_fn(PurePythonTensor([[1.0, 2.0]]), PurePythonTensor([[3.0], [4.0]]))
    assert isinstance(mm_res, PurePythonTensor)
    assert mm_res.to_flat_list() == [11.0]
    assert isinstance(tc.linalg.reshape_fn(PurePythonTensor([1.0, 2.0, 3.0, 4.0]), (2, 2)), PurePythonTensor)
    assert isinstance(tc.linalg.transpose_fn(PurePythonTensor([[1.0, 2.0]]), (1, 0)), PurePythonTensor)
    assert tc.reduction.sum_fn(PurePythonTensor([1.0, 2.0]), None, False) == 3.0
    assert isinstance(tc.reduction.sum_fn(PurePythonTensor([[1.0, 2.0]]), (1,), True), PurePythonTensor)
    assert isinstance(tc.reduction.mean_fn(PurePythonTensor([[1.0, 3.0]]), (1,), False), PurePythonTensor)
