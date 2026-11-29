"""Exhaustive unit and branch coverage tests for backend algebras, `CanonicalOp` ADTs, and runtime protocols."""

from __future__ import annotations

import math
import types
import typing
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from ml_switcheroo_ir import Eq, Err, Invalid, IRGraph, LogicalNode, Ok, Valid

from ml_switcheroo_compiler.backends.algebra_linalg_nn import (
    CollectivesDictionary,
    MinimalNNPrimitives,
    SpectralLinalgDictionary,
    derive_nn_kernel_dictionary,
    verify_nn_kernel_laws,
)
from ml_switcheroo_compiler.backends.algebra_math import (
    BufferInteropDictionary,
    DTypeBijectionDictionary,
    MinimalComparisonPrimitives,
    MinimalExtendedMathPrimitives,
    derive_comparison_dictionary,
    derive_extended_math_dictionary,
    verify_extended_math_laws,
)
from ml_switcheroo_compiler.backends.algebra_shape import (
    ShapeAndIndexingDictionary,
    verify_shape_indexing_laws,
)
from ml_switcheroo_compiler.backends.awkward._runtime_protocol import extract_awkward_module_bindings
from ml_switcheroo_compiler.backends.base_generator import PythonStringGenerator
from ml_switcheroo_compiler.backends.dpnp._runtime_protocol import extract_dpnp_module_bindings
from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.numpy._runtime_protocol import extract_numpy_module_bindings
from ml_switcheroo_compiler.backends.numpy.generator import NumpyGenerator
from ml_switcheroo_compiler.backends.op_adt import (
    ActivationKind,
    ActivationOp,
    BinaryMathKind,
    BinaryMathOp,
    CreationKind,
    CreationOp,
    FlipOp,
    OpEvalDictionaries,
    ReductionKind,
    ReductionOp,
    ReshapeOp,
    SoftmaxOp,
    TransposeOp,
    UnaryMathKind,
    UnaryMathOp,
    WhereSelectOp,
    evaluate_canonical_op,
    parse_node_to_canonical_op,
)
from ml_switcheroo_compiler.backends.pyarrow_compute._runtime_protocol import (
    extract_pyarrow_compute_module_bindings,
)
from ml_switcheroo_compiler.backends.pytorch.generator import PyTorchGenerator
from ml_switcheroo_compiler.backends.static_module_bindings import read_bound_member
from ml_switcheroo_compiler.backends.typeclasses import (
    MinimalCoreEagerPrimitives,
    derive_core_eager_dictionary,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import SpatialLayout
from ml_switcheroo_compiler.core.dtype import DType

_VecT = tuple[tuple[int, ...], tuple[float, ...]]


class _FakeOptionalArrayMod(types.ModuleType):
    """Synthetic module satisfying `CupyRuntimeProtocol` and `DpnpRuntimeProtocol`."""

    abs = staticmethod(abs)
    add = staticmethod(lambda a, b: a + b)
    array = staticmethod(lambda x: x)
    asarray = staticmethod(lambda x: x)
    cos = staticmethod(math.cos)
    divide = staticmethod(lambda a, b: a / b)
    empty = staticmethod(lambda s: s)
    exp = staticmethod(math.exp)
    log = staticmethod(math.log)
    matmul = staticmethod(lambda a, b: a)
    mean = staticmethod(lambda x: x)
    multiply = staticmethod(lambda a, b: a * b)
    ones = staticmethod(lambda s: s)
    reshape = staticmethod(lambda x, s: (x, s))
    sin = staticmethod(math.sin)
    sqrt = staticmethod(math.sqrt)
    subtract = staticmethod(lambda a, b: a - b)
    sum = staticmethod(sum)
    transpose = staticmethod(lambda x: x)
    zeros = staticmethod(lambda s: s)


def _build_ref_dictionaries() -> tuple[
    OpEvalDictionaries[_VecT],
    Eq[_VecT],
]:
    """Construct reference `CoreEager`, `Comparison`, `ExtendedMath`, `Shape`, and `NN` dictionaries.

    Returns:
        tuple[OpEvalDictionaries[_VecT], Eq[_VecT]]: Populated evaluation dictionaries and equality witness.
    """

    def _bin(fn_code: str, a: _VecT, b: _VecT) -> _VecT:
        """Broadcast scalar/vector binary operation over `_VecT`.

        Args:
            fn_code (str): Operation selector.
            a (_VecT): Left operand.
            b (_VecT): Right operand.

        Returns:
            _VecT: Resulting vector.
        """
        shp = b[0] if len(a[1]) == 1 else a[0]
        cnt = max(len(a[1]), len(b[1]))
        vals: list[float] = []
        for idx in range(cnt):
            u = a[1][0 if len(a[1]) == 1 else idx]
            v = b[1][0 if len(b[1]) == 1 else idx]
            if fn_code == "+":
                vals.append(u + v)
            elif fn_code == "*":
                vals.append(u * v)
            elif fn_code == "pow":
                vals.append(math.pow(u, v))
            elif fn_code == "atan2":
                vals.append(math.atan2(u, v))
            elif fn_code == "==":
                vals.append(1.0 if u == v else 0.0)
            else:
                vals.append(1.0 if u < v else 0.0)
        return (shp, tuple(vals))

    core = derive_core_eager_dictionary(
        MinimalCoreEagerPrimitives[_VecT](
            zeros_fn=lambda shp, _dt: (shp, (0.0,) * math.prod(shp)),
            ones_fn=lambda shp, _dt: (shp, (1.0,) * math.prod(shp)),
            array_fn=lambda d, _dt: (
                ((1,), (float(d),))
                if isinstance(d, (int, float))
                else ((len(d),), tuple(float(v) for v in d if isinstance(v, (int, float))))
                if isinstance(d, Sequence)
                else ((0,), ())
            ),
            exp_fn=lambda x: (x[0], tuple(math.exp(v) for v in x[1])),
            log_fn=lambda x: (x[0], tuple(math.log(v) for v in x[1])),
            sin_fn=lambda x: (x[0], tuple(math.sin(v) for v in x[1])),
            cos_fn=lambda x: (x[0], tuple(math.cos(v) for v in x[1])),
            add_fn=lambda a, b: _bin("+", a, b),
            multiply_fn=lambda a, b: _bin("*", a, b),
            reciprocal_fn=lambda x: (x[0], tuple(1.0 / v for v in x[1])),
            matmul_fn=lambda a, b: (
                (a[0][0], b[0][1]),
                tuple(
                    sum(a[1][i * a[0][1] + p] * b[1][p * b[0][1] + j] for p in range(a[0][1]))
                    for i in range(a[0][0])
                    for j in range(b[0][1])
                ),
            ),
            reshape_fn=lambda x, shp: (shp, x[1]),
            transpose_fn=lambda x, _ax: (
                (x[0][1], x[0][0]) if len(x[0]) == 2 else tuple(reversed(x[0])),
                tuple(x[1][r * x[0][1] + c] for c in range(x[0][1]) for r in range(x[0][0]))
                if len(x[0]) == 2
                else tuple(reversed(x[1])),
            ),
            sum_fn=lambda x, _ax, _kd: ((1,), (sum(x[1]),)),
        )
    )

    def _where_fn(c_t: _VecT, x_t: _VecT, y_t: _VecT) -> _VecT:
        """Select elementwise from `x_t` or `y_t` according to `c_t`.

        Args:
            c_t (_VecT): Condition vector.
            x_t (_VecT): True-branch vector.
            y_t (_VecT): False-branch vector.

        Returns:
            _VecT: Selected vector.
        """
        return (
            x_t[0],
            tuple(
                x_t[1][0 if len(x_t[1]) == 1 else i]
                if c_t[1][0 if len(c_t[1]) == 1 else i] != 0.0
                else y_t[1][0 if len(y_t[1]) == 1 else i]
                for i in range(max(len(x_t[1]), len(y_t[1])))
            ),
        )

    comp = derive_comparison_dictionary(
        MinimalComparisonPrimitives[_VecT](
            equal_fn=lambda a, b: _bin("==", a, b),
            less_fn=lambda a, b: _bin("<", a, b),
            where_fn=_where_fn,
            logical_not_fn=lambda x: (x[0], tuple(0.0 if v != 0.0 else 1.0 for v in x[1])),
            isnan_fn=lambda x: (x[0], tuple(1.0 if math.isnan(v) else 0.0 for v in x[1])),
            isinf_fn=lambda x: (x[0], tuple(1.0 if math.isinf(v) else 0.0 for v in x[1])),
            false_like_fn=lambda x: (x[0], (0.0,) * len(x[1])),
            true_like_fn=lambda x: (x[0], (1.0,) * len(x[1])),
        )
    )
    ext = derive_extended_math_dictionary(
        MinimalExtendedMathPrimitives[_VecT](
            core=core,
            power_fn=lambda a, b: _bin("pow", a, b),
            atan2_fn=lambda a, b: _bin("atan2", a, b),
            floor_fn=lambda x: (x[0], tuple(float(math.floor(v)) for v in x[1])),
            ceil_fn=lambda x: (x[0], tuple(float(math.ceil(v)) for v in x[1])),
            sign_fn=lambda x: (x[0], tuple(1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0) for v in x[1])),
            erf_fn=lambda x: (x[0], tuple(math.erf(v) for v in x[1])),
            where_fn=_where_fn,
            less_fn=lambda a, b: _bin("<", a, b),
        )
    )
    shp = ShapeAndIndexingDictionary[_VecT](
        concat_fn=lambda seq, _ax: ((sum(t[0][0] for t in seq), *seq[0][0][1:]), tuple(v for t in seq for v in t[1])),
        stack_fn=lambda seq, _ax: ((len(seq), *seq[0][0]), tuple(v for t in seq for v in t[1])),
        split_fn=lambda x, n_s, _ax: tuple(
            ((1, x[0][1]), x[1][r * x[0][1] : (r + 1) * x[0][1]])
            for r in range(n_s if isinstance(n_s, int) else len(n_s))
        ),
        squeeze_fn=lambda x, _ax: (tuple(d for idx, d in enumerate(x[0]) if idx != 0 or d != 1), x[1]),
        expand_dims_fn=lambda x, _ax: ((1, *x[0]), x[1]),
        broadcast_to_fn=lambda x, s: (s, x[1]),
        pad_fn=lambda x, _p, _v: x,
        gather_fn=lambda x, _i, _a: x,
        scatter_update_fn=lambda x, _i, _u: x,
        scatter_add_fn=lambda x, _i, _u: x,
        argsort_fn=lambda x, _a, _d: x,
        flip_fn=lambda x, _a: (
            x[0],
            tuple(v for r in reversed(range(x[0][0])) for v in x[1][r * x[0][1] : (r + 1) * x[0][1]])
            if len(x[0]) == 2
            else tuple(reversed(x[1])),
        ),
    )
    nn = derive_nn_kernel_dictionary(
        MinimalNNPrimitives[_VecT](
            core=core,
            ext_math=ext,
            max_reduce_fn=lambda x, _ax, _kd: ((1,), (max(x[1]),)),
        )
    )
    approx_eq: Eq[_VecT] = Eq(
        eq=lambda a, b: (
            a[0] == b[0]
            and len(a[1]) == len(b[1])
            and all(math.isclose(u, v, abs_tol=1e-9, rel_tol=1e-9) for u, v in zip(a[1], b[1]))
        )
    )
    return (
        OpEvalDictionaries(
            backend_name="ref",
            core=core,
            comparison=comp,
            math_ext=ext,
            shape_idx=shp,
            nn=nn,
        ),
        approx_eq,
    )


def test_algebra_math_shape_linalg_nn_mcd_and_overrides() -> None:
    """Verify MCD derivations, explicit fast-path overrides, and law suites across all domain algebras."""
    dicts, approx_eq = _build_ref_dictionaries()
    assert dicts.comparison is not None
    assert dicts.math_ext is not None
    assert dicts.shape_idx is not None
    assert dicts.nn is not None

    a = ((3,), (1.0, 2.0, 3.0))
    b = ((3,), (2.0, 2.0, 1.0))
    assert dicts.comparison.not_equal_fn(a, b) == ((3,), (1.0, 0.0, 1.0))
    assert dicts.comparison.less_equal_fn(a, b) == ((3,), (1.0, 1.0, 0.0))
    assert dicts.comparison.greater_fn(a, b) == ((3,), (0.0, 0.0, 1.0))
    assert dicts.comparison.greater_equal_fn(a, b) == ((3,), (0.0, 1.0, 1.0))
    t_bool = ((2,), (1.0, 0.0))
    f_bool = ((2,), (1.0, 1.0))
    assert dicts.comparison.logical_xor_fn(t_bool, f_bool) == ((2,), (0.0, 1.0))
    assert dicts.comparison.isfinite_fn(((2,), (1.0, float("inf")))) == ((2,), (1.0, 0.0))

    assert dicts.math_ext.fix_fn(((2,), (-1.7, 1.7))) == ((2,), (-1.0, 1.0))
    assert isinstance(verify_extended_math_laws(dicts.core, dicts.math_ext, approx_eq), Valid)
    assert isinstance(verify_shape_indexing_laws(dicts.core, dicts.shape_idx, approx_eq), Valid)
    assert isinstance(verify_nn_kernel_laws(dicts.core, dicts.nn, approx_eq), Valid)

    custom_comp = derive_comparison_dictionary(
        MinimalComparisonPrimitives[_VecT](
            equal_fn=dicts.comparison.equal_fn,
            less_fn=dicts.comparison.less_fn,
            where_fn=dicts.comparison.where_fn,
            logical_not_fn=dicts.comparison.logical_not_fn,
            isnan_fn=dicts.comparison.isnan_fn,
            isinf_fn=dicts.comparison.isinf_fn,
            false_like_fn=lambda x: x,
            true_like_fn=lambda x: x,
            not_equal_fn=dicts.comparison.not_equal_fn,
            less_equal_fn=dicts.comparison.less_equal_fn,
            greater_fn=dicts.comparison.greater_fn,
            greater_equal_fn=dicts.comparison.greater_equal_fn,
            logical_and_fn=dicts.comparison.logical_and_fn,
            logical_or_fn=dicts.comparison.logical_or_fn,
            logical_xor_fn=dicts.comparison.logical_xor_fn,
            isfinite_fn=dicts.comparison.isfinite_fn,
        )
    )
    assert custom_comp.not_equal_fn(a, b) == ((3,), (1.0, 0.0, 1.0))

    custom_ext = derive_extended_math_dictionary(
        MinimalExtendedMathPrimitives[_VecT](
            core=dicts.core,
            power_fn=dicts.math_ext.power_fn,
            atan2_fn=dicts.math_ext.atan2_fn,
            floor_fn=dicts.math_ext.floor_fn,
            ceil_fn=dicts.math_ext.ceil_fn,
            sign_fn=dicts.math_ext.sign_fn,
            erf_fn=dicts.math_ext.erf_fn,
            where_fn=dicts.comparison.where_fn,
            less_fn=dicts.comparison.less_fn,
            cbrt_fn=dicts.math_ext.cbrt_fn,
            deg2rad_fn=dicts.math_ext.deg2rad_fn,
            rad2deg_fn=dicts.math_ext.rad2deg_fn,
            fix_fn=dicts.math_ext.fix_fn,
            hypot_fn=dicts.math_ext.hypot_fn,
            expm1_fn=dicts.math_ext.expm1_fn,
            log1p_fn=dicts.math_ext.log1p_fn,
            sinh_fn=dicts.math_ext.sinh_fn,
            cosh_fn=dicts.math_ext.cosh_fn,
            rsqrt_fn=dicts.math_ext.rsqrt_fn,
            maximum_fn=dicts.math_ext.maximum_fn,
            minimum_fn=dicts.math_ext.minimum_fn,
            clip_fn=dicts.math_ext.clip_fn,
        )
    )
    assert isinstance(verify_extended_math_laws(dicts.core, custom_ext, approx_eq), Valid)

    custom_nn = derive_nn_kernel_dictionary(
        MinimalNNPrimitives[_VecT](
            core=dicts.core,
            ext_math=dicts.math_ext,
            relu_fn=dicts.nn.relu_fn,
            sigmoid_fn=dicts.nn.sigmoid_fn,
            silu_fn=dicts.nn.silu_fn,
            gelu_fn=dicts.nn.gelu_fn,
            softmax_fn=dicts.nn.softmax_fn,
            log_softmax_fn=dicts.nn.log_softmax_fn,
        )
    )
    assert isinstance(verify_nn_kernel_laws(dicts.core, custom_nn, approx_eq), Valid)
    unshifted_nn = derive_nn_kernel_dictionary(
        MinimalNNPrimitives[_VecT](
            core=dicts.core,
            ext_math=dicts.math_ext,
            max_reduce_fn=None,
        )
    )
    assert isinstance(verify_nn_kernel_laws(dicts.core, unshifted_nn, approx_eq), Valid)

    buf = BufferInteropDictionary[_VecT, str, str](
        shape_of=lambda x: x[0],
        ndim_of=lambda x: len(x[0]),
        dtype_of=lambda _x: "float32",
        device_of=lambda _x: "cpu",
        astype_fn=lambda x, _d: x,
        to_scalar_fn=lambda x: x[1][0],
        to_bytes_fn=lambda _x: b"\x00",
        from_bytes_fn=lambda _b, _d, shp: (shp, (0.0,)),
        clone_fn=lambda x: (x[0], tuple(x[1])),
    )
    assert buf.ndim_of(a) == 1

    dt_bij = DTypeBijectionDictionary[str](
        to_backend_dtype=lambda dt: Ok(dt.value),
        from_backend_dtype=lambda s: Ok(DType(s)),
    )
    assert dt_bij.to_backend_dtype(DType.Float32) == Ok("float32")

    spec = SpectralLinalgDictionary[_VecT](
        svd_fn=lambda x, _f: (x, x, x),
        qr_fn=lambda x: (x, x),
        cholesky_fn=lambda x: x,
        eigh_fn=lambda x: (x, x),
        solve_fn=lambda x, _y: x,
        inv_fn=lambda x: x,
        fft_fn=lambda x, _n, _a: x,
        ifft_fn=lambda x, _n, _a: x,
        rfft_fn=lambda x, _n, _a: x,
        irfft_fn=lambda x, _n, _a: x,
    )
    coll = CollectivesDictionary[_VecT](
        all_reduce_fn=lambda x, _op: x,
        all_gather_fn=lambda x, _ax: x,
        reduce_scatter_fn=lambda x, _op, _ax: x,
        broadcast_fn=lambda x, _r: x,
    )
    assert spec.inv_fn(a) == a
    assert coll.broadcast_fn(a, 0) == a

    false_eq: Eq[_VecT] = Eq(eq=lambda _u, _v: False)
    assert isinstance(verify_extended_math_laws(dicts.core, dicts.math_ext, false_eq), Invalid)
    assert isinstance(verify_shape_indexing_laws(dicts.core, dicts.shape_idx, false_eq), Invalid)
    assert isinstance(verify_nn_kernel_laws(dicts.core, dicts.nn, false_eq), Invalid)


def test_canonical_op_adt_parsing_and_exhaustive_evaluation() -> None:
    """Cover every `CanonicalOp` variant, `LogicalNode` parser branch, arity check, and missing capability fault."""
    dicts, _ = _build_ref_dictionaries()
    core_only = OpEvalDictionaries[_VecT](backend_name="core_only", core=dicts.core)

    x = ((2,), (0.5, 1.5))
    y = ((2,), (1.0, 2.0))
    cond = ((2,), (1.0, 0.0))
    mat = ((2, 2), (1.0, 2.0, 3.0, 4.0))

    assert isinstance(evaluate_canonical_op(dicts, CreationOp(kind=CreationKind.ZEROS, shape=(2,)), []), Ok)
    assert isinstance(
        evaluate_canonical_op(dicts, CreationOp(kind=CreationKind.ONES, shape=(2,), dtype="float32"), []), Ok
    )

    for u_kind in UnaryMathKind:
        u_op = UnaryMathOp(kind=u_kind)
        assert isinstance(evaluate_canonical_op(dicts, u_op, [x]), Ok)
        assert isinstance(evaluate_canonical_op(dicts, u_op, []), Err)
    assert isinstance(evaluate_canonical_op(core_only, UnaryMathOp(kind=UnaryMathKind.SIGN), [x]), Err)

    for b_kind in BinaryMathKind:
        b_op = BinaryMathOp(kind=b_kind)
        lhs_in = mat if b_kind is BinaryMathKind.MATMUL else x
        rhs_in = mat if b_kind is BinaryMathKind.MATMUL else y
        assert isinstance(evaluate_canonical_op(dicts, b_op, [lhs_in, rhs_in]), Ok)
        assert isinstance(evaluate_canonical_op(dicts, b_op, [lhs_in]), Err)
    assert isinstance(evaluate_canonical_op(core_only, BinaryMathOp(kind=BinaryMathKind.POWER), [x, y]), Err)

    assert isinstance(evaluate_canonical_op(dicts, WhereSelectOp(), [cond, x, y]), Ok)
    assert isinstance(evaluate_canonical_op(dicts, WhereSelectOp(), [cond, x]), Err)
    assert isinstance(evaluate_canonical_op(core_only, WhereSelectOp(), [cond, x, y]), Err)

    assert isinstance(evaluate_canonical_op(dicts, ReductionOp(kind=ReductionKind.SUM, axis=0), [x]), Ok)
    assert isinstance(
        evaluate_canonical_op(dicts, ReductionOp(kind=ReductionKind.MEAN, axis=(0,), keepdims=True), [x]), Ok
    )
    assert isinstance(evaluate_canonical_op(dicts, ReductionOp(kind=ReductionKind.SUM), []), Err)

    assert isinstance(evaluate_canonical_op(dicts, ReshapeOp(shape=(1, 2)), [x]), Ok)
    assert isinstance(evaluate_canonical_op(dicts, TransposeOp(axes=(1, 0)), [mat]), Ok)
    assert isinstance(evaluate_canonical_op(dicts, FlipOp(axis=0), [x]), Ok)
    assert isinstance(evaluate_canonical_op(dicts, FlipOp(axis=0), []), Err)
    assert isinstance(evaluate_canonical_op(core_only, FlipOp(axis=0), [x]), Err)

    for act_kind in ActivationKind:
        assert isinstance(evaluate_canonical_op(dicts, ActivationOp(kind=act_kind), [x]), Ok)
    assert isinstance(evaluate_canonical_op(dicts, ActivationOp(kind=ActivationKind.RELU), []), Err)
    assert isinstance(evaluate_canonical_op(core_only, ActivationOp(kind=ActivationKind.RELU), [x]), Err)

    assert isinstance(evaluate_canonical_op(dicts, SoftmaxOp(axis=0, logarithmic=False), [x]), Ok)
    assert isinstance(evaluate_canonical_op(dicts, SoftmaxOp(axis=0, logarithmic=True), [x]), Ok)
    assert isinstance(evaluate_canonical_op(core_only, SoftmaxOp(axis=0, logarithmic=False), [x]), Err)
    assert isinstance(evaluate_canonical_op(core_only, SoftmaxOp(axis=0, logarithmic=True), [x]), Err)

    node_cases = (
        LogicalNode(id="n0", op_type="Zeros", inputs=[], attributes={"shape": [2, 3], "dtype": "float32"}),
        LogicalNode(id="n1", op_type="Ones", inputs=[], shape_metadata=(4,)),
        LogicalNode(id="n2", op_type="Exp", inputs=["n0"]),
        LogicalNode(id="n3", op_type="Sub", inputs=["n0", "n1"]),
        LogicalNode(id="n4", op_type="Sum", inputs=["n0"], attributes={"axis": 1, "keepdims": True}),
        LogicalNode(id="n5", op_type="Mean", inputs=["n0"], attributes={"axis": [0, 1]}),
        LogicalNode(id="n6", op_type="Mean", inputs=["n0"], attributes={"axis": True}),
        LogicalNode(id="n7", op_type="Where", inputs=["n0", "n1", "n2"]),
        LogicalNode(id="n8", op_type="Reshape", inputs=["n0"], attributes={"shape": [6]}),
        LogicalNode(id="n9", op_type="Reshape", inputs=["n0"], attributes={"shape": "bad"}),
        LogicalNode(id="n10", op_type="Transpose", inputs=["n0"], attributes={"perm": [1, 0]}),
        LogicalNode(id="n11", op_type="Flip", inputs=["n0"], attributes={"axis": 0}),
        LogicalNode(id="n12", op_type="Gelu", inputs=["n0"]),
        LogicalNode(id="n13", op_type="Softmax", inputs=["n0"], attributes={"axis": 1}),
        LogicalNode(id="n14", op_type="LogSoftmax", inputs=["n0"], attributes={"axis": True}),
    )
    for ln in node_cases:
        assert isinstance(parse_node_to_canonical_op(ln), Ok)

    assert isinstance(parse_node_to_canonical_op(LogicalNode(id="bad1", op_type="CustomUnknownOp", inputs=[])), Err)
    assert isinstance(parse_node_to_canonical_op(LogicalNode(id="bad2", op_type="not-an-ident!", inputs=[])), Err)


@typing.runtime_checkable
class _HasTableBuildersProtocol(typing.Protocol):
    """Protocol for `_runtime_protocol` modules exposing `_TABLE_BUILDERS`."""

    _TABLE_BUILDERS: Mapping[int, Callable[[], Mapping[str, BackendOperand | types.ModuleType]]]


def _verify_optional_protocol_extractor(
    pkg_name: str,
    rp_mod_name: str,
    expected_sym: str,
    dummy_mod: types.ModuleType,
) -> None:
    """Exercise an optional backend `_runtime_protocol` extractor when its package is installed.

    Args:
        pkg_name (str): Runtime module name to import (e.g. `'torch'`, `'dask.array'`).
        rp_mod_name (str): Dotted `_runtime_protocol` module path.
        expected_sym (str): Expected public symbol key in the extracted table.
        dummy_mod (types.ModuleType): Unrelated module expected to yield an empty mapping.
    """
    import importlib
    import importlib.util

    root_pkg = pkg_name.split(".")[0]
    if importlib.util.find_spec(root_pkg) is None:
        return
    try:
        live_mod = importlib.import_module(pkg_name)
        rp_mod = importlib.import_module(rp_mod_name)
    except ImportError:
        return
    assert isinstance(rp_mod, _HasTableBuildersProtocol)
    for extractor in set(rp_mod._TABLE_BUILDERS.values()):
        assert isinstance(extractor(), dict)
    import ml_switcheroo_compiler.backends.static_module_bindings as smb

    ext_fn = smb._MODULE_BINDING_EXTRACTORS[pkg_name]
    assert expected_sym in ext_fn(live_mod)
    assert ext_fn(dummy_mod) == {}


def test_base_generator_algebra_bundle_and_installed_protocols() -> None:
    """Verify `BaseGenerator.algebra_bundle()` and installed backend `_runtime_protocol.py` modules."""
    import importlib.util

    g = IRGraph()
    assert PythonStringGenerator(g).algebra_bundle() is None

    np_bundle = NumpyGenerator(g).algebra_bundle()
    assert np_bundle is not None
    assert np_bundle.spatial_layout is SpatialLayout.NHWC

    pt_bundle = PyTorchGenerator(g).algebra_bundle()
    if importlib.util.find_spec("torch") is not None:
        assert pt_bundle is not None
        assert pt_bundle.spatial_layout is SpatialLayout.NCHW
    else:
        assert pt_bundle is None

    dummy_mod = types.ModuleType("unrelated_pkg")
    assert extract_numpy_module_bindings(np)["add"] is np.add
    assert extract_numpy_module_bindings(dummy_mod) == {}

    for pkg_name, rp_mod_name, sym in (
        ("torch", "ml_switcheroo_compiler.backends.pytorch._runtime_protocol", "add"),
        ("jax", "ml_switcheroo_compiler.backends.jax._runtime_protocol", "numpy"),
        ("mlx.core", "ml_switcheroo_compiler.backends.mlx._runtime_protocol", "add"),
        ("keras", "ml_switcheroo_compiler.backends.keras._runtime_protocol", "ops"),
        ("tensorflow", "ml_switcheroo_compiler.backends.tensorflow._runtime_protocol", "add"),
    ):
        _verify_optional_protocol_extractor(pkg_name, rp_mod_name, sym, dummy_mod)

    if importlib.util.find_spec("mlx") is not None:
        import mlx.core as mx

        from ml_switcheroo_compiler.backends.mlx._runtime_protocol import extract_mlx_dtypes

        assert "float32" in extract_mlx_dtypes(mx)
        assert extract_mlx_dtypes(dummy_mod) == {}


def test_domain_and_optional_runtime_protocols() -> None:
    """Verify domain and optional uninstalled `_runtime_protocol.py` modules and `read_bound_member` edge cases."""
    import awkward as ak
    import pyarrow as pa

    from ml_switcheroo_compiler.backends.cupy._runtime_protocol import extract_cupy_module_bindings

    dummy_mod = types.ModuleType("unrelated_pkg")
    for pkg_name, rp_mod_name, sym in (
        ("dask.array", "ml_switcheroo_compiler.backends.dask._runtime_protocol", "add"),
        ("numba", "ml_switcheroo_compiler.backends.numba._runtime_protocol", "jit"),
        ("sparse", "ml_switcheroo_compiler.backends.sparse._runtime_protocol", "add"),
    ):
        _verify_optional_protocol_extractor(pkg_name, rp_mod_name, sym, dummy_mod)

    assert "Array" in extract_awkward_module_bindings(ak)
    assert extract_awkward_module_bindings(dummy_mod) == {}
    assert "RecordBatch" in extract_pyarrow_compute_module_bindings(pa)
    assert extract_pyarrow_compute_module_bindings(dummy_mod) == {}

    fake_opt = _FakeOptionalArrayMod("cupy")
    assert "zeros" in extract_cupy_module_bindings(fake_opt)
    assert extract_cupy_module_bindings(dummy_mod) == {}
    assert "zeros" in extract_dpnp_module_bindings(fake_opt)
    assert extract_dpnp_module_bindings(dummy_mod) == {}

    found_none, val_none = read_bound_member(None, "zeros")
    assert (found_none, val_none) == (False, None)
    found_empty, val_empty = read_bound_member(np, "")
    assert (found_empty, val_empty) == (False, None)
    found_math, val_math = read_bound_member(__import__("math"), "sin")
    assert found_math is True and val_math is math.sin
    found_cj, _ = read_bound_member(__import__("http.cookiejar", fromlist=["CookieJar"]), "CookieJar")
    assert found_cj is True


def test_all_registered_runtime_protocol_builders_and_syn_fallbacks() -> None:
    """Exercise all registered `_runtime_protocol` submodule builders and synthetic module fallback groups."""
    import importlib
    import importlib.util

    import ml_switcheroo_compiler.backends.awkward._runtime_protocol as ak_rp
    import ml_switcheroo_compiler.backends.numpy._runtime_protocol as np_rp
    import ml_switcheroo_compiler.backends.pyarrow_compute._runtime_protocol as pa_rp
    import ml_switcheroo_compiler.backends.static_module_bindings as smb

    for rp_table in (ak_rp._TABLE_BUILDERS, np_rp._TABLE_BUILDERS, pa_rp._TABLE_BUILDERS):
        for builder in rp_table.values():
            assert isinstance(builder(), dict)
    for mod_name, extractor in list(smb._MODULE_BINDING_EXTRACTORS.items()):
        if mod_name.startswith(("cupy", "dpnp")) or importlib.util.find_spec(mod_name.split(".")[0]) is None:
            continue
        loaded_mod = importlib.import_module(mod_name)
        assert isinstance(extractor(loaded_mod), dict)

    class _SynAllMod(types.ModuleType):
        """Synthetic module exposing all fallback creation, IO, and submodule attributes."""

        array = staticmethod(lambda x: x)
        asarray = staticmethod(lambda x: x)
        zeros = staticmethod(lambda s: s)
        ones = staticmethod(lambda s: s)
        add = staticmethod(lambda a, b: a + b)
        tensor = staticmethod(lambda x: x)
        as_tensor = staticmethod(lambda x: x)
        convert_to_tensor = staticmethod(lambda x: x)
        load = staticmethod(lambda p: p)
        save = staticmethod(lambda p: p)
        save_safetensors = staticmethod(lambda p: p)
        float32 = "float32"
        slogdet = staticmethod(lambda x: x)
        ncclAllReduce = staticmethod(lambda x: x)
        ops = types.ModuleType("syn_ops")
        core = types.ModuleType("syn_core")
        linalg = types.ModuleType("syn_linalg")
        special = types.ModuleType("syn_special")
        random = types.ModuleType("syn_random")

    syn_m = _SynAllMod("syn_custom_backend")
    for syn_attr in (
        "array",
        "asarray",
        "zeros",
        "ones",
        "add",
        "tensor",
        "as_tensor",
        "convert_to_tensor",
        "load",
        "save",
        "save_safetensors",
        "float32",
        "slogdet",
        "ncclAllReduce",
        "ops",
        "core",
        "linalg",
        "special",
        "random",
    ):
        assert read_bound_member(syn_m, syn_attr)[0] is True
    assert read_bound_member(syn_m, "missing_syn_attr") == (False, None)

    smb._BACKEND_PROTOCOL_MODULES["missing_proto_pkg_test"] = "nonexistent_proto_module_xyz"
    try:
        smb._ensure_protocol_package_loaded("missing_proto_pkg_test.sub")
    finally:
        smb._BACKEND_PROTOCOL_MODULES.pop("missing_proto_pkg_test", None)
        smb._LOADED_PROTOCOL_PACKAGES.discard("nonexistent_proto_module_xyz")


def test_static_module_bindings_containers_and_props() -> None:
    """Exercise `ExplicitSymbolTableProtocol`, `Mapping`, `MagicMock`, `BaseModel`, and property protocols."""
    import dataclasses
    from unittest.mock import MagicMock, seal

    import pydantic

    class _ExplicitMod(types.ModuleType):
        """Module implementing `ExplicitSymbolTableProtocol`."""

        def resolve_stub_symbol(self, name: str) -> tuple[bool, BackendOperand | types.ModuleType]:
            """Resolve `hit` to `123`, else `(False, None)`.

            Args:
                name (str): Symbol key.

            Returns:
                tuple[bool, BackendOperand | types.ModuleType]: Resolution tuple.
            """
            return (True, 123) if name == "hit" else (False, None)

    class _ExplicitInst:
        """Instance implementing `ExplicitSymbolTableProtocol`."""

        def resolve_stub_symbol(self, name: str) -> tuple[bool, BackendOperand | types.ModuleType]:
            """Resolve `inst_hit` to `456`, else `(False, None)`.

            Args:
                name (str): Symbol key.

            Returns:
                tuple[bool, BackendOperand | types.ModuleType]: Resolution tuple.
            """
            return (True, 456) if name == "inst_hit" else (False, None)

    assert read_bound_member(_ExplicitMod("exp_mod"), "hit") == (True, 123)
    assert read_bound_member(_ExplicitInst(), "inst_hit") == (True, 456)
    assert read_bound_member({"alpha": 9}, "alpha") == (True, 9)
    assert read_bound_member({"alpha": 9}, "keys")[0] is True
    assert read_bound_member({"alpha": 9}, "beta") == (False, None)

    mk = MagicMock()
    mk()
    assert read_bound_member(mk, "return_value")[0] is True
    assert read_bound_member(mk, "called") == (True, True)
    assert read_bound_member(mk, "call_count") == (True, 1)
    sealed_mk = MagicMock()
    seal(sealed_mk)
    assert read_bound_member(sealed_mk, "unregistered_attr") == (False, None)

    class _PydModel(pydantic.BaseModel):
        """Sample Pydantic model for `read_bound_member`."""

        count: int = 7

    assert read_bound_member(_PydModel(), "count") == (True, 7)
    assert read_bound_member(_PydModel(), "nonexistent_field") == (False, None)

    @dataclasses.dataclass
    class _OmniPropsHolder:
        """Holder satisfying structural tensor, sparse, tabular, graph, and domain property protocols."""

        shape: tuple[int, ...] = (2, 2)
        ndim: int = 2
        dtype: str = "float32"
        data: int = 1
        device: str = "cpu"
        shape_metadata: tuple[int, ...] = (2, 2)
        size: int = 4
        strides: tuple[int, ...] = (8, 4)
        T: int = 1
        real: int = 1
        imag: int = 0
        flat: int = 1
        itemsize: int = 4
        nbytes: int = 16
        base: int = 0
        ctypes: int = 0
        type: str = "float32"
        grad: int = 0
        is_nested: bool = False
        layout: str = "strided"
        values: int = 1
        indices: int = 2
        coords: int = 3
        nnz: int = 1
        fill_value: int = 0
        num_rows: int = 5
        num_columns: int = 3
        schema: str = "s"
        contents: int = 9
        id: str = "id0"
        name: str = "nm"
        nodes: list[int] = dataclasses.field(default_factory=list)
        inputs: list[int] = dataclasses.field(default_factory=list)
        outputs: list[int] = dataclasses.field(default_factory=list)
        attributes: dict[str, int] = dataclasses.field(default_factory=dict)
        body: str = "b"
        bytecode: bytes = b"x"
        mlir: str = "module {}"
        children: list[str] = dataclasses.field(default_factory=list)
        single_child: str = "sc"
        get_module: str = "gm"
        ops: str = "ops_ns"
        random: str = "rand_ns"
        mesh_mapping: str = "m"
        val: int = 10
        value: int = 11
        active_graph: int = 12
        _server: int = 13
        config: int = 14
        buffer: int = 15
        address: int = 16

    holder = _OmniPropsHolder()
    for prop_name in (
        "shape",
        "ndim",
        "dtype",
        "data",
        "device",
        "shape_metadata",
        "size",
        "strides",
        "T",
        "real",
        "imag",
        "flat",
        "itemsize",
        "nbytes",
        "base",
        "ctypes",
        "type",
        "grad",
        "is_nested",
        "layout",
        "values",
        "indices",
        "coords",
        "nnz",
        "fill_value",
        "num_rows",
        "num_columns",
        "schema",
        "contents",
        "id",
        "name",
        "nodes",
        "inputs",
        "outputs",
        "attributes",
        "body",
        "bytecode",
        "mlir",
        "children",
        "single_child",
        "get_module",
        "ops",
        "random",
        "mesh_mapping",
        "val",
        "value",
        "active_graph",
        "_server",
        "config",
        "buffer",
        "address",
    ):
        assert read_bound_member(holder, prop_name)[0] is True


def test_descriptor_binding_and_adapter_edge_cases() -> None:
    """Exercise descriptor binding in `static_module_bindings` and edge branches in `StaticEagerBackendAdapter`."""
    import pytest

    import ml_switcheroo_compiler.backends.static_module_bindings as smb
    from ml_switcheroo_compiler.backends.protocols import StaticEagerBackendAdapter
    from ml_switcheroo_compiler.core.errors import _extract_explicit_dunder_name

    class _DescDemo:
        """Class with method, property, write-only property, staticmethod, classmethod, and data attributes."""

        const_int: int = 42

        def inst_m(self) -> int:
            """Return 1.

            Returns:
                int: Constant `1`.
            """
            return 1

        @property
        def read_p(self) -> int:
            """Return 2.

            Returns:
                int: Constant `2`.
            """
            return 2

        write_only_p = property(None, lambda _self, _v: None)

        @property
        def err_p(self) -> int:
            """Raise `AttributeError` when evaluated.

            Returns:
                int: Unreachable value.

            Raises:
                AttributeError: Always raised.
            """
            raise AttributeError("err_p")

        @staticmethod
        def stat_m() -> int:
            """Return 3.

            Returns:
                int: Constant `3`.
            """
            return 3

        @classmethod
        def cls_m(cls) -> str:
            """Return class name.

            Returns:
                str: Class name.
            """
            return str(cls)

    demo_inst = _DescDemo()
    for inst_attr in ("inst_m", "read_p", "stat_m", "cls_m", "const_int"):
        assert read_bound_member(demo_inst, inst_attr)[0] is True
    mp_inst = pytest.MonkeyPatch()
    mp_inst.setattr(demo_inst, "inst_m", lambda: 99)
    assert read_bound_member(demo_inst, "inst_m")[0] is True
    mp_inst.undo()
    assert read_bound_member(demo_inst, "write_only_p") == (False, None)
    assert read_bound_member(demo_inst, "err_p") == (False, None)
    for cls_attr in ("stat_m", "cls_m", "const_int", "inst_m"):
        assert read_bound_member(_DescDemo, cls_attr)[0] is True
    assert read_bound_member(_DescDemo, "write_only_p") == (False, None)
    assert smb._read_class_attr_member(None, "inst_m") == (False, None)

    cls_adp = StaticEagerBackendAdapter(backend_name="cls_b", module=NumpyGenerator)
    assert cls_adp.adapter_display_name() == "NumpyGenerator"
    assert _extract_explicit_dunder_name(cls_adp) == "NumpyGenerator"

    np_adp = StaticEagerBackendAdapter(
        backend_name="np_b",
        module=np,
        ops={"zeros": lambda shp, dtype=None: (shp, dtype)},
    )
    assert np_adp.get_op("linalg.inv") is not None
    assert np_adp.get_op("linalg.nonexistent_op_xyz") is None
    with pytest.raises(AttributeError):
        np_adp.require_op("nonexistent_op_xyz")
    assert np_adp.zeros((2,)) is not None
    assert np_adp.zeros((2,), dtype="float32") is not None

    class _NoneLeafObj:
        """Symbol table returning `(True, None)` for `'child'` and `'leaf'`."""

        def resolve_stub_symbol(self, name: str) -> tuple[bool, BackendOperand | types.ModuleType]:
            """Resolve `'sub'` to `self` and `'leaf'` to `None`.

            Args:
                name (str): Symbol key.

            Returns:
                tuple[bool, BackendOperand | types.ModuleType]: Resolution tuple.
            """
            if name == "sub":
                return True, {"leaf": None}
            return (True, None) if name == "leaf" else (False, None)

    none_adp = StaticEagerBackendAdapter(backend_name="none_b", module=_NoneLeafObj())
    with pytest.raises(AttributeError):
        none_adp.require_symbol("sub.leaf")
    with pytest.raises(AttributeError):
        none_adp.require_symbol("leaf")


def test_mock_and_subnamespace_branch_completion() -> None:
    """Cover synthetic module dict lookup, `MagicMock` child/attribute resolution, and non-module subnamespaces."""
    from unittest.mock import MagicMock

    import pytest

    from ml_switcheroo_compiler.backends.eager_registry.protocols import EagerCallableProtocol
    from ml_switcheroo_compiler.backends.protocols import StaticEagerBackendAdapter

    dyn_mod = types.ModuleType("dyn_syn_mod")
    pytest.MonkeyPatch().setattr(dyn_mod, "custom_dyn_fn", len, raising=False)
    assert read_bound_member(dyn_mod, "custom_dyn_fn") == (True, len)

    mk = MagicMock()
    assert read_bound_member(mk, "_mock_name") == (True, None)
    assert read_bound_member(mk, "auto_child_attr")[0] is True
    assert read_bound_member(mk, "auto_child_attr")[0] is True

    class _StrideNsStub:
        """Non-module sub-namespace satisfying `BackendStrideTricksNamespaceProtocol`."""

        as_strided: EagerCallableProtocol
        sliding_window_view: EagerCallableProtocol

    ns_adp = StaticEagerBackendAdapter(
        backend_name="ns_b",
        submodules={"stride_tricks": _StrideNsStub()},
    )
    assert ns_adp.resolve_symbol("stride_tricks", default="fallback_ns") == (False, "fallback_ns")
    assert read_bound_member(ns_adp, "stride_tricks") == (False, None)

    import ml_switcheroo_compiler.backends.static_module_bindings as smb

    err_mod = types.ModuleType("err_extractor_mod")
    pytest.MonkeyPatch().setattr(err_mod, "live_sym", 19, raising=False)
    smb.register_module_binding_extractor("err_extractor_mod", lambda _m: (_ for _ in ()).throw(AttributeError("gone")))
    try:
        assert read_bound_member(err_mod, "live_sym") == (True, 19)
    finally:
        smb._MODULE_BINDING_EXTRACTORS.pop("err_extractor_mod", None)

    class _NoGetMap(dict[str, int]):
        """Mapping subclass used to test `AttributeError` on `get`."""

    def _raise_no_get(_self: _NoGetMap) -> int:
        """Raise `AttributeError` when `get` is accessed.

        Args:
            _self (_NoGetMap): Mapping instance.

        Returns:
            int: Unreachable return value.

        Raises:
            AttributeError: Always raised.
        """
        raise AttributeError("get")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_NoGetMap, "get", property(_raise_no_get))
        assert read_bound_member(_NoGetMap(), "get") == (False, None)

    class _SlottedOnly:
        """Slotted class without `__dict__`."""

        __slots__ = ("slot_x",)

        def __init__(self) -> None:
            """Initialize `slot_x`."""
            self.slot_x = 5

    assert read_bound_member(_SlottedOnly(), "missing_slot") == (False, None)
