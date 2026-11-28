"""Domain-partitioned closed `CanonicalOp` sum-type ADTs with exhaustive `assert_never` evaluation."""

from __future__ import annotations

import dataclasses
import enum
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import AttributeValue, Err, LogicalNode, Ok, OpName, Result

from ml_switcheroo_compiler.backends.algebra_linalg_nn import NeuralNetKernelDictionary
from ml_switcheroo_compiler.backends.algebra_math import (
    ComparisonAndLogicDictionary,
    ExtendedMathDictionary,
)
from ml_switcheroo_compiler.backends.algebra_shape import ShapeAndIndexingDictionary
from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass
from ml_switcheroo_compiler.core.errors import (
    BackendCapabilityFault,
    CapabilityKind,
    CompilerDomainError,
    InterpreterEvalFault,
    assert_never,
)

TensorT = typing.TypeVar("TensorT")


class CreationKind(str, enum.Enum):
    """Closed enumeration of zero-input tensor allocation operations."""

    ZEROS = "Zeros"
    ONES = "Ones"


class UnaryMathKind(str, enum.Enum):
    """Closed enumeration of single-operand elementwise math operations."""

    ABS = "Abs"
    EXP = "Exp"
    LOG = "Log"
    SQRT = "Sqrt"
    SIN = "Sin"
    COS = "Cos"
    TANH = "Tanh"
    SIGN = "Sign"
    FLOOR = "Floor"
    CEIL = "Ceil"
    CBRT = "Cbrt"
    DEG2RAD = "Deg2Rad"
    RAD2DEG = "Rad2Deg"
    FIX = "Fix"
    EXPM1 = "Expm1"
    LOG1P = "Log1p"
    SINH = "Sinh"
    COSH = "Cosh"
    RSQRT = "Rsqrt"
    ERF = "Erf"


class BinaryMathKind(str, enum.Enum):
    """Closed enumeration of two-operand elementwise and contraction math operations."""

    ADD = "Add"
    SUBTRACT = "Subtract"
    MULTIPLY = "Multiply"
    DIVIDE = "Divide"
    MATMUL = "MatMul"
    POWER = "Power"
    ATAN2 = "Atan2"
    HYPOT = "Hypot"
    MAXIMUM = "Maximum"
    MINIMUM = "Minimum"


class ReductionKind(str, enum.Enum):
    """Closed enumeration of axis-wise aggregation operations."""

    SUM = "Sum"
    MEAN = "Mean"


class ActivationKind(str, enum.Enum):
    """Closed enumeration of unary neural activation operations."""

    RELU = "Relu"
    SIGMOID = "Sigmoid"
    SILU = "Silu"
    GELU = "Gelu"


@dataclasses.dataclass(frozen=True)
class CreationOp:
    """Typed descriptor for shape-based tensor allocation (`Zeros`, `Ones`)."""

    kind: CreationKind
    shape: tuple[int, ...]
    dtype: str | None = None


@dataclasses.dataclass(frozen=True)
class UnaryMathOp:
    """Typed descriptor for unary elementwise math evaluation."""

    kind: UnaryMathKind


@dataclasses.dataclass(frozen=True)
class BinaryMathOp:
    """Typed descriptor for binary elementwise or matrix-product evaluation."""

    kind: BinaryMathKind


@dataclasses.dataclass(frozen=True)
class WhereSelectOp:
    """Typed descriptor for ternary `Where(cond, x, y)` selection."""


@dataclasses.dataclass(frozen=True)
class ReductionOp:
    """Typed descriptor for axis-wise reduction (`Sum`, `Mean`)."""

    kind: ReductionKind
    axis: tuple[int, ...] | int | None = None
    keepdims: bool = False


@dataclasses.dataclass(frozen=True)
class ReshapeOp:
    """Typed descriptor for `Reshape(x, shape)`."""

    shape: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class TransposeOp:
    """Typed descriptor for `Transpose(x, axes)`."""

    axes: tuple[int, ...] | None = None


@dataclasses.dataclass(frozen=True)
class FlipOp:
    """Typed descriptor for `Flip(x, axis)`."""

    axis: tuple[int, ...] | int | None = None


@dataclasses.dataclass(frozen=True)
class ActivationOp:
    """Typed descriptor for unary neural activation (`Relu`, `Sigmoid`, `Silu`, `Gelu`)."""

    kind: ActivationKind


@dataclasses.dataclass(frozen=True)
class SoftmaxOp:
    """Typed descriptor for axis-normalized `Softmax` or `LogSoftmax`."""

    axis: int = -1
    logarithmic: bool = False


ShapeIndexOp = typing.Union["ReshapeOp", TransposeOp, FlipOp]
NeuralNetOp = typing.Union["ActivationOp", SoftmaxOp]
CanonicalOp = typing.Union[
    "CreationOp",
    UnaryMathOp,
    BinaryMathOp,
    WhereSelectOp,
    ReductionOp,
    ShapeIndexOp,
    NeuralNetOp,
]

_UNARY_OP_LOOKUP: dict[str, UnaryMathKind] = {k.value: k for k in UnaryMathKind}
_BINARY_OP_LOOKUP: dict[str, BinaryMathKind] = {
    **{k.value: k for k in BinaryMathKind},
    "Sub": BinaryMathKind.SUBTRACT,
    "Mul": BinaryMathKind.MULTIPLY,
    "Div": BinaryMathKind.DIVIDE,
    "Pow": BinaryMathKind.POWER,
}
_ACTIVATION_LOOKUP: dict[str, ActivationKind] = {k.value: k for k in ActivationKind}


@dataclasses.dataclass(frozen=True)
class OpEvalDictionaries(typing.Generic[TensorT]):
    """Grouped runtime dictionaries consumed by `evaluate_canonical_op`."""

    backend_name: str
    core: CoreEagerTypeclass[TensorT]
    comparison: ComparisonAndLogicDictionary[TensorT] | None = None
    math_ext: ExtendedMathDictionary[TensorT] | None = None
    shape_idx: ShapeAndIndexingDictionary[TensorT] | None = None
    nn: NeuralNetKernelDictionary[TensorT] | None = None


def _parse_int_tuple(raw: AttributeValue) -> tuple[int, ...] | None:
    """Extract a `tuple[int, ...]` from a node attribute value when present.

    Args:
        raw (AttributeValue): Candidate IR attribute value.

    Returns:
        tuple[int, ...] | None: Concrete integer tuple or `None`.
    """
    if isinstance(raw, (list, tuple)) and all(isinstance(v, int) and not isinstance(v, bool) for v in raw):
        return tuple(int(v) for v in raw if isinstance(v, int))
    return None


def _parse_axis_attr(raw: AttributeValue) -> tuple[int, ...] | int | None:
    """Extract an optional integer or integer-tuple axis specification from `raw`.

    Args:
        raw (AttributeValue): Candidate axis attribute value.

    Returns:
        tuple[int, ...] | int | None: Normalized axis or `None`.
    """
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return _parse_int_tuple(raw)


def _parse_shape_or_reduction_node(node: LogicalNode) -> CanonicalOp | None:
    """Parse reduction, `Where`, or shape-indexing `LogicalNode` when matching.

    Args:
        node (LogicalNode): Candidate logical IR node.

    Returns:
        CanonicalOp | None: Parsed operator descriptor or `None` if not a structural op.
    """
    op = node.op_type
    attrs = node.attributes
    parsed: CanonicalOp | None = None
    if op in ("Sum", "Mean"):
        r_kind = ReductionKind.SUM if op == "Sum" else ReductionKind.MEAN
        parsed = ReductionOp(
            kind=r_kind, axis=_parse_axis_attr(attrs.get("axis")), keepdims=bool(attrs.get("keepdims", False))
        )
    elif op == "Where":
        parsed = WhereSelectOp()
    elif op == "Reshape":
        shp = _parse_int_tuple(attrs.get("shape")) or _parse_int_tuple(node.shape_metadata) or ()
        parsed = ReshapeOp(shape=shp)
    elif op == "Transpose":
        axes = _parse_int_tuple(attrs.get("axes")) or _parse_int_tuple(attrs.get("perm"))
        parsed = TransposeOp(axes=axes)
    elif op == "Flip":
        parsed = FlipOp(axis=_parse_axis_attr(attrs.get("axis")))
    return parsed


def _parse_nn_node(node: LogicalNode) -> CanonicalOp | None:
    """Parse neural activation or softmax `LogicalNode` when matching.

    Args:
        node (LogicalNode): Candidate logical IR node.

    Returns:
        CanonicalOp | None: Parsed neural net op or `None`.
    """
    op = node.op_type
    if op in _ACTIVATION_LOOKUP:
        return ActivationOp(kind=_ACTIVATION_LOOKUP[op])
    if op in ("Softmax", "LogSoftmax"):
        raw_ax = node.attributes.get("axis", -1)
        ax = raw_ax if isinstance(raw_ax, int) and not isinstance(raw_ax, bool) else -1
        return SoftmaxOp(axis=ax, logarithmic=(op == "LogSoftmax"))
    return None


def parse_node_to_canonical_op(node: LogicalNode) -> Result[CompilerDomainError, CanonicalOp]:
    """Parse a `LogicalNode` into a closed `CanonicalOp` sum-type value.

    Args:
        node (LogicalNode): Source IR node.

    Returns:
        Result[CompilerDomainError, CanonicalOp]: Typed `CanonicalOp` variant or `Err(InterpreterEvalFault)`.
    """
    op = node.op_type
    found: CanonicalOp | None = None
    if op in ("Zeros", "Ones"):
        c_kind = CreationKind.ZEROS if op == "Zeros" else CreationKind.ONES
        shp = _parse_int_tuple(node.attributes.get("shape")) or _parse_int_tuple(node.shape_metadata) or ()
        raw_dt = node.attributes.get("dtype")
        dt_str = raw_dt if isinstance(raw_dt, str) else None
        found = CreationOp(kind=c_kind, shape=shp, dtype=dt_str)
    elif op in _UNARY_OP_LOOKUP:
        found = UnaryMathOp(kind=_UNARY_OP_LOOKUP[op])
    elif op in _BINARY_OP_LOOKUP:
        found = BinaryMathOp(kind=_BINARY_OP_LOOKUP[op])
    else:
        found = _parse_shape_or_reduction_node(node) or _parse_nn_node(node)

    if found is not None:
        return Ok(found)
    return Err(
        InterpreterEvalFault(
            node_id=None,
            op_type=OpName(op) if op.isidentifier() else None,
            reason=f"Unsupported LogicalNode op_type '{op}' for CanonicalOp ADT.",
        )
    )


def _missing_cap(backend_name: str, op_label: str) -> Err[CompilerDomainError]:
    """Construct a `BackendCapabilityFault` `Err` for a missing optional algebra dictionary.

    Args:
        backend_name (str): Backend identifier.
        op_label (str): Canonical operation name.

    Returns:
        Err[CompilerDomainError]: Wrapped `BackendCapabilityFault`.
    """
    return Err(
        BackendCapabilityFault(
            backend=backend_name,
            missing_capability=CapabilityKind.CORE_EAGER,
            op_type=OpName(op_label) if op_label.isidentifier() else None,
            reason=f"{backend_name}: missing algebra dictionary required for '{op_label}'.",
        )
    )


def _eval_unary_math(
    dicts: OpEvalDictionaries[TensorT],
    kind: UnaryMathKind,
    x: TensorT,
) -> Result[CompilerDomainError, TensorT]:
    """Evaluate a `UnaryMathKind` variant against `dicts.core` or `dicts.math_ext`.

    Args:
        dicts (OpEvalDictionaries[TensorT]): Bound backend evaluation dictionaries.
        kind (UnaryMathKind): Closed unary math kind.
        x (TensorT): Input operand tensor.

    Returns:
        Result[CompilerDomainError, TensorT]: Computed tensor or `Err(BackendCapabilityFault)`.
    """
    core_map: dict[UnaryMathKind, Callable[[TensorT], TensorT]] = {
        UnaryMathKind.ABS: dicts.core.abs,
        UnaryMathKind.EXP: dicts.core.exp,
        UnaryMathKind.LOG: dicts.core.log,
        UnaryMathKind.SQRT: dicts.core.sqrt,
        UnaryMathKind.SIN: dicts.core.sin,
        UnaryMathKind.COS: dicts.core.cos,
        UnaryMathKind.TANH: dicts.core.tanh,
    }
    if kind in core_map:
        return Ok(core_map[kind](x))
    if dicts.math_ext is None:
        return _missing_cap(dicts.backend_name, kind.value)
    ext = dicts.math_ext
    ext_map: dict[UnaryMathKind, Callable[[TensorT], TensorT]] = {
        UnaryMathKind.SIGN: ext.sign_fn,
        UnaryMathKind.FLOOR: ext.floor_fn,
        UnaryMathKind.CEIL: ext.ceil_fn,
        UnaryMathKind.CBRT: ext.cbrt_fn,
        UnaryMathKind.DEG2RAD: ext.deg2rad_fn,
        UnaryMathKind.RAD2DEG: ext.rad2deg_fn,
        UnaryMathKind.FIX: ext.fix_fn,
        UnaryMathKind.EXPM1: ext.expm1_fn,
        UnaryMathKind.LOG1P: ext.log1p_fn,
        UnaryMathKind.SINH: ext.sinh_fn,
        UnaryMathKind.COSH: ext.cosh_fn,
        UnaryMathKind.RSQRT: ext.rsqrt_fn,
        UnaryMathKind.ERF: ext.erf_fn,
    }
    return Ok(ext_map[kind](x))


def _eval_binary_math(
    dicts: OpEvalDictionaries[TensorT],
    kind: BinaryMathKind,
    lhs: TensorT,
    rhs: TensorT,
) -> Result[CompilerDomainError, TensorT]:
    """Evaluate a `BinaryMathKind` variant against `dicts.core` or `dicts.math_ext`.

    Args:
        dicts (OpEvalDictionaries[TensorT]): Bound backend evaluation dictionaries.
        kind (BinaryMathKind): Closed binary math kind.
        lhs (TensorT): Left operand tensor.
        rhs (TensorT): Right operand tensor.

    Returns:
        Result[CompilerDomainError, TensorT]: Computed tensor or `Err(BackendCapabilityFault)`.
    """
    core_bin: dict[BinaryMathKind, Callable[[TensorT, TensorT], TensorT]] = {
        BinaryMathKind.ADD: dicts.core.add,
        BinaryMathKind.SUBTRACT: dicts.core.subtract,
        BinaryMathKind.MULTIPLY: dicts.core.multiply,
        BinaryMathKind.DIVIDE: dicts.core.divide,
        BinaryMathKind.MATMUL: dicts.core.matmul,
    }
    if kind in core_bin:
        return Ok(core_bin[kind](lhs, rhs))
    if dicts.math_ext is None:
        return _missing_cap(dicts.backend_name, kind.value)
    ext = dicts.math_ext
    ext_bin: dict[BinaryMathKind, Callable[[TensorT, TensorT], TensorT]] = {
        BinaryMathKind.POWER: ext.power_fn,
        BinaryMathKind.ATAN2: ext.atan2_fn,
        BinaryMathKind.HYPOT: ext.hypot_fn,
        BinaryMathKind.MAXIMUM: ext.maximum_fn,
        BinaryMathKind.MINIMUM: ext.minimum_fn,
    }
    return Ok(ext_bin[kind](lhs, rhs))


def _eval_shape_index(
    dicts: OpEvalDictionaries[TensorT],
    op: ShapeIndexOp,
    x: TensorT,
) -> Result[CompilerDomainError, TensorT]:
    """Exhaustively evaluate `ShapeIndexOp` with `assert_never`.

    Args:
        dicts (OpEvalDictionaries[TensorT]): Bound backend evaluation dictionaries.
        op (ShapeIndexOp): Structural shape/indexing op descriptor.
        x (TensorT): Input tensor.

    Returns:
        Result[CompilerDomainError, TensorT]: Computed tensor or `Err(BackendCapabilityFault)`.
    """
    if isinstance(op, ReshapeOp):
        return Ok(dicts.core.reshape(x, op.shape))
    if isinstance(op, TransposeOp):
        return Ok(dicts.core.transpose(x, op.axes))
    if isinstance(op, FlipOp):
        if dicts.shape_idx is None:
            return _missing_cap(dicts.backend_name, "Flip")
        return Ok(dicts.shape_idx.flip_fn(x, op.axis))
    assert_never(op)


def _eval_neural_net(
    dicts: OpEvalDictionaries[TensorT],
    op: NeuralNetOp,
    x: TensorT,
) -> Result[CompilerDomainError, TensorT]:
    """Exhaustively evaluate `NeuralNetOp` with `assert_never`.

    Args:
        dicts (OpEvalDictionaries[TensorT]): Bound backend evaluation dictionaries.
        op (NeuralNetOp): Neural activation or softmax op descriptor.
        x (TensorT): Input tensor.

    Returns:
        Result[CompilerDomainError, TensorT]: Computed tensor or `Err(BackendCapabilityFault)`.
    """
    if isinstance(op, ActivationOp):
        if dicts.nn is None:
            return _missing_cap(dicts.backend_name, op.kind.value)
        act_map: dict[ActivationKind, Callable[[TensorT], TensorT]] = {
            ActivationKind.RELU: dicts.nn.relu_fn,
            ActivationKind.SIGMOID: dicts.nn.sigmoid_fn,
            ActivationKind.SILU: dicts.nn.silu_fn,
            ActivationKind.GELU: dicts.nn.gelu_fn,
        }
        return Ok(act_map[op.kind](x))
    if isinstance(op, SoftmaxOp):
        if dicts.nn is None:
            return _missing_cap(dicts.backend_name, "LogSoftmax" if op.logarithmic else "Softmax")
        fn = dicts.nn.log_softmax_fn if op.logarithmic else dicts.nn.softmax_fn
        return Ok(fn(x, op.axis))
    assert_never(op)


def _require_arity(inputs: Sequence[TensorT], expected: int, op_label: str) -> Result[CompilerDomainError, None]:
    """Verify `len(inputs) >= expected` before indexing positional operands.

    Args:
        inputs (Sequence[TensorT]): Supplied input operands.
        expected (int): Minimum required operand count.
        op_label (str): Operation name for fault diagnostics.

    Returns:
        Result[CompilerDomainError, None]: `Ok(None)` when satisfied, else `Err(InterpreterEvalFault)`.
    """
    if len(inputs) < expected:
        return Err(
            InterpreterEvalFault(
                node_id=None,
                op_type=OpName(op_label) if op_label.isidentifier() else None,
                reason=f"{op_label} requires {expected} inputs, got {len(inputs)}.",
            )
        )
    return Ok(None)


def _eval_creation_or_reduction(
    dicts: OpEvalDictionaries[TensorT],
    op: CreationOp | ReductionOp,
    inputs: Sequence[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Exhaustively evaluate `CreationOp | ReductionOp` with `assert_never`.

    Args:
        dicts (OpEvalDictionaries[TensorT]): Bound backend dictionaries.
        op (CreationOp | ReductionOp): Creation or reduction op descriptor.
        inputs (Sequence[TensorT]): Positional input tensors.

    Returns:
        Result[CompilerDomainError, TensorT]: Evaluated tensor or `Err(CompilerDomainError)`.
    """
    if isinstance(op, CreationOp):
        if op.kind is CreationKind.ZEROS:
            return Ok(dicts.core.zeros(op.shape, op.dtype))
        if op.kind is CreationKind.ONES:
            return Ok(dicts.core.ones(op.shape, op.dtype))
        assert_never(op.kind)
    if isinstance(op, ReductionOp):
        chkr = _require_arity(inputs, 1, op.kind.value)
        if isinstance(chkr, Err):
            return chkr
        if op.kind is ReductionKind.SUM:
            return Ok(dicts.core.sum(inputs[0], op.axis, op.keepdims))
        if op.kind is ReductionKind.MEAN:
            return Ok(dicts.core.mean(inputs[0], op.axis, op.keepdims))
        assert_never(op.kind)
    assert_never(op)


def _eval_where_select(
    dicts: OpEvalDictionaries[TensorT],
    inputs: Sequence[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Evaluate ternary `WhereSelectOp` checking 3-input arity and `dicts.comparison`.

    Args:
        dicts (OpEvalDictionaries[TensorT]): Bound backend dictionaries.
        inputs (Sequence[TensorT]): Positional input tensors `(cond, x, y)`.

    Returns:
        Result[CompilerDomainError, TensorT]: Selected tensor or `Err(CompilerDomainError)`.
    """
    chk3 = _require_arity(inputs, 3, "Where")
    if isinstance(chk3, Err):
        return chk3
    if dicts.comparison is None:
        return _missing_cap(dicts.backend_name, "Where")
    return Ok(dicts.comparison.where_fn(inputs[0], inputs[1], inputs[2]))


def evaluate_canonical_op(
    dicts: OpEvalDictionaries[TensorT],
    op: CanonicalOp,
    inputs: Sequence[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Exhaustively evaluate any `CanonicalOp` variant over `dicts` with `assert_never`.

    Args:
        dicts (OpEvalDictionaries[TensorT]): Bound backend dictionaries.
        op (CanonicalOp): Closed algebraic operator value.
        inputs (Sequence[TensorT]): Positional input tensors.

    Returns:
        Result[CompilerDomainError, TensorT]: Evaluated output tensor or `Err(CompilerDomainError)`.
    """
    res: Result[CompilerDomainError, TensorT]
    if isinstance(op, (CreationOp, ReductionOp)):
        res = _eval_creation_or_reduction(dicts, op, inputs)
    elif isinstance(op, UnaryMathOp):
        chk1 = _require_arity(inputs, 1, op.kind.value)
        res = chk1 if isinstance(chk1, Err) else _eval_unary_math(dicts, op.kind, inputs[0])
    elif isinstance(op, BinaryMathOp):
        chk2 = _require_arity(inputs, 2, op.kind.value)
        res = chk2 if isinstance(chk2, Err) else _eval_binary_math(dicts, op.kind, inputs[0], inputs[1])
    elif isinstance(op, WhereSelectOp):
        res = _eval_where_select(dicts, inputs)
    elif isinstance(op, (ReshapeOp, TransposeOp, FlipOp)):
        chks = _require_arity(inputs, 1, "ShapeIndexOp")
        res = chks if isinstance(chks, Err) else _eval_shape_index(dicts, op, inputs[0])
    elif isinstance(op, (ActivationOp, SoftmaxOp)):
        chkn = _require_arity(inputs, 1, "NeuralNetOp")
        res = chkn if isinstance(chkn, Err) else _eval_neural_net(dicts, op, inputs[0])
    else:
        assert_never(op)
    return res


__all__ = [
    "ActivationKind",
    "ActivationOp",
    "BinaryMathKind",
    "BinaryMathOp",
    "CanonicalOp",
    "CreationKind",
    "CreationOp",
    "FlipOp",
    "NeuralNetOp",
    "OpEvalDictionaries",
    "ReductionKind",
    "ReductionOp",
    "ReshapeOp",
    "ShapeIndexOp",
    "SoftmaxOp",
    "TransposeOp",
    "UnaryMathKind",
    "UnaryMathOp",
    "WhereSelectOp",
    "evaluate_canonical_op",
    "parse_node_to_canonical_op",
]
