"""Eager operator execution dispatch for Pure Python backend."""

from __future__ import annotations

import math
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_compiler.backends.pure_python._ops_kernels import (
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
from ml_switcheroo_compiler.backends.pure_python.types import NestedList, PurePythonTensor
from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

if typing.TYPE_CHECKING:
    Operand = PurePythonTensor | int | float | Sequence["Operand"]
    AttrScalar = int | float | str | bool | Sequence[int] | Sequence[float] | None
    OpHandler = Callable[[tuple[Operand, ...], Mapping[str, AttrScalar]], PurePythonTensor | float | int]


def _to_tensor(val: Operand) -> PurePythonTensor:
    """Ensure operand is wrapped as a ``PurePythonTensor``.

    Args:
        val (Operand): Scalar, nested list, or tensor operand.

    Returns:
        PurePythonTensor: Wrapped tensor instance.
    """
    if isinstance(val, PurePythonTensor):
        return val
    if isinstance(val, (int, float)):
        return PurePythonTensor(val)
    raw_seq: NestedList = _coerce_nested(val)
    return PurePythonTensor(raw_seq)


def _coerce_nested(val: Operand) -> NestedList:
    """Convert an ``Operand`` sequence recursively into ``NestedList``.

    Args:
        val (Operand): Scalar or nested sequence.

    Returns:
        NestedList: Nested numeric list or float scalar.
    """
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, PurePythonTensor):
        return val.data
    return [_coerce_nested(v) for v in val]


def _int_seq(raw: AttrScalar, default: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Extract an integer tuple from an attribute value.

    Args:
        raw (AttrScalar): Candidate integer or sequence attribute.
        default (tuple[int, ...]): Fallback tuple when absent.

    Returns:
        tuple[int, ...]: Extracted integer tuple.
    """
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (raw,)
    if isinstance(raw, (list, tuple)):
        return tuple(int(v) for v in raw if isinstance(v, int) and not isinstance(v, bool))
    return default


def _opt_int_seq(raw: AttrScalar) -> tuple[int, ...] | None:
    """Extract an optional integer tuple from an attribute value.

    Args:
        raw (AttrScalar): Candidate attribute value.

    Returns:
        tuple[int, ...] | None: Integer tuple or ``None``.
    """
    if raw is None:
        return None
    seq = _int_seq(raw)
    return seq if seq else None


def _handle_reshape(args: tuple[Operand, ...], kw: Mapping[str, AttrScalar]) -> PurePythonTensor:
    """Execute ``Reshape`` from positional shape operand or ``shape`` attribute.

    Args:
        args (tuple[Operand, ...]): Positional operands ``(x[, shape])``.
        kw (Mapping[str, AttrScalar]): Optional ``shape`` / ``newshape`` keyword.

    Returns:
        PurePythonTensor: Reshaped tensor.
    """
    x = _to_tensor(args[0])
    if len(args) > 1:
        shape_vals = [int(v) for v in _to_tensor(args[1]).to_flat_list()]
    else:
        shape_vals = list(_int_seq(kw.get("shape", kw.get("newshape"))))
    return pp_reshape(x, shape_vals)


def _handle_transpose(args: tuple[Operand, ...], kw: Mapping[str, AttrScalar]) -> PurePythonTensor:
    """Execute ``Transpose`` from ``axes`` / ``perm`` attribute or positional operand.

    Args:
        args (tuple[Operand, ...]): Positional operands ``(x[, axes])``.
        kw (Mapping[str, AttrScalar]): Optional ``axes`` or ``perm`` keyword.

    Returns:
        PurePythonTensor: Transposed tensor.
    """
    x = _to_tensor(args[0])
    axes_opt = _opt_int_seq(kw.get("axes", kw.get("perm")))
    if axes_opt is None and len(args) > 1:
        axes_opt = tuple(int(v) for v in _to_tensor(args[1]).to_flat_list())
    return pp_transpose(x, axes_opt)


def _handle_conv(args: tuple[Operand, ...], kw: Mapping[str, AttrScalar]) -> PurePythonTensor:
    """Execute ``Conv`` / ``Conv2D`` on ``(x, w)`` with optional ``strides`` and ``pads``.

    Args:
        args (tuple[Operand, ...]): Positional operands ``(x, w)``.
        kw (Mapping[str, AttrScalar]): Convolution attributes.

    Returns:
        PurePythonTensor: Convolved output tensor.
    """
    strides = _int_seq(kw.get("strides", kw.get("stride")), (1, 1))
    pads = _int_seq(kw.get("pads"), (0, 0, 0, 0))
    return pp_conv2d(_to_tensor(args[0]), _to_tensor(args[1]), strides=strides, pads=pads)


def _handle_gather(args: tuple[Operand, ...], kw: Mapping[str, AttrScalar]) -> PurePythonTensor:
    """Execute ``Gather`` / ``Take`` along ``axis``.

    Args:
        args (tuple[Operand, ...]): Positional operands ``(data, indices)``.
        kw (Mapping[str, AttrScalar]): Keyword attributes containing optional ``axis``.

    Returns:
        PurePythonTensor: Gathered tensor.
    """
    raw_ax = kw.get("axis", 0)
    axis = int(raw_ax) if isinstance(raw_ax, int) and not isinstance(raw_ax, bool) else 0
    return pp_gather(_to_tensor(args[0]), _to_tensor(args[1]), axis=axis)


def _handle_concat(args: tuple[Operand, ...], kw: Mapping[str, AttrScalar]) -> PurePythonTensor:
    """Execute ``Concat`` / ``Concatenate`` along ``axis``.

    Args:
        args (tuple[Operand, ...]): Input tensors to concatenate.
        kw (Mapping[str, AttrScalar]): Keyword attributes containing optional ``axis``.

    Returns:
        PurePythonTensor: Concatenated tensor.
    """
    raw_ax = kw.get("axis", 0)
    axis = int(raw_ax) if isinstance(raw_ax, int) and not isinstance(raw_ax, bool) else 0
    tensors = [_to_tensor(a) for a in args]
    return pp_concat(tensors, axis=axis)


def _handle_slice(args: tuple[Operand, ...], kw: Mapping[str, AttrScalar]) -> PurePythonTensor:
    """Execute ``Slice`` from ``starts``, ``ends``, ``axes``, and ``steps`` attributes.

    Args:
        args (tuple[Operand, ...]): Positional operand ``(x,)``.
        kw (Mapping[str, AttrScalar]): Slice attributes.

    Returns:
        PurePythonTensor: Sliced tensor.
    """
    starts = _int_seq(kw.get("starts"), (0,))
    ends = _int_seq(kw.get("ends"), (2147483647,))
    axes = _opt_int_seq(kw.get("axes"))
    steps = _opt_int_seq(kw.get("steps"))
    return pp_slice(_to_tensor(args[0]), starts, ends, axes=axes, steps=steps)


def _handle_reduce(mode: str) -> OpHandler:
    """Build a reduction handler for ``sum``, ``mean``, or ``max``.

    Args:
        mode (str): Reduction mode string.

    Returns:
        OpHandler: Reduction dispatch callable.
    """

    def _fn(args: tuple[Operand, ...], kw: Mapping[str, AttrScalar]) -> PurePythonTensor | float:
        """Execute reduction mode on ``args[0]``.

        Args:
            args (tuple[Operand, ...]): Positional operands.
            kw (Mapping[str, AttrScalar]): Optional ``axis``/``axes`` and ``keepdims`` attributes.

        Returns:
            PurePythonTensor | float: Reduced tensor or scalar float.
        """
        x = _to_tensor(args[0])
        raw_axes = kw.get("axes", kw.get("axis"))
        axes_opt = _opt_int_seq(raw_axes)
        keepdims = bool(kw.get("keepdims", False))
        if axes_opt is None and not keepdims and mode == "sum":
            return x.sum()
        return pp_reduce(x, mode, axes=axes_opt, keepdims=keepdims)

    return _fn


_OP_DISPATCH: dict[str, OpHandler] = {
    "add": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "add"),
    "plus": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "add"),
    "sub": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "sub"),
    "subtract": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "sub"),
    "minus": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "sub"),
    "mul": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "mul"),
    "multiply": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "mul"),
    "div": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "div"),
    "divide": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "div"),
    "truediv": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "div"),
    "pow": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "pow"),
    "power": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "pow"),
    "max": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "max"),
    "maximum": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "max"),
    "equal": lambda args, _kw: pp_binary_broadcast(_to_tensor(args[0]), _to_tensor(args[1]), "eq"),
    "matmul": lambda args, _kw: pp_matmul(_to_tensor(args[0]), _to_tensor(args[1])),
    "conv": _handle_conv,
    "conv2d": _handle_conv,
    "gather": _handle_gather,
    "take": _handle_gather,
    "where": lambda args, _kw: pp_where(_to_tensor(args[0]), _to_tensor(args[1]), _to_tensor(args[2])),
    "reshape": _handle_reshape,
    "transpose": _handle_transpose,
    "concat": _handle_concat,
    "concatenate": _handle_concat,
    "slice": _handle_slice,
    "neg": lambda args, _kw: -_to_tensor(args[0]),
    "negative": lambda args, _kw: -_to_tensor(args[0]),
    "exp": lambda args, _kw: _to_tensor(args[0]).exp(),
    "log": lambda args, _kw: _to_tensor(args[0]).log(),
    "sqrt": lambda args, _kw: _to_tensor(args[0]).sqrt(),
    "rsqrt": lambda args, _kw: _to_tensor(args[0]).apply_elementwise(lambda x: 1.0 / math.sqrt(x)),
    "abs": lambda args, _kw: _to_tensor(args[0]).apply_elementwise(abs),
    "sin": lambda args, _kw: _to_tensor(args[0]).sin(),
    "cos": lambda args, _kw: _to_tensor(args[0]).cos(),
    "tanh": lambda args, _kw: _to_tensor(args[0]).tanh(),
    "sum": _handle_reduce("sum"),
    "reducesum": _handle_reduce("sum"),
    "mean": _handle_reduce("mean"),
    "reducemean": _handle_reduce("mean"),
    "reducemax": _handle_reduce("max"),
    "relu": lambda args, _kw: _to_tensor(args[0]).apply_elementwise(lambda x: max(0.0, x)),
    "sigmoid": lambda args, _kw: _to_tensor(args[0]).apply_elementwise(lambda x: 1.0 / (1.0 + math.exp(-x))),
    "cast": lambda args, _kw: _to_tensor(args[0]),
    "identity": lambda args, _kw: _to_tensor(args[0]),
}


def execute_op(
    cls_or_op: type | str,
    op_type_or_first: str | Operand | None = None,
    *args: Operand,
    **kwargs: AttrScalar,
) -> PurePythonTensor | float | int:
    """Execute operation eagerly using pure Python runtime primitives.

    Args:
        cls_or_op (type | str): Calling class context or operation name string.
        op_type_or_first (str | Operand | None): Operation name or first operand.
        *args (Operand): Positional input tensor or scalar parameters.
        **kwargs (AttrScalar): Operation configuration attributes.

    Returns:
        PurePythonTensor | float | int: Evaluated pure Python tensor or scalar.

    Raises:
        BackendNotSupportedError: When the operation cannot be executed in pure Python.
    """
    op_type: str
    actual_args: tuple[Operand, ...]
    if isinstance(cls_or_op, type):
        op_type = str(op_type_or_first)
        actual_args = args
    else:
        op_type = str(cls_or_op)
        if op_type_or_first is not None and not isinstance(op_type_or_first, str):
            actual_args = (op_type_or_first,) + args
        else:
            actual_args = args

    op_norm: str = op_type.lower().replace("_", "")
    handler: OpHandler | None = _OP_DISPATCH.get(op_norm)
    if handler is not None:
        return handler(actual_args, kwargs)

    raise BackendNotSupportedError(f"Operation '{op_type}' not supported in pure_python backend.")
