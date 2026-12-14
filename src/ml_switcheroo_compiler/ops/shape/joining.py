"""Shape operations for Tensor objects."""

from __future__ import annotations

import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.backends.registry import coerce_operand_list, get_active_backend
from ml_switcheroo_compiler.core.config import config

# pylint: disable=duplicate-code
from ml_switcheroo_compiler.core.constants import MATRIX_RANK
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import describe_callable_name
from ml_switcheroo_compiler.core.shape import (
    DTypeHolderProtocol,
    OpValue,
    extract_data,
    extract_device,
    extract_dtype,
    extract_shape,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import get_op
from ml_switcheroo_compiler.ops.creation.api import asarray
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.api import reshape
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node


@typing.runtime_checkable
class _NameHolderProtocol(typing.Protocol):
    """Protocol for dtype descriptors exposing `.name`."""

    name: OpValue


@typing.runtime_checkable
class _DunderNameProtocol(typing.Protocol):
    """Protocol for dtype descriptors exposing `.__name__`."""

    __name__: str


@typing.runtime_checkable
class _ValueHolderProtocol(typing.Protocol):
    """Protocol for dtype descriptors exposing `.value`."""

    value: OpValue


def _resolve_stack_dtype_str(first_tensor: OpValue) -> str:
    """Resolve stacked tensor dtype string from the first input tensor.

    Args:
        first_tensor (OpValue): First input tensor.

    Returns:
        str: Lowercase dtype name string.
    """
    out_dtype: OpValue = (
        first_tensor.dtype
        if isinstance(first_tensor, DTypeHolderProtocol) and first_tensor.dtype is not None
        else "float32"
    )
    cand_out_dt: OpValue | _NameHolderProtocol | _DunderNameProtocol = out_dtype
    out_dtype_val: OpValue | _ValueHolderProtocol = out_dtype
    if isinstance(cand_out_dt, _NameHolderProtocol):
        return str(cand_out_dt.name).lower()
    if isinstance(cand_out_dt, _DunderNameProtocol):
        return str(describe_callable_name(cand_out_dt))
    val = out_dtype_val.value if isinstance(out_dtype_val, _ValueHolderProtocol) else out_dtype_val
    return str(val).split(".")[-1].lower()


def concatenate(tensors: Sequence[Tensor], axis: int = 0) -> OpValue:
    """Concatenate a sequence of tensors along a specified dimension.

    Args:
        tensors (Sequence[Tensor]): Input `tensors` argument (tensors).
        axis (int): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Concatenate", [extract_data(t) for t in tensors], axis=axis)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data),
                extract_dtype(tensors[0], "float32"),
                extract_device(tensors[0], None),
            ),
        )
    inputs = list(tensors)
    base_shape = inputs[0].shape if len(inputs) > 0 else ()
    rank = len(base_shape)
    norm_axis = axis if axis >= 0 else axis + rank
    if rank > 0:
        out_shape = tuple(
            sum(extract_shape(t)[norm_axis] for t in tensors) if i == norm_axis else base_shape[i] for i in range(rank)
        )
    else:
        out_shape = ()
    return _emit_shape_node(
        "Concatenate",
        inputs,
        {"axis": axis},
        out_shape,
        inputs[0].dtype if len(inputs) > 0 else DType.Float32,
    )


def stack(tensors: Sequence[Tensor], axis: int = 0) -> OpValue:
    """Stack a sequence of tensors along a new dimension.

    Args:
        tensors (Sequence[Tensor]): Input `tensors` argument (tensors).
        axis (int): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    out_dtype_str = _resolve_stack_dtype_str(tensors[0])

    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Stack", [extract_data(t) for t in tensors], axis=axis)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data),
                DType(out_dtype_str),
                extract_device(tensors[0], None),
            ),
        )
    inputs = list(tensors)
    base_shape = inputs[0].shape if len(inputs) > 0 else ()
    rank = len(base_shape) + 1
    norm_axis = axis if axis >= 0 else axis + rank
    norm_axis = max(0, min(norm_axis, rank - 1))
    out_shape = base_shape[:norm_axis] + (len(inputs),) + base_shape[norm_axis:]

    try:
        dt = DType(DType(out_dtype_str))
    except ValueError:
        dt = DType.Float32

    return _emit_shape_node(
        "Stack",
        inputs,
        {"axis": axis},
        out_shape,
        dt,
    )


def vstack(tup: Sequence[Tensor]) -> OpValue:
    """Stack arrays in sequence vertically (row wise).

    Args:
        tup (Sequence[Tensor]): The sequence of tensors to stack

    Returns:
        Tensor: The stacked tensor
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Vstack", [t.data for t in tup])
        return Tensor(data, TensorConfig(extract_shape(data), tup[0].dtype, tup[0].device))
    inputs = list(tup)
    out_shape = get_op("Vstack")().dispatch_infer_shape([t.shape for t in inputs])
    return _emit_shape_node("Vstack", inputs, {}, out_shape, inputs[0].dtype)


def hstack(tup: Sequence[Tensor]) -> OpValue:
    """Stack arrays in sequence horizontally (column wise).

    Args:
        tup (Sequence[Tensor]): The sequence of tensors to stack

    Returns:
        Tensor: The stacked tensor
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Hstack", [t.data for t in tup])
        return Tensor(data, TensorConfig(extract_shape(data), tup[0].dtype, tup[0].device))
    inputs = list(tup)
    out_shape = get_op("Hstack")().dispatch_infer_shape([t.shape for t in inputs])
    return _emit_shape_node("Hstack", inputs, {}, out_shape, inputs[0].dtype)


def dstack(tup: Sequence[Tensor]) -> OpValue:
    """Stack arrays in sequence depth wise (along third axis).

    Args:
        tup (Sequence[Tensor]): The sequence of tensors to stack

    Returns:
        Tensor: The stacked tensor
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Dstack", [t.data for t in tup])
        return Tensor(data, TensorConfig(extract_shape(data), tup[0].dtype, tup[0].device))
    inputs = list(tup)
    out_shape = get_op("Dstack")().dispatch_infer_shape([t.shape for t in inputs])
    return _emit_shape_node("Dstack", inputs, {}, out_shape, inputs[0].dtype)


def append(arr: OpValue, values: OpValue, axis: int | None = None) -> OpValue:
    """Append values to the end of an array.

    Args:
        arr (OpValue): Values are appended to a copy of this array.
        values (OpValue): These values are appended to a copy of arr.
        axis (int | None, optional): The axis along which values are appended.
            If axis is not given, both arr and values are flattened before use.

    Returns:
        Tensor: A copy of arr with values appended to axis.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Append", extract_data(arr), extract_data(values), axis=axis)
        arr_dtype = extract_dtype(arr, extract_dtype(values, "float32"))
        arr_device = extract_device(arr, None)
        return Tensor(data, TensorConfig(extract_shape(data), arr_dtype, arr_device))

    arr_t = asarray(arr)
    values_t = asarray(values)

    if axis is None:
        arr_t = reshape(arr_t, (-1,))
        values_t = reshape(values_t, (-1,))
        axis = 0

    return concatenate([arr_t, values_t], axis=axis)


def column_stack(tup: OpValue) -> OpValue:
    """Stack 1-D arrays as columns into a 2-D array.

    Args:
        tup (OpValue): Sequence of 1-D or 2-D arrays.

    Returns:
        Tensor: The array formed by stacking the given arrays.
    """
    tensors = [asarray(t) for t in coerce_operand_list(tup)]
    arrays = []
    for a in tensors:
        if len(a.shape) < MATRIX_RANK:
            arrays.append(reshape(a, (a.shape[0], 1)))
        else:
            arrays.append(a)
    return hstack(arrays)
