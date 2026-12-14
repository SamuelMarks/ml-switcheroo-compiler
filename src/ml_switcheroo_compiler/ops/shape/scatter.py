"""Scatter shape operations."""

from __future__ import annotations

from collections.abc import Sequence

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.registry import get_util

_emit_shape_node = get_util("_emit_shape_node")


def scatter(input: Tensor, axis: int, index: Tensor, src: Tensor) -> OpValue:
    """Scatter values from a source tensor into the input tensor along a specified.

    Args:
        input (Tensor): Input `input` argument (input).
        axis (int): Input `axis` argument (axis).
        index (Tensor): Input `index` argument (index).
        src (Tensor): Input `src` argument (src).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Scatter", input.data, index.data, src.data, axis=axis)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device))
    inputs = [input, index, src]
    attributes = {"axis": axis}
    # Output shape matches the target tensor being scattered into
    out_shape = inputs[0].shape
    return _emit_shape_node(
        "Scatter",
        inputs,
        attributes,
        out_shape,
        inputs[0].dtype if len(inputs) > 0 else DType.Float32,
    )


def scatter_nd(indices: Tensor, updates: Tensor, shape: Sequence[int]) -> OpValue:
    """Scatter updates into a new tensor of specified shape using indices.

    Args:
        indices (Tensor): Input `indices` argument (indices).
        updates (Tensor): Input `updates` argument (updates).
        shape (Sequence[int]): Input `shape` argument (shape).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "ScatterNd", indices.data, updates.data, shape=shape)
        return Tensor(backend.array(data), TensorConfig(tuple(shape), updates.dtype, updates.device))
    inputs = [indices, updates]
    attributes = {"shape": shape}
    return _emit_shape_node(
        "ScatterNd",
        inputs,
        attributes,
        tuple(shape),
        inputs[1].dtype if len(inputs) > 1 else DType.Float32,
    )


def scatter_add(input: Tensor, axis: int, index: Tensor, src: Tensor) -> OpValue:
    """Add values from a source tensor to the input tensor at specified indices along a.

    Args:
        input (Tensor): Input `input` argument (input).
        axis (int): Input `axis` argument (axis).
        index (Tensor): Input `index` argument (index).
        src (Tensor): Input `src` argument (src).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "ScatterAdd", input.data, index.data, src.data, axis=axis)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device))
    inputs = [input, index, src]
    attributes = {"axis": axis}
    # Output shape matches the target tensor being scattered into
    out_shape = inputs[0].shape
    return _emit_shape_node(
        "ScatterAdd",
        inputs,
        attributes,
        out_shape,
        inputs[0].dtype if len(inputs) > 0 else DType.Float32,
    )


def tensor_scatter_update(tensor: Tensor, indices: Tensor, updates: Tensor) -> OpValue:
    """Update the value of a tensor at given indices.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        indices (Tensor): Input `indices` argument (indices).
        updates (Tensor): Input `updates` argument (updates).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "TensorScatterUpdate", tensor.data, indices.data, updates.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), tensor.dtype, tensor.device),
        )
    inputs = [tensor, indices, updates]
    # Output shape matches the base tensor being updated
    out_shape = tensor.shape
    return _emit_shape_node(
        "TensorScatterUpdate",
        inputs,
        {},
        out_shape,
        tensor.dtype,
    )


def tensor_scatter_max(tensor: Tensor, indices: Tensor, updates: Tensor) -> OpValue:
    """Update a tensor at given indices with the maximum of the current value and the update.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        indices (Tensor): Input `indices` argument (indices).
        updates (Tensor): Input `updates` argument (updates).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "TensorScatterMax", tensor.data, indices.data, updates.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), tensor.dtype, tensor.device),
        )
    inputs = [tensor, indices, updates]
    # Output shape matches the base tensor being updated
    out_shape = tensor.shape
    return _emit_shape_node(
        "TensorScatterMax",
        inputs,
        {},
        out_shape,
        tensor.dtype,
    )


def tensor_scatter_min(tensor: Tensor, indices: Tensor, updates: Tensor) -> OpValue:
    """Update a tensor at given indices with the minimum of the current value and the update.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        indices (Tensor): Input `indices` argument (indices).
        updates (Tensor): Input `updates` argument (updates).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "TensorScatterMin", tensor.data, indices.data, updates.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), tensor.dtype, tensor.device),
        )
    inputs = [tensor, indices, updates]
    # Output shape matches the base tensor being updated
    out_shape = tensor.shape
    return _emit_shape_node(
        "TensorScatterMin",
        inputs,
        {},
        out_shape,
        tensor.dtype,
    )


def tensor_scatter_add(tensor: Tensor, indices: Tensor, updates: Tensor) -> OpValue:
    """Add updates to a tensor at given indices.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        indices (Tensor): Input `indices` argument (indices).
        updates (Tensor): Input `updates` argument (updates).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "TensorScatterAdd", tensor.data, indices.data, updates.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), tensor.dtype, tensor.device),
        )
    inputs = [tensor, indices, updates]
    # Output shape matches the base tensor being updated
    out_shape = tensor.shape
    return _emit_shape_node(
        "TensorScatterAdd",
        inputs,
        {},
        out_shape,
        tensor.dtype,
    )
