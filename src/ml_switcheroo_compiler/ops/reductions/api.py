"""Apply reduction operations frontend."""

from __future__ import annotations

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.shape import (
    extract_data,
    extract_device,
    extract_dtype,
    extract_shape,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

from .api_pool import (
    adaptive_avg_pool2d,
    adaptive_max_pool2d,
    fold,
    fractional_max_pool2d,
    unfold,
)
from .api_segment import (
    segment_max,
    segment_mean,
    segment_min,
    segment_prod,
    segment_sum,
    unsorted_segment_max,
    unsorted_segment_mean,
    unsorted_segment_min,
    unsorted_segment_prod,
    unsorted_segment_sqrt_n,
    unsorted_segment_sum,
)
from .api_stats import (
    approx_max_k,
    approx_min_k,
    corrcoef,
    correlate,
    cov,
    ctc_loss,
    pmean,
    psum,
)
from .api_utils import reduce_window


def sum(
    a: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Sum reduction operation.

    Args:
        a (Tensor): Input tensor to reduce.
        axis (int | tuple[int, ...] | None): Axis or axes along which to sum.
        keepdims (bool): Whether to keep the reduced dimensions with length 1.

    Returns:
        Tensor: Resulting reduced tensor.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Sum", extract_data(a), axis=axis, keepdims=keepdims)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    return _emit_shape_node("Sum", [a], {"axis": axis, "keepdims": keepdims}, (None,), extract_dtype(a, "float32"))


def max(
    a: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Max reduction operation.

    Args:
        a (Tensor): Input tensor to reduce.
        axis (int | tuple[int, ...] | None): Axis or axes along which to compute max.
        keepdims (bool): Whether to keep the reduced dimensions with length 1.

    Returns:
        Tensor: Resulting reduced tensor.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Max", extract_data(a), axis=axis, keepdims=keepdims)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    return _emit_shape_node("Max", [a], {"axis": axis, "keepdims": keepdims}, (None,), extract_dtype(a, "float32"))


def min(
    a: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Min reduction operation.

    Args:
        a (Tensor): Input tensor to reduce.
        axis (int | tuple[int, ...] | None): Axis or axes along which to compute min.
        keepdims (bool): Whether to keep the reduced dimensions with length 1.

    Returns:
        Tensor: Resulting reduced tensor.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Min", extract_data(a), axis=axis, keepdims=keepdims)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    return _emit_shape_node("Min", [a], {"axis": axis, "keepdims": keepdims}, (None,), extract_dtype(a, "float32"))


__all__ = [
    "adaptive_avg_pool2d",
    "sum",
    "max",
    "min",
    "adaptive_max_pool2d",
    "approx_max_k",
    "approx_min_k",
    "corrcoef",
    "correlate",
    "cov",
    "ctc_loss",
    "fold",
    "fractional_max_pool2d",
    "pmean",
    "psum",
    "reduce_window",
    "segment_max",
    "segment_mean",
    "segment_min",
    "segment_prod",
    "segment_sum",
    "unfold",
    "unsorted_segment_max",
    "unsorted_segment_mean",
    "unsorted_segment_min",
    "unsorted_segment_prod",
    "unsorted_segment_sqrt_n",
    "unsorted_segment_sum",
]
