"""Frontend reductions ops."""

from __future__ import annotations

from collections.abc import Sequence

import pydantic

from ml_switcheroo_compiler.backends.registry import coerce_shape, get_active_backend, unpack_pair
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.constants import MATRIX_RANK
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, extract_data
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig, ensure_tensor
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op

from .api_utils import _emit_reduction_node


class UnpoolOptions(pydantic.BaseModel):
    """Options for unpooling."""

    model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    kernel_size: int | tuple[int, ...]
    stride: int | tuple[int, ...] | None = None
    padding: int | tuple[int, ...] = 0
    output_size: tuple[int, ...] | list[int] | None = None


def fractional_max_pool2d(
    operand: Tensor,
    output_size: tuple[int, int],
) -> OpValue:
    """Fractional max pooling 2D.

    Args:
        operand (Tensor): The input tensor.
        output_size (tuple[int, int]): The output size.

    Returns:
        Tensor: The pooled tensor.
    """
    out_shape = list(operand.shape)
    if len(out_shape) >= MATRIX_RANK:
        out_shape[-2] = output_size[0]
        out_shape[-1] = output_size[1]
    return _emit_reduction_node(
        "FractionalMaxPool2D",
        [operand],
        {"output_size": output_size},
        tuple(out_shape),
        operand.dtype,
    )


def adaptive_avg_pool2d(
    operand: Tensor,
    output_size: tuple[int, int],
) -> OpValue:
    """Adaptive average pooling 2D.

    Args:
        operand (Tensor): The input tensor.
        output_size (tuple[int, int]): The output size.

    Returns:
        Tensor: The pooled tensor.
    """
    out_shape = list(operand.shape)
    if len(out_shape) >= MATRIX_RANK:
        out_shape[-2] = output_size[0]
        out_shape[-1] = output_size[1]

    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "AdaptiveAvgPool2D",
            operand.data,
            output_size=output_size,
        )
        return Tensor(backend.array(data), TensorConfig(tuple(out_shape), operand.dtype, operand.device))

    return _emit_reduction_node(
        "AdaptiveAvgPool2D",
        [operand],
        {"output_size": output_size},
        tuple(out_shape),
        operand.dtype,
    )


def adaptive_max_pool2d(
    operand: Tensor,
    output_size: tuple[int, int],
) -> OpValue:
    """Adaptive max pooling 2D.

    Args:
        operand (Tensor): The input tensor.
        output_size (tuple[int, int]): The output size.

    Returns:
        Tensor: The pooled tensor.
    """
    out_shape = list(operand.shape)
    if len(out_shape) >= MATRIX_RANK:
        out_shape[-2] = output_size[0]
        out_shape[-1] = output_size[1]

    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "AdaptiveMaxPool2D",
            operand.data,
            output_size=output_size,
        )
        return Tensor(backend.array(data), TensorConfig(tuple(out_shape), operand.dtype, operand.device))

    return _emit_reduction_node(
        "AdaptiveMaxPool2D",
        [operand],
        {"output_size": output_size},
        tuple(out_shape),
        operand.dtype,
    )


def unfold(
    operand: Tensor,
    kernel_size: tuple[int, int],
) -> OpValue:
    """Unfold (Im2Col) operator.

    Args:
        operand (Tensor): The input tensor.
        kernel_size (tuple[int, int]): The kernel size.

    Returns:
        Tensor: The unfolded tensor.
    """
    return _emit_reduction_node("Unfold", [operand], {"kernel_size": kernel_size}, (), operand.dtype)


def fold(
    operand: Tensor,
    output_size: tuple[int, int],
    kernel_size: tuple[int, int],
) -> OpValue:
    """Fold (Col2Im) operator.

    Args:
        operand (Tensor): The input tensor.
        output_size (tuple[int, int]): The output size.
        kernel_size (tuple[int, int]): The kernel size.

    Returns:
        Tensor: The folded tensor.
    """
    return _emit_reduction_node(
        "Fold",
        [operand],
        {"output_size": output_size, "kernel_size": kernel_size},
        (),
        operand.dtype,
    )


def fractional_max_pool3d(
    operand: Tensor,
    output_size: tuple[int, int, int],
    output_ratio: OpValue = None,
    random_samples: OpValue = None,
) -> OpValue:
    """Fractional max pooling 3D.

    Args:
        operand (Tensor): Input `operand` argument (operand).
        output_size (tuple[int, int, int]): Input `output_size` argument (output size).
        output_ratio (OpValue): Input `output_ratio` argument (output ratio).
        random_samples (OpValue): Input `random_samples` argument (random samples).

    Returns:
        tuple: Computed `tuple` output.
    """
    out_shape = list(operand.shape)
    if len(out_shape) >= 3:
        out_shape[-3] = output_size[0]
        out_shape[-2] = output_size[1]
        out_shape[-1] = output_size[2]

    if config.eager_mode:
        backend = get_active_backend()
        data, indices = unpack_pair(
            execute_eager_backend_op(
                backend,
                "FractionalMaxPool3D",
                operand.data,
                output_size=output_size,
                output_ratio=output_ratio,
                random_samples=extract_data(random_samples) if random_samples is not None else None,
            )
        )
        return Tensor(backend.array(data), TensorConfig(tuple(out_shape), operand.dtype, operand.device)), Tensor(
            backend.array(indices), TensorConfig(tuple(out_shape), "int64", operand.device)
        )

    fmp_attrs: dict[str, Tensor | Sequence[int] | Sequence[tuple[int, int]] | int | float | str | None] = {
        "output_size": output_size,
        "output_ratio": coerce_shape(output_ratio),
        "random_samples": ensure_tensor(random_samples),
    }
    pooled = _emit_reduction_node(
        "FractionalMaxPool3D",
        [operand],
        fmp_attrs,
        tuple(out_shape),
        operand.dtype,
    )
    indices_tensor = _emit_reduction_node(
        "FractionalMaxPool3D_Indices",
        [operand],
        fmp_attrs,
        tuple(out_shape),
        DType.Int64,
    )
    return pooled, indices_tensor


def adaptive_avg_pool3d(
    operand: Tensor,
    output_size: tuple[int, int, int],
) -> OpValue:
    """Adaptive average pooling 3D.

    Args:
        operand (Tensor): The input tensor.
        output_size (tuple[int, int, int]): The output size.

    Returns:
        Tensor: The pooled tensor.
    """
    out_shape = list(operand.shape)
    if len(out_shape) >= 3:
        out_shape[-3] = output_size[0]
        out_shape[-2] = output_size[1]
        out_shape[-1] = output_size[2]

    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "AdaptiveAvgPool3D",
            operand.data,
            output_size=output_size,
        )
        return Tensor(backend.array(data), TensorConfig(tuple(out_shape), operand.dtype, operand.device))

    return _emit_reduction_node(
        "AdaptiveAvgPool3D",
        [operand],
        {"output_size": output_size},
        tuple(out_shape),
        operand.dtype,
    )


def adaptive_max_pool3d(
    operand: Tensor,
    output_size: tuple[int, int, int],
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Adaptive max pooling 3D.

    Args:
        operand (Tensor): The input tensor.
        output_size (tuple[int, int, int]): The output size.
        return_indices (bool): Whether to return indices.

    Returns:
        Tensor | tuple[Tensor, Tensor]: The pooled tensor, or a tuple of (pooled, indices).
    """
    out_shape = list(operand.shape)
    if len(out_shape) >= 3:
        out_shape[-3] = output_size[0]
        out_shape[-2] = output_size[1]
        out_shape[-1] = output_size[2]

    if config.eager_mode:
        backend = get_active_backend()
        if return_indices:
            data, indices = unpack_pair(
                execute_eager_backend_op(
                    backend,
                    "AdaptiveMaxPool3D",
                    operand.data,
                    output_size=output_size,
                    return_indices=True,
                )
            )
            return Tensor(backend.array(data), TensorConfig(tuple(out_shape), operand.dtype, operand.device)), Tensor(
                backend.array(indices), TensorConfig(tuple(out_shape), "int64", operand.device)
            )
        else:
            single_data = execute_eager_backend_op(
                backend,
                "AdaptiveMaxPool3D",
                operand.data,
                output_size=output_size,
                return_indices=False,
            )
            return Tensor(backend.array(single_data), TensorConfig(tuple(out_shape), operand.dtype, operand.device))

    pooled = _emit_reduction_node(
        "AdaptiveMaxPool3D",
        [operand],
        {"output_size": output_size, "return_indices": return_indices},
        tuple(out_shape),
        operand.dtype,
    )
    if return_indices:
        indices_tensor = _emit_reduction_node(
            "AdaptiveMaxPool3D_Indices",
            [operand],
            {"output_size": output_size, "return_indices": return_indices},
            tuple(out_shape),
            DType.Int64,
        )
        return pooled, indices_tensor
    return pooled


def max_unpool1d(
    operand: Tensor,
    indices: Tensor,
    options: UnpoolOptions,
) -> OpValue:
    """Max unpooling 1D.

    Args:
        operand (Tensor): The input tensor.
        indices (Tensor): The indices.
        options (UnpoolOptions): Options.

    Returns:
        Tensor: Unpooled tensor.
    """
    out_shape = list(operand.shape)
    if options.output_size is not None:
        out_shape[-1] = options.output_size[0]

    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "MaxUnpool1D",
            operand.data,
            indices=indices.data,
            kernel_size=options.kernel_size,
            stride=options.stride,
            padding=options.padding,
            output_size=options.output_size,
        )
        return Tensor(backend.array(data), TensorConfig(tuple(out_shape), operand.dtype, operand.device))

    return _emit_reduction_node(
        "MaxUnpool1D",
        [operand, indices],
        {
            "kernel_size": options.kernel_size,
            "stride": options.stride,
            "padding": options.padding,
            "output_size": options.output_size,
        },
        tuple(out_shape),
        operand.dtype,
    )


def max_unpool2d(
    operand: Tensor,
    indices: Tensor,
    options: UnpoolOptions,
) -> OpValue:
    """Max unpooling 2D.

    Args:
        operand (Tensor): The input tensor.
        indices (Tensor): The indices.
        options (UnpoolOptions): Options.

    Returns:
        Tensor: Unpooled tensor.
    """
    out_shape = list(operand.shape)
    if options.output_size is not None:
        out_shape[-2] = options.output_size[0]
        out_shape[-1] = options.output_size[1]

    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "MaxUnpool2D",
            operand.data,
            indices=indices.data,
            kernel_size=options.kernel_size,
            stride=options.stride,
            padding=options.padding,
            output_size=options.output_size,
        )
        return Tensor(backend.array(data), TensorConfig(tuple(out_shape), operand.dtype, operand.device))

    return _emit_reduction_node(
        "MaxUnpool2D",
        [operand, indices],
        {
            "kernel_size": options.kernel_size,
            "stride": options.stride,
            "padding": options.padding,
            "output_size": options.output_size,
        },
        tuple(out_shape),
        operand.dtype,
    )


def max_unpool3d(
    operand: Tensor,
    indices: Tensor,
    options: UnpoolOptions,
) -> OpValue:
    """Max unpooling 3D.

    Args:
        operand (Tensor): The input tensor.
        indices (Tensor): The indices.
        options (UnpoolOptions): Options.

    Returns:
        Tensor: Unpooled tensor.
    """
    out_shape = list(operand.shape)
    if options.output_size is not None:
        out_shape[-3] = options.output_size[0]
        out_shape[-2] = options.output_size[1]
        out_shape[-1] = options.output_size[2]

    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "MaxUnpool3D",
            operand.data,
            indices=indices.data,
            kernel_size=options.kernel_size,
            stride=options.stride,
            padding=options.padding,
            output_size=options.output_size,
        )
        return Tensor(backend.array(data), TensorConfig(tuple(out_shape), operand.dtype, operand.device))

    return _emit_reduction_node(
        "MaxUnpool3D",
        [operand, indices],
        {
            "kernel_size": options.kernel_size,
            "stride": options.stride,
            "padding": options.padding,
            "output_size": options.output_size,
        },
        tuple(out_shape),
        operand.dtype,
    )
