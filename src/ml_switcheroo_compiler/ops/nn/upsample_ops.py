"""Upsampling operations."""

from __future__ import annotations

from collections.abc import (
    Callable as Callable,
)
from collections.abc import (
    Sequence,
)

from ml_switcheroo_compiler.core.shape import OpValue, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops import image
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op


def _resolve_scale_factor(
    input: Tensor,
    scale_factor: float | Sequence[float] | None,
    spatial_dims: int,
) -> tuple[int, ...] | None:
    """Resolve the scale factor for upsampling.

    Args:
        input (Tensor): Input `input` argument (input).
        scale_factor (float | Sequence[float] | None): Input `scale_factor` argument (scale factor).
        spatial_dims (int): Input `spatial_dims` argument (spatial dims).

    Returns:
        tuple: Computed `tuple` output.

    Raises:
        ValueError: If invalid inputs or unsupported runtime conditions trigger `ValueError`.
    """
    if scale_factor is None:
        from ml_switcheroo_ir import Err

        from ml_switcheroo_compiler.core.errors import InvariantViolationFault, raise_compiler_boundary

        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem="ops.nn.upsample_ops",
                    invariant="scale_factor_required",
                    context="_resolve_scale_factor",
                )
            )
        )
    if isinstance(scale_factor, (float, int)):
        sfs = [float(scale_factor)] * spatial_dims
    else:
        sfs = [float(sf) for sf in scale_factor]

    if len(sfs) != spatial_dims:
        raise ValueError(f"scale_factor length ({len(sfs)}) must match spatial dimensions ({spatial_dims}).")

    try:
        # Assuming shape is (N, C, D1, D2, ...) meaning spatial dimensions start at index 2
        res_dims: list[int] = []
        for i in range(spatial_dims):
            dim_i = input.shape[2 + i]
            if not isinstance(dim_i, int):
                raise TypeError("Dynamic spatial dimension")
            res_dims.append(int(dim_i * sfs[i]))
        return tuple(res_dims)
    except (TypeError, IndexError):
        # Fallback for dynamic shapes
        return None


def _upsample_resolve_size(
    input: Tensor,
    size: int | Sequence[int] | None,
    scale_factor: float | Sequence[float] | None,
) -> tuple[int, ...]:
    """Compute the upsample resolve size tensor operation.

    Args:
        input (Tensor): Input `input` argument (input).
        size (int | Sequence[int] | None): Input `size` argument (size).
        scale_factor (float | Sequence[float] | None): Input `scale_factor` argument (scale factor).

    Returns:
        tuple: Computed `tuple` output.

    Raises:
        ValueError: If invalid inputs or unsupported runtime conditions trigger `ValueError`.
    """
    has_size = size is not None
    has_sf = scale_factor is not None

    if not has_size:
        if not has_sf:
            raise ValueError("Either size or scale_factor must be defined.")
    elif has_sf:
        raise ValueError("Only one of size or scale_factor should be defined.")

    spatial_dims = len(input.shape) - 2 if len(input.shape) >= 3 else 1

    if has_sf or size is None:
        return _resolve_scale_factor(input, scale_factor, spatial_dims) or ()

    if isinstance(size, int):
        return tuple([size] * spatial_dims)

    return tuple(size)


def _upsample_dispatch(
    input: Tensor,
    mode: str,
    size: int | Sequence[int] | None,
    scale_factor: float | Sequence[float] | None,
    align_corners: bool,
) -> OpValue:
    """Compute the upsample dispatch tensor operation.

    Args:
        input (Tensor): Input `input` argument (input).
        mode (str): Input `mode` argument (mode).
        size (int | Sequence[int] | None): Input `size` argument (size).
        scale_factor (float | Sequence[float] | None): Input `scale_factor` argument (scale factor).
        align_corners (bool): Input `align_corners` argument (align corners).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    target_size = _upsample_resolve_size(input, size, scale_factor)
    spatial_dims = len(input.shape) - 2 if len(input.shape) >= 3 else 1
    sf = None if target_size else scale_factor

    # Hand off to image ops for 2D spatial size (N, C, H, W)
    if spatial_dims == 2:
        dispatch_map = {
            "linear": image.resize_bilinear,
            "bilinear": image.resize_bilinear,
            "trilinear": image.resize_bilinear,
            "bicubic": image.resize_bicubic,
        }
        fn = dispatch_map.get(mode, image.resize_nearest)
        pair2d: tuple[int, int] = (
            (target_size[0], target_size[1])
            if len(target_size) >= 2
            else ((target_size[0], target_size[0]) if len(target_size) == 1 else (1, 1))
        )
        return fn(input, size=pair2d, align_corners=align_corners)

    # 1D or 3D fallback
    dispatch_map_fallback = {
        "linear": upsample_bilinear,
        "bilinear": upsample_bilinear,
        "trilinear": upsample_bilinear,
        "bicubic": upsample_bicubic,
    }
    fn_fb = dispatch_map_fallback.get(mode, upsample_nearest)
    return fn_fb(input, size=target_size, scale_factor=sf)


def upsample(
    input: Tensor,
    size: int | Sequence[int] | None = None,
    scale_factor: float | Sequence[float] | None = None,
    mode: str = "nearest",
    align_corners: bool | None = None,
) -> OpValue:
    """Upsamples a given multi-channel data.

    Args:
        input: The input tensor.
        size: The output spatial size.
        scale_factor: The multiplier for the spatial size.
        mode: The upsampling algorithm: 'nearest', 'linear', 'bilinear', 'bicubic', 'trilinear'.
        align_corners: If True, the corner pixels of the input and output tensors are aligned.

    Returns:
        The upsampled tensor.
    """
    align_corners = bool(align_corners)
    return _upsample_dispatch(input, mode, size, scale_factor, align_corners)


def pixel_shuffle(input: Tensor, upscale_factor: int) -> OpValue:
    """Rearranges elements in a tensor of shape (*, C, H, W) to a tensor of shape (*, C/r^2, H*r, W*r).

    Args:
        input: The input tensor.
        upscale_factor: Factor to increase spatial resolution by.

    Returns:
        The shuffled tensor.
    """
    from ml_switcheroo_compiler.backends.registry import get_active_backend
    from ml_switcheroo_compiler.core.config import config
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "PixelShuffle", input.data, upscale_factor=upscale_factor)
        from ml_switcheroo_compiler.core.tensor import TensorConfig

        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device),
        )
    return _emit_shape_node(
        "PixelShuffle",
        [input],
        {"upscale_factor": upscale_factor},
        (),
        input.dtype,
    )


def upsample_nearest(
    input: Tensor,
    size: int | Sequence[int] | None = None,
    scale_factor: float | Sequence[float] | None = None,
) -> OpValue:
    """Upsamples the input using nearest-neighbor interpolation.

    Args:
        input: The input tensor.
        size: The output spatial size.
        scale_factor: The multiplier for the spatial size.

    Returns:
        The upsampled tensor.
    """
    from ml_switcheroo_compiler.backends.registry import get_active_backend
    from ml_switcheroo_compiler.core.config import config
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    target_size = _upsample_resolve_size(input, size, scale_factor)
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "UpsampleNearest", input.data, size=target_size, scale_factor=scale_factor
        )
        from ml_switcheroo_compiler.core.tensor import TensorConfig

        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device),
        )
    return _emit_shape_node(
        "UpsampleNearest",
        [input],
        {"size": target_size, "scale_factor": scale_factor},
        (),
        input.dtype,
    )


def upsample_bilinear(
    input: Tensor,
    size: int | Sequence[int] | None = None,
    scale_factor: float | Sequence[float] | None = None,
) -> OpValue:
    """Upsamples the input using bilinear interpolation.

    Args:
        input: The input tensor.
        size: The output spatial size.
        scale_factor: The multiplier for the spatial size.

    Returns:
        The upsampled tensor.
    """
    from ml_switcheroo_compiler.backends.registry import get_active_backend
    from ml_switcheroo_compiler.core.config import config
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    target_size = _upsample_resolve_size(input, size, scale_factor)
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "UpsampleBilinear", input.data, size=target_size, scale_factor=scale_factor
        )
        from ml_switcheroo_compiler.core.tensor import TensorConfig

        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device),
        )
    return _emit_shape_node(
        "UpsampleBilinear",
        [input],
        {"size": target_size, "scale_factor": scale_factor},
        (),
        input.dtype,
    )


def upsample_bicubic(
    input: Tensor,
    size: int | Sequence[int] | None = None,
    scale_factor: float | Sequence[float] | None = None,
) -> OpValue:
    """Upsamples the input using bicubic interpolation.

    Args:
        input: The input tensor.
        size: The output spatial size.
        scale_factor: The multiplier for the spatial size.

    Returns:
        The upsampled tensor.
    """
    from ml_switcheroo_compiler.backends.registry import get_active_backend
    from ml_switcheroo_compiler.core.config import config
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    target_size = _upsample_resolve_size(input, size, scale_factor)
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "UpsampleBicubic", input.data, size=target_size, scale_factor=scale_factor
        )
        from ml_switcheroo_compiler.core.tensor import TensorConfig

        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device),
        )
    return _emit_shape_node(
        "UpsampleBicubic",
        [input],
        {"size": target_size, "scale_factor": scale_factor},
        (),
        input.dtype,
    )
