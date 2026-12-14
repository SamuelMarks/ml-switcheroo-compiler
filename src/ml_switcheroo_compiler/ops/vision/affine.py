"""Vision operations."""

from __future__ import annotations

import pydantic

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.config import config as global_config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, get_op, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node


class AffineConfig(pydantic.BaseModel):
    """Affine Config."""

    model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    fill_mode: str = "reflect"
    interpolation: str = "bilinear"
    seed: int | None = None
    fill_value: float = 0.0
    data_format: str | None = None


def affine_transform(images: Tensor, transforms: Tensor, interpolation: str = "nearest") -> OpValue:
    """Apply the given 2D affine transforms to the given images.

    Args:
        images (Tensor): Input images.
        transforms (Tensor): Transform matrices.
        interpolation (str): Interpolation method.

    Returns:
        Tensor: Transformed images.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "AffineTransform", images.data, transforms.data, interpolation=interpolation
        )
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))
    return _emit_shape_node("AffineTransform", [images, transforms], {"interpolation": interpolation}, (), DType.Int32)


def affine_generator(batch_size: int, angles: Tensor, shears: Tensor, zooms: Tensor) -> OpValue:
    """Construct 2D/3D affine matrices from angles, shears, and zoom factors.

    Args:
        batch_size (int): The batch size.
        angles (Tensor): Rotation angles.
        shears (Tensor): Shear values.
        zooms (Tensor): Zoom factors.

    Returns:
        Tensor: Generated affine matrices.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "AffineGenerator",
            batch_size=batch_size,
            angles=angles.data,
            shears=shears.data,
            zooms=zooms.data,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), angles.dtype, angles.device),
        )
    return _emit_shape_node("AffineGenerator", [angles, shears, zooms], {"batch_size": batch_size}, (), angles.dtype)


def random_flip(
    images: Tensor,
    mode: OpValue = "horizontal_and_vertical",
    seed: OpValue = None,
    **kwargs: OpValue,
) -> OpValue:
    """Randomly flip images horizontally and/or vertically.

    Args:
        images (Tensor): Input images.
        mode (OpValue): String indicating which flip to apply.
        seed (OpValue): Random seed.
        **kwargs: Additional kwargs.

    Returns:
        Tensor: Flipped images.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RandomFlip", images.data, mode=mode, seed=seed)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    kwargs = {"mode": mode, "seed": seed}
    return get_op("RandomFlip")()(images, **kwargs)


def random_rotation(
    images: Tensor,
    factor: float,
    config: AffineConfig | None = None,
    **kwargs: OpValue,
) -> OpValue:
    """Randomly rotate images.

    Args:
        images (Tensor): Input images.
        factor (float): A float represented as fraction of 2 Pi.
        config: Config.
        **kwargs: Additional kwargs.

    Returns:
        Tensor: Rotated images.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "RandomRotation",
            images.data,
            factor=factor,
            **kwargs,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "RandomRotation",
        [images],
        {
            "factor": factor,
            **kwargs,
        },
        (),
        images.dtype,
    )


def random_crop(images: Tensor, size: OpValue, seed: OpValue = None, **kwargs: OpValue) -> OpValue:
    """Randomly crop images.

    Args:
        images (Tensor): Input images.
        size (OpValue): Target size.
        seed (OpValue): Random seed.
        **kwargs: Additional kwargs.

    Returns:
        Tensor: Cropped images.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RandomCrop", images.data, size=size, seed=seed)
        new_shape = list(extract_shape(backend.array(data)))
        return Tensor(backend.array(data), TensorConfig(tuple(new_shape), images.dtype, images.device))

    kwargs = {"size": size, "seed": seed}
    return get_op("RandomCrop")()(images, **kwargs)


def random_zoom(
    images: Tensor,
    height_factor: tuple[float, float] | float,
    width_factor: tuple[float, float] | float | None = None,
    **kwargs: OpValue,
) -> OpValue:
    """Randomly zoom images.

    Args:
        images (Tensor): Input `images` argument (images).
        height_factor (tuple[float, float] | float): Input `height_factor` argument (height factor).
        width_factor (tuple[float, float] | float | None): Input `width_factor` argument (width factor).
        **kwargs (OpValue): Keyword args.

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "RandomZoom",
            images.data,
            height_factor=height_factor,
            width_factor=width_factor,
            **kwargs,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "RandomZoom",
        [images],
        {
            "height_factor": height_factor,
            "width_factor": width_factor,
            **kwargs,
        },
        (),
        images.dtype,
    )


def random_translation(
    images: Tensor,
    height_factor: tuple[float, float] | float,
    width_factor: tuple[float, float] | float,
    config: AffineConfig | None = None,
    **kwargs: OpValue,
) -> OpValue:
    """Randomly translate images.

    Args:
        images (Tensor): Input images.
        height_factor (Union[tuple[float, float], float]): Factor for translating height.
        width_factor (Union[tuple[float, float], float]): Factor for translating width.
        config: Config.
        **kwargs: Additional kwargs.

    Returns:
        Tensor: Translated images.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "RandomTranslation",
            images.data,
            height_factor=height_factor,
            width_factor=width_factor,
            **kwargs,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "RandomTranslation",
        [images],
        {
            "height_factor": height_factor,
            "width_factor": width_factor,
            **kwargs,
        },
        (),
        images.dtype,
    )


def random_shear(
    images: Tensor,
    y_factor: float | tuple[float, float],
    x_factor: float | tuple[float, float] | None = None,
    **kwargs: OpValue,
) -> OpValue:
    """Randomly shear images.

    Args:
        images (Tensor): Input images.
        y_factor (Union[float, tuple[float, float]]): Factor for y shear.
        x_factor (Union[float, tuple[float, float], None]): Factor for x shear.
        **kwargs: Additional kwargs.

    Returns:
        Tensor: Sheared images.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "RandomShear",
            images.data,
            y_factor=y_factor,
            x_factor=x_factor,
            **kwargs,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "RandomShear",
        [images],
        {
            "y_factor": y_factor,
            "x_factor": x_factor,
            **kwargs,
        },
        (),
        images.dtype,
    )


def random_perspective(
    images: Tensor,
    factor: float | tuple[float, float],
    **kwargs: OpValue,
) -> OpValue:
    """Randomly apply perspective transform to images.

    Args:
        images (Tensor): Input images.
        factor (Union[float, tuple[float, float]]): Factor for perspective transform.
        **kwargs: Additional kwargs.

    Returns:
        Tensor: Transformed images.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "RandomPerspective",
            images.data,
            factor=factor,
            **kwargs,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "RandomPerspective",
        [images],
        {
            "factor": factor,
            **kwargs,
        },
        (),
        images.dtype,
    )


def random_elastic_transform(
    images: Tensor,
    alpha: float | tuple[float, float],
    sigma: float | tuple[float, float],
    **kwargs: OpValue,
) -> OpValue:
    """Randomly apply elastic transform to images.

    Args:
        images (Tensor): Input images.
        alpha (Union[float, tuple[float, float]]): Alpha factor for elastic transform.
        sigma (Union[float, tuple[float, float]]): Sigma factor for elastic transform.
        **kwargs: Additional kwargs.

    Returns:
        Tensor: Transformed images.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "RandomElasticTransform",
            images.data,
            alpha=alpha,
            sigma=sigma,
            **kwargs,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "RandomElasticTransform",
        [images],
        {
            "alpha": alpha,
            "sigma": sigma,
            **kwargs,
        },
        (),
        images.dtype,
    )


def affine_grid(theta: Tensor, size: tuple[int, ...], align_corners: bool = False) -> OpValue:
    """Generate a 2D or 3D flow field (sampling grid), given a batch of affine matrices theta.

    Args:
        theta (Tensor): Input `theta` argument (theta).
        size (tuple[int, ...]): Input `size` argument (size).
        align_corners (bool): Input `align_corners` argument (align corners).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "AffineGrid", theta.data, size=size, align_corners=align_corners)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), theta.dtype, theta.device))
    return _emit_shape_node("AffineGrid", [theta], {"size": size, "align_corners": align_corners}, (), theta.dtype)


def grid_sample(
    input: Tensor,
    grid: Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> OpValue:
    """Given an input and a flow-field grid, computes the output using input values and pixel locations from grid.

    Args:
        input (Tensor): Input `input` argument (input).
        grid (Tensor): Input `grid` argument (grid).
        mode (str): Input `mode` argument (mode).
        padding_mode (str): Input `padding_mode` argument (padding mode).
        align_corners (bool): Input `align_corners` argument (align corners).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "GridSample",
            input.data,
            grid.data,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device))
    return _emit_shape_node(
        "GridSample",
        [input, grid],
        {"mode": mode, "padding_mode": padding_mode, "align_corners": align_corners},
        (),
        input.dtype,
    )


@register_op("AffineGenerator")
class AffineGenerator(OpDef):
    """AffineGenerator operation."""

    op_name = "AffineGenerator"

    def infer_shape(self, inputs: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
        inputs (OpValue): Input `inputs` argument (inputs).
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_1: OpValue = extract_shape(inputs)
        return _typed_ret_1


@register_op("AffineGrid")
class AffineGrid(OpDef):
    """AffineGrid operation."""

    op_name = "AffineGrid"

    def infer_shape(self, inputs: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            inputs (OpValue): Input `inputs` argument (inputs).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_2: OpValue = extract_shape(inputs)
        return _typed_ret_2


@register_op("AffineTransform")
class AffineTransform(OpDef):
    """AffineTransform operation."""

    op_name = "AffineTransform"

    def infer_shape(self, inputs: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            inputs (OpValue): Input `inputs` argument (inputs).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_3: OpValue = extract_shape(inputs)
        return _typed_ret_3


@register_op("PerspectiveTransform")
class PerspectiveTransform(OpDef):
    """PerspectiveTransform operation."""

    op_name = "PerspectiveTransform"

    def infer_shape(self, inputs: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            inputs (OpValue): Input `inputs` argument (inputs).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_4: OpValue = extract_shape(inputs)
        return _typed_ret_4


__all__ = [
    "AffineConfig",
    "AffineGenerator",
    "AffineGrid",
    "AffineTransform",
    "PerspectiveTransform",
    "affine_generator",
    "affine_grid",
    "affine_transform",
    "grid_sample",
    "random_crop",
    "random_elastic_transform",
    "random_flip",
    "random_perspective",
    "random_rotation",
    "random_shear",
    "random_translation",
    "random_zoom",
]
