"""Vision operations."""

from __future__ import annotations

import pydantic

from ml_switcheroo_compiler.backends.registry import (
    coerce_float,
    coerce_opt_str,
    coerce_shape,
    coerce_str,
)
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node


class ExtractPatchesOptions(pydantic.BaseModel):
    """Options for extracting patches."""

    model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    strides: int | tuple[int, int] | list[int] | OpValue | None = None
    dilation_rate: int | tuple[int, int] | list[int] | OpValue | None = None
    padding: str | OpValue = "valid"
    data_format: str | OpValue | None = None

    def __init__(self, *args: OpValue, **kwargs: OpValue) -> None:
        """Initialize ExtractPatchesOptions from positional or keyword arguments.

        Args:
            *args (OpValue): Positional field values.
            **kwargs (OpValue): Keyword field values.
        """
        field_names = ("strides", "dilation_rate", "padding", "data_format")
        merged: dict[str, OpValue] = {**dict(zip(field_names, args)), **kwargs}
        super().__init__(
            strides=merged.get("strides"),
            dilation_rate=merged.get("dilation_rate"),
            padding=merged.get("padding", "valid"),
            data_format=merged.get("data_format"),
        )


def crop_and_resize(
    images: Tensor,
    boxes: Tensor,
    box_indices: Tensor,
    crop_size: tuple[int, int],
    **kwargs: OpValue,
) -> OpValue:
    """Extract crops from the input image tensor and resizes them.

    Args:
        images (Tensor): Input `images` argument (images).
        boxes (Tensor): Input `boxes` argument (boxes).
        box_indices (Tensor): Input `box_indices` argument (box indices).
        crop_size (tuple[int, int]): Input `crop_size` argument (crop size).
        **kwargs (OpValue): Keyword args.

    Returns:
        Tensor: Computed `Tensor` output.
    """
    method = kwargs.get("method", "bilinear")
    extrapolation_value = kwargs.get("extrapolation_value", 0.0)

    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "CropAndResize",
            images.data,
            boxes.data,
            box_indices.data,
            crop_size=crop_size,
            method=method,
            extrapolation_value=extrapolation_value,
        )
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))
    return _emit_shape_node(
        "CropAndResize",
        [images, boxes, box_indices],
        {"crop_size": crop_size, "method": method, "extrapolation_value": extrapolation_value},
        (),
        DType.Int32,
    )


def _extract_bounding_boxes_eager(
    images: Tensor,
    boxes: Tensor,
    box_indices: Tensor,
    config_obj: OpValue,
) -> OpValue:
    """Compute the extract bounding boxes eager tensor operation.

    Args:
        images (Tensor): Input `images` argument (images).
        boxes (Tensor): Input `boxes` argument (boxes).
        box_indices (Tensor): Input `box_indices` argument (box indices).
        config_obj (OpValue): Input `config_obj` argument (config obj).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    from ml_switcheroo_compiler.backends.registry import get_active_backend

    backend = get_active_backend()
    data = execute_eager_backend_op(
        backend,
        "ExtractBoundingBoxes",
        images.data,
        boxes.data,
        box_indices.data,
        config=config_obj,
    )
    return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))


def extract_bounding_boxes(
    images: Tensor,
    boxes: Tensor,
    box_indices: Tensor,
    config_obj: OpValue = None,
    **kwargs: OpValue,
) -> OpValue:
    """Extract crops from the input image tensor and resizes them.

    Args:
        images (Tensor): Input `images` argument (images).
        boxes (Tensor): Input `boxes` argument (boxes).
        box_indices (Tensor): Input `box_indices` argument (box indices).
        config_obj (OpValue): Input `config_obj` argument (config obj).
        **kwargs (OpValue): Keyword args.

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config_obj is None:
        from ml_switcheroo_compiler.ops.configs import BBoxConfig

        raw_crop = kwargs.get("crop_size", (0, 0))
        if isinstance(raw_crop, int):
            crop_pair: tuple[int, int] = (raw_crop, raw_crop)
        else:
            cs_dims = coerce_shape(raw_crop)
            crop_pair = (cs_dims[0], cs_dims[1]) if len(cs_dims) >= 2 else (0, 0)
        config_obj = BBoxConfig(
            crop_size=crop_pair,
            interpolation=coerce_str(kwargs.get("interpolation", "bilinear")),
            extrapolation_value=coerce_float(kwargs.get("extrapolation_value", 0.0)),
            data_format=coerce_opt_str(kwargs.get("data_format", None)),
        )

    if config.eager_mode:
        return _extract_bounding_boxes_eager(images, boxes, box_indices, config_obj)

    return _emit_shape_node(
        "ExtractBoundingBoxes",
        [images, boxes, box_indices],
        {
            "config": config_obj,
        },
        (),
        DType.Int32,
    )


def crop(
    images: Tensor,
    offset_height: int,
    offset_width: int,
    target_height: int,
    target_width: int,
) -> OpValue:
    """Crops an image to a specified bounding box.

    Args:
        images (Tensor): Input `images` argument (images).
        offset_height (int): Input `offset_height` argument (offset height).
        offset_width (int): Input `offset_width` argument (offset width).
        target_height (int): Input `target_height` argument (target height).
        target_width (int): Input `target_width` argument (target width).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Crop",
            images.data,
            offset_height=offset_height,
            offset_width=offset_width,
            target_height=target_height,
            target_width=target_width,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "Crop",
        [images],
        {
            "offset_height": offset_height,
            "offset_width": offset_width,
            "target_height": target_height,
            "target_width": target_width,
        },
        (),
        images.dtype,
    )


def pad_to_bounding_box(
    images: Tensor,
    offset_height: int,
    offset_width: int,
    target_height: int,
    target_width: int,
) -> OpValue:
    """Pad an image with zeros to the specified height and width.

    Args:
        images (Tensor): Input `images` argument (images).
        offset_height (int): Input `offset_height` argument (offset height).
        offset_width (int): Input `offset_width` argument (offset width).
        target_height (int): Input `target_height` argument (target height).
        target_width (int): Input `target_width` argument (target width).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "PadToBoundingBox",
            images.data,
            offset_height=offset_height,
            offset_width=offset_width,
            target_height=target_height,
            target_width=target_width,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "PadToBoundingBox",
        [images],
        {
            "offset_height": offset_height,
            "offset_width": offset_width,
            "target_height": target_height,
            "target_width": target_width,
        },
        (),
        images.dtype,
    )


def draw_bounding_boxes(
    images: Tensor,
    boxes: Tensor,
    colors: Tensor | None = None,
    texts: list[str] | None = None,
) -> OpValue:
    """Draw bounding boxes on a batch of images.

    Args:
        images (Tensor): Input `images` argument (images).
        boxes (Tensor): Input `boxes` argument (boxes).
        colors (Tensor | None): Input `colors` argument (colors).
        texts (list[str] | None): Input `texts` argument (texts).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        colors_data = colors.data if colors is not None else None
        data = execute_eager_backend_op(
            backend, "DrawBoundingBoxes", images.data, boxes.data, colors=colors_data, texts=texts
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "DrawBoundingBoxes",
        [images, boxes] + ([colors] if colors is not None else []),
        {"texts": texts},
        (),
        images.dtype,
    )


def crop_images(
    images: Tensor,
    cropping: tuple[int, int, int, int],
    data_format: str | None = None,
) -> OpValue:
    """Crops images.

    Args:
        images (Tensor): Input images.
        cropping (tuple[int, int, int, int]): Cropping.
        data_format (str | None): Data format.

    Returns:
        Tensor: Cropped images.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "CropImages",
            images.data,
            top_cropping=cropping[0],
            bottom_cropping=cropping[1],
            left_cropping=cropping[2],
            right_cropping=cropping[3],
            data_format=data_format,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "CropImages",
        [images],
        {
            "top_cropping": cropping[0],
            "bottom_cropping": cropping[1],
            "left_cropping": cropping[2],
            "right_cropping": cropping[3],
            "data_format": data_format,
        },
        (),
        images.dtype,
    )


def extract_patches(
    images: Tensor,
    size: int | tuple[int, int] | list[int],
    options: ExtractPatchesOptions | None = None,
    **kwargs: OpValue,
) -> OpValue:
    """Extract patches from images.

    Args:
        images (Tensor): Input images.
        size (int | tuple[int, int] | list[int]): Patch size.
        options (ExtractPatchesOptions | None): Options.
        **kwargs: Extra arguments.

    Returns:
        Tensor: Patches.
    """
    options = options or ExtractPatchesOptions()
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "ExtractPatches",
            images.data,
            size=size,
            strides=options.strides,
            dilation_rate=options.dilation_rate,
            padding=options.padding,
            data_format=options.data_format,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "ExtractPatches",
        [images],
        {
            "size": size,
            "strides": options.strides,
            "dilation_rate": options.dilation_rate,
            "padding": options.padding,
            "data_format": options.data_format,
        },
        (),
        images.dtype,
    )


def pad_images(
    images: Tensor,
    padding: tuple[int, int, int, int],
    target_shape: tuple[int | None, int | None],
    data_format: str | None = None,
) -> OpValue:
    """Pad images.

    Args:
        images (Tensor): Input images.
        padding (tuple[int, int, int, int]): Padding.
        target_shape (tuple[int | None, int | None]): Target shape.
        data_format (str | None): Data format.

    Returns:
        Tensor: Padded images.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "PadImages",
            images.data,
            top_padding=padding[0],
            bottom_padding=padding[1],
            left_padding=padding[2],
            right_padding=padding[3],
            target_height=target_shape[0],
            target_width=target_shape[1],
            data_format=data_format,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "PadImages",
        [images],
        {
            "top_padding": padding[0],
            "bottom_padding": padding[1],
            "left_padding": padding[2],
            "right_padding": padding[3],
            "target_height": target_shape[0],
            "target_width": target_shape[1],
            "data_format": data_format,
        },
        (),
        images.dtype,
    )


@register_op("ExtractBoundingBoxes")
class ExtractBoundingBoxes(OpDef):
    """ExtractBoundingBoxes operation."""

    op_name = "ExtractBoundingBoxes"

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


@register_op("Iou")
class Iou(OpDef):
    """Iou operation."""

    op_name = "Iou"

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


@register_op("Nms")
class Nms(OpDef):
    """Nms operation."""

    op_name = "Nms"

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


__all__ = [
    "ExtractBoundingBoxes",
    "ExtractPatchesOptions",
    "Iou",
    "Nms",
    "crop",
    "crop_and_resize",
    "crop_images",
    "draw_bounding_boxes",
    "extract_bounding_boxes",
    "extract_patches",
    "pad_images",
    "pad_to_bounding_box",
]
