"""Vision operations."""

from __future__ import annotations

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, get_op, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node


def rgb_to_hsv(images: Tensor) -> OpValue:
    """Convert one or more images from RGB to HSV.

    Args:
        images (Tensor): Input images.

    Returns:
        Tensor: HSV images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RgbToHsv", images.data)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))

    return get_op("RgbToHsv")()(images, dtype=DType.Int32)


def hsv_to_rgb(images: Tensor) -> OpValue:
    """Convert one or more images from HSV to RGB.

    Args:
        images (Tensor): Input images.

    Returns:
        Tensor: RGB images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "HsvToRgb", images.data)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))

    return get_op("HsvToRgb")()(images, dtype=DType.Int32)


def adjust_hue(images: Tensor, delta: float) -> OpValue:
    """Adjust hue of RGB images.

    Args:
        images (Tensor): Input images.
        delta (float): How much to add to the hue channel.

    Returns:
        Tensor: Adjusted images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "AdjustHue", images.data, delta=delta)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))

    kwargs = {"delta": delta}
    return get_op("AdjustHue")()(images, dtype=DType.Int32, **kwargs)


def adjust_saturation(images: Tensor, saturation_factor: float) -> OpValue:
    """Adjust saturation of RGB images.

    Args:
        images (Tensor): Input images.
        saturation_factor (float): Multiplier for the saturation channel.

    Returns:
        Tensor: Adjusted images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "AdjustSaturation", images.data, saturation_factor=saturation_factor)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))
    return _emit_shape_node("AdjustSaturation", [images], {"saturation_factor": saturation_factor}, (), DType.Int32)


def adjust_contrast(images: Tensor, contrast_factor: float) -> OpValue:
    """Adjust contrast of RGB or grayscale images.

    Args:
        images (Tensor): Input images.
        contrast_factor (float): Multiplier for the contrast.

    Returns:
        Tensor: Adjusted images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "AdjustContrast", images.data, contrast_factor=contrast_factor)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))
    return _emit_shape_node("AdjustContrast", [images], {"contrast_factor": contrast_factor}, (), DType.Int32)


def adjust_brightness(images: Tensor, delta: float) -> OpValue:
    """Adjust brightness of images.

    Args:
        images (Tensor): Input images.
        delta (float): Amount to add to pixel values.

    Returns:
        Tensor: Adjusted images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "AdjustBrightness", images.data, delta=delta)
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, images.device))

    kwargs = {"delta": delta}
    return get_op("AdjustBrightness")()(images, dtype=DType.Int32, **kwargs)


def rgb_to_grayscale(images: Tensor, data_format: str = "channels_last") -> OpValue:
    """Convert RGB images to grayscale.

    Args:
        images (Tensor): Input image or batch of images. Must be 3D or 4D.
        data_format (str): A string specifying the data format of the input tensor.

    Returns:
        Tensor: Grayscale image or batch of grayscale images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RgbToGrayscale", images.data, data_format=data_format)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node("RgbToGrayscale", [images], {"data_format": data_format}, (), images.dtype)


def random_color_jitter(
    images: Tensor,
    **kwargs: OpValue,
) -> OpValue:
    """Randomly applies color jitter to images.

    Args:
        images (Tensor): Input images.
        **kwargs (OpValue): Additional keyword arguments.

    Returns:
        Tensor: Jittered images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "RandomColorJitter",
            images.data,
            **kwargs,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node(
        "RandomColorJitter",
        [images],
        {
            **kwargs,
        },
        (),
        images.dtype,
    )


def solarize(images: Tensor, threshold: float = 0.5, value_range: OpValue = (0, 255)) -> OpValue:
    """Solarize images (invert all pixel values above a threshold).

    Args:
        images (Tensor): Input `images` argument (images).
        threshold (float): Input `threshold` argument (threshold).
        value_range (OpValue): Input `value_range` argument (value range).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Solarize", images.data, threshold=threshold)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    kwargs = {"threshold": threshold, "value_range": value_range}
    return get_op("Solarize")()(images, **kwargs)


def invert(images: Tensor, value_range: OpValue = (0, 255)) -> OpValue:
    """Invert image pixels.

    Args:
        images (Tensor): Input `images` argument (images).
        value_range (OpValue): Input `value_range` argument (value range).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Invert", images.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    return get_op("Invert")()(images, value_range=value_range)


def posterize(images: Tensor, bits: int) -> OpValue:
    """Posterize images (reduce the number of bits for each color channel).

    Args:
        images (Tensor): Input images.
        bits (int): Number of bits to keep for each channel.

    Returns:
        Tensor: Posterized images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Posterize", images.data, bits=bits)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    kwargs = {"bits": bits}
    return get_op("Posterize")()(images, **kwargs)


def degeneration(images: Tensor, factor: float = 0.0) -> OpValue:
    """Apply degeneration/noise to images.

    Args:
        images (Tensor): Input images.
        factor (float): Factor of degeneration.

    Returns:
        Tensor: Degenerated images.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Degeneration", images.data, factor=factor)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    kwargs = {"factor": factor}
    return get_op("Degeneration")()(images, **kwargs)


def augmix(images: Tensor, factor: float = 0.3) -> OpValue:
    """AugMix operation.

    Args:
        images: Input images.
        factor: Factor.

    Returns:
        Tensor.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "AugMix", images.data, factor=factor)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    kwargs = {"factor": factor}
    return get_op("AugMix")()(images, **kwargs)


def auto_contrast(images: Tensor, value_range: OpValue = (0, 255)) -> OpValue:
    """AutoContrast operation.

    Args:
        images (Tensor): Input `images` argument (images).
        value_range (OpValue): Input `value_range` argument (value range).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "AutoContrast", images.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    return get_op("AutoContrast")()(images, value_range=value_range)


def rand_augment(images: Tensor, factor: float = 0.5) -> OpValue:
    """RandAugment operation.

    Args:
        images: Input images.
        factor: Factor.

    Returns:
        Tensor.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RandAugment", images.data, factor=factor)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    kwargs = {"factor": factor}
    return get_op("RandAugment")()(images, **kwargs)


def random_erasing(images: Tensor, factor: float = 1.0) -> OpValue:
    """RandomErasing operation.

    Args:
        images: Input images.
        factor: Factor.

    Returns:
        Tensor.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RandomErasing", images.data, factor=factor)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    kwargs = {"factor": factor}
    return get_op("RandomErasing")()(images, **kwargs)


def equalization(images: Tensor) -> OpValue:
    """Equalization operation.

    Args:
        images: Input images.

    Returns:
        Tensor.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Equalization", images.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )

    return get_op("Equalization")()(images)


def rgb_to_yiq(images: Tensor) -> OpValue:
    """Convert one or more images from RGB to YIQ.

    Args:
        images (Tensor): Input `images` argument (images).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RgbToYiq", images.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node("RgbToYiq", [images], {}, (), images.dtype)


def yiq_to_rgb(images: Tensor) -> OpValue:
    """Convert one or more images from YIQ to RGB.

    Args:
        images (Tensor): Input `images` argument (images).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "YiqToRgb", images.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node("YiqToRgb", [images], {}, (), images.dtype)


def rgb_to_yuv(images: Tensor) -> OpValue:
    """Convert one or more images from RGB to YUV.

    Args:
        images (Tensor): Input `images` argument (images).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RgbToYuv", images.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node("RgbToYuv", [images], {}, (), images.dtype)


def yuv_to_rgb(images: Tensor) -> OpValue:
    """Convert one or more images from YUV to RGB.

    Args:
        images (Tensor): Input `images` argument (images).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "YuvToRgb", images.data)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), images.dtype, images.device),
        )
    return _emit_shape_node("YuvToRgb", [images], {}, (), images.dtype)


@register_op("AdjustBrightness")
class AdjustBrightness(OpDef):
    """AdjustBrightness operation."""

    op_name = "AdjustBrightness"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
        images (OpValue): Input `images` argument (images).
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_1: OpValue = extract_shape(images)
        return _typed_ret_1


@register_op("AdjustContrast")
class AdjustContrast(OpDef):
    """AdjustContrast operation."""

    op_name = "AdjustContrast"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_2: OpValue = extract_shape(images)
        return _typed_ret_2


@register_op("AdjustHue")
class AdjustHue(OpDef):
    """AdjustHue operation."""

    op_name = "AdjustHue"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_3: OpValue = extract_shape(images)
        return _typed_ret_3


@register_op("AdjustSaturation")
class AdjustSaturation(OpDef):
    """AdjustSaturation operation."""

    op_name = "AdjustSaturation"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_4: OpValue = extract_shape(images)
        return _typed_ret_4


@register_op("AugMix")
class AugMix(OpDef):
    """AugMix operation."""

    op_name = "AugMix"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_5: OpValue = extract_shape(images)
        return _typed_ret_5


@register_op("AutoContrast")
class AutoContrast(OpDef):
    """AutoContrast operation."""

    op_name = "AutoContrast"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_6: OpValue = extract_shape(images)
        return _typed_ret_6


@register_op("Equalization")
class Equalization(OpDef):
    """Equalization operation."""

    op_name = "Equalization"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_7: OpValue = extract_shape(images)
        return _typed_ret_7


@register_op("Invert")
class Invert(OpDef):
    """Invert operation."""

    op_name = "Invert"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_8: OpValue = extract_shape(images)
        return _typed_ret_8


@register_op("Posterize")
class Posterize(OpDef):
    """Posterize operation."""

    op_name = "Posterize"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_9: OpValue = extract_shape(images)
        return _typed_ret_9


@register_op("RgbToGrayscale")
class RgbToGrayscale(OpDef):
    """RgbToGrayscale operation."""

    op_name = "RgbToGrayscale"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        s = list(extract_shape(images))
        if len(s) > 0:
            data_format = kwargs.get("data_format", "channels_last")
            if data_format == "channels_first":
                s[-3] = 1
            else:
                s[-1] = 1
        return tuple(s)


@register_op("Solarize")
class Solarize(OpDef):
    """Solarize operation."""

    op_name = "Solarize"

    def infer_shape(self, images: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            images (OpValue): Input `images` argument (images).
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_10: OpValue = extract_shape(images)
        return _typed_ret_10


__all__ = [
    "AdjustBrightness",
    "AdjustContrast",
    "AdjustHue",
    "AdjustSaturation",
    "AugMix",
    "AutoContrast",
    "Equalization",
    "Invert",
    "Posterize",
    "RgbToGrayscale",
    "Solarize",
    "adjust_brightness",
    "adjust_contrast",
    "adjust_hue",
    "adjust_saturation",
    "augmix",
    "auto_contrast",
    "degeneration",
    "equalization",
    "hsv_to_rgb",
    "invert",
    "posterize",
    "rand_augment",
    "random_color_jitter",
    "random_erasing",
    "rgb_to_grayscale",
    "rgb_to_hsv",
    "rgb_to_yiq",
    "rgb_to_yuv",
    "solarize",
    "yiq_to_rgb",
    "yuv_to_rgb",
]
