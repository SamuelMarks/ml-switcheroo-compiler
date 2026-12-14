"""General and transposed convolution operators and dispatch functions (`ml_switcheroo_compiler.ops.linalg.conv`)."""

from __future__ import annotations

from collections.abc import Sequence

import pydantic

from ml_switcheroo_compiler.backends.registry import (
    coerce_shape,
)
from ml_switcheroo_compiler.core.constants import BINARY_OP_ARITY
from ml_switcheroo_compiler.core.shape import OpValue, ShapeProtocol, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.base import OpArgValue, OpDef, dispatch_eager, register_op
from ml_switcheroo_compiler.ops.configs import ConvConfig, ConvDimensionNumbers, ConvGeneralDilatedDimensionNumbers
from ml_switcheroo_compiler.ops.linalg.products import _has_valid_shape
from ml_switcheroo_compiler.ops.linalg.utils import _emit_linalg_node


def _parse_single_dim_spec(spec: str | Sequence[int], *, is_rhs: bool, rank: int) -> tuple[int, int, tuple[int, ...]]:
    """Parse one convolution dimension-number layout spec into ``(dim0, dim1, spatial_dims)``.

    For ``lhs`` and ``out`` specs, ``(dim0, dim1)`` are ``(batch_dim, feature_dim)``.
    For ``rhs`` specs, ``(dim0, dim1)`` are ``(out_feature_dim, in_feature_dim)``.

    Args:
        spec (str | Sequence[int]): String layout mnemonic (e.g. ``'NHWC'``, ``'HWIO'``) or int axis sequence.
        is_rhs (bool): ``True`` when parsing kernel (``rhs``) dimensions, ``False`` for activation/output dims.
        rank (int): Expected tensor rank used as fallback when ``spec`` is empty.

    Returns:
        tuple[int, int, tuple[int, ...]]: Parsed ``(first_dim, second_dim, spatial_dims)``.
    """
    if isinstance(spec, str) and len(spec) >= 3:
        upper = spec.upper()
        c0, c1 = ("O", "I") if is_rhs else ("N", "C")
        if c0 in upper and c1 in upper:
            d0 = upper.index(c0)
            d1 = upper.index(c1)
            spatial = tuple(idx for idx in range(len(upper)) if idx not in (d0, d1))
            return d0, d1, spatial
    if isinstance(spec, (list, tuple)) and len(spec) >= 3 and all(isinstance(v, int) for v in spec):
        return int(spec[0]), int(spec[1]), tuple(int(v) for v in spec[2:])
    return 0, 1, tuple(range(2, rank))


def _resolve_conv_dim_numbers(
    dim_nums: OpValue,
    lhs_rank: int,
    rhs_rank: int,
) -> tuple[tuple[int, int, tuple[int, ...]], tuple[int, int, tuple[int, ...]], tuple[int, int, tuple[int, ...]]]:
    """Resolve ``ConvConfig.dimension_numbers`` into parsed ``(lhs_spec, rhs_spec, out_spec)`` triples.

    Args:
        dim_nums (OpValue): Raw ``dimension_numbers`` (``None``, 3-tuple of specs, or ``ConvDimensionNumbers``).
        lhs_rank (int): Rank of input activation tensor.
        rhs_rank (int): Rank of filter kernel tensor.

    Returns:
        tuple[tuple[int, int, tuple[int, ...]], tuple[int, int, tuple[int, ...]], tuple[int, int, tuple[int, ...]]]:
            Parsed ``(lhs_parsed, rhs_parsed, out_parsed)`` layout tuples.
    """
    default_lhs = (0, 1, tuple(range(2, lhs_rank)))
    default_rhs = (0, 1, tuple(range(2, rhs_rank)))
    if dim_nums is None:
        return default_lhs, default_rhs, default_lhs
    if isinstance(dim_nums, (ConvDimensionNumbers, ConvGeneralDilatedDimensionNumbers)):
        lhs_raw: str | Sequence[int] = dim_nums.lhs_spec
        rhs_raw: str | Sequence[int] = dim_nums.rhs_spec
        out_raw: str | Sequence[int] = dim_nums.out_spec
        return (
            _parse_single_dim_spec(lhs_raw, is_rhs=False, rank=lhs_rank),
            _parse_single_dim_spec(rhs_raw, is_rhs=True, rank=rhs_rank),
            _parse_single_dim_spec(out_raw, is_rhs=False, rank=lhs_rank),
        )
    if isinstance(dim_nums, (list, tuple)) and len(dim_nums) == 3:
        raw_l, raw_r, raw_o = dim_nums[0], dim_nums[1], dim_nums[2]
        if (
            isinstance(raw_l, (str, list, tuple))
            and isinstance(raw_r, (str, list, tuple))
            and isinstance(raw_o, (str, list, tuple))
        ):
            l_spec: str | Sequence[int] = (
                raw_l if isinstance(raw_l, str) else [int(v) for v in raw_l if isinstance(v, int)]
            )
            r_spec: str | Sequence[int] = (
                raw_r if isinstance(raw_r, str) else [int(v) for v in raw_r if isinstance(v, int)]
            )
            o_spec: str | Sequence[int] = (
                raw_o if isinstance(raw_o, str) else [int(v) for v in raw_o if isinstance(v, int)]
            )
            return (
                _parse_single_dim_spec(l_spec, is_rhs=False, rank=lhs_rank),
                _parse_single_dim_spec(r_spec, is_rhs=True, rank=rhs_rank),
                _parse_single_dim_spec(o_spec, is_rhs=False, rank=lhs_rank),
            )
    return default_lhs, default_rhs, default_lhs


def _compute_conv_spatial_dim(
    d_in: int,
    k: int,
    stride: int,
    pad_spec: str | Sequence[tuple[int, int]] | Sequence[int],
    idx: int,
    lhs_dil: int,
    rhs_dil: int,
) -> int:
    """Compute a single spatial output dimension for dilated convolution.

    Args:
        d_in (int): Input spatial length.
        k (int): Kernel spatial length.
        stride (int): Window stride along this spatial axis.
        pad_spec (str | Sequence[tuple[int, int]] | Sequence[int]): Padding mode string or explicit pair sequence.
        idx (int): Spatial axis index.
        lhs_dil (int): Input base dilation factor.
        rhs_dil (int): Kernel window dilation factor.

    Returns:
        int: Computed non-negative spatial output extent.
    """
    eff_in = (d_in - 1) * lhs_dil + 1
    eff_k = (k - 1) * rhs_dil + 1
    if isinstance(pad_spec, str):
        upper = pad_spec.upper()
        if upper in ("SAME", "SAME_LOWER", "SAME_UPPER"):
            return max(0, (eff_in + stride - 1) // stride)
        return max(0, (eff_in - eff_k) // stride + 1)
    pad_i = pad_spec[idx] if idx < len(pad_spec) else (0, 0)
    pad_val = int(pad_i[0]) + int(pad_i[1]) if isinstance(pad_i, (list, tuple)) else int(pad_i) * 2
    return max(0, (eff_in + pad_val - eff_k) // stride + 1)


class ConvLocalHyperparams(pydantic.BaseModel):
    """Hyperparameters for unshared local N-dimensional dilated convolution."""

    model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    window_strides: Sequence[int] | None = None
    padding: str | Sequence[tuple[int, int]] | None = None
    filter_shape: Sequence[int] | None = None


@register_op("ConvGeneralDilated")
class ConvGeneralDilated(OpDef):
    """General N-dimensional dilated convolution operator."""

    op_name = "ConvGeneralDilated"

    def infer_shape(self, *args: OpArgValue, **kwargs: OpArgValue) -> tuple[int, ...]:
        """Infer the output shape for general N-dimensional dilated convolution.

        Args:
            *args (OpArgValue): Positional arguments `(lhs, rhs, config)`.
            **kwargs (OpArgValue): Optional keyword arguments (`lhs`, `rhs`, `config`).

        Returns:
            tuple[int, ...]: Inferred spatial output shape `(batch, out_channels, *spatial_out)`.
        """
        lhs = args[0] if len(args) > 0 else kwargs.get("lhs")
        rhs = args[1] if len(args) > 1 else kwargs.get("rhs")
        config: OpArgValue | ConvConfig = args[2] if len(args) > BINARY_OP_ARITY else kwargs.get("config", None)
        if not _has_valid_shape(lhs) or not _has_valid_shape(rhs):
            return ()

        lhs_shape = extract_shape(lhs)
        rhs_shape = extract_shape(rhs)
        if not lhs_shape or not rhs_shape or len(lhs_shape) < 3 or len(rhs_shape) < 3:
            return ()

        cfg = config if isinstance(config, ConvConfig) else ConvConfig(window_strides=[], padding=[])
        lhs_spec, rhs_spec, out_spec = _resolve_conv_dim_numbers(
            cfg.dimension_numbers,
            len(lhs_shape),
            len(rhs_shape),
        )
        batch = lhs_shape[lhs_spec[0]]
        out_channels = rhs_shape[rhs_spec[0]]
        spatial_in = [lhs_shape[d] for d in lhs_spec[2]]
        spatial_k = [rhs_shape[d] for d in rhs_spec[2]]
        strides = cfg.window_strides or [1] * len(spatial_in)
        pad_spec: str | Sequence[tuple[int, int]] = cfg.padding if cfg.padding is not None else "VALID"
        lhs_dilation = cfg.lhs_dilation or [1] * len(spatial_in)
        rhs_dilation = cfg.rhs_dilation or [1] * len(spatial_in)

        out_spatial: list[int] = [
            _compute_conv_spatial_dim(
                int(d_in),
                int(k),
                int(strides[i] if i < len(strides) else 1),
                pad_spec,
                i,
                int(lhs_dilation[i] if i < len(lhs_dilation) else 1),
                int(rhs_dilation[i] if i < len(rhs_dilation) else 1),
            )
            for i, (d_in, k) in enumerate(zip(spatial_in, spatial_k))
        ]

        out_dims: list[int] = [0] * (2 + len(out_spatial))
        out_dims[out_spec[0]] = int(batch)
        out_dims[out_spec[1]] = int(out_channels)
        for s_val, out_ax in zip(out_spatial, out_spec[2]):
            out_dims[out_ax] = s_val
        return tuple(out_dims)


@register_op("Convolve")
class Convolve(OpDef):
    """Discrete 1D linear convolution operator."""

    op_name = "Convolve"
    np_op_name = "convolve"

    def infer_shape(
        self,
        a: OpValue,
        v: OpValue,
        mode: str = "full",
        **kwargs: OpValue,
    ) -> OpValue:
        """Infer the output shape for 1D discrete linear convolution.

        Args:
            a (OpValue): First 1D input sequence.
            v (OpValue): Second 1D filter sequence.
            mode (str): Boundary mode (`'full'`, `'same'`, or `'valid'`).
            **kwargs (OpValue): Additional keyword attributes.

        Returns:
            OpValue: Inferred 1D output shape tuple.
        """
        if not _has_valid_shape(a) or not _has_valid_shape(v):
            return ()
        a_shape = extract_shape(a)
        v_shape = extract_shape(v)
        na = a_shape[0] if a_shape else 1
        nv = v_shape[0] if v_shape else 1
        if mode == "full":
            return (int(na) + int(nv) - 1,)
        if mode == "same":
            return (max(int(na), int(nv)),)
        if mode == "valid":
            return (max(int(na), int(nv)) - min(int(na), int(nv)) + 1,)
        return (int(na) + int(nv) - 1,)


@register_op("ConvGeneralDilatedLocal")
class ConvGeneralDilatedLocal(OpDef):
    """Unshared-weights general N-dimensional dilated local convolution operator."""

    op_name = "ConvGeneralDilatedLocal"

    def infer_shape(self, *args: ShapeProtocol, **kwargs: OpValue) -> OpValue:
        """Infer output shape for local dilated convolution.

        Args:
            *args (ShapeProtocol): Positional input tensors.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        return extract_shape(args[0]) if args else ()


@register_op("ConvGeneralDilatedPatches")
class ConvGeneralDilatedPatches(OpDef):
    """Sliding-window dilated patch extraction operator."""

    op_name = "ConvGeneralDilatedPatches"

    def infer_shape(self, *args: ShapeProtocol, **kwargs: OpValue) -> OpValue:
        """Infer output shape for dilated patch extraction.

        Args:
            *args (ShapeProtocol): Positional input tensors.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        return extract_shape(args[0]) if args else ()


@register_op("ConvWithGeneralPadding")
class ConvWithGeneralPadding(OpDef):
    """General convolution with explicit asymmetric per-dimension padding."""

    op_name = "ConvWithGeneralPadding"

    def infer_shape(self, *args: ShapeProtocol, **kwargs: OpValue) -> OpValue:
        """Infer output shape for general-padded convolution.

        Args:
            *args (ShapeProtocol): Positional input tensors.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        return extract_shape(args[0]) if args else ()


@register_op("ConvTransposeShapeTuple")
class ConvTransposeShapeTuple(OpDef):
    """Transposed convolution output shape helper operator."""

    op_name = "ConvTransposeShapeTuple"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Return empty shape tuple metadata for transposed shape helper.

        Args:
            *args (OpValue): Positional input arguments.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Empty shape tuple `()`.
        """
        return ()


@register_op("ConvTranspose")
class ConvTranspose(OpDef):
    """N-dimensional transposed convolution (fractionally strided convolution) operator."""

    op_name = "ConvTranspose"

    def infer_shape(
        self,
        lhs: OpValue,
        rhs: OpValue,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infer channels-last output shape for transposed convolution.

        Args:
            lhs (OpValue): Channels-last input tensor `(batch, *spatial, c_in)`.
            rhs (OpValue): Filter tensor `(*spatial_k, c_in, c_out)`.
            **kwargs (OpValue): Keyword attributes (`strides`, `padding`).

        Returns:
            OpValue: Inferred output shape `(batch, *out_spatial, c_out)`.
        """
        strides = kwargs.get("strides", 1)
        padding = kwargs.get("padding", "VALID")

        batch = extract_shape(lhs)[0]
        c_out = extract_shape(rhs)[-1]

        spatial_in = extract_shape(lhs)[1:-1]
        spatial_k = extract_shape(rhs)[:-2]

        if isinstance(strides, int):
            strides = (strides,) * len(spatial_in)

        out_spatial = []
        for s_in, k, st in zip(spatial_in, spatial_k, coerce_shape(strides)):
            if padding == "VALID":
                s_out = (s_in - 1) * st + k
            else:
                s_out = s_in * st
            out_spatial.append(s_out)

        return (batch,) + tuple(out_spatial) + (c_out,)


@dispatch_eager("ConvGeneralDilated")
def conv_general_dilated(
    lhs: Tensor,
    rhs: Tensor,
    config: ConvConfig,
) -> OpValue:
    """Execute or trace general N-dimensional convolution with strides, padding, and dilations.

    Args:
        lhs (Tensor): Input activation tensor.
        rhs (Tensor): Convolution kernel tensor.
        config (ConvConfig): Convolution dimension numbers, strides, padding, and dilations.

    Returns:
        OpValue: Convolved output tensor.
    """
    inputs = [lhs, rhs]
    attributes: dict[str, OpValue] = {
        "config": config,
        "window_strides": list(config.window_strides),
        "padding": config.padding,
        "feature_group_count": config.feature_group_count,
    }
    if config.lhs_dilation is not None:
        attributes["lhs_dilation"] = list(config.lhs_dilation)
    if config.rhs_dilation is not None:
        attributes["rhs_dilation"] = list(config.rhs_dilation)
    if config.dimension_numbers is not None:
        attributes["dimension_numbers"] = config.dimension_numbers

    op = ConvGeneralDilated()
    cfg = ConvConfig(
        window_strides=config.window_strides,
        padding=config.padding,
        lhs_dilation=config.lhs_dilation,
        rhs_dilation=config.rhs_dilation,
        dimension_numbers=config.dimension_numbers,
        feature_group_count=config.feature_group_count,
    )
    out_shape = op.infer_shape(lhs, rhs, cfg)

    return _emit_linalg_node("ConvGeneralDilated", inputs, attributes, [out_shape], [lhs.dtype])


@dispatch_eager("ConvGeneralDilatedLocal")
def conv_general_dilated_local(
    lhs: Tensor,
    rhs: Tensor,
    config: ConvLocalHyperparams,
    **kwargs: OpValue,
) -> OpValue:
    """Execute or trace unshared-weights local N-dimensional dilated convolution.

    Args:
        lhs (Tensor): Input activation tensor.
        rhs (Tensor): Unshared local filter tensor.
        config (ConvLocalHyperparams): Local convolution hyperparameters.
        **kwargs (OpValue): Additional keyword attributes.

    Returns:
        OpValue: Locally convolved output tensor.
    """
    window_strides, padding, filter_shape = config.window_strides, config.padding, config.filter_shape
    inputs = [lhs, rhs]
    attributes = {
        "window_strides": window_strides,
        "padding": padding,
        "filter_shape": filter_shape,
        **kwargs,
    }

    out_shape = coerce_shape(ConvGeneralDilatedLocal().infer_shape(lhs, rhs, **attributes))
    return _emit_linalg_node("ConvGeneralDilatedLocal", inputs, attributes, [out_shape], [lhs.dtype])


@dispatch_eager("ConvGeneralDilatedPatches")
def conv_general_dilated_patches(
    lhs: Tensor,
    filter_shape: OpValue,
    window_strides: OpValue,
    padding: OpValue,
    **kwargs: OpValue,
) -> OpValue:
    """Extract dilated sliding-window spatial patches from `lhs`.

    Args:
        lhs (Tensor): Input activation tensor.
        filter_shape (OpValue): Spatial window dimensions.
        window_strides (OpValue): Spatial stride lengths.
        padding (OpValue): Padding specification.
        **kwargs (OpValue): Additional keyword attributes.

    Returns:
        OpValue: Extracted patches tensor.
    """
    inputs = [lhs]
    attributes = {
        "filter_shape": filter_shape,
        "window_strides": window_strides,
        "padding": padding,
        **kwargs,
    }

    out_shape = coerce_shape(ConvGeneralDilatedPatches().infer_shape(lhs, **attributes))
    return _emit_linalg_node("ConvGeneralDilatedPatches", inputs, attributes, [out_shape], [lhs.dtype])


@dispatch_eager("ConvWithGeneralPadding")
def conv_with_general_padding(
    lhs: Tensor,
    rhs: Tensor,
    window_strides: OpValue,
    padding: OpValue,
    **kwargs: OpValue,
) -> OpValue:
    """Execute or trace convolution with explicit asymmetric spatial padding.

    Args:
        lhs (Tensor): Input activation tensor.
        rhs (Tensor): Convolution kernel tensor.
        window_strides (OpValue): Spatial stride lengths.
        padding (OpValue): Explicit padding specification.
        **kwargs (OpValue): Additional keyword attributes.

    Returns:
        OpValue: Convolved output tensor.
    """
    inputs = [lhs, rhs]
    attributes = {"window_strides": window_strides, "padding": padding, **kwargs}

    out_shape = coerce_shape(ConvWithGeneralPadding().infer_shape(lhs, rhs, **attributes))
    return _emit_linalg_node("ConvWithGeneralPadding", inputs, attributes, [out_shape], [lhs.dtype])


__all__ = [
    "ConvGeneralDilated",
    "ConvGeneralDilatedLocal",
    "ConvGeneralDilatedPatches",
    "ConvLocalHyperparams",
    "ConvTranspose",
    "ConvTransposeShapeTuple",
    "ConvWithGeneralPadding",
    "Convolve",
    "conv_general_dilated",
    "conv_general_dilated_local",
    "conv_general_dilated_patches",
    "conv_with_general_padding",
]
