"""Shape operations for Tensor objects."""

from __future__ import annotations

import typing
from collections.abc import Sequence

# pylint: disable=duplicate-code
from ml_switcheroo_compiler.backends.registry import (
    coerce_int,
    coerce_operand_list,
    get_active_backend,
)
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import (
    OpValue,
    ShapeProtocol,
    extract_data,
    extract_device,
    extract_shape,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node, _extract_shape_dtype
from ml_switcheroo_compiler.tracing import builder


@typing.runtime_checkable
class _UnstackBackendProtocol(typing.Protocol):
    """Protocol for backends exposing `.unstack`."""

    unstack: OpValue


def _calculate_num_splits(input: OpValue, split_size_or_sections: int | Sequence[int], axis: int) -> OpValue:  #
    """Calculate the number of splits for a tensor.

    Args:
        input (OpValue): The input tensor
        split_size_or_sections (int | Sequence[int]): The size of a single chunk or list of sizes
        axis (int): The dimension along which to split

    Returns:
        int: The number of splits
    """
    if not isinstance(split_size_or_sections, int):
        return len(split_size_or_sections) + 1

    if not isinstance(input, ShapeProtocol) or input.shape is None:
        return split_size_or_sections

    if split_size_or_sections <= 0:
        return 1

    in_shape = extract_shape(input)
    if in_shape and in_shape[axis] % split_size_or_sections == 0:
        return in_shape[axis] // split_size_or_sections

    return split_size_or_sections


def _validate_split_axis(input: OpValue, axis: int) -> OpValue:  #
    """Validate the split axis against the input tensor shape.

    Args:
        input (OpValue): Input `input` argument (input).
        axis (int): Input `axis` argument (axis).

    Returns:
        int: Computed `int` output.

    Raises:
        ValueError: If invalid inputs or unsupported runtime conditions trigger `ValueError`.
    """
    if not isinstance(input, ShapeProtocol) or input.shape is None:
        return axis
    shape = extract_shape(input)
    rank = len(shape)
    if not (0 <= axis < rank or -rank <= axis < 0):
        raise ValueError(f"Split axis {axis} is out of bounds for tensor of rank {rank}.")
    return axis


# pylint: disable=too-many-locals


def _compute_even_split_shapes(
    in_shape: Sequence[int | str],
    split_size: int,
    axis: int,
    num_splits: int,
) -> list[tuple[int | str, ...]]:
    """Compute exact per-output shapes for an even ``Split`` along ``axis``.

    Args:
        in_shape (Sequence[int | str]): Input tensor shape (preserving symbolic tokens).
        split_size (int): Requested split size or section count.
        axis (int): Split axis (positive or negative).
        num_splits (int): Number of output chunks.

    Returns:
        list[tuple[int | str, ...]]: Per-output shape tuples of length ``num_splits``.
    """
    count = max(1, num_splits)
    if not in_shape:
        return [() for _ in range(count)]
    rank = len(in_shape)
    norm_axis = axis if axis >= 0 else axis + rank
    if not 0 <= norm_axis < rank:
        return [tuple(in_shape) for _ in range(count)]

    axis_dim = in_shape[norm_axis]
    out_shapes: list[tuple[int | str, ...]] = []
    if isinstance(axis_dim, int) and not isinstance(axis_dim, bool):
        base, rem = divmod(axis_dim, count)
        for idx in range(count):
            chunk_dim: int | str = base + (1 if idx < rem else 0)
            out_shapes.append(tuple(in_shape[:norm_axis]) + (chunk_dim,) + tuple(in_shape[norm_axis + 1 :]))
        return out_shapes

    sym_dim: int | str = split_size if split_size > 0 else f"({axis_dim} // {count})"
    return [tuple(in_shape[:norm_axis]) + (sym_dim,) + tuple(in_shape[norm_axis + 1 :]) for _ in range(count)]


def _compute_section_split_shapes(
    in_shape: Sequence[int | str],
    sections: Sequence[int],
    axis: int,
    num_splits: int,
) -> list[tuple[int | str, ...]]:
    """Compute exact per-output shapes for a section-indexed ``Split`` along ``axis``.

    Args:
        in_shape (Sequence[int | str]): Input tensor shape (preserving symbolic tokens).
        sections (Sequence[int]): Split indices or explicit chunk sizes.
        axis (int): Split axis (positive or negative).
        num_splits (int): Number of output chunks.

    Returns:
        list[tuple[int | str, ...]]: Per-output shape tuples of length ``num_splits``.
    """
    count = max(1, num_splits)
    if not in_shape:
        return [() for _ in range(count)]
    rank = len(in_shape)
    norm_axis = axis if axis >= 0 else axis + rank
    if not 0 <= norm_axis < rank:
        return [tuple(in_shape) for _ in range(count)]

    axis_dim = in_shape[norm_axis]
    if len(sections) == count:
        chunk_dims: list[int | str] = [int(s) for s in sections]
    elif isinstance(axis_dim, int) and not isinstance(axis_dim, bool):
        bounds = [0, *[int(s) for s in sections], axis_dim]
        chunk_dims = [max(0, b - a) for a, b in zip(bounds, bounds[1:])]
    else:
        chunk_dims = [f"split_{idx}" for idx in range(count)]
    return [tuple(in_shape[:norm_axis]) + (dim_val,) + tuple(in_shape[norm_axis + 1 :]) for dim_val in chunk_dims]


def _extract_raw_split_shape(inp: OpValue) -> tuple[int | str, ...]:
    """Extract input shape preserving symbolic ``ShapeDim`` tokens when available.

    Args:
        inp (OpValue): Input tensor or shape-bearing value.

    Returns:
        tuple[int | str, ...]: Shape tuple with concrete ``int`` or symbolic ``str`` dimensions.
    """
    if isinstance(inp, Tensor):
        return tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in inp.shape)
    return extract_shape(inp)


def _split_even(input: OpValue, split_size: int, axis: int, num_splits: int) -> OpValue:
    """Handle splitting when an integer split_size_or_sections is provided.

    Args:
        input (OpValue): Input `input` argument (input).
        split_size (int): Input `split_size` argument (split size).
        axis (int): Input `axis` argument (axis).
        num_splits (int): Input `num_splits` argument (num splits).

    Returns:
        Sequence: Computed `Sequence` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        input_data = extract_data(input)
        datas = execute_eager_backend_op(backend, "Split", input_data, split_size, axis=axis)
        input_dtype = _extract_shape_dtype(input, _extract_shape_dtype(backend.array(input_data), None))
        input_device = extract_device(input, config.default_device)
        return tuple(
            Tensor(d, TensorConfig(extract_shape(d), input_dtype, input_device)) for d in coerce_operand_list(datas)
        )

    in_shape = _extract_raw_split_shape(input)
    out_shapes = _compute_even_split_shapes(in_shape, split_size, axis, num_splits)
    out_dtype = _extract_shape_dtype(input, DType.Float32) or DType.Float32
    return builder.TracingNodeBuilder.emit_multi_output_tracing_node(
        "Split",
        [input],
        {"axis": axis, "num_outputs": len(out_shapes)},
        out_shapes,
        out_dtype=out_dtype,
    )


def _split_sections(  # pylint: disable=too-many-locals
    input: OpValue,
    sections: Sequence[int],
    axis: int,
    num_splits: int,  #
) -> OpValue:
    """Handle splitting when a sequence of sections is provided.

    Args:
        input (OpValue): Input `input` argument (input).
        sections (Sequence[int]): Input `sections` argument (sections).
        axis (int): Input `axis` argument (axis).
        num_splits (int): Input `num_splits` argument (num splits).

    Returns:
        Sequence: Computed `Sequence` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        input_data = extract_data(input)
        datas = execute_eager_backend_op(backend, "Split", input_data, sections, axis=axis)
        input_dtype = _extract_shape_dtype(input, _extract_shape_dtype(backend.array(input_data), None))
        input_device = extract_device(input, config.default_device)
        return tuple(
            Tensor(d, TensorConfig(extract_shape(d), input_dtype, input_device)) for d in coerce_operand_list(datas)
        )

    in_shape = _extract_raw_split_shape(input)
    out_shapes = _compute_section_split_shapes(in_shape, sections, axis, num_splits)
    out_dtype = _extract_shape_dtype(input, DType.Float32) or DType.Float32
    return builder.TracingNodeBuilder.emit_multi_output_tracing_node(
        "Split",
        [input],
        {"axis": axis, "num_outputs": len(out_shapes)},
        out_shapes,
        out_dtype=out_dtype,
    )


def split(
    input: OpValue,  #
    split_size_or_sections: int | Sequence[int],
    axis: int = 0,
) -> OpValue:
    """Split the input tensor into multiple sub-tensors.

    Args:
        input (OpValue): Input `input` argument (input).
        split_size_or_sections (int | Sequence[int]): Input `split_size_or_sections` argument (split size or sections).
        axis (int): Input `axis` argument (axis).

    Returns:
        Sequence: Computed `Sequence` output.
    """
    valid_axis = _validate_split_axis(input, axis)
    num_splits = _calculate_num_splits(input, split_size_or_sections, coerce_int(valid_axis))

    if isinstance(split_size_or_sections, int):
        return _split_even(input, split_size_or_sections, coerce_int(valid_axis), coerce_int(num_splits))
    return _split_sections(input, split_size_or_sections, coerce_int(valid_axis), coerce_int(num_splits))


def unstack(input: OpValue, axis: int = 0) -> OpValue:
    """Unstack the input tensor along a specified dimension into a sequence of tensors.

    Args:
        input (OpValue): Input `input` argument (input).
        axis (int): Input `axis` argument (axis).

    Returns:
        Sequence: Computed `Sequence` output.
    """
    if config.eager_mode:
        backend: OpValue | _UnstackBackendProtocol = get_active_backend()
        act_backend = get_active_backend()
        in_data = extract_data(input)
        datas = (
            execute_eager_backend_op(act_backend, "Unstack", in_data, axis=axis)
            if isinstance(backend, _UnstackBackendProtocol)
            else execute_eager_backend_op(act_backend, "Moveaxis", in_data, axis, 0)
        )
        input_dtype = _extract_shape_dtype(input, _extract_shape_dtype(act_backend.array(in_data), None))
        input_device = extract_device(input, config.default_device)
        return tuple(
            Tensor(d, TensorConfig(extract_shape(d), input_dtype, input_device)) for d in coerce_operand_list(datas)
        )
    inputs = [input]
    base_shape = extract_shape(inputs[0]) if len(inputs) > 0 else ()
    rank = len(base_shape)
    norm_axis = axis if axis >= 0 else axis + rank
    if rank > 0 and 0 <= norm_axis < rank:
        n_slices = int(base_shape[norm_axis])
        out_shape = base_shape[:norm_axis] + base_shape[norm_axis + 1 :]
    else:
        n_slices = 1
        out_shape = ()
    return tuple(
        _emit_shape_node(
            "Unstack",
            inputs,
            {"axis": axis, "index": i},
            out_shape,
            _extract_shape_dtype(inputs[0], DType.Float32) if len(inputs) > 0 else DType.Float32,
        )
        for i in range(n_slices)
    )


def array_split(
    ary: OpValue,  #
    indices_or_sections: int | Sequence[int],
    axis: int = 0,
) -> OpValue:
    """Split an array into multiple sub-arrays.

    Args:
        ary (OpValue): Input `ary` argument (ary).
        indices_or_sections (int | Sequence[int]): Input `indices_or_sections` argument (indices or sections).
        axis (int): Input `axis` argument (axis).

    Returns:
        Sequence: Computed `Sequence` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        datas = execute_eager_backend_op(backend, "ArraySplit", extract_data(ary), indices_or_sections, axis=axis)
        return tuple(
            Tensor(d, TensorConfig(extract_shape(d), _extract_shape_dtype(ary, None), extract_device(ary, None)))
            for d in coerce_operand_list(datas)
        )
    return (
        _emit_shape_node(
            "ArraySplit",
            [ary],
            {"indices_or_sections": indices_or_sections, "axis": axis},
            extract_shape(ary),
            _extract_shape_dtype(ary, None),
        ),
    )


def vsplit(ary: OpValue, indices_or_sections: int | Sequence[int]) -> OpValue:
    """Split an array into multiple sub-arrays vertically (row-wise).

    Args:
        ary (OpValue): Input `ary` argument (ary).
        indices_or_sections (int | Sequence[int]): Input `indices_or_sections` argument (indices or sections).

    Returns:
        Sequence: Computed `Sequence` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        datas = execute_eager_backend_op(backend, "Vsplit", extract_data(ary), indices_or_sections)
        return tuple(
            Tensor(d, TensorConfig(extract_shape(d), _extract_shape_dtype(ary, None), extract_device(ary, None)))
            for d in coerce_operand_list(datas)
        )

    ary_shape = extract_shape(ary)
    num_splits = len(indices_or_sections) + 1 if not isinstance(indices_or_sections, int) else indices_or_sections
    node = _emit_shape_node(
        "Vsplit", [ary], {"indices_or_sections": indices_or_sections}, ary_shape, _extract_shape_dtype(ary, None)
    )
    out_tensors = []

    # Calculate output shapes
    out_shapes = []
    if isinstance(indices_or_sections, int):
        s = list(ary_shape)
        if len(s) > 0:
            s[0] = s[0] // indices_or_sections
        out_shapes = [tuple(s)] * num_splits
    else:
        # Just approximate
        out_shapes = [ary_shape] * num_splits

    for i in range(num_splits):
        item_node = builder.TracingNodeBuilder.emit_tracing_node("GetItem", node, output_index=i, key=str(i))
        item_node._shape = out_shapes[i]
        item_node.config = TensorConfig(out_shapes[i], item_node.dtype, item_node.device)
        out_tensors.append(item_node)
    return tuple(out_tensors)


def hsplit(ary: OpValue, indices_or_sections: int | Sequence[int]) -> OpValue:
    """Split an array into multiple sub-arrays horizontally (column-wise).

    Args:
        ary (OpValue): Input `ary` argument (ary).
        indices_or_sections (int | Sequence[int]): Input `indices_or_sections` argument (indices or sections).

    Returns:
        Sequence: Computed `Sequence` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        datas = execute_eager_backend_op(backend, "Hsplit", extract_data(ary), indices_or_sections)
        return tuple(
            Tensor(d, TensorConfig(extract_shape(d), _extract_shape_dtype(ary, None), extract_device(ary, None)))
            for d in coerce_operand_list(datas)
        )

    ary_shape = extract_shape(ary)
    num_splits = len(indices_or_sections) + 1 if not isinstance(indices_or_sections, int) else indices_or_sections
    node = _emit_shape_node(
        "Hsplit", [ary], {"indices_or_sections": indices_or_sections}, ary_shape, _extract_shape_dtype(ary, None)
    )
    out_tensors = []

    out_shapes = []
    if isinstance(indices_or_sections, int):
        s = list(ary_shape)
        if len(s) > 1:
            s[1] = s[1] // indices_or_sections
        out_shapes = [tuple(s)] * num_splits
    else:
        out_shapes = [ary_shape] * num_splits

    for i in range(num_splits):
        item_node = builder.TracingNodeBuilder.emit_tracing_node("GetItem", node, output_index=i, key=str(i))
        item_node._shape = out_shapes[i]
        item_node.config = TensorConfig(out_shapes[i], item_node.dtype, item_node.device)
        out_tensors.append(item_node)
    return tuple(out_tensors)


def dsplit(ary: OpValue, indices_or_sections: int | Sequence[int]) -> OpValue:
    """Split array into multiple sub-arrays along the 3rd axis (depth).

    Args:
        ary (OpValue): Input `ary` argument (ary).
        indices_or_sections (int | Sequence[int]): Input `indices_or_sections` argument (indices or sections).

    Returns:
        Sequence: Computed `Sequence` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        datas = execute_eager_backend_op(backend, "Dsplit", extract_data(ary), indices_or_sections)
        return tuple(
            Tensor(d, TensorConfig(extract_shape(d), _extract_shape_dtype(ary, None), extract_device(ary, None)))
            for d in coerce_operand_list(datas)
        )

    ary_shape = extract_shape(ary)
    num_splits = len(indices_or_sections) + 1 if not isinstance(indices_or_sections, int) else indices_or_sections
    node = _emit_shape_node(
        "Dsplit", [ary], {"indices_or_sections": indices_or_sections}, ary_shape, _extract_shape_dtype(ary, None)
    )
    out_tensors = []

    out_shapes = []
    if isinstance(indices_or_sections, int):
        s = list(ary_shape)
        if len(s) > 2:
            s[2] = s[2] // indices_or_sections
        out_shapes = [tuple(s)] * num_splits
    else:
        out_shapes = [ary_shape] * num_splits

    for i in range(num_splits):
        item_node = builder.TracingNodeBuilder.emit_tracing_node("GetItem", node, output_index=i, key=str(i))
        item_node._shape = out_shapes[i]
        item_node.config = TensorConfig(out_shapes[i], item_node.dtype, item_node.device)
        out_tensors.append(item_node)
    return tuple(out_tensors)


@register_op("GetItem")
class GetItemOp(OpDef):
    """Operation to retrieve an item from a tensor."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> tuple[int, ...]:
        """Infer shape for Unstack.

        Args:
            *args (OpValue): Positional arguments (e.g. input tensor).
            **kwargs (OpValue): Keyword arguments.

        Returns:
            tuple[int, ...]: Inferred shape.
        """
        x = args[0] if args else None
        return extract_shape(x)


old_split = split


@register_op("Unstack")
class Unstack(OpDef):
    """Unstack op for shape inference."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape for Unstack.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        input_shape = extract_shape(args[0])
        ax = int(coerce_int(kwargs.get("axis", 0)))
        return tuple([input_shape[:ax] + input_shape[ax + 1 :]] * int(input_shape[ax]))
