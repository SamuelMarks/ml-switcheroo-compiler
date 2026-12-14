"""Symbolic N-D indexing and slicing graph emission for traced ``Tensor.__getitem__``."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import (
    OpValue,
    ShapeDim,
    SliceProtocol,
    is_backend_buffer,
    is_traced_data,
)
from ml_switcheroo_compiler.tracing.state import global_tracing_state

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.core.tensor import Tensor

_SYMBOLIC_SLICE_END: int = 2147483647


def _is_int_index(item: OpValue) -> typing.TypeGuard[int]:
    """Return ``True`` when ``item`` is a plain integer index (excluding ``bool``).

    Args:
        item (OpValue): Candidate index element.

    Returns:
        typing.TypeGuard[int]: ``True`` when ``item`` is an ``int`` and not a ``bool``.
    """
    return isinstance(item, int) and not isinstance(item, bool)


def _is_full_slice(item: OpValue) -> bool:
    """Return ``True`` when ``item`` is an unbounded unit-step slice (``:``).

    Args:
        item (OpValue): Candidate index element.

    Returns:
        bool: ``True`` if ``item`` is ``slice(None, None, None)`` or ``slice(None, None, 1)``.
    """
    return isinstance(item, slice) and item.start is None and item.stop is None and item.step in (None, 1)


def _normalize_index_items(key: OpValue, rank: int) -> list[OpValue]:
    """Expand ``Ellipsis`` and pad trailing full slices for an N-D index key.

    Args:
        key (OpValue): Raw index key passed to ``Tensor.__getitem__``.
        rank (int): Number of dimensions of the indexed tensor.

    Returns:
        list[OpValue]: Normalized list of per-axis index entries and ``None`` insertions.

    Raises:
        IndexError: If multiple ellipses are present or more axes are indexed than ``rank``.
    """
    raw_items: list[OpValue] = list(key) if isinstance(key, tuple) else [key]
    ellipsis_positions = [idx for idx, item in enumerate(raw_items) if item is Ellipsis]
    if len(ellipsis_positions) > 1:
        msg = "an index can only have a single ellipsis ('...')"
        raise IndexError(msg)

    consumed = sum(1 for item in raw_items if item is not None and item is not Ellipsis)
    if consumed > rank:
        msg = f"too many indices for array: array is {rank}-dimensional, but {consumed} were indexed"
        raise IndexError(msg)

    expanded: list[OpValue] = []
    for item in raw_items:
        if item is Ellipsis:
            expanded.extend([slice(None)] * (rank - consumed))
        else:
            expanded.append(item)

    remaining = rank - sum(1 for item in expanded if item is not None)
    expanded.extend([slice(None)] * remaining)
    return expanded


def _compute_slice_axis(dim: ShapeDim, slc: SliceProtocol) -> tuple[int, int, int, ShapeDim]:
    """Compute canonical ``(start, end, step, out_dim)`` for a single sliced axis.

    Args:
        dim (ShapeDim): Input dimension size (concrete ``int`` or symbolic token).
        slc (SliceProtocol): Python slice object for this axis.

    Returns:
        tuple[int, int, int, ShapeDim]: Resolved ``(start, end, step)`` and inferred output dimension.

    Raises:
        ValueError: If ``slc.step == 0``.
    """
    if slc.step == 0:
        msg = "slice step cannot be zero"
        raise ValueError(msg)

    raw_start = int(slc.start) if isinstance(slc.start, int) else None
    raw_stop = int(slc.stop) if isinstance(slc.stop, int) else None
    raw_step = int(slc.step) if isinstance(slc.step, int) else None

    if isinstance(dim, int) and not isinstance(dim, bool):
        start, stop, step = slice(raw_start, raw_stop, raw_step).indices(dim)
        out_dim: ShapeDim = len(range(start, stop, step))
        return start, stop, step, out_dim

    step = 1 if raw_step is None else raw_step
    start = 0 if raw_start is None else raw_start
    end = _SYMBOLIC_SLICE_END if raw_stop is None else raw_stop
    if raw_start is None and raw_stop is not None and raw_stop >= 0 and step == 1:
        return start, end, step, raw_stop
    stop_repr = "" if raw_stop is None else str(raw_stop)
    return start, end, step, f"{dim}[{start}:{stop_repr}:{step}]"


def _resolve_int_axis(dim: ShapeDim, idx: int) -> int:
    """Normalize a concrete integer index against ``dim`` and validate bounds.

    Args:
        dim (ShapeDim): Input dimension size.
        idx (int): Integer index (possibly negative).

    Returns:
        int: Normalized axis index.

    Raises:
        IndexError: If ``dim`` is concrete and ``idx`` is out of bounds.
    """
    if isinstance(dim, int) and not isinstance(dim, bool):
        norm = idx + dim if idx < 0 else idx
        if not 0 <= norm < dim:
            msg = f"index {idx} is out of bounds for axis with size {dim}"
            raise IndexError(msg)
        return norm
    return idx


def _resolve_operand_node_id(operand: OpValue, shape: Sequence[ShapeDim]) -> str:
    """Resolve the graph node ID for a traced proxy, ``Tensor``, or concrete constant operand.

    Args:
        operand (OpValue): Traced ``ProxyTensor``, ``Tensor``, or concrete array/scalar.
        shape (Sequence[ShapeDim]): Shape metadata for constant node materialization.

    Returns:
        str: Node ID in the active tracing graph.
    """
    from ml_switcheroo_compiler.core.tensor import Tensor
    from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder

    if isinstance(operand, Tensor):
        nid, _ = TracingNodeBuilder.extract_from_tensor(operand)
        return nid
    if is_traced_data(operand):
        return str(operand.id)
    val = operand.tolist() if is_backend_buffer(operand) else operand
    return TracingNodeBuilder.create_constant_node(val, shape)


def _resolve_index_tensor(idx_operand: OpValue) -> tuple[str, tuple[ShapeDim, ...]]:
    """Extract ``(node_id, shape)`` for an advanced tensor/sequence index operand.

    Args:
        idx_operand (OpValue): ``Tensor``, ``ProxyTensor``, or concrete index sequence.

    Returns:
        tuple[str, tuple[ShapeDim, ...]]: Graph node ID and exact shape (preserving symbolic dims).
    """
    from ml_switcheroo_compiler.core.tensor import Tensor
    from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder

    if isinstance(idx_operand, Tensor):
        nid, shape = TracingNodeBuilder.extract_from_tensor(idx_operand)
        return nid, shape
    if is_traced_data(idx_operand):
        return str(idx_operand.id), tuple(idx_operand.shape)
    raw_id, raw_shape_val = TracingNodeBuilder.extract_from_constant(idx_operand)
    nid_str = raw_id if isinstance(raw_id, str) else str(raw_id[0])
    shape_tup: tuple[ShapeDim, ...] = (
        tuple(raw_shape_val) if isinstance(raw_shape_val, tuple) else tuple(raw_shape_val[0])
    )
    return nid_str, shape_tup


@dataclasses.dataclass
class _SymbolicIndexPlan:
    """Collected canonical IR lowering plan for a symbolic ``__getitem__`` call."""

    slice_axes: list[int]
    slice_starts: list[int]
    slice_ends: list[int]
    slice_steps: list[int]
    sliced_shape: list[ShapeDim]
    squeeze_axes: list[int]
    gather_specs: list[tuple[int, str, tuple[ShapeDim, ...]]]
    none_out_axes: list[int]


def _build_symbolic_index_plan(items: Sequence[OpValue], in_shape: Sequence[ShapeDim]) -> _SymbolicIndexPlan:
    """Analyze normalized index entries and compute staged Slice/Squeeze/Gather/Unsqueeze plan.

    Args:
        items (Sequence[OpValue]): Normalized per-axis index items including ``None`` insertions.
        in_shape (Sequence[ShapeDim]): Input tensor shape tuple.

    Returns:
        _SymbolicIndexPlan: Ordered lowering plan with exact output shapes.
    """
    slice_axes: list[int] = []
    slice_starts: list[int] = []
    slice_ends: list[int] = []
    slice_steps: list[int] = []
    sliced_shape: list[ShapeDim] = list(in_shape)
    squeeze_axes: list[int] = []
    gather_specs: list[tuple[int, str, tuple[ShapeDim, ...]]] = []
    none_out_axes: list[int] = []

    in_ax = 0
    out_ax = 0
    for item in items:
        if item is None:
            none_out_axes.append(out_ax)
            out_ax += 1
        elif _is_full_slice(item):
            in_ax += 1
            out_ax += 1
        elif isinstance(item, slice):
            start, end, step, out_dim = _compute_slice_axis(in_shape[in_ax], item)
            slice_axes.append(in_ax)
            slice_starts.append(start)
            slice_ends.append(end)
            slice_steps.append(step)
            sliced_shape[in_ax] = out_dim
            in_ax += 1
            out_ax += 1
        elif _is_int_index(item):
            norm_idx = _resolve_int_axis(in_shape[in_ax], item)
            slice_axes.append(in_ax)
            slice_starts.append(norm_idx)
            slice_ends.append(norm_idx + 1)
            slice_steps.append(1)
            sliced_shape[in_ax] = 1
            squeeze_axes.append(in_ax)
            in_ax += 1
        else:
            idx_id, idx_shape = _resolve_index_tensor(item)
            gather_specs.append((in_ax, idx_id, idx_shape))
            in_ax += 1
            out_ax += len(idx_shape)

    return _SymbolicIndexPlan(
        slice_axes=slice_axes,
        slice_starts=slice_starts,
        slice_ends=slice_ends,
        slice_steps=slice_steps,
        sliced_shape=sliced_shape,
        squeeze_axes=squeeze_axes,
        gather_specs=gather_specs,
        none_out_axes=none_out_axes,
    )


def trace_symbolic_getitem(
    data: OpValue,
    in_shape: Sequence[ShapeDim],
    dtype: DType,
    device: Device | str | None,
    key: OpValue,
) -> Tensor:
    """Emit canonical IR nodes (``Slice``, ``Squeeze``, ``Gather``, ``Unsqueeze``, ``Identity``) for indexing.

    Args:
        data (OpValue): Underlying tensor payload (``ProxyTensor`` or concrete array).
        in_shape (Sequence[ShapeDim]): Input tensor shape preserving symbolic ``ShapeDim`` tokens.
        dtype (DType): Tensor data type.
        device (Device | str | None): Tensor device placement.
        key (OpValue): N-D index key (slices, ints, ``Ellipsis``, ``None``, or traced index tensors).

    Returns:
        Tensor: New ``ProxyTensor``-backed ``Tensor`` with exact inferred N-D output shape.

    Raises:
        IndexError: If indexing bounds, rank, or ellipsis constraints are violated.
        RuntimeError: If invoked outside an active tracing context.
    """
    from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
    from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
    from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

    items = _normalize_index_items(key, len(in_shape))
    if not global_tracing_state.is_tracing:
        msg = "Cannot add node: not currently tracing."
        raise RuntimeError(msg)

    curr_id = _resolve_operand_node_id(data, in_shape)
    plan = _build_symbolic_index_plan(items, in_shape)
    curr_shape: list[ShapeDim] = list(in_shape)
    emitted = False

    if plan.slice_axes:
        curr_shape = list(plan.sliced_shape)
        curr_id = TracingNodeBuilder.create_tracing_logical_node(
            "Slice",
            [curr_id],
            {
                "starts": plan.slice_starts,
                "ends": plan.slice_ends,
                "axes": plan.slice_axes,
                "steps": plan.slice_steps,
            },
            curr_shape,
        )
        emitted = True

    if plan.squeeze_axes:
        squeezed_set = set(plan.squeeze_axes)
        curr_shape = [d for idx, d in enumerate(curr_shape) if idx not in squeezed_set]
        curr_id = TracingNodeBuilder.create_tracing_logical_node(
            "Squeeze",
            [curr_id],
            {"axes": plan.squeeze_axes},
            curr_shape,
        )
        emitted = True

    rank_delta = 0
    for orig_ax, idx_id, idx_shape in plan.gather_specs:
        squeezed_before = sum(1 for s_ax in plan.squeeze_axes if s_ax < orig_ax)
        adj_ax = orig_ax - squeezed_before + rank_delta
        curr_shape = [*curr_shape[:adj_ax], *idx_shape, *curr_shape[adj_ax + 1 :]]
        curr_id = TracingNodeBuilder.create_tracing_logical_node(
            "Gather",
            [curr_id, idx_id],
            {"axis": adj_ax},
            curr_shape,
        )
        rank_delta += len(idx_shape) - 1
        emitted = True

    if plan.none_out_axes:
        for pos in plan.none_out_axes:
            curr_shape.insert(pos, 1)
        curr_id = TracingNodeBuilder.create_tracing_logical_node(
            "Unsqueeze",
            [curr_id],
            {"axes": plan.none_out_axes},
            curr_shape,
        )
        emitted = True

    if not emitted:
        curr_id = TracingNodeBuilder.create_tracing_logical_node("Identity", [curr_id], {}, curr_shape)

    final_shape: tuple[ShapeDim, ...] = tuple(curr_shape)
    proxy = ProxyTensor(curr_id, final_shape, dtype.value)
    return Tensor(proxy, TensorConfig(final_shape, dtype, device))


__all__ = ["trace_symbolic_getitem"]
