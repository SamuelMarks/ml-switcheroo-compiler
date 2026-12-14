"""Autodiff VJP and JVP rules for windowing, indexing, broadcasting, tiling, triangular, and split ops."""

from __future__ import annotations

import typing
import uuid
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
    AttributeValue,
    LogicalGraph,
    LogicalNode,
    Ok,
    ShapeMetadataType,
    resolve_canonical_op_domain,
)

from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_common import _node_shape_meta
from ml_switcheroo_compiler.transforms.autodiff_rules.common import UnconnectedGradients
from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import register_jvp
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import register_vjp


def _emit_ad_node(
    graph: LogicalGraph,
    op_type: str,
    inputs: Sequence[str],
    *,
    attrs: Mapping[str, AttributeValue] | None = None,
    shape_meta: ShapeMetadataType | Sequence[int | str] | None = None,
    prefix: str = "ad",
) -> str:
    """Create and attach a canonically-domained ``LogicalNode`` inside an autodiff graph.

    Args:
        graph (LogicalGraph): Target autodiff computation graph.
        op_type (str): Operator mnemonic.
        inputs (Sequence[str]): Ordered input node identifiers.
        attrs (Mapping[str, AttributeValue] | None): Optional IR node attributes.
        shape_meta (ShapeMetadataType | Sequence[int | str] | None): Optional output shape metadata.
        prefix (str): Node ID prefix.

    Returns:
        str: Newly minted node identifier registered on ``graph.nodes``.
    """
    resolved = resolve_canonical_op_domain(op_type)
    domain = str(resolved.value[0]) if isinstance(resolved, Ok) else "ai.custom"
    nid = f"{prefix}_{op_type.lower()}_{uuid.uuid4().hex[:6]}"
    norm_shape: tuple[int | str, ...] | None = (
        tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in shape_meta)
        if isinstance(shape_meta, (list, tuple))
        else None
    )
    graph.nodes[nid] = LogicalNode(
        id=nid,
        op_type=op_type,
        domain=domain,
        inputs=list(inputs),
        outputs=[nid],
        attributes=dict(attrs) if attrs else {},
        shape_metadata=norm_shape,
    )
    return nid


def _first_tangent(tangents: Sequence[str] | str) -> str:
    """Extract the primary input tangent identifier from a JVP tangent argument.

    Args:
        tangents (Sequence[str] | str): Single tangent ID or ordered tangent sequence.

    Returns:
        str: Primary tangent identifier.
    """
    if isinstance(tangents, (list, tuple)):
        return str(tangents[0]) if tangents else ""
    return str(tangents)


def _pad_unconnected(
    first_adj: str,
    input_count: int,
) -> tuple[str | UnconnectedGradients, ...]:
    """Return ``(first_adj, ZERO, ...)`` matching ``input_count``.

    Args:
        first_adj (str): Adjoint node ID for input 0.
        input_count (int): Total number of primal inputs on the node.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Adjoint tuple matching primal arity.
    """
    return (first_adj, *(UnconnectedGradients.ZERO for _ in range(max(0, input_count - 1))))


def _window_volume(attrs: Mapping[str, AttributeValue]) -> float:
    """Compute product of ``window_dimensions`` attribute entries (defaulting to ``1.0``).

    Args:
        attrs (Mapping[str, AttributeValue]): Primal ``ReduceWindow`` attributes.

    Returns:
        float: Positive window element count.
    """
    raw_dims = attrs.get("window_dimensions")
    if isinstance(raw_dims, (list, tuple)):
        vol = 1.0
        for d in raw_dims:
            if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0:
                vol *= float(d)
        return vol
    return 1.0


@register_vjp("ReduceWindow")
def reduce_window_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``ReduceWindow`` supporting ``max``, ``avg``/``mean``, and ``sum`` pooling.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``ReduceWindow`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints for ``operand`` (and optional ``init_value``).
    """
    inp_id = node.inputs[0]
    inp_shape = _node_shape_meta(graph, inp_id)
    attrs = dict(node.attributes or {})
    comp = str(attrs.get("computation", "max")).lower()
    bcast_cot = _emit_ad_node(graph, "BroadcastLike", [cotangent, inp_id], shape_meta=inp_shape, prefix="rw_vjp")

    if comp in ("avg", "mean"):
        vol_const = _emit_ad_node(
            graph,
            "Constant",
            [],
            attrs={"value": _window_volume(attrs)},
            shape_meta=(),
            prefix="rw_vol",
        )
        grad_x = _emit_ad_node(graph, "Div", [bcast_cot, vol_const], shape_meta=inp_shape, prefix="rw_vjp")
    elif comp == "sum":
        grad_x = bcast_cot
    else:
        bcast_out = _emit_ad_node(graph, "BroadcastLike", [node.id, inp_id], shape_meta=inp_shape, prefix="rw_vjp")
        mask = _emit_ad_node(graph, "Equal", [inp_id, bcast_out], shape_meta=inp_shape, prefix="rw_vjp")
        grad_x = _emit_ad_node(graph, "Mul", [bcast_cot, mask], shape_meta=inp_shape, prefix="rw_vjp")
    return _pad_unconnected(grad_x, len(node.inputs))


@register_jvp("ReduceWindow")
def reduce_window_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``ReduceWindow`` supporting ``max``, ``avg``/``mean``, and ``sum`` pooling.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``ReduceWindow`` node.
        tangents (Sequence[str] | str): Input tangent node ID(s).

    Returns:
        str: Output tangent node ID.
    """
    t0 = _first_tangent(tangents)
    attrs = dict(node.attributes or {})
    comp = str(attrs.get("computation", "max")).lower()
    if comp in ("avg", "mean", "sum"):
        return _emit_ad_node(graph, "ReduceWindow", [t0], attrs=attrs, shape_meta=node.shape_metadata, prefix="rw_jvp")

    inp_id = node.inputs[0]
    inp_shape = _node_shape_meta(graph, inp_id)
    bcast_out = _emit_ad_node(graph, "BroadcastLike", [node.id, inp_id], shape_meta=inp_shape, prefix="rw_jvp")
    mask = _emit_ad_node(graph, "Equal", [inp_id, bcast_out], shape_meta=inp_shape, prefix="rw_jvp")
    masked_t = _emit_ad_node(graph, "Mul", [t0, mask], shape_meta=inp_shape, prefix="rw_jvp")
    sum_attrs = {**attrs, "computation": "sum"}
    return _emit_ad_node(
        graph,
        "ReduceWindow",
        [masked_t],
        attrs=sum_attrs,
        shape_meta=node.shape_metadata,
        prefix="rw_jvp",
    )


def _scatter_index_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Emit ``ScatterElements(ZerosLike(data), indices, cotangent, axis=...)`` VJP for index-gathering ops.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``TakeAlongAxis``, ``Take``, or ``Gather`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Data adjoint plus ``ZERO`` for integer indices.
    """
    data_id = node.inputs[0]
    idx_id = node.inputs[1]
    data_shape = _node_shape_meta(graph, data_id)
    raw_axis = (node.attributes or {}).get("axis", 0)
    axis_val: int = int(raw_axis) if isinstance(raw_axis, int) and not isinstance(raw_axis, bool) else 0
    zeros_id = _emit_ad_node(graph, "ZerosLike", [data_id], shape_meta=data_shape, prefix="gather_vjp")
    scatter_id = _emit_ad_node(
        graph,
        "ScatterElements",
        [zeros_id, idx_id, cotangent],
        attrs={"axis": axis_val, "reduction": "add"},
        shape_meta=data_shape,
        prefix="gather_vjp",
    )
    return _pad_unconnected(scatter_id, len(node.inputs))


def _make_index_jvp(op_type: str) -> typing.Callable[[LogicalGraph, LogicalNode, Sequence[str] | str], str]:
    """Create a linear forward-mode JVP rule for ``TakeAlongAxis``, ``Take``, or ``Gather``.

    Args:
        op_type (str): Target indexing operator name.

    Returns:
        typing.Callable[[LogicalGraph, LogicalNode, Sequence[str] | str], str]: Forward-mode JVP callable.
    """

    def _jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
        """Propagate data tangent through the indexing operation with primal indices.

        Args:
            graph (LogicalGraph): Target forward-mode graph.
            node (LogicalNode): Primal indexing node.
            tangents (Sequence[str] | str): Input tangents.

        Returns:
            str: Output tangent node ID.
        """
        t0 = _first_tangent(tangents)
        idx_id = node.inputs[1]
        return _emit_ad_node(
            graph,
            op_type,
            [t0, idx_id],
            attrs=dict(node.attributes or {}),
            shape_meta=node.shape_metadata,
            prefix="idx_jvp",
        )

    return _jvp


@register_vjp("TakeAlongAxis")
def take_along_axis_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``TakeAlongAxis`` via additive ``ScatterElements``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``TakeAlongAxis`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Adjoints for ``(arr, indices)``.
    """
    return _scatter_index_vjp(graph, node, cotangent)


@register_jvp("TakeAlongAxis")
def take_along_axis_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``TakeAlongAxis``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``TakeAlongAxis`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _make_index_jvp("TakeAlongAxis")(graph, node, tangents)


@register_vjp("Take")
def take_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Take`` via additive ``ScatterElements``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Take`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Adjoints for ``(params, indices)``.
    """
    return _scatter_index_vjp(graph, node, cotangent)


@register_jvp("Take")
def take_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``Take``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Take`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _make_index_jvp("Take")(graph, node, tangents)


@register_vjp("Gather")
def gather_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Gather`` via additive ``ScatterElements``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Gather`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Adjoints for ``(data, indices)``.
    """
    return _scatter_index_vjp(graph, node, cotangent)


@register_jvp("Gather")
def gather_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``Gather``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Gather`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _make_index_jvp("Gather")(graph, node, tangents)


def _broadcast_reduce_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reduce broadcasted axes of ``cotangent`` back to the primal input shape.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``BroadcastTo`` or ``BroadcastInDim`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Adjoint matching primal input arity.
    """
    inp_id = node.inputs[0]
    in_shape = _node_shape_meta(graph, inp_id)
    out_shape = _node_shape_meta(graph, node.id)
    reduced_axes: list[int] = []
    if in_shape and out_shape and len(out_shape) >= len(in_shape):
        lead = len(out_shape) - len(in_shape)
        reduced_axes.extend(range(lead))
        for idx, (d_in, d_out) in enumerate(zip(in_shape, out_shape[lead:])):
            if d_in == 1 and d_out != 1:
                reduced_axes.append(lead + idx)
    if reduced_axes:
        summed = _emit_ad_node(
            graph,
            "ReduceSum",
            [cotangent],
            attrs={"axes": reduced_axes, "keepdims": 0},
            shape_meta=in_shape,
            prefix="bcast_vjp",
        )
        grad_x = _emit_ad_node(
            graph,
            "Reshape",
            [summed],
            attrs={"shape": list(in_shape)},
            shape_meta=in_shape,
            prefix="bcast_vjp",
        )
    else:
        grad_x = _emit_ad_node(
            graph,
            "ReduceSum",
            [cotangent],
            attrs={"keepdims": 0},
            shape_meta=in_shape,
            prefix="bcast_vjp",
        )
    return _pad_unconnected(grad_x, len(node.inputs))


@register_vjp("BroadcastTo")
def broadcast_to_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``BroadcastTo``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``BroadcastTo`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoint(s).
    """
    return _broadcast_reduce_vjp(graph, node, cotangent)


@register_jvp("BroadcastTo")
def broadcast_to_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``BroadcastTo``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``BroadcastTo`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    t0 = _first_tangent(tangents)
    inps = [t0, *node.inputs[1:]]
    return _emit_ad_node(
        graph,
        "BroadcastTo",
        inps,
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="bcast_jvp",
    )


@register_vjp("BroadcastInDim")
def broadcast_in_dim_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``BroadcastInDim``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``BroadcastInDim`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoint(s).
    """
    return _broadcast_reduce_vjp(graph, node, cotangent)


@register_jvp("BroadcastInDim")
def broadcast_in_dim_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``BroadcastInDim``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``BroadcastInDim`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "BroadcastInDim",
        [t0],
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="bcast_jvp",
    )


def _repeat_or_tile_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Sum repeated/tiled cotangent blocks back to the original primal input shape.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Repeat`` or ``Tile`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Adjoint matching primal input arity.
    """
    inp_id = node.inputs[0]
    in_shape = _node_shape_meta(graph, inp_id)
    attrs = dict(node.attributes or {})
    raw_axis = attrs.get("axis")
    raw_rep = attrs.get("repeats")
    if (
        node.op_type == "Repeat"
        and in_shape
        and isinstance(raw_axis, int)
        and not isinstance(raw_axis, bool)
        and isinstance(raw_rep, int)
        and not isinstance(raw_rep, bool)
        and raw_rep > 0
    ):
        norm_ax = raw_axis if raw_axis >= 0 else raw_axis + len(in_shape)
        split_shape = [*in_shape[:norm_ax], in_shape[norm_ax], raw_rep, *in_shape[norm_ax + 1 :]]
        reshaped = _emit_ad_node(
            graph,
            "Reshape",
            [cotangent],
            attrs={"shape": split_shape},
            shape_meta=split_shape,
            prefix="rep_vjp",
        )
        grad_x = _emit_ad_node(
            graph,
            "ReduceSum",
            [reshaped],
            attrs={"axes": [norm_ax + 1], "keepdims": 0},
            shape_meta=in_shape,
            prefix="rep_vjp",
        )
        return _pad_unconnected(grad_x, len(node.inputs))

    reduced = _emit_ad_node(
        graph,
        "ReduceSum",
        [cotangent],
        attrs={"keepdims": 0},
        shape_meta=in_shape,
        prefix="tile_vjp",
    )
    grad_x = (
        _emit_ad_node(
            graph,
            "Reshape",
            [reduced],
            attrs={"shape": list(in_shape)},
            shape_meta=in_shape,
            prefix="tile_vjp",
        )
        if in_shape
        else reduced
    )
    return _pad_unconnected(grad_x, len(node.inputs))


@register_vjp("Repeat")
def repeat_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Repeat``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Repeat`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoint(s).
    """
    return _repeat_or_tile_vjp(graph, node, cotangent)


@register_jvp("Repeat")
def repeat_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``Repeat``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Repeat`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "Repeat",
        [t0, *node.inputs[1:]],
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="rep_jvp",
    )


@register_vjp("Tile")
def tile_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Tile``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Tile`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoint(s).
    """
    return _repeat_or_tile_vjp(graph, node, cotangent)


@register_jvp("Tile")
def tile_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``Tile``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Tile`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "Tile",
        [t0, *node.inputs[1:]],
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="tile_jvp",
    )


@register_vjp("Tril")
def tril_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for lower-triangular masking ``Tril`` (self-adjoint projection).

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Tril`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Projected cotangent tuple.
    """
    grad_x = _emit_ad_node(
        graph,
        "Tril",
        [cotangent],
        attrs=dict(node.attributes or {}),
        shape_meta=_node_shape_meta(graph, node.inputs[0]),
        prefix="tril_vjp",
    )
    return _pad_unconnected(grad_x, len(node.inputs))


@register_jvp("Tril")
def tril_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for lower-triangular masking ``Tril``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Tril`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Projected tangent node ID.
    """
    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "Tril",
        [t0],
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="tril_jvp",
    )


@register_vjp("Triu")
def triu_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for upper-triangular masking ``Triu`` (self-adjoint projection).

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Triu`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Projected cotangent tuple.
    """
    grad_x = _emit_ad_node(
        graph,
        "Triu",
        [cotangent],
        attrs=dict(node.attributes or {}),
        shape_meta=_node_shape_meta(graph, node.inputs[0]),
        prefix="triu_vjp",
    )
    return _pad_unconnected(grad_x, len(node.inputs))


@register_jvp("Triu")
def triu_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for upper-triangular masking ``Triu``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Triu`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Projected tangent node ID.
    """
    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "Triu",
        [t0],
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="triu_jvp",
    )


@register_vjp("Split")
def split_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Split`` via ``Concat`` along the split axis.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Split`` node.
        cotangent (str): Upstream cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Concatenated input adjoint matching primal arity.
    """
    axis_val = (node.attributes or {}).get("axis", 0)
    concat_id = _emit_ad_node(
        graph,
        "Concat",
        [cotangent],
        attrs={"axis": axis_val},
        shape_meta=_node_shape_meta(graph, node.inputs[0]),
        prefix="split_vjp",
    )
    return _pad_unconnected(concat_id, len(node.inputs))


@register_jvp("Split")
def split_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``Split``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Split`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Split tangent node ID.
    """
    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "Split",
        [t0, *node.inputs[1:]],
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="split_jvp",
    )


@register_vjp("Unsqueeze")
def unsqueeze_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Unsqueeze`` via ``Squeeze`` over the inserted axes.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Unsqueeze`` node.
        cotangent (str): Upstream cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Squeezed input adjoint matching primal arity.
    """
    axes_val = (node.attributes or {}).get("axes", [0])
    squeezed = _emit_ad_node(
        graph,
        "Squeeze",
        [cotangent],
        attrs={"axes": axes_val},
        shape_meta=_node_shape_meta(graph, node.inputs[0]),
        prefix="unsq_vjp",
    )
    return _pad_unconnected(squeezed, len(node.inputs))


@register_jvp("Unsqueeze")
def unsqueeze_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``Unsqueeze``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Unsqueeze`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Unsqueezed tangent node ID.
    """
    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "Unsqueeze",
        [t0, *node.inputs[1:]],
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="unsq_jvp",
    )


@register_vjp("Squeeze")
def squeeze_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Squeeze`` forwarding squeezed ``axes`` to ``Unsqueeze``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Squeeze`` node.
        cotangent (str): Upstream cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Unsqueezed input adjoint matching primal arity.
    """
    attrs = dict(node.attributes or {})
    axes_val = attrs.get("axes", attrs.get("axis", [0]))
    expanded = _emit_ad_node(
        graph,
        "Unsqueeze",
        [cotangent],
        attrs={"axes": axes_val},
        shape_meta=_node_shape_meta(graph, node.inputs[0]),
        prefix="sq_vjp",
    )
    return _pad_unconnected(expanded, len(node.inputs))


@register_vjp("Slice")
def slice_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Slice`` via ``IndexPut(ZerosLike(x), cotangent, **attrs)``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Slice`` node.
        cotangent (str): Upstream cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Scattered slice input adjoint matching primal arity.
    """
    inp_id = node.inputs[0]
    inp_shape = _node_shape_meta(graph, inp_id)
    zeros_id = _emit_ad_node(graph, "ZerosLike", [inp_id], shape_meta=inp_shape, prefix="slice_vjp")
    put_id = _emit_ad_node(
        graph,
        "IndexPut",
        [zeros_id, cotangent],
        attrs=dict(node.attributes or {}),
        shape_meta=inp_shape,
        prefix="slice_vjp",
    )
    return _pad_unconnected(put_id, len(node.inputs))


__all__ = [
    "broadcast_in_dim_jvp",
    "broadcast_in_dim_vjp",
    "broadcast_to_jvp",
    "broadcast_to_vjp",
    "gather_jvp",
    "gather_vjp",
    "reduce_window_jvp",
    "reduce_window_vjp",
    "repeat_jvp",
    "repeat_vjp",
    "slice_vjp",
    "split_jvp",
    "split_vjp",
    "squeeze_vjp",
    "take_along_axis_jvp",
    "take_along_axis_vjp",
    "take_jvp",
    "take_vjp",
    "tile_jvp",
    "tile_vjp",
    "tril_jvp",
    "tril_vjp",
    "triu_jvp",
    "triu_vjp",
    "unsqueeze_jvp",
    "unsqueeze_vjp",
]
