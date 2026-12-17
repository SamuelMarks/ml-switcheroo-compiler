"""Pre- and post-autodiff IR canonicalization, shape propagation, and cotangent unbroadcasting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
    ALLOWED_STRUCTURAL_BOUNDARY_ATTRS,
    AttributeValue,
    DimensionType,
    LogicalGraph,
    LogicalNode,
    Ok,
    ShapeMetadataType,
    TensorShape,
    canonicalize_common_op_alias,
    is_non_bool_int,
    resolve_canonical_op_domain,
)

from ml_switcheroo_compiler.core.errors import CompilationError
from ml_switcheroo_compiler.core.utils.graph_utils import topological_sort
from ml_switcheroo_compiler.ir.core import clone_logical_node

_BINARY_BCAST_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Max",
        "Min",
        "Pow",
        "Greater",
        "Less",
        "Equal",
        "LessOrEqual",
        "GreaterOrEqual",
    }
)


def _extract_concrete_int_shape(
    raw_shape: ShapeMetadataType | TensorShape | Sequence[DimensionType] | None,
) -> tuple[int, ...]:
    """Extract an all-concrete integer shape tuple when every dimension is a non-boolean ``int``.

    Args:
        raw_shape (ShapeMetadataType | TensorShape | Sequence[DimensionType] | None): Candidate shape metadata.

    Returns:
        tuple[int, ...]: Concrete integer tuple, or ``()`` when symbolic or missing.
    """
    if isinstance(raw_shape, Sequence) and not isinstance(raw_shape, (str, bytes)):
        dims = [int(d) for d in raw_shape if is_non_bool_int(d)]
        if len(dims) == len(raw_shape):
            return tuple(dims)
    return ()


def _shape_product(dims: Sequence[int]) -> int:
    """Compute the integer element product of ``dims`` (``1`` for scalar ``()``).

    Args:
        dims (Sequence[int]): Concrete non-negative integer dimensions.

    Returns:
        int: Product of all dimensions.
    """
    prod = 1
    for dim in dims:
        prod *= dim
    return prod


def _broadcast_two_shapes(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> tuple[int, ...]:
    """Compute NumPy-style broadcasted shape for two concrete integer shapes.

    Args:
        lhs (tuple[int, ...]): Left operand concrete shape.
        rhs (tuple[int, ...]): Right operand concrete shape.

    Returns:
        tuple[int, ...]: Broadcasted concrete shape tuple.
    """
    rank = max(len(lhs), len(rhs))
    pad_l = (1,) * (rank - len(lhs)) + lhs
    pad_r = (1,) * (rank - len(rhs)) + rhs
    return tuple(max(dl, dr) for dl, dr in zip(pad_l, pad_r))


def _lookup_primal_shape(graph: LogicalGraph, ref_id: str) -> tuple[int, ...]:
    """Resolve concrete shape for ``ref_id`` from ``graph.nodes`` or ``graph.input_specs``.

    Args:
        graph (LogicalGraph): Graph containing ``ref_id``.
        ref_id (str): Node or input SSA reference.

    Returns:
        tuple[int, ...]: Concrete shape tuple or ``()``.
    """
    base = ref_id.split(":")[0]
    node = graph.nodes.get(base)
    if node is not None:
        return _extract_concrete_int_shape(node.shape_metadata)
    spec = graph.input_specs.get(base)
    if spec is not None:
        return _extract_concrete_int_shape(spec.shape)
    return ()


def _parse_axis_ints(raw_ax: AttributeValue) -> list[int]:
    """Normalize an integer or sequence axis attribute into a concrete ``list[int]``.

    Args:
        raw_ax (AttributeValue): Integer or sequence axis attribute.

    Returns:
        list[int]: Extracted integer axis indices.
    """
    if isinstance(raw_ax, (list, tuple)):
        return [int(a) for a in raw_ax if is_non_bool_int(a)]
    if is_non_bool_int(raw_ax):
        return [int(raw_ax)]
    return []


def _clone_ad_graph(graph: LogicalGraph) -> LogicalGraph:
    """Clone ``graph`` preserving ``inputs``, ``outputs``, ``input_specs``, and subgraph attributes safely.

    Args:
        graph (LogicalGraph): Source computation graph.

    Returns:
        LogicalGraph: Cloned ``LogicalGraph`` safe for ``CustomVJP`` and ``Checkpoint`` subgraphs.
    """
    cloned = LogicalGraph(
        name=graph.name,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        input_specs=dict(graph.input_specs),
        initializers=dict(graph.initializers),
        attributes=dict(graph.attributes),
        metadata=dict(graph.metadata),
        mesh=graph.mesh,
        pipeline_topology=graph.pipeline_topology,
        loop_options=graph.loop_options,
    )
    for nid, node in graph.nodes.items():
        cloned.nodes[nid] = clone_logical_node(node)
    return cloned


def _normalize_single_primal_node(node: LogicalNode) -> None:
    """Normalize ``Permute``, variadic ``Max``/``Min``, and 2-input ``Reshape`` in place on ``node``.

    Args:
        node (LogicalNode): Primal node being normalized before reverse-mode AD.
    """
    if node.op_type == "Permute":
        raw_dims = node.attributes.get("dims", node.attributes.get("perm", []))
        perm_vals = _parse_axis_ints(raw_dims)
        node.op_type = "Transpose"
        node.domain = "ai.onnx"
        node.attributes = {"perm": perm_vals} if perm_vals else {}
    elif node.op_type == "Max" and len(node.inputs) == 2:
        node.op_type = "Maximum"
    elif node.op_type == "Min" and len(node.inputs) == 2:
        node.op_type = "Minimum"
    elif node.op_type == "Reshape" and len(node.inputs) == 2:
        nshape = _extract_concrete_int_shape(node.shape_metadata)
        if len(nshape) > 0:
            node.inputs = [node.inputs[0]]
            if "shape" not in node.attributes:
                node.attributes = {**node.attributes, "shape": list(nshape)}


def normalize_primal_for_autodiff(graph: LogicalGraph) -> LogicalGraph:
    """Normalize frontend primal graph constructs on a clone prior to reverse-mode differentiation.

    Prunes dead ``domain == 'chex'`` diagnostic nodes, rewrites ``Permute`` to ``Transpose``,
    disambiguates 2-operand ``Max``/``Min`` to ``Maximum``/``Minimum``, and attaches concrete
    ``shape`` attributes to 2-input ``Reshape(data, shape_const)`` nodes.

    Args:
        graph (LogicalGraph): Primal forward ``LogicalGraph``.

    Returns:
        LogicalGraph: Normalized primal ``LogicalGraph`` copy ready for ``_backward_pass``.
    """
    cloned = _clone_ad_graph(graph)
    consumed: set[str] = set(cloned.outputs)
    for node in cloned.nodes.values():
        if node.domain != "chex":
            for inp in node.inputs:
                consumed.add(inp.split(":")[0])

    for nid, node in list(cloned.nodes.items()):
        if node.domain == "chex" and nid not in consumed:
            del cloned.nodes[nid]
        else:
            _normalize_single_primal_node(node)
    return cloned


def _lower_broadcast_reduce_nodes(graph: LogicalGraph) -> None:
    """Lower synthetic ``BroadcastReduce(cotangent, primal_ref)`` nodes into ONNX ``ReduceSum``.

    Args:
        graph (LogicalGraph): Mutable differentiated graph modified in place.
    """
    remap: dict[str, str] = {}
    for nid, node in list(graph.nodes.items()):
        if node.op_type != "BroadcastReduce" or len(node.inputs) < 2:
            continue
        grad_ref = remap.get(node.inputs[0], node.inputs[0])
        primal_ref = remap.get(node.inputs[1], node.inputs[1])
        primal_shape = _lookup_primal_shape(graph, primal_ref)
        grad_shape = _lookup_primal_shape(graph, grad_ref)
        if len(primal_shape) == 0:
            node.op_type = "ReduceSum"
            node.domain = "ai.onnx"
            node.inputs = [grad_ref]
            node.attributes = {"keepdims": 0}
        elif len(grad_shape) == 0 or primal_shape == grad_shape:
            remap[nid] = grad_ref
            for out_name in node.outputs:
                remap[out_name] = grad_ref
            del graph.nodes[nid]
        else:
            lead = max(0, len(grad_shape) - len(primal_shape))
            red_axes = [
                ax
                for ax in range(len(grad_shape))
                if ax < lead or (primal_shape[ax - lead] == 1 and grad_shape[ax] > 1)
            ]
            node.op_type = "ReduceSum"
            node.domain = "ai.onnx"
            node.inputs = [grad_ref]
            node.attributes = {"axes": red_axes, "keepdims": 0}

    if remap:
        for node in graph.nodes.values():
            node.inputs = [remap.get(inp, inp) for inp in node.inputs]
        graph.outputs = [remap.get(out, out) for out in graph.outputs]


def _lower_broadcast_like_nodes(graph: LogicalGraph) -> None:
    """Lower synthetic ``BroadcastLike(val_ref, like_ref)`` nodes into grounded ONNX ``Mul + Add``.

    Args:
        graph (LogicalGraph): Mutable differentiated graph modified in place.
    """
    rebuilt: dict[str, LogicalNode] = {}
    blike_idx = 0
    for nid, node in graph.nodes.items():
        if node.op_type != "BroadcastLike" or len(node.inputs) < 2:
            rebuilt[nid] = node
            continue
        val_ref, like_ref = node.inputs[0], node.inputs[1]
        like_shape = _lookup_primal_shape(graph, like_ref)
        out_meta = like_shape if len(like_shape) > 0 else node.shape_metadata
        zero_id = f"bcast_zero_{blike_idx}"
        mask_id = f"bcast_mask_{blike_idx}"
        blike_idx += 1
        rebuilt[zero_id] = LogicalNode(
            id=zero_id,
            op_type="Constant",
            domain="ai.onnx",
            inputs=[],
            outputs=[zero_id],
            attributes={"value": 0.0},
            shape_metadata=(),
        )
        rebuilt[mask_id] = LogicalNode(
            id=mask_id,
            op_type="Mul",
            domain="ai.onnx",
            inputs=[like_ref, zero_id],
            outputs=[mask_id],
            shape_metadata=out_meta,
        )
        rebuilt[nid] = LogicalNode(
            id=nid,
            op_type="Add",
            domain="ai.onnx",
            inputs=[val_ref, mask_id],
            outputs=list(node.outputs) or [nid],
            shape_metadata=out_meta,
        )
    graph.nodes.clear()
    graph.nodes.update(rebuilt)


def _canonicalize_node_mnemonic_and_domain(node: LogicalNode) -> None:
    """Normalize a backward node's operator mnemonic, canonical domain, and boundary attributes.

    Args:
        node (LogicalNode): Node mutated in place.
    """
    if node.op_type in ("Input", "Output"):
        node.domain = "ai.onnx"
        node.attributes = {k: v for k, v in node.attributes.items() if k in ALLOWED_STRUCTURAL_BOUNDARY_ATTRS}
        return
    canon_op = canonicalize_common_op_alias(node.op_type)
    if canon_op != node.op_type:
        node.op_type = canon_op
    resolved = resolve_canonical_op_domain(node.op_type)
    if isinstance(resolved, Ok):
        node.domain = str(resolved.value[0])
    if node.op_type == "Reshape":
        r_meta = _extract_concrete_int_shape(node.shape_metadata)
        if len(r_meta) > 0:
            node.attributes = {**node.attributes, "shape": list(r_meta)}


def _compute_unbroadcast_kept_axes(src_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> set[int]:
    """Identify source axes preserved when summing ``src_shape`` down to ``target_shape``.

    Args:
        src_shape (tuple[int, ...]): Broadcasted cotangent shape.
        target_shape (tuple[int, ...]): Primal operand target shape.

    Returns:
        set[int]: Indices of ``src_shape`` axes retained before final reshape.
    """
    kept_src_axes: list[int] = []
    search_end = len(src_shape)
    for tgt_dim in reversed(target_shape):
        if tgt_dim == 1:
            continue
        for cand in range(search_end - 1, -1, -1):
            if src_shape[cand] == tgt_dim:
                kept_src_axes.append(cand)
                search_end = cand
                break
    kept_set = set(kept_src_axes)
    tgt_elems = _shape_product(target_shape)
    kept_elems = _shape_product([src_shape[ax] for ax in kept_set])
    if kept_elems != tgt_elems:
        suffix_prod = 1
        for ax in range(len(src_shape) - 1, -1, -1):
            suffix_prod *= src_shape[ax]
            if suffix_prod == tgt_elems:
                return set(range(ax, len(src_shape)))
    return kept_set


def _emit_unbroadcast_to_target_shape(
    out_nodes: dict[str, LogicalNode],
    src_ref: str,
    src_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
    tag: str,
) -> str:
    """Emit ONNX ``ReduceSum`` + ``Reshape`` unbroadcasting ``src_ref`` to ``target_shape``.

    Args:
        out_nodes (dict[str, LogicalNode]): Ordered destination node dictionary.
        src_ref (str): Broadcasted cotangent SSA reference.
        src_shape (tuple[int, ...]): Concrete shape of ``src_ref``.
        target_shape (tuple[int, ...]): Desired concrete target shape.
        tag (str): Unique suffix for emitted node IDs.

    Returns:
        str: SSA node ID holding a tensor of ``target_shape``.
    """
    if len(src_shape) == 0 or src_shape == target_shape:
        return src_ref
    if _shape_product(src_shape) == _shape_product(target_shape):
        r_id = f"unbcast_reshape_{tag}"
        out_nodes[r_id] = LogicalNode(
            id=r_id,
            op_type="Reshape",
            domain="ai.onnx",
            inputs=[src_ref],
            outputs=[r_id],
            attributes={"shape": list(target_shape)},
            shape_metadata=target_shape,
        )
        return r_id

    kept_set = _compute_unbroadcast_kept_axes(src_shape, target_shape)
    red_axes = [ax for ax in range(len(src_shape)) if ax not in kept_set]
    cur_ref = src_ref
    reduced_shape = src_shape
    if red_axes:
        red_id = f"unbcast_sum_{tag}"
        reduced_shape = tuple(src_shape[ax] for ax in range(len(src_shape)) if ax in kept_set)
        out_nodes[red_id] = LogicalNode(
            id=red_id,
            op_type="ReduceSum",
            domain="ai.onnx",
            inputs=[cur_ref],
            outputs=[red_id],
            attributes={"axes": red_axes, "keepdims": 0},
            shape_metadata=reduced_shape,
        )
        cur_ref = red_id
    if reduced_shape != target_shape:
        rs_id = f"unbcast_shape_{tag}"
        out_nodes[rs_id] = LogicalNode(
            id=rs_id,
            op_type="Reshape",
            domain="ai.onnx",
            inputs=[cur_ref],
            outputs=[rs_id],
            attributes={"shape": list(target_shape)},
            shape_metadata=target_shape,
        )
        cur_ref = rs_id
    return cur_ref


def _infer_squeeze_or_unsqueeze_shape(node: LogicalNode, s0: tuple[int, ...]) -> tuple[int, ...]:
    """Infer concrete output shape for ``Squeeze`` or ``Unsqueeze`` from operand shape ``s0``.

    Args:
        node (LogicalNode): ``Squeeze`` or ``Unsqueeze`` node.
        s0 (tuple[int, ...]): Input operand concrete shape.

    Returns:
        tuple[int, ...]: Inferred concrete output shape.
    """
    raw_ax = node.attributes.get("axes", node.attributes.get("axis"))
    ax_ints = _parse_axis_ints(raw_ax)
    if node.op_type == "Squeeze":
        if not ax_ints:
            return tuple(d for d in s0 if d != 1)
        drop = {(a if a >= 0 else len(s0) + a) for a in ax_ints}
        return tuple(d for idx, d in enumerate(s0) if idx not in drop)
    new_rank = len(s0) + len(ax_ints)
    norm_set = {(a if a >= 0 else new_rank + a) for a in ax_ints}
    out_dims: list[int] = []
    src_cur = 0
    for idx in range(new_rank):
        if idx in norm_set:
            out_dims.append(1)
        elif src_cur < len(s0):
            out_dims.append(s0[src_cur])
            src_cur += 1
    return tuple(out_dims)


def _infer_reduce_sum_shape(node: LogicalNode, s0: tuple[int, ...]) -> tuple[int, ...]:
    """Infer concrete output shape for ``ReduceSum`` from operand shape ``s0``.

    Args:
        node (LogicalNode): ``ReduceSum`` node.
        s0 (tuple[int, ...]): Input operand concrete shape.

    Returns:
        tuple[int, ...]: Reduced concrete output shape.
    """
    raw_ax = node.attributes.get("axes", node.attributes.get("axis"))
    keep = bool(node.attributes.get("keepdims", 0))
    if raw_ax is None:
        return tuple(1 for _ in s0) if keep else ()
    norm_red = {(a if a >= 0 else len(s0) + a) for a in _parse_axis_ints(raw_ax)}
    if keep:
        return tuple(1 if idx in norm_red else d for idx, d in enumerate(s0))
    return tuple(d for idx, d in enumerate(s0) if idx not in norm_red)


def _infer_bwd_axis_or_reduction_shape(node: LogicalNode, s0: tuple[int, ...]) -> tuple[int, ...] | None:
    """Infer output shape for ``Transpose``, ``Squeeze``, ``Unsqueeze``, or ``ReduceSum`` nodes.

    Args:
        node (LogicalNode): Backward node under inspection.
        s0 (tuple[int, ...]): Concrete shape of primary input ``node.inputs[0]``.

    Returns:
        tuple[int, ...] | None: Inferred concrete shape if matched, else ``None``.
    """
    op = node.op_type
    if op == "Transpose" and len(s0) > 0:
        perm = _parse_axis_ints(node.attributes.get("perm"))
        return tuple(s0[p] for p in perm) if len(perm) == len(s0) else tuple(reversed(s0))
    if op in ("Squeeze", "Unsqueeze"):
        return _infer_squeeze_or_unsqueeze_shape(node, s0)
    if op == "ReduceSum":
        return _infer_reduce_sum_shape(node, s0)
    return None


def _infer_bwd_node_shape(
    node: LogicalNode,
    known: Mapping[str, tuple[int, ...]],
) -> tuple[int, ...]:
    """Infer concrete output shape of a backward ``LogicalNode`` from ``known`` shapes.

    Args:
        node (LogicalNode): Backward node under inspection.
        known (Mapping[str, tuple[int, ...]]): Known concrete SSA tensor shapes.

    Returns:
        tuple[int, ...]: Inferred concrete output shape.
    """
    meta = _extract_concrete_int_shape(node.shape_metadata)
    in_shapes = [known.get(inp.split(":")[0], ()) for inp in node.inputs]
    op = node.op_type
    if op in ("ZerosLike", "IndexPut", "Cast", "Identity") and in_shapes:
        return in_shapes[0] or meta
    if op == "Reshape":
        parsed_s = _parse_axis_ints(node.attributes.get("shape"))
        return tuple(parsed_s) if parsed_s else meta
    if op == "MatMul" and len(in_shapes) == 2 and len(in_shapes[0]) >= 2 and len(in_shapes[1]) >= 2:
        sa, sb = in_shapes[0], in_shapes[1]
        return (*_broadcast_two_shapes(sa[:-2], sb[:-2]), sa[-2], sb[-1])
    if op in _BINARY_BCAST_OPS and len(in_shapes) >= 2:
        return _broadcast_two_shapes(in_shapes[0], in_shapes[1])
    if in_shapes:
        ax_res = _infer_bwd_axis_or_reduction_shape(node, in_shapes[0])
        if ax_res is not None:
            return ax_res
    return meta or (in_shapes[0] if in_shapes else ())


def _compute_expected_index_put_slice_shape(
    base_shape: tuple[int, ...],
    attrs: Mapping[str, AttributeValue],
) -> tuple[int, ...]:
    """Compute expected update slice shape for an ``IndexPut`` carrying ONNX ``Slice`` attributes.

    Args:
        base_shape (tuple[int, ...]): Target base tensor shape.
        attrs (Mapping[str, AttributeValue]): ``IndexPut`` attributes (``starts``, ``ends``, ``axes``).

    Returns:
        tuple[int, ...]: Expected concrete shape of the sliced region.
    """
    slice_dims = list(base_shape)
    axes = _parse_axis_ints(attrs.get("axes"))
    starts = _parse_axis_ints(attrs.get("starts"))
    ends = _parse_axis_ints(attrs.get("ends"))
    for ax_v, st_v, en_v in zip(axes, starts, ends):
        n_ax = ax_v if ax_v >= 0 else len(slice_dims) + ax_v
        if 0 <= n_ax < len(slice_dims):
            dim_len = slice_dims[n_ax]
            e_st = max(0, st_v if st_v >= 0 else dim_len + st_v)
            e_en = min(dim_len, en_v if en_v >= 0 else dim_len + en_v)
            slice_dims[n_ax] = max(1, e_en - e_st)
    return tuple(slice_dims)


def _repair_bwd_node_shapes(
    node: LogicalNode,
    final_nodes: dict[str, LogicalNode],
    known_shapes: dict[str, tuple[int, ...]],
    matmul_operands: set[str],
    counter: int,
) -> int:
    """Repair batched ``MatMul`` ``Transpose`` ``perm`` and unbroadcast ``Reshape``/``IndexPut`` inputs.

    Args:
        node (LogicalNode): Current topologically visited backward node.
        final_nodes (dict[str, LogicalNode]): Accumulating output node map.
        known_shapes (dict[str, tuple[int, ...]]): Known concrete SSA tensor shapes.
        matmul_operands (set[str]): Node IDs feeding ``MatMul`` inputs.
        counter (int): Monotonic helper-node counter.

    Returns:
        int: Updated helper-node counter.
    """
    if node.op_type == "Transpose" and len(node.inputs) == 1:
        in_s = known_shapes.get(node.inputs[0].split(":")[0], ())
        perm = _parse_axis_ints(node.attributes.get("perm"))
        if not perm and node.id in matmul_operands and len(in_s) >= 3:
            rk = len(in_s)
            node.attributes = {**node.attributes, "perm": [*range(rk - 2), rk - 1, rk - 2]}
        elif 0 < len(perm) < len(in_s):
            tgt_tp_s = in_s[len(in_s) - len(perm) :]
            counter += 1
            red_ref = _emit_unbroadcast_to_target_shape(final_nodes, node.inputs[0], in_s, tgt_tp_s, f"tp_{counter}")
            known_shapes[red_ref] = tgt_tp_s
            node.inputs = [red_ref]
    elif node.op_type == "Reshape" and len(node.inputs) == 1:
        tgt_s = _extract_concrete_int_shape(node.shape_metadata)
        in_s = known_shapes.get(node.inputs[0].split(":")[0], ())
        if len(tgt_s) > 0 and len(in_s) > 0 and _shape_product(in_s) > _shape_product(tgt_s):
            counter += 1
            red_ref = _emit_unbroadcast_to_target_shape(final_nodes, node.inputs[0], in_s, tgt_s, f"r_{counter}")
            known_shapes[red_ref] = tgt_s
            node.inputs = [red_ref]
            node.attributes = {**node.attributes, "shape": list(tgt_s)}
    elif node.op_type == "IndexPut" and len(node.inputs) >= 2 and "starts" in node.attributes:
        z_ref, c_ref = node.inputs[0], node.inputs[1]
        base_s = known_shapes.get(z_ref.split(":")[0], _extract_concrete_int_shape(node.shape_metadata))
        c_s = known_shapes.get(c_ref.split(":")[0], ())
        if len(base_s) > 0 and len(c_s) > 0:
            target_slice_s = _compute_expected_index_put_slice_shape(base_s, node.attributes)
            if c_s != target_slice_s:
                counter += 1
                c_ref = _emit_unbroadcast_to_target_shape(final_nodes, c_ref, c_s, target_slice_s, f"ip_{counter}")
                known_shapes[c_ref] = target_slice_s
                node.inputs = [z_ref, c_ref]
            node.shape_metadata = base_s
    return counter


def _align_bwd_outputs_to_wrt_shapes(
    cloned: LogicalGraph,
    wrt_ids: Sequence[str],
    final_nodes: dict[str, LogicalNode],
    known_shapes: dict[str, tuple[int, ...]],
    counter: int,
) -> None:
    """Align final ``cloned.outputs`` cotangents to their declared ``wrt_ids`` primal shapes.

    Args:
        cloned (LogicalGraph): Differentiated graph whose ``outputs`` are updated in place.
        wrt_ids (Sequence[str]): Ordered primal parameter IDs.
        final_nodes (dict[str, LogicalNode]): Mutable output node dictionary.
        known_shapes (dict[str, tuple[int, ...]]): Known concrete SSA shapes.
        counter (int): Monotonic helper-node counter.
    """
    if len(wrt_ids) != len(cloned.outputs):
        return
    aligned_outputs: list[str] = []
    for idx, (wrt_id, out_ref) in enumerate(zip(wrt_ids, cloned.outputs)):
        wrt_s = known_shapes.get(wrt_id, ())
        out_s = known_shapes.get(out_ref.split(":")[0], ())
        if len(wrt_s) > 0 and len(out_s) > 0 and out_s != wrt_s:
            counter += 1
            aligned_ref = _emit_unbroadcast_to_target_shape(final_nodes, out_ref, out_s, wrt_s, f"out_{idx}_{counter}")
            known_shapes[aligned_ref] = wrt_s
            aligned_outputs.append(aligned_ref)
        else:
            aligned_outputs.append(out_ref)
    cloned.outputs = aligned_outputs


def canonicalize_post_autodiff_graph(
    graph: LogicalGraph,
    wrt_ids: Sequence[str] = (),
) -> LogicalGraph:
    """Canonicalize post-autodiff op mnemonics, domains, batched ``MatMul`` transposes, and unbroadcasting.

    Args:
        graph (LogicalGraph): Raw reverse-mode ``LogicalGraph`` emitted by ``_backward_pass``.
        wrt_ids (Sequence[str]): Ordered primal ``wrt`` identifiers corresponding to ``graph.outputs``.

    Returns:
        LogicalGraph: Grounded, shape-consistent ``LogicalGraph``.
    """
    cloned = _clone_ad_graph(graph)
    _lower_broadcast_reduce_nodes(cloned)
    _lower_broadcast_like_nodes(cloned)
    for node in cloned.nodes.values():
        _canonicalize_node_mnemonic_and_domain(node)

    try:
        ordered_list = topological_sort(cloned)
    except CompilationError:
        return cloned
    known_shapes: dict[str, tuple[int, ...]] = {
        inp_id: _extract_concrete_int_shape(spec.shape) for inp_id, spec in cloned.input_specs.items()
    }
    for nid, node in cloned.nodes.items():
        if node.op_type == "Input":
            in_meta = _extract_concrete_int_shape(node.shape_metadata)
            if len(in_meta) > 0:
                known_shapes[nid] = in_meta

    final_nodes: dict[str, LogicalNode] = {}
    counter = 0
    matmul_operands: set[str] = {
        inp.split(":")[0] for cand in cloned.nodes.values() if cand.op_type == "MatMul" for inp in cand.inputs
    }
    for orig_node in ordered_list:
        node = cloned.nodes.get(orig_node.id, orig_node)
        counter = _repair_bwd_node_shapes(node, final_nodes, known_shapes, matmul_operands, counter)
        final_nodes[node.id] = node
        inferred_s = _infer_bwd_node_shape(node, known_shapes)
        if len(inferred_s) > 0:
            known_shapes[node.id] = inferred_s
            for out_name in node.outputs:
                known_shapes[out_name] = inferred_s

    _align_bwd_outputs_to_wrt_shapes(cloned, wrt_ids, final_nodes, known_shapes, counter)
    cloned.nodes.clear()
    cloned.nodes.update(final_nodes)
    return cloned


__all__ = [
    "canonicalize_post_autodiff_graph",
    "normalize_primal_for_autodiff",
]
