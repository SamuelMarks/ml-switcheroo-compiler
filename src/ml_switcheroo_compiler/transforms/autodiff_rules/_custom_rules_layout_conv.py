"""Canonical built-in VJP rules for Transpose, Permute, Cast, Concat, ConstantOfShape, and ConvGeneralDilated."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import AttributeValue, DType, LogicalGraph, LogicalNode, is_non_bool_int

from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_shape_window import _emit_ad_node
from ml_switcheroo_compiler.transforms.autodiff_rules.common import UnconnectedGradients
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import register_vjp

_ONNX_FLOAT_DTYPE_CODES: Mapping[str, int] = {
    "float32": 1,
    "float16": 10,
    "float64": 11,
    "bfloat16": 16,
}


def _extract_concrete_shape(graph: LogicalGraph, ref_id: str) -> tuple[int, ...]:
    """Resolve concrete integer dimensions for ``ref_id`` from ``graph.nodes`` or ``graph.input_specs``.

    Args:
        graph (LogicalGraph): Computation graph containing ``ref_id``.
        ref_id (str): Node or graph input SSA identifier.

    Returns:
        tuple[int, ...]: Concrete positive/non-negative integer shape, or ``()`` when unknown.
    """
    base = ref_id.split(":")[0]
    node = graph.nodes.get(base)
    if node is not None and node.shape_metadata is not None:
        dims = [int(d) for d in node.shape_metadata if is_non_bool_int(d)]
        if len(dims) == len(node.shape_metadata):
            return tuple(dims)
    spec = graph.input_specs.get(base)
    if spec is not None:
        dims_spec = [int(d) for d in spec.shape if is_non_bool_int(d)]
        if len(dims_spec) == len(spec.shape):
            return tuple(dims_spec)
    return ()


def _extract_dtype_name(graph: LogicalGraph, ref_id: str) -> str | None:
    """Resolve lowercase dtype name for ``ref_id`` from ``graph.nodes`` or ``graph.input_specs``.

    Args:
        graph (LogicalGraph): Computation graph containing ``ref_id``.
        ref_id (str): Node or graph input SSA identifier.

    Returns:
        str | None: Normalized lowercase dtype string (e.g. ``'float32'``, ``'int32'``) or ``None``.
    """
    base = ref_id.split(":")[0]
    node = graph.nodes.get(base)
    raw_dt: DType | str | AttributeValue | None = None
    if node is not None:
        raw_dt = node.dtype if node.dtype is not None else node.attributes.get("dtype")
    if raw_dt is None:
        spec = graph.input_specs.get(base)
        if spec is not None:
            raw_dt = spec.dtype
    if isinstance(raw_dt, DType):
        return raw_dt.value.lower()
    if isinstance(raw_dt, str) and raw_dt:
        return raw_dt.strip().lower()
    return None


def _invert_permutation(perm: Sequence[int]) -> list[int]:
    """Compute the inverse axis permutation ``inv`` such that ``inv[perm[i]] == i``.

    Args:
        perm (Sequence[int]): Forward 0-indexed axis permutation.

    Returns:
        list[int]: Inverse 0-indexed axis permutation.
    """
    inv = [0 for _ in perm]
    for idx, axis in enumerate(perm):
        if 0 <= axis < len(inv):
            inv[axis] = idx
    return inv


def _parse_int_list(raw: AttributeValue) -> list[int] | None:
    """Extract an all-integer list from ``raw`` when ``raw`` is a non-empty sequence of non-bool ints.

    Args:
        raw (AttributeValue): Candidate attribute value.

    Returns:
        list[int] | None: Concrete integer list or ``None``.
    """
    if isinstance(raw, (list, tuple)) and len(raw) > 0:
        vals = [int(v) for v in raw if is_non_bool_int(v)]
        if len(vals) == len(raw):
            return vals
    return None


def _conv_layout_to_perm(raw_spec: AttributeValue, canonical: str) -> list[int]:
    """Convert a ``ConvGeneralDilated`` layout specification (e.g. ``'NHWC'``) into a 4-D permutation.

    Args:
        raw_spec (AttributeValue): String layout code or 4-element axis index sequence.
        canonical (str): Target canonical layout string (``'NCHW'`` or ``'OIHW'``).

    Returns:
        list[int]: 4-element axis permutation mapping ``raw_spec`` into ``canonical``.
    """
    if isinstance(raw_spec, str) and len(raw_spec) == len(canonical):
        upper = raw_spec.upper()
        if all(ch in upper for ch in canonical):
            return [upper.index(ch) for ch in canonical]
    parsed = _parse_int_list(raw_spec)
    if parsed is not None and len(parsed) == 4:
        return parsed
    return [0, 1, 2, 3]


def _resolve_conv_dim_perms(
    attrs: Mapping[str, AttributeValue],
) -> tuple[list[int], list[int], list[int]]:
    """Extract ``(lhs_perm, rhs_perm, out_perm)`` mapping 4-D conv tensors into ``NCHW``/``OIHW``.

    Args:
        attrs (Mapping[str, AttributeValue]): Primal ``ConvGeneralDilated`` node attributes.

    Returns:
        tuple[list[int], list[int], list[int]]: ``(lhs_perm, rhs_perm, out_perm)`` 4-D permutations.
    """
    raw_cfg = attrs.get("config")
    cfg_map: Mapping[str, AttributeValue] = raw_cfg if isinstance(raw_cfg, Mapping) else {}
    dim_nums = attrs.get("dimension_numbers", cfg_map.get("dimension_numbers"))
    if isinstance(dim_nums, (list, tuple)) and len(dim_nums) == 3:
        return (
            _conv_layout_to_perm(dim_nums[0], "NCHW"),
            _conv_layout_to_perm(dim_nums[1], "OIHW"),
            _conv_layout_to_perm(dim_nums[2], "NCHW"),
        )
    if isinstance(dim_nums, Mapping):
        return (
            _conv_layout_to_perm(dim_nums.get("lhs_spec"), "NCHW"),
            _conv_layout_to_perm(dim_nums.get("rhs_spec"), "OIHW"),
            _conv_layout_to_perm(dim_nums.get("out_spec"), "NCHW"),
        )
    return ([0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3])


def _resolve_conv_2d_pads(
    attrs: Mapping[str, AttributeValue],
    kh: int,
    kw: int,
) -> tuple[int, int, int, int]:
    """Extract 2-D spatial padding ``(pad_h0, pad_h1, pad_w0, pad_w1)`` from ``ConvGeneralDilated`` attrs.

    Args:
        attrs (Mapping[str, AttributeValue]): Primal ``ConvGeneralDilated`` attributes.
        kh (int): Spatial kernel height.
        kw (int): Spatial kernel width.

    Returns:
        tuple[int, int, int, int]: ``(pad_h0, pad_h1, pad_w0, pad_w1)``.
    """
    raw_cfg = attrs.get("config")
    cfg_map: Mapping[str, AttributeValue] = raw_cfg if isinstance(raw_cfg, Mapping) else {}
    raw_pad = attrs.get("padding", cfg_map.get("padding", "SAME"))
    if isinstance(raw_pad, (list, tuple)) and len(raw_pad) == 2:
        p0 = _parse_int_list(raw_pad[0])
        p1 = _parse_int_list(raw_pad[1])
        if p0 is not None and len(p0) == 2 and p1 is not None and len(p1) == 2:
            return (p0[0], p0[1], p1[0], p1[1])
    if isinstance(raw_pad, str) and raw_pad.upper() == "VALID":
        return (0, 0, 0, 0)
    pad_h0 = (kh - 1) // 2
    pad_w0 = (kw - 1) // 2
    return (pad_h0, (kh - 1) - pad_h0, pad_w0, (kw - 1) - pad_w0)


def _maybe_transpose_4d(
    graph: LogicalGraph,
    src_id: str,
    perm: list[int],
    shape: tuple[int, ...],
    prefix: str,
) -> str:
    """Emit a 4-D ``Transpose`` node only when ``perm`` is non-identity.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        src_id (str): Source tensor SSA identifier.
        perm (list[int]): 4-element axis permutation.
        shape (tuple[int, ...]): Output 4-D concrete shape.
        prefix (str): Node ID prefix.

    Returns:
        str: Transposed node ID or ``src_id`` when ``perm == [0, 1, 2, 3]``.
    """
    if perm == [0, 1, 2, 3]:
        return src_id
    return _emit_ad_node(
        graph,
        "Transpose",
        [src_id],
        attrs={"perm": perm},
        shape_meta=shape,
        prefix=prefix,
    )


def _transpose_or_permute_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str, ...]:
    """Compute exact inverse-permutation ``Transpose`` VJP for ``Transpose`` and ``Permute`` nodes.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Transpose`` or ``Permute`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[str, ...]: Single-element tuple containing the inverse-transposed cotangent ID.
    """
    attrs = node.attributes or {}
    raw_perm = attrs.get("perm", attrs.get("dims", attrs.get("axes")))
    perm = _parse_int_list(raw_perm)
    in_shape = _extract_concrete_shape(graph, node.inputs[0]) if node.inputs else ()
    if perm is None and len(in_shape) > 0:
        perm = list(reversed(range(len(in_shape))))
    out_attrs: dict[str, AttributeValue] = {"perm": _invert_permutation(perm)} if perm is not None else {}
    out_id = _emit_ad_node(
        graph,
        "Transpose",
        [cotangent],
        attrs=out_attrs,
        shape_meta=in_shape if len(in_shape) > 0 else None,
        prefix="tp_vjp",
    )
    return (out_id,)


@register_vjp("Transpose")
def transpose_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Reverse-mode VJP for ``Transpose`` using the mathematical inverse of ``perm``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Transpose`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[str, ...]: Single-element tuple containing the inverse-transposed cotangent ID.
    """
    return _transpose_or_permute_vjp(graph, node, cotangent)


@register_vjp("Permute")
def permute_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Reverse-mode VJP for ``Permute`` using the mathematical inverse of ``dims`` / ``perm``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Permute`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[str, ...]: Single-element tuple containing the inverse-transposed cotangent ID.
    """
    return _transpose_or_permute_vjp(graph, node, cotangent)


@register_vjp("Cast")
def cast_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``Cast`` projecting cotangents back to floating-point primal dtypes.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Cast`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Casted cotangent (or ``ZERO`` for integer/bool inputs).
    """
    if not node.inputs:
        return ()
    in_id = node.inputs[0]
    in_dt = _extract_dtype_name(graph, in_id)
    if in_dt is not None and ("int" in in_dt or "uint" in in_dt or "bool" in in_dt):
        return (UnconnectedGradients.ZERO,)
    if in_dt is not None and in_dt in _ONNX_FLOAT_DTYPE_CODES:
        in_shape = _extract_concrete_shape(graph, in_id)
        cast_back = _emit_ad_node(
            graph,
            "Cast",
            [cotangent],
            attrs={"to": _ONNX_FLOAT_DTYPE_CODES[in_dt]},
            shape_meta=in_shape if len(in_shape) > 0 else node.shape_metadata,
            prefix="cast_vjp",
        )
        return (cast_back,)
    return (cotangent,)


def _concat_vjp_impl(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Compute N-ary ``Slice`` input adjoints for ``Concat`` and ``Concatenate`` nodes.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Concat`` or ``Concatenate`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[str, ...]: Per-input ``Slice`` adjoint node identifiers.
    """
    raw_ax = (node.attributes or {}).get("axis", 0)
    ax = int(raw_ax) if is_non_bool_int(raw_ax) else 0
    out_shape = _extract_concrete_shape(graph, node.id)
    first_shape = _extract_concrete_shape(graph, node.inputs[0]) if node.inputs else ()
    rank = len(out_shape) if len(out_shape) > 0 else len(first_shape)
    norm_ax = ax if ax >= 0 or rank == 0 else rank + ax

    adjoints: list[str] = []
    offset = 0
    for inp_id in node.inputs:
        in_shape = _extract_concrete_shape(graph, inp_id)
        dim_len = in_shape[norm_ax] if 0 <= norm_ax < len(in_shape) else 1
        end = offset + dim_len
        slice_id = _emit_ad_node(
            graph,
            "Slice",
            [cotangent],
            attrs={
                "starts": [offset],
                "ends": [end],
                "axes": [norm_ax],
                "steps": [1],
            },
            shape_meta=in_shape if len(in_shape) > 0 else None,
            prefix="concat_vjp",
        )
        adjoints.append(slice_id)
        offset = end
    return tuple(adjoints)


@register_vjp("Concat")
def concat_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Reverse-mode VJP for N-ary ``Concat`` via per-operand ``Slice`` nodes.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Concat`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[str, ...]: Per-operand ``Slice`` adjoint identifiers.
    """
    return _concat_vjp_impl(graph, node, cotangent)


@register_vjp("Concatenate")
def concatenate_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Reverse-mode VJP for N-ary ``Concatenate`` via per-operand ``Slice`` nodes.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Concatenate`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[str, ...]: Per-operand ``Slice`` adjoint identifiers.
    """
    return _concat_vjp_impl(graph, node, cotangent)


@register_vjp("ConstantOfShape")
def constant_of_shape_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[UnconnectedGradients, ...]:
    """Reverse-mode VJP for non-differentiable ``ConstantOfShape`` shape-input nodes.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``ConstantOfShape`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[UnconnectedGradients, ...]: ``UnconnectedGradients.NONE`` for every shape input.
    """
    del graph, cotangent
    return tuple(UnconnectedGradients.NONE for _ in node.inputs)


@register_vjp("ConvGeneralDilated")
def conv_general_dilated_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Compute analytical ``(dX, dW[, dB])`` VJPs for 2-input and 3-input 2-D ``ConvGeneralDilated``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``ConvGeneralDilated`` node.
        cotangent (str): Upstream output cotangent identifier.

    Returns:
        tuple[str | UnconnectedGradients, ...]: ``(dX, dW)`` or ``(dX, dW, dB)`` matching ``len(node.inputs)``.
    """
    x_id, w_id = node.inputs[0], node.inputs[1]
    x_shape = _extract_concrete_shape(graph, x_id)
    w_shape = _extract_concrete_shape(graph, w_id)
    attrs = node.attributes or {}
    lhs_perm, rhs_perm, out_perm = _resolve_conv_dim_perms(attrs)

    w_oihw_shape = tuple(w_shape[p] for p in rhs_perm) if len(w_shape) == 4 else (1, 1, 3, 3)
    x_nchw_shape = tuple(x_shape[p] for p in lhs_perm) if len(x_shape) == 4 else (1, 1, 4, 4)
    out_raw = _extract_concrete_shape(graph, node.id)
    dy_nchw_shape = (
        tuple(out_raw[p] for p in out_perm)
        if len(out_raw) == 4
        else (x_nchw_shape[0], w_oihw_shape[0], x_nchw_shape[2], x_nchw_shape[3])
    )
    kh, kw = w_oihw_shape[2], w_oihw_shape[3]
    pad_h0, pad_h1, pad_w0, pad_w1 = _resolve_conv_2d_pads(attrs, kh, kw)

    x_nchw = _maybe_transpose_4d(graph, x_id, lhs_perm, x_nchw_shape, "conv_x")
    w_oihw = _maybe_transpose_4d(graph, w_id, rhs_perm, w_oihw_shape, "conv_w")
    dy_nchw = _maybe_transpose_4d(graph, cotangent, out_perm, dy_nchw_shape, "conv_dy")

    dw_oihw = _emit_ad_node(
        graph,
        "ConvGeneralDilated",
        [x_nchw, dy_nchw],
        attrs={
            "dimension_numbers": [[1, 0, 2, 3], [1, 0, 2, 3], [1, 0, 2, 3]],
            "padding": [[pad_h0, pad_h1], [pad_w0, pad_w1]],
            "window_strides": [1, 1],
            "rhs_dilation": [1, 1],
            "feature_group_count": 1,
        },
        shape_meta=w_oihw_shape,
        prefix="conv_dw",
    )
    grad_w = _maybe_transpose_4d(
        graph,
        dw_oihw,
        _invert_permutation(rhs_perm),
        w_shape if len(w_shape) == 4 else w_oihw_shape,
        "conv_dw_perm",
    )

    rev_h = _emit_ad_node(
        graph,
        "Constant",
        [],
        attrs={"value": list(range(kh - 1, -1, -1))},
        shape_meta=(kh,),
        prefix="conv_revh",
    )
    rev_w = _emit_ad_node(
        graph,
        "Constant",
        [],
        attrs={"value": list(range(kw - 1, -1, -1))},
        shape_meta=(kw,),
        prefix="conv_revw",
    )
    w_flip_h = _emit_ad_node(
        graph,
        "Gather",
        [w_oihw, rev_h],
        attrs={"axis": 2},
        shape_meta=w_oihw_shape,
        prefix="conv_fliph",
    )
    w_flip_hw = _emit_ad_node(
        graph,
        "Gather",
        [w_flip_h, rev_w],
        attrs={"axis": 3},
        shape_meta=w_oihw_shape,
        prefix="conv_flipw",
    )
    dx_nchw = _emit_ad_node(
        graph,
        "ConvGeneralDilated",
        [dy_nchw, w_flip_hw],
        attrs={
            "dimension_numbers": [[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 2, 3]],
            "padding": [[(kh - 1) - pad_h0, (kh - 1) - pad_h1], [(kw - 1) - pad_w0, (kw - 1) - pad_w1]],
            "window_strides": [1, 1],
            "rhs_dilation": [1, 1],
            "feature_group_count": 1,
        },
        shape_meta=x_nchw_shape,
        prefix="conv_dx",
    )
    grad_x = _maybe_transpose_4d(
        graph,
        dx_nchw,
        _invert_permutation(lhs_perm),
        x_shape if len(x_shape) == 4 else x_nchw_shape,
        "conv_dx_perm",
    )
    if len(node.inputs) >= 3:
        b_shape = _extract_concrete_shape(graph, node.inputs[2]) or (w_oihw_shape[0],)
        grad_b = _emit_ad_node(
            graph,
            "ReduceSum",
            [dy_nchw],
            attrs={"axes": [0, 2, 3], "keepdims": 0},
            shape_meta=b_shape,
            prefix="conv_db",
        )
        return (grad_x, grad_w, grad_b, *(UnconnectedGradients.NONE for _ in node.inputs[3:]))
    return (grad_x, grad_w)


__all__ = [
    "cast_vjp",
    "concat_vjp",
    "concatenate_vjp",
    "constant_of_shape_vjp",
    "conv_general_dilated_vjp",
    "permute_vjp",
    "transpose_vjp",
]
