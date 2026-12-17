"""Specialized ONNX and multi-layout IR operation handlers for the graph interpreter."""

from __future__ import annotations

import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import AttributeValue, LogicalNode, canonicalize_common_op_alias, is_non_bool_int

from ml_switcheroo_compiler.interpreter.environment import Environment, InterpreterValue, as_eval_value
from ml_switcheroo_compiler.interpreter.op_handlers import (
    InterpreterBackend,
    _has_eval_shape,
    _has_scalar_item,
    _invoke_backend_execute_op,
)
from ml_switcheroo_compiler.interpreter.slice_parser import _eval_to_int
from ml_switcheroo_compiler.ops.configs import ConvConfig

_ONNX_TENSORPROTO_DTYPE_MAP: dict[int, str] = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    16: "bfloat16",
}

_REDUCE_OPS: frozenset[str] = frozenset(
    {
        "Sum",
        "Mean",
        "ReduceSum",
        "ReduceMean",
        "ReduceMax",
        "ReduceMin",
        "ReduceProd",
    }
)


@typing.runtime_checkable
class _FlatListValueProtocol(typing.Protocol):
    """Structural protocol for pure-Python tensors exposing ``.to_flat_list()``."""

    def to_flat_list(self) -> list[int | float]:
        """Return flattened numeric values.

        Returns:
            list[int | float]: Flattened scalar list.
        """
        ...


@typing.runtime_checkable
class _ToListValueProtocol(typing.Protocol):
    """Structural protocol for backend arrays exposing ``.tolist()``."""

    def tolist(self) -> AttributeValue:
        """Return nested Python list or scalar value.

        Returns:
            AttributeValue: Python scalar or nested list representation.
        """
        ...


def bind_node_result(node: LogicalNode, env: Environment, value: InterpreterValue) -> None:
    """Bind ``value`` to ``node.id`` and any distinct single declared ``node.outputs[0]`` alias.

    Args:
        node (LogicalNode): Evaluated IR node.
        env (Environment): Active interpreter environment.
        value (InterpreterValue): Computed value to bind.
    """
    env.set(node.id, value)
    if len(node.outputs) == 1 and node.outputs[0] and node.outputs[0] != node.id:
        env.set(node.outputs[0], value)


def resolve_op_target_name(op_type: str, arity: int) -> str:
    """Resolve an IR ``op_type`` and input ``arity`` to its standardized backend operation name.

    Disambiguates variadic binary/N-ary ``Max`` and ``Min`` from unary reductions while
    normalizing common frontend and ONNX aliases.

    Args:
        op_type (str): Raw node ``op_type`` string.
        arity (int): Number of positional input operands on the node.

    Returns:
        str: Standardized backend eager operation name.
    """
    if op_type == "Max" and arity >= 2:
        return "Maximum"
    if op_type == "Min" and arity >= 2:
        return "Minimum"
    direct_aliases: dict[str, str] = {
        "Sub": "Subtract",
        "Mul": "Multiply",
        "Div": "TrueDivide",
        "Divide": "TrueDivide",
        "Neg": "Negative",
        "Pow": "Power",
        "MatMul": "Matmul",
        "Expand": "BroadcastTo",
        "Permute": "Transpose",
        "Unsqueeze": "ExpandDims",
        "Concatenate": "Concat",
        "LessOrEqual": "LessEqual",
        "GreaterOrEqual": "GreaterEqual",
        "index_put": "IndexPut",
    }
    if op_type in direct_aliases:
        return direct_aliases[op_type]
    canon = canonicalize_common_op_alias(op_type)
    return direct_aliases.get(canon, canon if canon != op_type else op_type)


_LeafCandidateT = typing.TypeVar("_LeafCandidateT")


def _flatten_numeric_leaves(raw: _LeafCandidateT) -> list[float]:
    """Extract numeric leaf values in row-major order from an array, scalar, or nested sequence.

    Args:
        raw (_LeafCandidateT): Candidate scalar, sequence, or array value.

    Returns:
        list[float]: Flattened numeric values.
    """
    if isinstance(raw, _FlatListValueProtocol):
        return [float(v) for v in raw.to_flat_list()]
    if isinstance(raw, _ToListValueProtocol):
        return _flatten_numeric_leaves(raw.tolist())
    if isinstance(raw, (int, float, bool)):
        return [float(raw)]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        acc: list[float] = []
        for elem in raw:
            acc.extend(_flatten_numeric_leaves(elem))
        return acc
    item_obj = as_eval_value(raw)
    if _has_scalar_item(item_obj):
        item_v = item_obj.item()
        if isinstance(item_v, (int, float, bool)):
            return [float(item_v)]
    return []


def extract_int_tuple_from_value(raw: InterpreterValue | AttributeValue) -> tuple[int, ...] | None:
    """Extract a concrete integer tuple from an attribute or evaluated 1-D tensor operand.

    Args:
        raw (InterpreterValue | AttributeValue): Attribute or tensor holding integer indices/axes/shape.

    Returns:
        tuple[int, ...] | None: Extracted integer tuple, or ``None`` when ``raw`` is ``None`` or non-numeric.
    """
    if raw is None or isinstance(raw, (str, bytes, bool)):
        return None
    if is_non_bool_int(raw):
        return (int(raw),)
    leaves = _flatten_numeric_leaves(raw)
    if leaves:
        return tuple(int(v) for v in leaves)
    if isinstance(raw, Sequence) and len(raw) == 0:
        return ()
    return None


def resolve_onnx_cast_dtype(raw_to: AttributeValue) -> str:
    """Translate an ONNX ``Cast`` ``to`` integer code or dtype string into a canonical dtype name.

    Args:
        raw_to (AttributeValue): ONNX TensorProto integer code or string dtype.

    Returns:
        str: Canonical lowercase dtype name (defaults to ``'float32'``).
    """
    if is_non_bool_int(raw_to):
        return _ONNX_TENSORPROTO_DTYPE_MAP.get(int(raw_to), "float32")
    if isinstance(raw_to, str) and raw_to:
        return raw_to
    return "float32"


def _handle_cast_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> None:
    """Execute ``Cast`` supporting both ``dtype`` strings and ONNX ``to`` integer/string attributes.

    Args:
        node (LogicalNode): Cast IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        in_vals (Sequence[InterpreterValue]): Single input operand sequence.
        kwargs (Mapping[str, AttributeValue]): Node attributes containing ``dtype`` or ``to``.
    """
    raw_dt = kwargs.get("dtype", kwargs.get("to", "float32"))
    dtype_str = resolve_onnx_cast_dtype(raw_dt)
    res = _invoke_backend_execute_op(backend, "Cast", in_vals[0], dtype=dtype_str)
    bind_node_result(node, env, as_eval_value(res))


def _handle_onnx_gather_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> None:
    """Execute 2-input ONNX ``Gather(data, indices, axis=...)`` via backend ``Take``.

    Args:
        node (LogicalNode): Gather IR node without PyTorch ``dim``.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        in_vals (Sequence[InterpreterValue]): ``(data, indices)`` operands.
        kwargs (Mapping[str, AttributeValue]): Node attributes containing optional ``axis``.
    """
    axis = _eval_to_int(kwargs.get("axis", 0), 0)
    res = _invoke_backend_execute_op(backend, "Take", in_vals[0], in_vals[1], axis=axis)
    bind_node_result(node, env, as_eval_value(res))


def _handle_transpose_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> None:
    """Execute ``Transpose`` / ``Permute`` translating ``perm`` or ``dims`` into ``axes``.

    Args:
        node (LogicalNode): Transpose or Permute IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        in_vals (Sequence[InterpreterValue]): Input tensor (plus optional permutation tensor).
        kwargs (Mapping[str, AttributeValue]): Node attributes.
    """
    raw_perm: InterpreterValue | AttributeValue = kwargs.get("axes", kwargs.get("perm", kwargs.get("dims")))
    if raw_perm is None and len(in_vals) >= 2:
        raw_perm = in_vals[1]
    perm_tup = extract_int_tuple_from_value(raw_perm)
    if perm_tup is not None and len(perm_tup) > 0:
        res = _invoke_backend_execute_op(backend, "Transpose", in_vals[0], axes=perm_tup)
    else:
        res = _invoke_backend_execute_op(backend, "Transpose", in_vals[0])
    bind_node_result(node, env, as_eval_value(res))


def _handle_squeeze_or_expand_dims_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    target_op: str,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> None:
    """Execute ``Squeeze`` or ``ExpandDims`` (``Unsqueeze``) with attribute or 2nd-input ``axes``.

    Args:
        node (LogicalNode): Squeeze, Unsqueeze, or ExpandDims IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        target_op (str): ``'Squeeze'`` or ``'ExpandDims'``.
        in_vals (Sequence[InterpreterValue]): Input tensor and optional 2nd-input axes tensor.
        kwargs (Mapping[str, AttributeValue]): Node attributes.
    """
    raw_axes: InterpreterValue | AttributeValue = (
        in_vals[1] if len(in_vals) >= 2 else kwargs.get("axes", kwargs.get("axis"))
    )
    axes_tup = extract_int_tuple_from_value(raw_axes)
    noop = bool(kwargs.get("noop_with_empty_axes", 0))
    if target_op == "Squeeze":
        if axes_tup is None or len(axes_tup) == 0:
            if noop:
                bind_node_result(node, env, in_vals[0])
                return
            res = _invoke_backend_execute_op(backend, "Squeeze", in_vals[0])
        else:
            axis_arg: int | tuple[int, ...] = axes_tup[0] if len(axes_tup) == 1 else axes_tup
            res = _invoke_backend_execute_op(backend, "Squeeze", in_vals[0], axis=axis_arg)
        bind_node_result(node, env, as_eval_value(res))
        return

    eff_axes = axes_tup if axes_tup is not None and len(axes_tup) > 0 else (0,)
    if len(eff_axes) == 1:
        res_single = _invoke_backend_execute_op(backend, "ExpandDims", in_vals[0], axis=eff_axes[0])
        bind_node_result(node, env, as_eval_value(res_single))
        return
    in_rank = len(in_vals[0].shape) if _has_eval_shape(in_vals[0]) else 1
    out_rank = in_rank + len(eff_axes)
    norm_axes = sorted(ax + out_rank if ax < 0 else ax for ax in eff_axes)
    curr = in_vals[0]
    for ax in norm_axes:
        curr = as_eval_value(_invoke_backend_execute_op(backend, "ExpandDims", curr, axis=ax))
    bind_node_result(node, env, curr)


def _handle_reduce_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    target_op: str,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> None:
    """Execute ``Reduce*`` / ``Sum`` / ``Mean`` with ``axis``, ``axes``, or 2nd-input axes tensor.

    Args:
        node (LogicalNode): Reduction IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        target_op (str): Target reduction op name.
        in_vals (Sequence[InterpreterValue]): Input tensor and optional 2nd-input axes tensor.
        kwargs (Mapping[str, AttributeValue]): Node attributes.
    """
    raw_axes: InterpreterValue | AttributeValue = (
        in_vals[1] if len(in_vals) >= 2 else kwargs.get("axes", kwargs.get("axis"))
    )
    axes_tup = extract_int_tuple_from_value(raw_axes)
    noop = bool(kwargs.get("noop_with_empty_axes", 0))
    if (axes_tup is None or len(axes_tup) == 0) and noop:
        bind_node_result(node, env, in_vals[0])
        return
    axis_arg: int | tuple[int, ...] | None = (
        None if axes_tup is None or len(axes_tup) == 0 else (axes_tup[0] if len(axes_tup) == 1 else axes_tup)
    )
    keepdims = bool(kwargs.get("keepdims", False))
    res = _invoke_backend_execute_op(backend, target_op, in_vals[0], axis=axis_arg, keepdims=keepdims)
    bind_node_result(node, env, as_eval_value(res))


def _handle_constant_of_shape_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> None:
    """Execute ``ConstantOfShape`` resolving shape from ``in_vals[0]`` or ``kwargs['shape']``.

    Args:
        node (LogicalNode): ConstantOfShape IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        in_vals (Sequence[InterpreterValue]): Optional 1-D shape tensor input.
        kwargs (Mapping[str, AttributeValue]): Node attributes including optional ``value`` and ``shape``.
    """
    raw_shape: InterpreterValue | AttributeValue = in_vals[0] if len(in_vals) >= 1 else kwargs.get("shape", ())
    shape_tup = extract_int_tuple_from_value(raw_shape) or ()
    raw_val = kwargs.get("value", 0.0)
    fill_val: float | int | bool
    if isinstance(raw_val, bool):
        fill_val = raw_val
    elif is_non_bool_int(raw_val):
        fill_val = int(raw_val)
    elif isinstance(raw_val, float):
        fill_val = raw_val
    else:
        leaves = _flatten_numeric_leaves(raw_val)
        fill_val = leaves[0] if leaves else 0.0
    res = _invoke_backend_execute_op(backend, "ConstantOfShape", shape_tup, value=fill_val)
    bind_node_result(node, env, as_eval_value(res))


def _handle_variadic_minmax_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    target_op: str,
    in_vals: Sequence[InterpreterValue],
) -> None:
    """Fold binary ``Maximum`` or ``Minimum`` across two or more positional operands.

    Args:
        node (LogicalNode): Variadic Max or Min IR node with ``len(in_vals) >= 2``.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        target_op (str): ``'Maximum'`` or ``'Minimum'``.
        in_vals (Sequence[InterpreterValue]): Two or more operands.
    """
    acc = in_vals[0]
    for nxt in in_vals[1:]:
        acc = as_eval_value(_invoke_backend_execute_op(backend, target_op, acc, nxt))
    bind_node_result(node, env, acc)


def _add_conv_bias(
    backend: InterpreterBackend,
    conv_out: InterpreterValue,
    bias_val: InterpreterValue,
    channel_axis: int = 1,
) -> InterpreterValue:
    """Broadcast and add a 1-D convolution bias tensor along ``channel_axis`` of ``conv_out``.

    Args:
        backend (InterpreterBackend): Active compute backend.
        conv_out (InterpreterValue): Convolved tensor output.
        bias_val (InterpreterValue): 1-D bias tensor of length ``C_out``.
        channel_axis (int): Output channel axis index (``1`` for ``NCHW``, ``3`` for ``NHWC``).

    Returns:
        InterpreterValue: Bias-added convolution output.
    """
    rank = len(conv_out.shape) if _has_eval_shape(conv_out) else 4
    c_out = (
        _eval_to_int(conv_out.shape[channel_axis], 1)
        if _has_eval_shape(conv_out) and 0 <= channel_axis < len(conv_out.shape)
        else 1
    )
    b_shape = tuple(c_out if ax == channel_axis else 1 for ax in range(rank))
    b_reshaped = as_eval_value(_invoke_backend_execute_op(backend, "Reshape", bias_val, newshape=b_shape))
    return as_eval_value(_invoke_backend_execute_op(backend, "Add", conv_out, b_reshaped))


def _handle_onnx_conv_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> None:
    """Execute ONNX ``Conv(X, W[, B], strides, pads, dilations, auto_pad, group)``.

    Args:
        node (LogicalNode): ONNX Conv IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        in_vals (Sequence[InterpreterValue]): ``(X, W)`` or ``(X, W, B)`` operands in ``NCHW``/``OIHW``.
        kwargs (Mapping[str, AttributeValue]): ONNX convolution attributes.
    """
    strides = extract_int_tuple_from_value(kwargs.get("strides")) or (1, 1)
    dilations = extract_int_tuple_from_value(kwargs.get("dilations")) or (1, 1)
    raw_grp = kwargs.get("group", kwargs.get("groups", 1))
    groups = int(raw_grp) if is_non_bool_int(raw_grp) else 1
    auto_pad = str(kwargs.get("auto_pad", "")).upper()
    pads = extract_int_tuple_from_value(kwargs.get("pads"))

    if auto_pad in ("SAME_UPPER", "SAME_LOWER", "SAME"):
        cfg = ConvConfig(
            window_strides=strides,
            padding="SAME",
            rhs_dilation=dilations,
            feature_group_count=groups,
        )
        out = as_eval_value(
            _invoke_backend_execute_op(backend, "ConvGeneralDilated", in_vals[0], in_vals[1], as_eval_value(cfg))
        )
    elif auto_pad == "VALID" or pads is None or all(p == 0 for p in pads):
        cfg = ConvConfig(
            window_strides=strides,
            padding="VALID",
            rhs_dilation=dilations,
            feature_group_count=groups,
        )
        out = as_eval_value(
            _invoke_backend_execute_op(backend, "ConvGeneralDilated", in_vals[0], in_vals[1], as_eval_value(cfg))
        )
    else:
        n_sp = len(strides)
        pad_pairs: list[tuple[int, int]] = (
            [(pads[i], pads[i + n_sp]) for i in range(n_sp)] if len(pads) == 2 * n_sp else [(p, p) for p in pads[:n_sp]]
        )
        cfg = ConvConfig(
            window_strides=strides,
            padding=pad_pairs,
            rhs_dilation=dilations,
            feature_group_count=groups,
        )
        out = as_eval_value(
            _invoke_backend_execute_op(backend, "ConvGeneralDilated", in_vals[0], in_vals[1], as_eval_value(cfg))
        )

    if len(in_vals) >= 3 and in_vals[2] is not None:
        out = _add_conv_bias(backend, out, in_vals[2], channel_axis=1)
    bind_node_result(node, env, out)


def _parse_layout_axis_perm(raw_spec: AttributeValue, canonical_order: str) -> tuple[int, ...]:
    """Parse a 4-D ``ConvGeneralDilated`` layout spec (string or index sequence) into a permutation.

    Args:
        raw_spec (AttributeValue): Layout string (e.g. ``'NHWC'``, ``'HWIO'``) or 4-int sequence.
        canonical_order (str): Canonical target layout string (``'NCHW'`` or ``'OIHW'``).

    Returns:
        tuple[int, ...]: 4-element permutation mapping ``raw_spec`` axes into ``canonical_order``.
    """
    if isinstance(raw_spec, str) and len(raw_spec) == len(canonical_order):
        upper = raw_spec.upper()
        if all(ch in upper for ch in canonical_order):
            return tuple(upper.index(ch) for ch in canonical_order)
    seq = extract_int_tuple_from_value(raw_spec)
    if seq is not None and len(seq) == 4 and set(seq) == {0, 1, 2, 3}:
        return seq
    return (0, 1, 2, 3)


def _extract_conv_dim_perms(
    dim_nums: AttributeValue,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Extract ``(lhs_perm, rhs_perm, out_perm)`` into ``(NCHW, OIHW, NCHW)`` from ``dimension_numbers``.

    Args:
        dim_nums (AttributeValue): 3-element sequence or ``{'lhs_spec', 'rhs_spec', 'out_spec'}`` mapping.

    Returns:
        tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]: ``(lhs_perm, rhs_perm, out_perm)``.
    """
    if isinstance(dim_nums, (list, tuple)) and len(dim_nums) == 3:
        return (
            _parse_layout_axis_perm(dim_nums[0], "NCHW"),
            _parse_layout_axis_perm(dim_nums[1], "OIHW"),
            _parse_layout_axis_perm(dim_nums[2], "NCHW"),
        )
    if isinstance(dim_nums, Mapping):
        return (
            _parse_layout_axis_perm(dim_nums.get("lhs_spec"), "NCHW"),
            _parse_layout_axis_perm(dim_nums.get("rhs_spec"), "OIHW"),
            _parse_layout_axis_perm(dim_nums.get("out_spec"), "NCHW"),
        )
    return ((0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3))


def _parse_conv_padding_attr(raw_pad: AttributeValue) -> str | list[tuple[int, int]]:
    """Normalize ``ConvGeneralDilated`` ``padding`` attribute into ``'SAME'``, ``'VALID'``, or ``[(lo, hi), ...]``.

    Args:
        raw_pad (AttributeValue): String mode or nested sequence of ``(pad_lo, pad_hi)`` integer pairs.

    Returns:
        str | list[tuple[int, int]]: Normalized padding specification for ``ConvConfig``.
    """
    if isinstance(raw_pad, str):
        return "VALID" if raw_pad.upper() == "VALID" else "SAME"
    if isinstance(raw_pad, (list, tuple)):
        pairs: list[tuple[int, int]] = []
        for item in raw_pad:
            seq = extract_int_tuple_from_value(item)
            if seq is not None and len(seq) == 2:
                pairs.append((seq[0], seq[1]))
        if pairs:
            return pairs
    return "SAME"


def _handle_conv_general_dilated_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> None:
    """Execute 2-arg, 3-arg (bias or ``ConvConfig``), or 4-arg ``ConvGeneralDilated`` across layouts.

    Args:
        node (LogicalNode): ConvGeneralDilated IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        in_vals (Sequence[InterpreterValue]): Input operands.
        kwargs (Mapping[str, AttributeValue]): Convolution attributes.
    """
    if len(in_vals) == 4 or (len(in_vals) >= 3 and isinstance(in_vals[2], ConvConfig)):
        res_direct = _invoke_backend_execute_op(backend, "ConvGeneralDilated", *in_vals, **kwargs)
        bind_node_result(node, env, as_eval_value(res_direct))
        return

    raw_cfg = kwargs.get("config")
    cfg_map: Mapping[str, AttributeValue] = raw_cfg if isinstance(raw_cfg, Mapping) else {}
    dim_nums = kwargs.get("dimension_numbers", cfg_map.get("dimension_numbers"))
    lhs_perm, rhs_perm, out_perm = _extract_conv_dim_perms(dim_nums)

    strides = extract_int_tuple_from_value(kwargs.get("window_strides", cfg_map.get("window_strides"))) or (1, 1)
    lhs_dil = extract_int_tuple_from_value(kwargs.get("lhs_dilation", cfg_map.get("lhs_dilation"))) or (1, 1)
    rhs_dil = extract_int_tuple_from_value(kwargs.get("rhs_dilation", cfg_map.get("rhs_dilation"))) or (1, 1)
    raw_fgc = kwargs.get("feature_group_count", cfg_map.get("feature_group_count", 1))
    fgc = int(raw_fgc) if is_non_bool_int(raw_fgc) else 1
    padding = _parse_conv_padding_attr(kwargs.get("padding", cfg_map.get("padding", "SAME")))

    lhs_val = in_vals[0]
    if lhs_perm != (0, 1, 2, 3):
        lhs_val = as_eval_value(_invoke_backend_execute_op(backend, "Transpose", lhs_val, axes=lhs_perm))
    rhs_val = in_vals[1]
    if rhs_perm != (0, 1, 2, 3):
        rhs_val = as_eval_value(_invoke_backend_execute_op(backend, "Transpose", rhs_val, axes=rhs_perm))

    conv_cfg = ConvConfig(
        window_strides=strides,
        padding=padding,
        lhs_dilation=lhs_dil,
        rhs_dilation=rhs_dil,
        feature_group_count=fgc,
    )
    out_val = as_eval_value(
        _invoke_backend_execute_op(backend, "ConvGeneralDilated", lhs_val, rhs_val, as_eval_value(conv_cfg))
    )

    inv_out_tup = tuple(out_perm.index(i) for i in range(4))
    if inv_out_tup != (0, 1, 2, 3):
        out_val = as_eval_value(_invoke_backend_execute_op(backend, "Transpose", out_val, axes=inv_out_tup))

    if len(in_vals) == 3 and in_vals[2] is not None:
        out_val = _add_conv_bias(backend, out_val, in_vals[2], channel_axis=out_perm[1])
    bind_node_result(node, env, out_val)


def try_dispatch_specialized_onnx_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    target_op: str,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> bool:
    """Attempt specialized ONNX/multi-layout execution for ``target_op``, returning ``True`` if handled.

    Args:
        node (LogicalNode): Target IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        target_op (str): Standardized operation name.
        in_vals (Sequence[InterpreterValue]): Evaluated positional inputs.
        kwargs (Mapping[str, AttributeValue]): Prepared keyword arguments.

    Returns:
        bool: ``True`` if the node was evaluated and bound in ``env``, else ``False``.
    """
    if target_op in ("Maximum", "Minimum") and node.op_type in ("Max", "Min") and len(in_vals) >= 2:
        _handle_variadic_minmax_op(node, env, backend, target_op, in_vals)
        return True
    if target_op == "Cast" and len(in_vals) >= 1 and ("to" in kwargs or "dtype" in kwargs):
        _handle_cast_op(node, env, backend, in_vals, kwargs)
        return True
    if target_op == "Gather" and len(in_vals) == 2 and "dim" not in kwargs:
        _handle_onnx_gather_op(node, env, backend, in_vals, kwargs)
        return True
    if target_op == "Transpose" and len(in_vals) >= 1 and ("perm" in kwargs or "dims" in kwargs or len(in_vals) >= 2):
        _handle_transpose_op(node, env, backend, in_vals, kwargs)
        return True
    return _try_dispatch_conv_or_shape_op(node, env, backend, target_op, in_vals, kwargs)


def _try_dispatch_conv_or_shape_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    target_op: str,
    in_vals: Sequence[InterpreterValue],
    kwargs: Mapping[str, AttributeValue],
) -> bool:
    """Dispatch ``Squeeze``, ``ExpandDims``, ``Reduce*``, ``ConstantOfShape``, ``Conv``, or ``ConvGeneralDilated``.

    Args:
        node (LogicalNode): Target IR node.
        env (Environment): Active interpreter environment.
        backend (InterpreterBackend): Active compute backend.
        target_op (str): Standardized operation name.
        in_vals (Sequence[InterpreterValue]): Evaluated positional inputs.
        kwargs (Mapping[str, AttributeValue]): Prepared keyword arguments.

    Returns:
        bool: ``True`` if handled, else ``False``.
    """
    if target_op in ("Squeeze", "ExpandDims") and len(in_vals) >= 1:
        _handle_squeeze_or_expand_dims_op(node, env, backend, target_op, in_vals, kwargs)
        return True
    if (
        target_op in _REDUCE_OPS
        and len(in_vals) >= 1
        and ("axes" in kwargs or "noop_with_empty_axes" in kwargs or len(in_vals) >= 2)
    ):
        _handle_reduce_op(node, env, backend, target_op, in_vals, kwargs)
        return True
    if target_op == "ConstantOfShape":
        _handle_constant_of_shape_op(node, env, backend, in_vals, kwargs)
        return True
    if target_op == "Conv" and len(in_vals) >= 2:
        _handle_onnx_conv_op(node, env, backend, in_vals, kwargs)
        return True
    if target_op == "ConvGeneralDilated" and len(in_vals) >= 2:
        _handle_conv_general_dilated_op(node, env, backend, in_vals, kwargs)
        return True
    return False


__all__ = [
    "bind_node_result",
    "extract_int_tuple_from_value",
    "resolve_onnx_cast_dtype",
    "resolve_op_target_name",
    "try_dispatch_specialized_onnx_op",
]
