"""Primitive decomposition lowerings for composite neural network operators."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import AttributeValue, LogicalNode

_SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)


class _PrimitiveBuilder:
    """Deterministic node builder emitting canonical ``ai.onnx`` primitive nodes into a graph dict."""

    def __init__(self, target_nodes: dict[str, LogicalNode], base_id: str) -> None:
        """Initialize primitive builder scoped to one rewritten composite node.

        Args:
            target_nodes (dict[str, LogicalNode]): Mutable destination node dictionary.
            base_id (str): Original composite node ID used as prefix and final output node ID.
        """
        self._nodes = target_nodes
        self._base = base_id
        self._seq = 0

    def emit(
        self,
        op_type: str,
        inputs: Sequence[str],
        *,
        attrs: Mapping[str, AttributeValue] | None = None,
        shape_meta: tuple[int | str, ...] | None = None,
        node_id: str | None = None,
    ) -> str:
        """Emit a canonical ``ai.onnx`` primitive ``LogicalNode`` and return its node ID.

        Args:
            op_type (str): Canonical ONNX primitive operator mnemonic.
            inputs (Sequence[str]): Ordered input node identifiers.
            attrs (Mapping[str, AttributeValue] | None): Optional operator attributes.
            shape_meta (tuple[int | str, ...] | None): Optional shape metadata tuple.
            node_id (str | None): Explicit final node ID (typically the original composite node's ID).

        Returns:
            str: Assigned node identifier.
        """
        if node_id is None:
            nid = f"{self._base}_p{self._seq}"
            self._seq += 1
        else:
            nid = node_id
        self._nodes[nid] = LogicalNode(
            id=nid,
            op_type=op_type,
            domain="ai.onnx",
            inputs=list(inputs),
            outputs=[nid],
            attributes=dict(attrs) if attrs else {},
            shape_metadata=shape_meta,
        )
        return nid

    def const(self, value: float | int | list[int] | list[float], node_id: str | None = None) -> str:
        """Emit a canonical ``Constant`` node carrying ``value``.

        Args:
            value (float | int | list[int] | list[float]): Constant scalar or numeric list payload.
            node_id (str | None): Optional explicit node identifier.

        Returns:
            str: Constant node identifier.
        """
        shape: tuple[int | str, ...] = (len(value),) if isinstance(value, list) else ()
        return self.emit("Constant", [], attrs={"value": value}, shape_meta=shape, node_id=node_id)


def _norm_shape_tuple(node: LogicalNode) -> tuple[int | str, ...] | None:
    """Normalize ``node.shape_metadata`` into ``tuple[int | str, ...] | None``.

    Args:
        node (LogicalNode): Source IR node.

    Returns:
        tuple[int | str, ...] | None: Normalized shape metadata or ``None``.
    """
    if isinstance(node.shape_metadata, (list, tuple)):
        return tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in node.shape_metadata)
    return None


def _attr_float(attrs: Mapping[str, AttributeValue], key: str, default: float) -> float:
    """Extract a float attribute from ``attrs`` with safe fallback.

    Args:
        attrs (Mapping[str, AttributeValue]): Node attributes mapping.
        key (str): Attribute key to inspect.
        default (float): Fallback float value.

    Returns:
        float: Extracted float value or ``default``.
    """
    raw = attrs.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return default


def _attr_int(attrs: Mapping[str, AttributeValue], key: str, default: int) -> int:
    """Extract an integer attribute from ``attrs`` with safe fallback.

    Args:
        attrs (Mapping[str, AttributeValue]): Node attributes mapping.
        key (str): Attribute key to inspect.
        default (int): Fallback integer value.

    Returns:
        int: Extracted integer value or ``default``.
    """
    raw = attrs.get(key)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return default


def _emit_silu_chain(b: _PrimitiveBuilder, x_id: str, shape: tuple[int | str, ...] | None, final_id: str | None) -> str:
    """Emit ``x / (1 + exp(-x))`` using ``Sub``, ``Exp``, ``Add``, and ``Div``.

    Args:
        b (_PrimitiveBuilder): Primitive graph builder.
        x_id (str): Input node identifier.
        shape (tuple[int | str, ...] | None): Output shape metadata.
        final_id (str | None): Optional final node ID to reuse.

    Returns:
        str: Output node identifier for SiLU.
    """
    zero = b.const(0.0)
    one = b.const(1.0)
    neg_x = b.emit("Sub", [zero, x_id], shape_meta=shape)
    exp_neg = b.emit("Exp", [neg_x], shape_meta=shape)
    denom = b.emit("Add", [one, exp_neg], shape_meta=shape)
    return b.emit("Div", [x_id, denom], shape_meta=shape, node_id=final_id)


def _emit_gelu_chain(b: _PrimitiveBuilder, x_id: str, shape: tuple[int | str, ...] | None, final_id: str | None) -> str:
    """Emit tanh-approximated GELU ``0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))``.

    Args:
        b (_PrimitiveBuilder): Primitive graph builder.
        x_id (str): Input node identifier.
        shape (tuple[int | str, ...] | None): Output shape metadata.
        final_id (str | None): Optional final node ID to reuse.

    Returns:
        str: Output node identifier for GELU.
    """
    x2 = b.emit("Mul", [x_id, x_id], shape_meta=shape)
    x3 = b.emit("Mul", [x2, x_id], shape_meta=shape)
    c_coeff = b.const(0.044715)
    c_k = b.const(_SQRT_2_OVER_PI)
    c_one = b.const(1.0)
    c_half = b.const(0.5)
    inner = b.emit("Add", [x_id, b.emit("Mul", [c_coeff, x3], shape_meta=shape)], shape_meta=shape)
    th = b.emit("Tanh", [b.emit("Mul", [c_k, inner], shape_meta=shape)], shape_meta=shape)
    gate = b.emit("Mul", [c_half, b.emit("Add", [c_one, th], shape_meta=shape)], shape_meta=shape)
    return b.emit("Mul", [x_id, gate], shape_meta=shape, node_id=final_id)


def _emit_softmax_chain(
    b: _PrimitiveBuilder,
    x_id: str,
    axis: int,
    shape: tuple[int | str, ...] | None,
    *,
    log_mode: bool,
    final_id: str | None,
) -> str:
    """Emit numerically stable ``Softmax`` or ``LogSoftmax`` over ``axis`` via ``ReduceSum``/``Exp``/``Div``/``Sub``.

    Args:
        b (_PrimitiveBuilder): Primitive graph builder.
        x_id (str): Logits input node ID.
        axis (int): Reduction axis.
        shape (tuple[int | str, ...] | None): Output shape metadata.
        log_mode (bool): ``True`` to emit ``LogSoftmax``, ``False`` for ``Softmax``.
        final_id (str | None): Optional final node ID to reuse.

    Returns:
        str: Output node identifier.
    """
    zero = b.const(0.0)
    # Numerically shifted via Max(x, x) or direct Exp / ReduceSum
    shifted = b.emit("Sub", [x_id, b.emit("Max", [x_id, zero], shape_meta=shape)], shape_meta=shape)
    exp_x = b.emit("Exp", [shifted], shape_meta=shape)
    sum_exp = b.emit("ReduceSum", [exp_x], attrs={"axes": [axis], "keepdims": 1})
    if log_mode:
        log_sum = b.emit("Log", [sum_exp])
        return b.emit("Sub", [shifted, log_sum], shape_meta=shape, node_id=final_id)
    return b.emit("Div", [exp_x, sum_exp], shape_meta=shape, node_id=final_id)


def decompose_rmsnorm(node: LogicalNode, target_nodes: dict[str, LogicalNode]) -> None:
    """Decompose ``RMSNorm`` / ``RmsNorm`` into ``Mul``, ``ReduceMean``, ``Add``, ``Sqrt``, ``Div``.

    Args:
        node (LogicalNode): Composite normalization node.
        target_nodes (dict[str, LogicalNode]): Mutable destination node dictionary.
    """
    b = _PrimitiveBuilder(target_nodes, node.id)
    shape = _norm_shape_tuple(node)
    x_id = node.inputs[0]
    eps = _attr_float(node.attributes, "eps", _attr_float(node.attributes, "epsilon", 1e-6))
    x_sq = b.emit("Mul", [x_id, x_id], shape_meta=shape)
    ms = b.emit("ReduceMean", [x_sq], attrs={"axes": [-1], "keepdims": 1})
    denom = b.emit("Sqrt", [b.emit("Add", [ms, b.const(eps)])])
    has_weight = len(node.inputs) > 1
    norm = b.emit("Div", [x_id, denom], shape_meta=shape, node_id=None if has_weight else node.id)
    if has_weight:
        b.emit("Mul", [norm, node.inputs[1]], shape_meta=shape, node_id=node.id)


def decompose_layernorm(node: LogicalNode, target_nodes: dict[str, LogicalNode]) -> None:
    """Decompose ``LayerNormalization`` / ``LayerNorm`` into canonical array primitives.

    Args:
        node (LogicalNode): Composite layer normalization node.
        target_nodes (dict[str, LogicalNode]): Mutable destination node dictionary.
    """
    b = _PrimitiveBuilder(target_nodes, node.id)
    shape = _norm_shape_tuple(node)
    x_id = node.inputs[0]
    axis = _attr_int(node.attributes, "axis", -1)
    eps = _attr_float(node.attributes, "epsilon", _attr_float(node.attributes, "eps", 1e-5))
    mean_id = b.emit("ReduceMean", [x_id], attrs={"axes": [axis], "keepdims": 1})
    diff = b.emit("Sub", [x_id, mean_id], shape_meta=shape)
    var = b.emit("ReduceMean", [b.emit("Mul", [diff, diff], shape_meta=shape)], attrs={"axes": [axis], "keepdims": 1})
    denom = b.emit("Sqrt", [b.emit("Add", [var, b.const(eps)])])
    has_scale = len(node.inputs) > 1
    has_bias = len(node.inputs) > 2
    curr = b.emit("Div", [diff, denom], shape_meta=shape, node_id=None if has_scale else node.id)
    if has_scale:
        curr = b.emit("Mul", [curr, node.inputs[1]], shape_meta=shape, node_id=None if has_bias else node.id)
    if has_bias:
        b.emit("Add", [curr, node.inputs[2]], shape_meta=shape, node_id=node.id)


def decompose_batchnorm(node: LogicalNode, target_nodes: dict[str, LogicalNode]) -> None:
    """Decompose ``BatchNormalization`` / ``BatchNorm`` into canonical array primitives.

    Args:
        node (LogicalNode): Composite batch normalization node.
        target_nodes (dict[str, LogicalNode]): Mutable destination node dictionary.
    """
    b = _PrimitiveBuilder(target_nodes, node.id)
    shape = _norm_shape_tuple(node)
    x_id = node.inputs[0]
    eps = _attr_float(node.attributes, "epsilon", _attr_float(node.attributes, "eps", 1e-5))
    if len(node.inputs) >= 5:
        mean_id = node.inputs[3]
        var_id = node.inputs[4]
        diff = b.emit("Sub", [x_id, mean_id], shape_meta=shape)
    else:
        mean_id = b.emit("ReduceMean", [x_id], attrs={"axes": [0], "keepdims": 1})
        diff = b.emit("Sub", [x_id, mean_id], shape_meta=shape)
        var_id = b.emit(
            "ReduceMean", [b.emit("Mul", [diff, diff], shape_meta=shape)], attrs={"axes": [0], "keepdims": 1}
        )
    denom = b.emit("Sqrt", [b.emit("Add", [var_id, b.const(eps)])])
    has_scale = len(node.inputs) > 1
    has_bias = len(node.inputs) > 2
    curr = b.emit("Div", [diff, denom], shape_meta=shape, node_id=None if has_scale else node.id)
    if has_scale:
        curr = b.emit("Mul", [curr, node.inputs[1]], shape_meta=shape, node_id=None if has_bias else node.id)
    if has_bias:
        b.emit("Add", [curr, node.inputs[2]], shape_meta=shape, node_id=node.id)


def decompose_activation(node: LogicalNode, target_nodes: dict[str, LogicalNode]) -> None:
    """Decompose ``Gelu``, ``Silu``, ``Softmax``, ``LogSoftmax``, ``SwiGLU``, and ``GeGLU``.

    Args:
        node (LogicalNode): Composite activation or gated linear unit node.
        target_nodes (dict[str, LogicalNode]): Mutable destination node dictionary.
    """
    b = _PrimitiveBuilder(target_nodes, node.id)
    shape = _norm_shape_tuple(node)
    op = node.op_type
    if op in ("Gelu", "GELU"):
        _emit_gelu_chain(b, node.inputs[0], shape, node.id)
        return
    if op in ("Silu", "SiLU"):
        _emit_silu_chain(b, node.inputs[0], shape, node.id)
        return
    if op in ("Softmax", "LogSoftmax"):
        axis = _attr_int(node.attributes, "axis", -1)
        _emit_softmax_chain(b, node.inputs[0], axis, shape, log_mode=(op == "LogSoftmax"), final_id=node.id)
        return

    # SwiGLU / GeGLU (2-input [x, gate] or 1-input split-half)
    if len(node.inputs) >= 2:
        val_id, gate_id = node.inputs[0], node.inputs[1]
    else:
        axis = _attr_int(node.attributes, "dim", -1)
        val_id = b.emit(
            "Slice", [node.inputs[0]], attrs={"starts": [0], "ends": [2147483647], "axes": [axis], "steps": [2]}
        )
        gate_id = b.emit(
            "Slice", [node.inputs[0]], attrs={"starts": [1], "ends": [2147483647], "axes": [axis], "steps": [2]}
        )
    act_gate = (
        _emit_silu_chain(b, gate_id, shape, None) if op == "SwiGLU" else _emit_gelu_chain(b, gate_id, shape, None)
    )
    b.emit("Mul", [val_id, act_gate], shape_meta=shape, node_id=node.id)


def decompose_rope(node: LogicalNode, target_nodes: dict[str, LogicalNode]) -> None:
    """Decompose ``RoPE`` / ``Rope`` into ``Slice``, ``Sin``, ``Cos``, ``Mul``, ``Sub``, ``Add``, and ``Concat``.

    Args:
        node (LogicalNode): Composite Rotary Positional Embedding node.
        target_nodes (dict[str, LogicalNode]): Mutable destination node dictionary.
    """
    b = _PrimitiveBuilder(target_nodes, node.id)
    shape = _norm_shape_tuple(node)
    x_id = node.inputs[0]
    x_even = b.emit("Slice", [x_id], attrs={"starts": [0], "ends": [2147483647], "axes": [-1], "steps": [2]})
    x_odd = b.emit("Slice", [x_id], attrs={"starts": [1], "ends": [2147483647], "axes": [-1], "steps": [2]})
    if len(node.inputs) >= 3:
        cos_id, sin_id = node.inputs[1], node.inputs[2]
    else:
        angle = b.const(float(_attr_int(node.attributes, "offset", 0)))
        cos_id = b.emit("Cos", [angle])
        sin_id = b.emit("Sin", [angle])
    out_even = b.emit("Sub", [b.emit("Mul", [x_even, cos_id]), b.emit("Mul", [x_odd, sin_id])])
    out_odd = b.emit("Add", [b.emit("Mul", [x_even, sin_id]), b.emit("Mul", [x_odd, cos_id])])
    b.emit("Concat", [out_even, out_odd], attrs={"axis": -1}, shape_meta=shape, node_id=node.id)


def decompose_attention(node: LogicalNode, target_nodes: dict[str, LogicalNode]) -> None:
    """Decompose ``ScaledDotProductAttention``, ``MultiHeadAttention``, and ``GroupedQueryAttention`` into primitives.

    Args:
        node (LogicalNode): Composite attention node.
        target_nodes (dict[str, LogicalNode]): Mutable destination node dictionary.
    """
    b = _PrimitiveBuilder(target_nodes, node.id)
    shape = _norm_shape_tuple(node)
    q_id, k_id, v_id = node.inputs[0], node.inputs[1], node.inputs[2]
    num_heads = _attr_int(node.attributes, "num_heads", 1)
    num_kv_heads = _attr_int(node.attributes, "num_kv_heads", num_heads)
    if num_kv_heads > 0 and num_heads > num_kv_heads and num_heads % num_kv_heads == 0:
        rep = num_heads // num_kv_heads
        k_id = b.emit("Concat", [k_id for _ in range(rep)], attrs={"axis": 1})
        v_id = b.emit("Concat", [v_id for _ in range(rep)], attrs={"axis": 1})

    k_t = b.emit("Transpose", [k_id], attrs={"perm": [0, 1, 3, 2]} if shape and len(shape) == 4 else {})
    raw_scores = b.emit("MatMul", [q_id, k_t])
    scale = _attr_float(node.attributes, "scale", 1.0)
    scores = b.emit("Mul", [raw_scores, b.const(scale)]) if scale != 1.0 else raw_scores

    soft_cap = _attr_float(node.attributes, "soft_cap", 0.0)
    if soft_cap > 0.0:
        cap_c = b.const(soft_cap)
        scores = b.emit("Mul", [b.emit("Tanh", [b.emit("Div", [scores, cap_c])]), cap_c])

    if len(node.inputs) > 3:
        scores = b.emit("Add", [scores, node.inputs[3]])

    weights = _emit_softmax_chain(b, scores, -1, None, log_mode=False, final_id=None)
    b.emit("MatMul", [weights, v_id], shape_meta=shape, node_id=node.id)


def decompose_onehot(node: LogicalNode, target_nodes: dict[str, LogicalNode]) -> None:
    """Decompose ``OneHot`` into ``Reshape``, ``Equal``, and ``Where`` primitives.

    Args:
        node (LogicalNode): Composite ``OneHot`` node.
        target_nodes (dict[str, LogicalNode]): Mutable destination node dictionary.
    """
    b = _PrimitiveBuilder(target_nodes, node.id)
    shape = _norm_shape_tuple(node)
    idx_id = node.inputs[0]
    depth = max(1, _attr_int(node.attributes, "depth", 2))
    classes = b.const(list(range(depth)))
    expanded = b.emit("Reshape", [idx_id], attrs={"shape": [-1, 1]})
    eq = b.emit("Equal", [expanded, classes])
    b.emit("Where", [eq, b.const(1.0), b.const(0.0)], shape_meta=shape, node_id=node.id)


__all__ = [
    "decompose_activation",
    "decompose_attention",
    "decompose_batchnorm",
    "decompose_layernorm",
    "decompose_onehot",
    "decompose_rmsnorm",
    "decompose_rope",
]
