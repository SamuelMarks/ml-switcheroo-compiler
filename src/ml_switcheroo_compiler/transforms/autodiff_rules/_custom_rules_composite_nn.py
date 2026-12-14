"""Autodiff VJP and JVP rules for composite neural network norms, gated activations, RoPE, and attention ops."""

from __future__ import annotations

from collections.abc import Sequence

from ml_switcheroo_ir import LogicalGraph, LogicalNode, ShapeMetadataType

from ml_switcheroo_compiler.transforms._autodiff_nn_vjp_rules import (
    _batch_norm_vjp,
    _layer_norm_vjp,
    _rms_norm_vjp,
)
from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_common import _node_shape_meta
from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_shape_window import (
    _emit_ad_node,
    _first_tangent,
    _pad_unconnected,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.common import UnconnectedGradients
from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import register_jvp
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import register_vjp


def _tangent_at(tangents: Sequence[str] | str, idx: int) -> str:
    """Extract tangent identifier at positional index ``idx`` (or ``''`` if absent).

    Args:
        tangents (Sequence[str] | str): Single tangent ID or tangent sequence.
        idx (int): Positional operand index.

    Returns:
        str: Tangent ID at ``idx`` or empty string.
    """
    if isinstance(tangents, (list, tuple)):
        return str(tangents[idx]) if idx < len(tangents) else ""
    return str(tangents) if idx == 0 else ""


def _norm_jvp_impl(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str, eps_default: float) -> str:
    """Compute forward-mode JVP for RMS/Layer/Batch normalization using canonical ops.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal normalization node.
        tangents (Sequence[str] | str): Input tangents ``(dx[, dgamma, dbeta])``.
        eps_default (float): Fallback numerical epsilon.

    Returns:
        str: Output tangent node ID.
    """
    x_id = node.inputs[0]
    t_x = _tangent_at(tangents, 0)
    raw_eps = (node.attributes or {}).get("eps", (node.attributes or {}).get("epsilon", eps_default))
    eps_val = float(raw_eps) if isinstance(raw_eps, (int, float)) and not isinstance(raw_eps, bool) else eps_default
    out_shape = node.shape_metadata

    x_sq = _emit_ad_node(graph, "Mul", [x_id, x_id], shape_meta=out_shape, prefix="norm_jvp")
    ms = _emit_ad_node(graph, "ReduceMean", [x_sq], attrs={"axes": [-1], "keepdims": 1}, prefix="norm_jvp")
    eps_c = _emit_ad_node(graph, "Constant", [], attrs={"value": eps_val}, shape_meta=(), prefix="norm_jvp")
    rms = _emit_ad_node(graph, "Sqrt", [_emit_ad_node(graph, "Add", [ms, eps_c], prefix="norm_jvp")], prefix="norm_jvp")
    out_t = _emit_ad_node(graph, "Div", [t_x, rms], shape_meta=out_shape, prefix="norm_jvp")
    if len(node.inputs) > 1:
        out_t = _emit_ad_node(graph, "Mul", [out_t, node.inputs[1]], shape_meta=out_shape, prefix="norm_jvp")
    return out_t


@register_vjp("RmsNorm")
def rms_norm_alias_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP alias for ``RmsNorm`` delegating to ``_rms_norm_vjp``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``RmsNorm`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints matching primal arity.
    """
    return _rms_norm_vjp(graph, node, cotangent)


@register_jvp("RMSNorm")
def rms_norm_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``RMSNorm``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``RMSNorm`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _norm_jvp_impl(graph, node, tangents, 1e-6)


@register_jvp("RmsNorm")
def rms_norm_alias_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP alias for ``RmsNorm``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``RmsNorm`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _norm_jvp_impl(graph, node, tangents, 1e-6)


@register_vjp("BatchNormalization")
def batch_normalization_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``BatchNormalization`` delegating to ``_batch_norm_vjp``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``BatchNormalization`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints matching primal arity.
    """
    return _batch_norm_vjp(graph, node, cotangent)


@register_jvp("BatchNormalization")
def batch_normalization_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``BatchNormalization``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``BatchNormalization`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _norm_jvp_impl(graph, node, tangents, 1e-5)


@register_jvp("BatchNorm")
def batch_norm_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``BatchNorm``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``BatchNorm`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _norm_jvp_impl(graph, node, tangents, 1e-5)


@register_vjp("LayerNormalization")
def layer_normalization_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``LayerNormalization`` delegating to ``_layer_norm_vjp``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``LayerNormalization`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints matching primal arity.
    """
    return _layer_norm_vjp(graph, node, cotangent)


@register_jvp("LayerNormalization")
def layer_normalization_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``LayerNormalization``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``LayerNormalization`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _norm_jvp_impl(graph, node, tangents, 1e-5)


@register_jvp("LayerNorm")
def layer_norm_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``LayerNorm``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``LayerNorm`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _norm_jvp_impl(graph, node, tangents, 1e-5)


def _silu_deriv_factor(
    graph: LogicalGraph, x_id: str, shape_meta: ShapeMetadataType | Sequence[int | str] | None
) -> str:
    """Emit ``sigmoid(x) * (1 + x * (1 - sigmoid(x)))`` derivative factor for ``Silu``.

    Args:
        graph (LogicalGraph): Target autodiff graph.
        x_id (str): Primal input node ID.
        shape_meta (ShapeMetadataType | Sequence[int | str] | None): Optional shape metadata.

    Returns:
        str: Derivative multiplier node ID.
    """
    sig = _emit_ad_node(graph, "Sigmoid", [x_id], shape_meta=shape_meta, prefix="silu_d")
    one = _emit_ad_node(graph, "Constant", [], attrs={"value": 1.0}, shape_meta=(), prefix="silu_d")
    one_minus_sig = _emit_ad_node(graph, "Sub", [one, sig], shape_meta=shape_meta, prefix="silu_d")
    x_sig = _emit_ad_node(graph, "Mul", [x_id, sig], shape_meta=shape_meta, prefix="silu_d")
    term2 = _emit_ad_node(graph, "Mul", [x_sig, one_minus_sig], shape_meta=shape_meta, prefix="silu_d")
    return _emit_ad_node(graph, "Add", [sig, term2], shape_meta=shape_meta, prefix="silu_d")


def _silu_vjp_impl(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Compute reverse-mode VJP for ``Silu`` / ``SiLU``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Silu`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str, ...]: Single-element input adjoint tuple.
    """
    x_id = node.inputs[0]
    shape_x = _node_shape_meta(graph, x_id)
    deriv = _silu_deriv_factor(graph, x_id, shape_x)
    return (_emit_ad_node(graph, "Mul", [cotangent, deriv], shape_meta=shape_x, prefix="silu_vjp"),)


def _silu_jvp_impl(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Compute forward-mode JVP for ``Silu`` / ``SiLU``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Silu`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    deriv = _silu_deriv_factor(graph, node.inputs[0], node.shape_metadata)
    return _emit_ad_node(
        graph, "Mul", [_first_tangent(tangents), deriv], shape_meta=node.shape_metadata, prefix="silu_jvp"
    )


@register_vjp("Silu")
def silu_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Reverse-mode VJP for ``Silu``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Silu`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str, ...]: Single-element input adjoint tuple.
    """
    return _silu_vjp_impl(graph, node, cotangent)


@register_jvp("Silu")
def silu_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``Silu``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Silu`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _silu_jvp_impl(graph, node, tangents)


@register_vjp("SiLU")
def silu_caps_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Reverse-mode VJP alias for ``SiLU``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``SiLU`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str, ...]: Single-element input adjoint tuple.
    """
    return _silu_vjp_impl(graph, node, cotangent)


@register_jvp("SiLU")
def silu_caps_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP alias for ``SiLU``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``SiLU`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _silu_jvp_impl(graph, node, tangents)


def _gelu_deriv_factor(
    graph: LogicalGraph, x_id: str, shape_meta: ShapeMetadataType | Sequence[int | str] | None
) -> str:
    """Emit smooth GELU derivative factor ``0.5*(1 + tanh(z)) + 0.5*x*(1 - tanh(z)^2)*dz`` via canonical ops.

    Args:
        graph (LogicalGraph): Target autodiff graph.
        x_id (str): Primal gate input node ID.
        shape_meta (ShapeMetadataType | Sequence[int | str] | None): Optional shape metadata.

    Returns:
        str: GELU derivative multiplier node ID.
    """
    c_half = _emit_ad_node(graph, "Constant", [], attrs={"value": 0.5}, shape_meta=(), prefix="gelu_d")
    c_one = _emit_ad_node(graph, "Constant", [], attrs={"value": 1.0}, shape_meta=(), prefix="gelu_d")
    c_k = _emit_ad_node(graph, "Constant", [], attrs={"value": 0.7978845608}, shape_meta=(), prefix="gelu_d")
    z = _emit_ad_node(graph, "Mul", [c_k, x_id], shape_meta=shape_meta, prefix="gelu_d")
    th = _emit_ad_node(graph, "Tanh", [z], shape_meta=shape_meta, prefix="gelu_d")
    cdf = _emit_ad_node(
        graph,
        "Mul",
        [c_half, _emit_ad_node(graph, "Add", [c_one, th], shape_meta=shape_meta, prefix="gelu_d")],
        shape_meta=shape_meta,
        prefix="gelu_d",
    )
    sech2 = _emit_ad_node(
        graph,
        "Sub",
        [c_one, _emit_ad_node(graph, "Mul", [th, th], shape_meta=shape_meta, prefix="gelu_d")],
        shape_meta=shape_meta,
        prefix="gelu_d",
    )
    pdf_term = _emit_ad_node(
        graph,
        "Mul",
        [_emit_ad_node(graph, "Mul", [c_half, x_id], shape_meta=shape_meta, prefix="gelu_d"), sech2],
        shape_meta=shape_meta,
        prefix="gelu_d",
    )
    return _emit_ad_node(graph, "Add", [cdf, pdf_term], shape_meta=shape_meta, prefix="gelu_d")


def _gated_glu_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
    *,
    gate_op: str,
) -> tuple[str, ...]:
    """Compute reverse-mode VJP for 1-input or 2-input ``SwiGLU`` / ``GeGLU``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``SwiGLU`` or ``GeGLU`` node.
        cotangent (str): Upstream output cotangent node ID.
        gate_op (str): Activation op applied to gate (``'Silu'`` or ``'Gelu'``).

    Returns:
        tuple[str, ...]: Adjoint tuple matching 1-input or 2-input primal signature.
    """
    deriv_fn = _silu_deriv_factor if gate_op == "Silu" else _gelu_deriv_factor
    if len(node.inputs) >= 2:
        x_id, gate_id = node.inputs[0], node.inputs[1]
        sx, sg = _node_shape_meta(graph, x_id), _node_shape_meta(graph, gate_id)
        act_gate = _emit_ad_node(graph, gate_op, [gate_id], shape_meta=sg, prefix="glu_vjp")
        dx = _emit_ad_node(graph, "Mul", [cotangent, act_gate], shape_meta=sx, prefix="glu_vjp")
        dact = deriv_fn(graph, gate_id, sg)
        dgate = _emit_ad_node(
            graph,
            "Mul",
            [_emit_ad_node(graph, "Mul", [cotangent, x_id], shape_meta=sg, prefix="glu_vjp"), dact],
            shape_meta=sg,
            prefix="glu_vjp",
        )
        return (dx, dgate)

    inp_id = node.inputs[0]
    axis_val = (node.attributes or {}).get("dim", -1)
    sp_id = _emit_ad_node(graph, "Split", [inp_id], attrs={"axis": axis_val, "num_outputs": 2}, prefix="glu_vjp")
    act_half = _emit_ad_node(graph, gate_op, [sp_id], shape_meta=node.shape_metadata, prefix="glu_vjp")
    dx_half = _emit_ad_node(graph, "Mul", [cotangent, act_half], shape_meta=node.shape_metadata, prefix="glu_vjp")
    dg_half = _emit_ad_node(
        graph,
        "Mul",
        [cotangent, deriv_fn(graph, sp_id, node.shape_metadata)],
        shape_meta=node.shape_metadata,
        prefix="glu_vjp",
    )
    joined = _emit_ad_node(
        graph,
        "Concat",
        [dx_half, dg_half],
        attrs={"axis": axis_val},
        shape_meta=_node_shape_meta(graph, inp_id),
        prefix="glu_vjp",
    )
    return (joined,)


def _gated_glu_jvp(
    graph: LogicalGraph,
    node: LogicalNode,
    tangents: Sequence[str] | str,
    *,
    gate_op: str,
) -> str:
    """Compute forward-mode JVP for 1-input or 2-input ``SwiGLU`` / ``GeGLU``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``SwiGLU`` or ``GeGLU`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).
        gate_op (str): Activation op applied to gate (``'Silu'`` or ``'Gelu'``).

    Returns:
        str: Output tangent node ID.
    """
    deriv_fn = _silu_deriv_factor if gate_op == "Silu" else _gelu_deriv_factor
    if len(node.inputs) >= 2:
        x_id, gate_id = node.inputs[0], node.inputs[1]
        tx, tg = _tangent_at(tangents, 0), _tangent_at(tangents, 1)
        act_g = _emit_ad_node(graph, gate_op, [gate_id], shape_meta=node.shape_metadata, prefix="glu_jvp")
        term1 = _emit_ad_node(graph, "Mul", [tx, act_g], shape_meta=node.shape_metadata, prefix="glu_jvp")
        dact = deriv_fn(graph, gate_id, node.shape_metadata)
        term2 = _emit_ad_node(
            graph,
            "Mul",
            [_emit_ad_node(graph, "Mul", [x_id, dact], shape_meta=node.shape_metadata, prefix="glu_jvp"), tg],
            shape_meta=node.shape_metadata,
            prefix="glu_jvp",
        )
        return _emit_ad_node(graph, "Add", [term1, term2], shape_meta=node.shape_metadata, prefix="glu_jvp")

    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "Mul",
        [t0, deriv_fn(graph, node.inputs[0], node.shape_metadata)],
        shape_meta=node.shape_metadata,
        prefix="glu_jvp",
    )


@register_vjp("SwiGLU")
def swiglu_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Reverse-mode VJP for ``SwiGLU``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``SwiGLU`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str, ...]: Input adjoint tuple.
    """
    return _gated_glu_vjp(graph, node, cotangent, gate_op="Silu")


@register_jvp("SwiGLU")
def swiglu_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``SwiGLU``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``SwiGLU`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _gated_glu_jvp(graph, node, tangents, gate_op="Silu")


@register_vjp("GeGLU")
def geglu_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str, ...]:
    """Reverse-mode VJP for ``GeGLU``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``GeGLU`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str, ...]: Input adjoint tuple.
    """
    return _gated_glu_vjp(graph, node, cotangent, gate_op="Gelu")


@register_jvp("GeGLU")
def geglu_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``GeGLU``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``GeGLU`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _gated_glu_jvp(graph, node, tangents, gate_op="Gelu")


def _rope_vjp_impl(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for orthogonal Rotary Positional Embedding (``RoPE`` / ``Rope``).

    Applies inverse rotation (negated ``sin`` when ``(x, cos, sin)`` are supplied, or ``inverse=True``
    attribute for 1-input ``RoPE``) to ``cotangent``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``RoPE`` or ``Rope`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Adjoint for ``x`` (plus ``ZERO`` for ``cos``/``sin``).
    """
    x_shape = _node_shape_meta(graph, node.inputs[0])
    attrs = dict(node.attributes or {})
    if len(node.inputs) >= 3:
        cos_id, sin_id = node.inputs[1], node.inputs[2]
        neg_sin = _emit_ad_node(graph, "Neg", [sin_id], shape_meta=_node_shape_meta(graph, sin_id), prefix="rope_vjp")
        dx = _emit_ad_node(
            graph,
            "RoPE",
            [cotangent, cos_id, neg_sin],
            attrs=attrs,
            shape_meta=x_shape,
            prefix="rope_vjp",
        )
    else:
        inv_attrs = {**attrs, "inverse": True}
        dx = _emit_ad_node(graph, "RoPE", [cotangent], attrs=inv_attrs, shape_meta=x_shape, prefix="rope_vjp")
    return _pad_unconnected(dx, len(node.inputs))


def _rope_jvp_impl(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for linear orthogonal ``RoPE`` / ``Rope``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``RoPE`` or ``Rope`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Rotated tangent node ID.
    """
    t0 = _first_tangent(tangents)
    return _emit_ad_node(
        graph,
        "RoPE",
        [t0, *node.inputs[1:]],
        attrs=dict(node.attributes or {}),
        shape_meta=node.shape_metadata,
        prefix="rope_jvp",
    )


@register_vjp("RoPE")
def rope_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``RoPE``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``RoPE`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints.
    """
    return _rope_vjp_impl(graph, node, cotangent)


@register_jvp("RoPE")
def rope_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``RoPE``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``RoPE`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _rope_jvp_impl(graph, node, tangents)


@register_vjp("Rope")
def rope_alias_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP alias for ``Rope``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``Rope`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints.
    """
    return _rope_vjp_impl(graph, node, cotangent)


@register_jvp("Rope")
def rope_alias_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP alias for ``Rope``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``Rope`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _rope_jvp_impl(graph, node, tangents)


def _attention_vjp_impl(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Compute canonical reverse-mode VJP ``(dQ, dK, dV[, ZERO])`` for attention operators.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``ScaledDotProductAttention``, ``MultiHeadAttention``, or ``GroupedQueryAttention``.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints matching primal arity.
    """
    q_id, k_id, v_id = node.inputs[0], node.inputs[1], node.inputs[2]
    sq = _node_shape_meta(graph, q_id)
    sk = _node_shape_meta(graph, k_id)
    sv = _node_shape_meta(graph, v_id)

    k_t = _emit_ad_node(graph, "Transpose", [k_id], prefix="attn_vjp")
    scores = _emit_ad_node(graph, "MatMul", [q_id, k_t], prefix="attn_vjp")
    weights = _emit_ad_node(graph, "Softmax", [scores], attrs={"axis": -1}, prefix="attn_vjp")

    w_t = _emit_ad_node(graph, "Transpose", [weights], prefix="attn_vjp")
    dv = _emit_ad_node(graph, "MatMul", [w_t, cotangent], shape_meta=sv, prefix="attn_vjp")

    v_t = _emit_ad_node(graph, "Transpose", [v_id], prefix="attn_vjp")
    dw = _emit_ad_node(graph, "MatMul", [cotangent, v_t], prefix="attn_vjp")
    dw_w = _emit_ad_node(graph, "Mul", [dw, weights], prefix="attn_vjp")
    dot_sum = _emit_ad_node(graph, "ReduceSum", [dw_w], attrs={"axes": [-1], "keepdims": 1}, prefix="attn_vjp")
    dscores = _emit_ad_node(
        graph,
        "Mul",
        [weights, _emit_ad_node(graph, "Sub", [dw, dot_sum], prefix="attn_vjp")],
        prefix="attn_vjp",
    )

    dq = _emit_ad_node(graph, "MatMul", [dscores, k_id], shape_meta=sq, prefix="attn_vjp")
    dscores_t = _emit_ad_node(graph, "Transpose", [dscores], prefix="attn_vjp")
    dk = _emit_ad_node(graph, "MatMul", [dscores_t, q_id], shape_meta=sk, prefix="attn_vjp")

    adjs: list[str | UnconnectedGradients] = [dq, dk, dv]
    for _ in range(max(0, len(node.inputs) - 3)):
        adjs.append(UnconnectedGradients.ZERO)
    return tuple(adjs)


def _attention_jvp_impl(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Compute canonical forward-mode JVP for attention operators.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal attention node.
        tangents (Sequence[str] | str): Input tangents ``(dQ, dK, dV[, dMask])``.

    Returns:
        str: Output tangent node ID.
    """
    q_id, k_id, v_id = node.inputs[0], node.inputs[1], node.inputs[2]
    dq = _tangent_at(tangents, 0)
    dk = _tangent_at(tangents, 1)
    dv = _tangent_at(tangents, 2)

    k_t = _emit_ad_node(graph, "Transpose", [k_id], prefix="attn_jvp")
    dk_t = _emit_ad_node(graph, "Transpose", [dk], prefix="attn_jvp")
    scores = _emit_ad_node(graph, "MatMul", [q_id, k_t], prefix="attn_jvp")
    weights = _emit_ad_node(graph, "Softmax", [scores], attrs={"axis": -1}, prefix="attn_jvp")

    dscores = _emit_ad_node(
        graph,
        "Add",
        [
            _emit_ad_node(graph, "MatMul", [dq, k_t], prefix="attn_jvp"),
            _emit_ad_node(graph, "MatMul", [q_id, dk_t], prefix="attn_jvp"),
        ],
        prefix="attn_jvp",
    )
    ds_w = _emit_ad_node(graph, "Mul", [weights, dscores], prefix="attn_jvp")
    s_sum = _emit_ad_node(graph, "ReduceSum", [ds_w], attrs={"axes": [-1], "keepdims": 1}, prefix="attn_jvp")
    dw = _emit_ad_node(
        graph,
        "Sub",
        [ds_w, _emit_ad_node(graph, "Mul", [weights, s_sum], prefix="attn_jvp")],
        prefix="attn_jvp",
    )
    return _emit_ad_node(
        graph,
        "Add",
        [
            _emit_ad_node(graph, "MatMul", [dw, v_id], shape_meta=node.shape_metadata, prefix="attn_jvp"),
            _emit_ad_node(graph, "MatMul", [weights, dv], shape_meta=node.shape_metadata, prefix="attn_jvp"),
        ],
        shape_meta=node.shape_metadata,
        prefix="attn_jvp",
    )


@register_vjp("ScaledDotProductAttention")
def sdpa_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``ScaledDotProductAttention``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``ScaledDotProductAttention`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints ``(dQ, dK, dV[, ZERO])``.
    """
    return _attention_vjp_impl(graph, node, cotangent)


@register_jvp("ScaledDotProductAttention")
def sdpa_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``ScaledDotProductAttention``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``ScaledDotProductAttention`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _attention_jvp_impl(graph, node, tangents)


@register_vjp("MultiHeadAttention")
def mha_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``MultiHeadAttention``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``MultiHeadAttention`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints ``(dQ, dK, dV[, ZERO])``.
    """
    return _attention_vjp_impl(graph, node, cotangent)


@register_jvp("MultiHeadAttention")
def mha_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``MultiHeadAttention``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``MultiHeadAttention`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _attention_jvp_impl(graph, node, tangents)


@register_vjp("GroupedQueryAttention")
def gqa_vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP for ``GroupedQueryAttention``.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal ``GroupedQueryAttention`` node.
        cotangent (str): Upstream output cotangent node ID.

    Returns:
        tuple[str | UnconnectedGradients, ...]: Input adjoints ``(dQ, dK, dV[, ZERO])``.
    """
    return _attention_vjp_impl(graph, node, cotangent)


@register_jvp("GroupedQueryAttention")
def gqa_jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
    """Forward-mode JVP for ``GroupedQueryAttention``.

    Args:
        graph (LogicalGraph): Target forward-mode graph.
        node (LogicalNode): Primal ``GroupedQueryAttention`` node.
        tangents (Sequence[str] | str): Input tangent ID(s).

    Returns:
        str: Output tangent node ID.
    """
    return _attention_jvp_impl(graph, node, tangents)


__all__ = [
    "batch_norm_jvp",
    "batch_normalization_jvp",
    "batch_normalization_vjp",
    "geglu_jvp",
    "geglu_vjp",
    "gqa_jvp",
    "gqa_vjp",
    "layer_norm_jvp",
    "layer_normalization_jvp",
    "layer_normalization_vjp",
    "mha_jvp",
    "mha_vjp",
    "rms_norm_alias_jvp",
    "rms_norm_alias_vjp",
    "rms_norm_jvp",
    "rope_alias_jvp",
    "rope_alias_vjp",
    "rope_jvp",
    "rope_vjp",
    "sdpa_jvp",
    "sdpa_vjp",
    "silu_caps_jvp",
    "silu_caps_vjp",
    "silu_jvp",
    "silu_vjp",
    "swiglu_jvp",
    "swiglu_vjp",
]
