"""Attention operations (`ScaledDotProductAttention`, `MultiHeadAttention`, `GroupedQueryAttention`)."""

from __future__ import annotations

import math

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import OpValue, ShapeDim, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig, ensure_tensor
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node


def _infer_attention_output_shape(q: OpValue, v: OpValue) -> tuple[ShapeDim, ...]:
    """Infer attention output shape ``(*q.shape[:-1], v.shape[-1])`` preserving symbolic dimensions.

    Args:
        q (OpValue): Query tensor or shape-bearing operand.
        v (OpValue): Value tensor or shape-bearing operand.

    Returns:
        tuple[ShapeDim, ...]: Output shape tuple.
    """
    q_shape: tuple[ShapeDim, ...] = tuple(q.shape) if isinstance(q, Tensor) else extract_shape(q)
    v_shape: tuple[ShapeDim, ...] = tuple(v.shape) if isinstance(v, Tensor) else extract_shape(v)
    if not q_shape:
        return ()
    if not v_shape:
        return q_shape
    return (*q_shape[:-1], v_shape[-1])


def _resolve_head_counts(
    q: Tensor,
    k: Tensor,
    kwargs: dict[str, int | float | bool | None],
) -> tuple[int, int]:
    """Resolve ``(num_heads, num_kv_heads)`` from keyword overrides or 4-D tensor shapes.

    Args:
        q (Tensor): Query tensor.
        k (Tensor): Key tensor.
        kwargs (dict[str, int | float | bool | None]): Optional ``num_heads`` and ``num_kv_heads`` overrides.

    Returns:
        tuple[int, int]: Positive ``(num_heads, num_kv_heads)`` head counts.
    """
    raw_nh = kwargs.get("num_heads")
    raw_nkv = kwargs.get("num_kv_heads")
    default_nh = int(q.shape[-3]) if len(q.shape) >= 4 and isinstance(q.shape[-3], int) else 1
    default_nkv = int(k.shape[-3]) if len(k.shape) >= 4 and isinstance(k.shape[-3], int) else default_nh
    nh = int(raw_nh) if isinstance(raw_nh, int) and not isinstance(raw_nh, bool) else default_nh
    nkv = int(raw_nkv) if isinstance(raw_nkv, int) and not isinstance(raw_nkv, bool) else default_nkv
    return max(1, nh), max(1, nkv)


def _qk_rms_normalize(t: Tensor, eps: float = 1e-6) -> Tensor:
    """Apply last-axis RMS normalization to query or key projections.

    Args:
        t (Tensor): Input query or key tensor.
        eps (float): Numerical stability constant added to mean squared norm.

    Returns:
        Tensor: RMS-normalized tensor with identical shape.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.ops.binary import add, divide, multiply
        from ml_switcheroo_compiler.ops.reductions import mean
        from ml_switcheroo_compiler.ops.unary import sqrt

        sq = ensure_tensor(multiply(t, t))
        ms = ensure_tensor(mean(sq, axis=-1, keepdims=True))
        denom = ensure_tensor(sqrt(ensure_tensor(add(ms, eps))))
        return ensure_tensor(divide(t, denom))

    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

    sq_t = dispatch_op("Mul", t, t)
    ms_t = _emit_shape_node(
        "ReduceMean",
        [sq_t],
        {"axes": [-1], "keepdims": 1},
        (*t.shape[:-1], 1) if t.shape else (),
        t.dtype,
    )
    denom_t = dispatch_op("Sqrt", dispatch_op("Add", ms_t, eps))
    return dispatch_op("Div", t, denom_t)


def _repeat_kv_heads(kv: Tensor, num_heads: int, num_kv_heads: int) -> Tensor:
    """Repeat key/value heads along axis ``-3`` for Grouped-Query Attention (GQA).

    Args:
        kv (Tensor): Key or value tensor of shape ``(B, H_kv, T, D)``.
        num_heads (int): Number of query heads ``H``.
        num_kv_heads (int): Number of key/value heads ``H_kv``.

    Returns:
        Tensor: Expanded tensor of shape ``(B, H, T, D)`` when ``H > H_kv``, else ``kv`` unchanged.

    Raises:
        ValueError: If ``num_heads`` is not an integer multiple of ``num_kv_heads``.
    """
    if num_heads == num_kv_heads or len(kv.shape) < 4:
        return kv
    if num_heads % num_kv_heads != 0:
        msg = f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
        raise ValueError(msg)

    from ml_switcheroo_compiler.ops.shape.api import expand_dims, reshape
    from ml_switcheroo_compiler.ops.shape.joining import concatenate

    repeat_factor = num_heads // num_kv_heads
    head_axis = len(kv.shape) - 3
    expanded = ensure_tensor(expand_dims(kv, axis=head_axis + 1))
    tiled = ensure_tensor(concatenate([expanded for _ in range(repeat_factor)], axis=head_axis + 1))
    target_shape = (*kv.shape[:head_axis], num_heads, *kv.shape[head_axis + 1 :])
    return ensure_tensor(reshape(tiled, target_shape))


def _apply_causal_mask_eager(scores: Tensor) -> Tensor:
    """Apply an upper-triangular causal attention mask (``-1e9`` above diagonal) in eager mode.

    Args:
        scores (Tensor): Attention score tensor of shape ``(..., T_q, T_k)``.

    Returns:
        Tensor: Causally masked attention score tensor.
    """
    from ml_switcheroo_compiler.ops.binary import add, multiply

    if len(scores.shape) < 2:
        return scores
    t_q = int(scores.shape[-2]) if isinstance(scores.shape[-2], int) else 0
    t_k = int(scores.shape[-1]) if isinstance(scores.shape[-1], int) else 0
    if t_q <= 1 or t_k <= 1:
        return scores

    backend = get_active_backend()
    ones_arr = execute_eager_backend_op(backend, "Ones", (t_q, t_k))
    mask_arr = execute_eager_backend_op(backend, "Triu", ones_arr, k=1)
    mask_tensor = Tensor(mask_arr, TensorConfig((t_q, t_k), scores.dtype, scores.device))
    neg_inf_mask = ensure_tensor(multiply(mask_tensor, -1e9))
    return ensure_tensor(add(scores, neg_inf_mask))


def _eager_attention_core(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None,
    *,
    causal: bool,
    soft_cap: float | None,
    normalize_qk: bool,
    extra: dict[str, int | float | bool | None],
) -> Tensor:
    """Evaluate Multi-Head or Grouped-Query Attention eagerly via IR-routed primitive ops.

    Args:
        q (Tensor): Query tensor ``(..., T_q, D_k)``.
        k (Tensor): Key tensor ``(..., T_k, D_k)``.
        v (Tensor): Value tensor ``(..., T_k, D_v)``.
        attn_mask (Tensor | None): Optional additive attention mask broadcastable to ``(..., T_q, T_k)``.
        causal (bool): Whether to apply causal upper-triangular masking.
        soft_cap (float | None): Optional logit soft-capping threshold (``cap * tanh(scores / cap)``).
        normalize_qk (bool): Whether to apply RMS normalization to ``q`` and ``k``.
        extra (dict[str, int | float | bool | None]): Optional ``scale``, ``num_heads``, ``num_kv_heads`` overrides.

    Returns:
        Tensor: Attention output tensor of shape ``(*q.shape[:-1], v.shape[-1])``.
    """
    from ml_switcheroo_compiler.ops.binary import add, divide, multiply
    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op
    from ml_switcheroo_compiler.ops.linalg.matmul import matmul
    from ml_switcheroo_compiler.ops.nn.activations import softmax
    from ml_switcheroo_compiler.ops.unary import tanh

    q_work = _qk_rms_normalize(q) if normalize_qk else q
    k_work = _qk_rms_normalize(k) if normalize_qk else k
    num_heads, num_kv_heads = _resolve_head_counts(q_work, k_work, extra)
    k_work = _repeat_kv_heads(k_work, num_heads, num_kv_heads)
    v_work = _repeat_kv_heads(v, num_heads, num_kv_heads)

    k_rank = len(k_work.shape)
    perm = tuple(range(k_rank - 2)) + (k_rank - 1, k_rank - 2) if k_rank >= 2 else ()
    k_t = ensure_tensor(dispatch_op("Transpose", k_work, axes=perm)) if perm else k_work

    raw_scale = extra.get("scale")
    head_dim = int(q_work.shape[-1]) if q_work.shape and isinstance(q_work.shape[-1], int) else 1
    scale_val = (
        float(raw_scale)
        if isinstance(raw_scale, (int, float)) and not isinstance(raw_scale, bool)
        else (1.0 / math.sqrt(max(1, head_dim)))
    )

    scores = ensure_tensor(multiply(ensure_tensor(matmul(q_work, k_t)), scale_val))
    if soft_cap is not None and soft_cap > 0.0:
        scores = ensure_tensor(multiply(ensure_tensor(tanh(ensure_tensor(divide(scores, soft_cap)))), soft_cap))
    if attn_mask is not None:
        scores = ensure_tensor(add(scores, attn_mask))
    if causal:
        scores = _apply_causal_mask_eager(scores)

    weights = ensure_tensor(softmax(scores, axis=-1))
    return ensure_tensor(matmul(weights, v_work))


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, scale_factor: Tensor) -> OpValue:
    """Scaled Dot-Product Attention.

    Args:
        q (Tensor): Queries.
        k (Tensor): Keys.
        v (Tensor): Values.
        scale_factor (Tensor): Scale factor.

    Returns:
        OpValue: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "ScaledDotProductAttention",
            (q.data if describe_type_name(q) == "Tensor" else q),
            (k.data if describe_type_name(k) == "Tensor" else k),
            (v.data if describe_type_name(v) == "Tensor" else v),
            (scale_factor.data if describe_type_name(scale_factor) == "Tensor" else scale_factor),
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(q)), q.dtype, q.device))
    return _emit_shape_node("ScaledDotProductAttention", [q, k, v, scale_factor], {}, q.shape, q.dtype)


@register_op("ScaledDotProductAttention")
class ScaledDotProductAttention(OpDef):
    """Scaled Dot-Product Attention op."""

    op_name = "ScaledDotProductAttention"

    def infer_shape(
        self,
        q: OpValue,
        k: OpValue,
        v: OpValue,
        scale_factor: OpValue,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infer shape.

        Args:
            q (OpValue): Input `q` argument (q).
            k (OpValue): Input `k` argument (k).
            v (OpValue): Input `v` argument (v).
            scale_factor (OpValue): The scale factor parameter.
            **kwargs (OpValue): Keyword args.

        Returns:
            OpValue: Computed output shape tuple.
        """
        _ = (k, v, scale_factor, kwargs)
        _typed_ret_1: OpValue = extract_shape(q)
        return _typed_ret_1


@register_op("MultiHeadAttention")
class MultiHeadAttention(OpDef):
    """Canonical Multi-Head Attention operator."""

    op_name = "MultiHeadAttention"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for Multi-Head Attention.

        Args:
            *args (OpValue): Positional operands ``(q, k, v[, attn_mask])``.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Inferred output shape tuple ``(*q.shape[:-1], v.shape[-1])``.
        """
        _ = kwargs
        if len(args) < 3:
            return extract_shape(args[0]) if args else ()
        out_shape: OpValue = _infer_attention_output_shape(args[0], args[2])
        return out_shape


def multi_head_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None = None,
    *,
    causal: bool = False,
    soft_cap: float | None = None,
    normalize_qk: bool = False,
    **kwargs: int | float | bool | None,
) -> Tensor:
    """Compute Multi-Head Attention in eager or traced IR mode.

    Args:
        q (Tensor): Query tensor of shape ``(B, H, T_q, D_k)`` or ``(B, T_q, D_k)``.
        k (Tensor): Key tensor of shape ``(B, H, T_k, D_k)`` or ``(B, T_k, D_k)``.
        v (Tensor): Value tensor of shape ``(B, H, T_k, D_v)`` or ``(B, T_k, D_v)``.
        attn_mask (Tensor | None): Optional additive attention mask broadcastable to score shape.
        causal (bool): Whether to apply causal upper-triangular attention masking.
        soft_cap (float | None): Optional logit soft-capping threshold.
        normalize_qk (bool): Whether to apply last-axis RMS normalization to ``q`` and ``k``.
        **kwargs (int | float | bool | None): Optional ``num_heads``, ``scale``, or ``is_causal`` overrides.

    Returns:
        Tensor: Attention output tensor of shape ``(*q.shape[:-1], v.shape[-1])``.
    """
    is_causal_eff = bool(causal or kwargs.get("is_causal", False))
    if config.eager_mode:
        return _eager_attention_core(
            q,
            k,
            v,
            attn_mask,
            causal=is_causal_eff,
            soft_cap=soft_cap,
            normalize_qk=normalize_qk,
            extra=kwargs,
        )

    num_heads, _ = _resolve_head_counts(q, k, kwargs)
    attrs: dict[str, OpValue] = {
        "num_heads": num_heads,
        "causal": is_causal_eff,
        "is_causal": is_causal_eff,
        "normalize_qk": bool(normalize_qk),
    }
    raw_scale = kwargs.get("scale")
    if isinstance(raw_scale, (int, float)) and not isinstance(raw_scale, bool):
        attrs["scale"] = float(raw_scale)
    inputs: list[Tensor] = [q, k, v] if attn_mask is None else [q, k, v, attn_mask]
    out_shape = _infer_attention_output_shape(q, v)
    return _emit_shape_node("MultiHeadAttention", inputs, attrs, out_shape, q.dtype)


@register_op("GroupedQueryAttention")
class GroupedQueryAttention(OpDef):
    """Canonical Grouped-Query Attention (GQA) operator."""

    op_name = "GroupedQueryAttention"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for Grouped-Query Attention.

        Args:
            *args (OpValue): Positional operands ``(q, k, v[, attn_mask])``.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Inferred output shape tuple ``(*q.shape[:-1], v.shape[-1])``.
        """
        _ = kwargs
        if len(args) < 3:
            return extract_shape(args[0]) if args else ()
        out_shape: OpValue = _infer_attention_output_shape(args[0], args[2])
        return out_shape


def grouped_query_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None = None,
    *,
    causal: bool = False,
    soft_cap: float | None = None,
    normalize_qk: bool = False,
    **kwargs: int | float | bool | None,
) -> Tensor:
    """Compute Grouped-Query Attention (GQA) supporting KV-head repetition, causal masking, soft-cap, and QK-norm.

    Args:
        q (Tensor): Query tensor of shape ``(B, H, T_q, D_k)``.
        k (Tensor): Key tensor of shape ``(B, H_kv, T_k, D_k)``.
        v (Tensor): Value tensor of shape ``(B, H_kv, T_k, D_v)``.
        attn_mask (Tensor | None): Optional additive attention mask broadcastable to ``(B, H, T_q, T_k)``.
        causal (bool): Whether to apply causal upper-triangular attention masking.
        soft_cap (float | None): Optional logit soft-capping threshold (``cap * tanh(scores / cap)``).
        normalize_qk (bool): Whether to apply RMS normalization to ``q`` and ``k`` prior to attention.
        **kwargs (int | float | bool | None): Optional ``num_heads``, ``num_kv_heads``, ``scale``, or ``is_causal``.

    Returns:
        Tensor: Attention output tensor of shape ``(*q.shape[:-1], v.shape[-1])``.
    """
    is_causal_eff = bool(causal or kwargs.get("is_causal", False))
    if config.eager_mode:
        return _eager_attention_core(
            q,
            k,
            v,
            attn_mask,
            causal=is_causal_eff,
            soft_cap=soft_cap,
            normalize_qk=normalize_qk,
            extra=kwargs,
        )

    q_eff = _qk_rms_normalize(q) if normalize_qk else q
    k_eff = _qk_rms_normalize(k) if normalize_qk else k
    num_heads, num_kv_heads = _resolve_head_counts(q_eff, k_eff, kwargs)
    attrs: dict[str, OpValue] = {
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "causal": is_causal_eff,
    }
    raw_scale = kwargs.get("scale")
    if isinstance(raw_scale, (int, float)) and not isinstance(raw_scale, bool):
        attrs["scale"] = float(raw_scale)
    if soft_cap is not None:
        attrs["soft_cap"] = float(soft_cap)
    inputs: list[Tensor] = [q_eff, k_eff, v] if attn_mask is None else [q_eff, k_eff, v, attn_mask]
    out_shape = _infer_attention_output_shape(q_eff, v)
    return _emit_shape_node("GroupedQueryAttention", inputs, attrs, out_shape, q_eff.dtype)


__all__ = [
    "GroupedQueryAttention",
    "MultiHeadAttention",
    "ScaledDotProductAttention",
    "grouped_query_attention",
    "multi_head_attention",
    "scaled_dot_product_attention",
]
