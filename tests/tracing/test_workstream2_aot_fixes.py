"""Tests for Workstream 2: AoT tracing, symbolic indexing, conv shapes, split, attention, and contracts."""

from __future__ import annotations

import numpy as np
import pytest
from ml_switcheroo_ir import (
    Codec,
    Err,
    GraphCycleDiagnosticError,
    Ok,
    Result,
    TensorSpec,
    prove_fully_verified,
)
from ml_switcheroo_ir import DType as IRDType

from ml_switcheroo_compiler.backends.numpy.generator import NumpyGenerator
from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    convert_between_dialects,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core._tensor_symbolic_indexing import _resolve_operand_node_id, trace_symbolic_getitem
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.device import Device, DeviceType
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerDomainError, FrontendLiftFault, TracingError
from ml_switcheroo_compiler.core.shape import is_backend_buffer
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter import evaluate_graph
from ml_switcheroo_compiler.ops import add
from ml_switcheroo_compiler.ops.configs import ConvConfig, ConvDimensionNumbers, ConvGeneralDilatedDimensionNumbers
from ml_switcheroo_compiler.ops.linalg.conv import (
    ConvGeneralDilated,
    _compute_conv_spatial_dim,
    _parse_single_dim_spec,
    _resolve_conv_dim_numbers,
    conv_general_dilated,
)
from ml_switcheroo_compiler.ops.nn import (
    GroupedQueryAttention,
    MultiHeadAttention,
    grouped_query_attention,
    multi_head_attention,
)
from ml_switcheroo_compiler.ops.nn.activations import (
    LogSoftmax,
    Sigmoid,
    Softmax,
    _infer_activation_broadcast_shape,
    log_softmax,
    sigmoid,
    softmax,
)
from ml_switcheroo_compiler.ops.nn.attention import (
    _apply_causal_mask_eager,
    _infer_attention_output_shape,
    _repeat_kv_heads,
)
from ml_switcheroo_compiler.ops.shape.indexing import take
from ml_switcheroo_compiler.ops.shape.splitting import (
    _compute_even_split_shapes,
    _compute_section_split_shapes,
    _extract_raw_split_shape,
    split,
)
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession, _resolve_traced_output_id


def _make_traced_input(
    session: TracerSession,
    node_id: str,
    shape: tuple[int | str, ...],
    dtype: DType = DType.Float32,
) -> Tensor:
    """Register a graph input on ``session.graph`` and return a traced ``Tensor``.

    Args:
        session (TracerSession): Active tracing session.
        node_id (str): Graph input identifier.
        shape (tuple[int | str, ...]): Tensor shape (concrete or symbolic).
        dtype (DType): Tensor data type.

    Returns:
        Tensor: Symbolic ``ProxyTensor``-backed ``Tensor``.
    """
    if node_id not in session.graph.inputs:
        session.graph.inputs.append(node_id)
    ir_dt = IRDType(dtype.value) if dtype.value in {m.value for m in IRDType} else IRDType("float32")
    session.graph.input_specs[node_id] = TensorSpec(shape=shape, dtype=ir_dt)
    return Tensor(ProxyTensor(node_id, shape, dtype.value), TensorConfig(shape, dtype, Device(DeviceType.CPU)))


def test_tracing_canonical_domains_and_activations() -> None:
    """Verify canonical domains (never graph name) and Tensor(ProxyTensor) outputs from traced activations."""
    prev_eager = config.eager_mode
    config.eager_mode = False
    try:
        with TracerSession(name="ShouldNeverBeDomain") as session:
            x = _make_traced_input(session, "x", (2, 4))
            y1 = softmax(x, axis=-1)
            y2 = log_softmax(x, axis=-1)
            y3 = sigmoid(x)
            assert isinstance(y1, Tensor) and isinstance(y1.data, ProxyTensor) and tuple(y1.shape) == (2, 4)
            assert isinstance(y2, Tensor) and isinstance(y2.data, ProxyTensor) and tuple(y2.shape) == (2, 4)
            assert isinstance(y3.data, ProxyTensor) and tuple(y3.shape) == (2, 4)
            session.graph.outputs = [y1.data.id, y2.data.id, y3.data.id]

        for node in session.graph.nodes.values():
            assert node.domain != "ShouldNeverBeDomain"
            assert node.domain == "ai.onnx"

        verified = prove_fully_verified(session.graph)
        assert isinstance(verified, Ok)

        assert Softmax().infer_shape((3, 5)) == (3, 5)
        assert LogSoftmax().infer_shape((3, 5)) == (3, 5)
        assert Sigmoid().infer_shape((3, 5)) == (3, 5)
    finally:
        config.eager_mode = prev_eager


def test_symbolic_getitem_slices_gather_and_unsqueeze() -> None:
    """Verify symbolic N-D slicing, Ellipsis, None, negative/step indices, Gather, and symbolic dims."""
    prev_eager = config.eager_mode
    config.eager_mode = False
    try:
        with TracerSession(name="SymbolicIdx") as session:
            x = _make_traced_input(session, "x", (2, 4, 8))
            table = _make_traced_input(session, "table", (10, 6))
            idx = _make_traced_input(session, "idx", (2, 3), dtype=DType.Int64)
            sym_x = _make_traced_input(session, "sym_x", ("B", "T", 8))

            assert tuple(x[..., ::2].shape) == (2, 4, 4)
            assert tuple(x[..., 1::2].shape) == (2, 4, 4)
            assert tuple(x[:, -1, None, :].shape) == (2, 1, 8)
            assert tuple(x[:].shape) == (2, 4, 8)

            emb = table[idx]
            assert tuple(emb.shape) == (2, 3, 6)
            assert isinstance(emb.data, ProxyTensor)
            gather_node = session.graph.nodes[emb.data.id]
            assert gather_node.op_type == "Gather"
            assert gather_node.inputs == ["table", "idx"]

            assert tuple(table[ProxyTensor("idx", (2, 3), "int64")].shape) == (2, 3, 6)
            assert tuple(table[[0, 2]].shape) == (2, 6)
            assert tuple(sym_x[..., ::2].shape) == ("B", "T", 4)
            assert tuple(sym_x[:2, :, :].shape) == (2, "T", 8)
            assert tuple(sym_x[::2, :, :].shape) == ("B[0::2]", "T", 8)
            assert tuple(sym_x[slice(None, None, 1), :, :].shape) == ("B", "T", 8)
            assert tuple(sym_x[0, :, :].shape) == ("T", 8)
            assert _resolve_operand_node_id(x, x.shape) == "x"
            assert _resolve_operand_node_id(np.array([1.0, 2.0]), (2,)) in session.graph.nodes
    finally:
        config.eager_mode = prev_eager


def test_symbolic_getitem_errors_and_eval() -> None:
    """Verify symbolic indexing error guards, ProxyTensor materialization fault, and graph evaluation."""
    prev_eager = config.eager_mode
    prev_backend = config.backend
    config.eager_mode = False
    config.backend = "numpy"
    try:
        with TracerSession(name="EvalRoPE") as eval_sess:
            x_e = _make_traced_input(eval_sess, "x_e", (2, 4, 8))
            with pytest.raises(IndexError, match="single ellipsis"):
                _ = x_e[..., ...]
            with pytest.raises(IndexError, match="too many indices"):
                _ = x_e[0, 0, 0, 0]
            with pytest.raises(IndexError, match="out of bounds"):
                _ = x_e[99]
            with pytest.raises(ValueError, match="slice step cannot be zero"):
                _ = x_e[::0]
            with pytest.raises(TracingError, match="Cannot materialize traced ProxyTensor"):
                x_e.to_backend_array()

            even_e = x_e[..., ::2]
            assert isinstance(even_e.data, ProxyTensor)
            eval_sess.graph.outputs = [even_e.data.id]

        verified = prove_fully_verified(eval_sess.graph)
        assert isinstance(verified, Ok)
        x_val = np.arange(64, dtype=np.float32).reshape(2, 4, 8)
        out_env = evaluate_graph(verified.value, {"x_e": x_val}, backend=NumpyGenerator)
        out_val = out_env[eval_sess.graph.outputs[0]]
        assert is_backend_buffer(out_val)
        np.testing.assert_array_equal(np.asarray(out_val.tolist()), x_val[..., ::2])

        with pytest.raises(RuntimeError, match="not currently tracing"):
            trace_symbolic_getitem(ProxyTensor("p", (2,), "float32"), (2,), DType.Float32, None, 0)
    finally:
        config.eager_mode = prev_eager
        config.backend = prev_backend


def test_conv_general_dilated_nhwc_shape_inference() -> None:
    """Verify ``ConvGeneralDilated`` infers exact NHWC+HWIO, NCHW+OIHW, SAME, VALID, and dilated shapes."""
    prev_eager = config.eager_mode
    config.eager_mode = False
    try:
        op = ConvGeneralDilated()
        nhwc_cfg = TensorConfig((2, 28, 28, 3), DType.Float32, None)
        hwio_cfg = TensorConfig((3, 3, 3, 16), DType.Float32, None)
        lhs_nhwc = Tensor(ProxyTensor("x", (2, 28, 28, 3), "float32"), nhwc_cfg)
        rhs_hwio = Tensor(ProxyTensor("w", (3, 3, 3, 16), "float32"), hwio_cfg)

        cfg_tuple_valid = ConvConfig(
            window_strides=(1, 1),
            padding="VALID",
            dimension_numbers=((0, 3, 1, 2), (3, 2, 0, 1), (0, 3, 1, 2)),
        )
        assert op.infer_shape(lhs_nhwc, rhs_hwio, cfg_tuple_valid) == (2, 26, 26, 16)

        cfg_str_same = ConvConfig(
            window_strides=(2, 2),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        assert op.infer_shape(lhs_nhwc, rhs_hwio, cfg_str_same) == (2, 14, 14, 16)

        cfg_model_pad = ConvConfig(
            window_strides=(1, 1),
            padding=((1, 1), (1, 1)),
            lhs_dilation=(1, 1),
            rhs_dilation=(1, 1),
            dimension_numbers=ConvDimensionNumbers(lhs_spec="NHWC", rhs_spec="HWIO", out_spec="NHWC"),
        )
        assert op.infer_shape(lhs_nhwc, rhs_hwio, cfg_model_pad) == (2, 28, 28, 16)

        cfg_gen_model = ConvConfig(
            window_strides=(1, 1),
            padding="VALID",
            dimension_numbers=ConvGeneralDilatedDimensionNumbers(
                lhs_spec=(0, 3, 1, 2), rhs_spec=(3, 2, 0, 1), out_spec=(0, 3, 1, 2)
            ),
        )
        assert op.infer_shape(lhs_nhwc, rhs_hwio, cfg_gen_model) == (2, 26, 26, 16)

        assert _resolve_conv_dim_numbers(None, 4, 4)[0] == (0, 1, (2, 3))
        assert _resolve_conv_dim_numbers("bad", 4, 4)[0] == (0, 1, (2, 3))
        assert _resolve_conv_dim_numbers(("XY", "AB", "CD"), 4, 4)[0] == (0, 1, (2, 3))
        assert _resolve_conv_dim_numbers((1, 2, 3), 4, 4)[0] == (0, 1, (2, 3))
        assert _compute_conv_spatial_dim(10, 3, 1, [1], 0, 1, 1) == 10

        with TracerSession(name="ConvNHWC") as session:
            x_t = _make_traced_input(session, "x_t", (2, 28, 28, 3))
            w_t = _make_traced_input(session, "w_t", (3, 3, 3, 16))
            y_t = conv_general_dilated(x_t, w_t, cfg_model_pad)
            assert isinstance(y_t, Tensor) and isinstance(y_t.data, ProxyTensor)
            assert tuple(y_t.shape) == (2, 28, 28, 16)
            node = session.graph.nodes[y_t.data.id]
            assert node.domain == "ml.switcheroo.custom"
            assert "window_strides" in node.attributes
            assert "dimension_numbers" in node.attributes
            session.graph.outputs = [y_t.data.id]
        assert isinstance(prove_fully_verified(session.graph), Ok)
    finally:
        config.eager_mode = prev_eager


def test_take_and_multi_output_split_traced() -> None:
    """Verify traced ``take`` attributes/shapes and multi-output ``split`` node structure."""
    prev_eager = config.eager_mode
    config.eager_mode = False
    try:
        with TracerSession(name="TakeAndSplit") as session:
            params = _make_traced_input(session, "params", (100, 64))
            idx = _make_traced_input(session, "idx", ("B", "T"), dtype=DType.Int64)
            emb = take(params, idx, axis=0)
            assert isinstance(emb, Tensor) and isinstance(emb.data, ProxyTensor)
            assert tuple(emb.shape) == ("B", "T", 64)
            assert session.graph.nodes[emb.data.id].attributes["axis"] == 0

            qkv = _make_traced_input(session, "qkv", (2, 4, 192))
            qkv_outs = split(qkv, 64, axis=-1)
            assert isinstance(qkv_outs, tuple) and len(qkv_outs) == 3
            q_t, k_t, v_t = qkv_outs
            assert isinstance(q_t, Tensor) and isinstance(q_t.data, ProxyTensor)
            assert isinstance(k_t, Tensor) and isinstance(k_t.data, ProxyTensor)
            assert isinstance(v_t, Tensor) and isinstance(v_t.data, ProxyTensor)
            assert tuple(q_t.shape) == (2, 4, 64)
            assert tuple(k_t.shape) == (2, 4, 64)
            assert tuple(v_t.shape) == (2, 4, 64)
            split_nodes = [n for n in session.graph.nodes.values() if n.op_type == "Split"]
            assert len(split_nodes) == 1
            assert split_nodes[0].domain == "ai.onnx"
            assert split_nodes[0].outputs == [q_t.data.id, k_t.data.id, v_t.data.id]
    finally:
        config.eager_mode = prev_eager


def test_multi_output_split_eval_and_shape_helpers() -> None:
    """Verify multi-output ``Split`` verification, execution via ``evaluate_graph``, and edge helpers."""
    prev_eager = config.eager_mode
    prev_backend = config.backend
    config.eager_mode = False
    config.backend = "numpy"
    try:
        with TracerSession(name="EvalSplit") as s_eval:
            qkv_e = _make_traced_input(s_eval, "qkv_e", (2, 4, 6))
            parts = split(qkv_e, 2, axis=-1)
            assert isinstance(parts, tuple) and len(parts) == 3
            p0, p1, p2 = parts
            assert isinstance(p0, Tensor) and isinstance(p0.data, ProxyTensor)
            assert isinstance(p1, Tensor) and isinstance(p1.data, ProxyTensor)
            assert isinstance(p2, Tensor) and isinstance(p2.data, ProxyTensor)
            s_eval.graph.outputs = [p0.data.id, p1.data.id, p2.data.id]
        verified_split = prove_fully_verified(s_eval.graph)
        assert isinstance(verified_split, Ok)
        arr = np.arange(48, dtype=np.float32).reshape(2, 4, 6)
        env = evaluate_graph(verified_split.value, {"qkv_e": arr}, backend=NumpyGenerator)
        out0 = env[s_eval.graph.outputs[0]]
        assert is_backend_buffer(out0)
        np.testing.assert_array_equal(np.asarray(out0.tolist()), arr[..., 0:2])

        assert _compute_even_split_shapes((), 2, 0, 2) == [(), ()]
        assert _compute_even_split_shapes((5, 4), 2, 9, 2) == [(5, 4), (5, 4)]
        assert _compute_even_split_shapes((5, 4), 2, 0, 2) == [(3, 4), (2, 4)]
        assert _compute_even_split_shapes(("N", 4), 0, 0, 2) == [("(N // 2)", 4), ("(N // 2)", 4)]
        assert _compute_section_split_shapes((), [1], 0, 2) == [(), ()]
        assert _compute_section_split_shapes((6, 4), [2], 9, 2) == [(6, 4), (6, 4)]
        assert _compute_section_split_shapes((6, 4), [2, 4], 0, 2) == [(2, 4), (4, 4)]
        assert _compute_section_split_shapes(("N", 4), [2], 0, 2) == [("split_0", 4), ("split_1", 4)]
        assert _extract_raw_split_shape(np.zeros((2, 3))) == (2, 3)

        with pytest.raises(RuntimeError, match="outside of a tracing context"):
            TracingNodeBuilder.emit_multi_output_tracing_node("Split", [], {}, [()])
    finally:
        config.eager_mode = prev_eager
        config.backend = prev_backend


def test_grouped_query_and_multi_head_attention_eager() -> None:
    """Verify ``grouped_query_attention`` and ``multi_head_attention`` eager execution and edge helpers."""
    prev_eager = config.eager_mode
    prev_backend = config.backend
    config.eager_mode = True
    config.backend = "numpy"
    try:
        rng = np.random.default_rng(0)
        q_arr = rng.standard_normal((1, 4, 3, 8)).astype(np.float32)
        k_arr = rng.standard_normal((1, 2, 3, 8)).astype(np.float32)
        v_arr = rng.standard_normal((1, 2, 3, 8)).astype(np.float32)
        q_t = Tensor(q_arr, TensorConfig((1, 4, 3, 8), DType.Float32, None))
        k_t = Tensor(k_arr, TensorConfig((1, 2, 3, 8), DType.Float32, None))
        v_t = Tensor(v_arr, TensorConfig((1, 2, 3, 8), DType.Float32, None))
        mask_t = Tensor(np.zeros((1, 1, 3, 3), dtype=np.float32), TensorConfig((1, 1, 3, 3), DType.Float32, None))

        out_gqa = grouped_query_attention(
            q_t, k_t, v_t, mask_t, causal=True, soft_cap=50.0, normalize_qk=True, scale=0.25
        )
        assert tuple(out_gqa.shape) == (1, 4, 3, 8)

        out_mha = multi_head_attention(q_t, q_t, q_t, causal=False, normalize_qk=False)
        assert tuple(out_mha.shape) == (1, 4, 3, 8)

        with pytest.raises(ValueError, match="divisible"):
            _repeat_kv_heads(k_t, num_heads=5, num_kv_heads=2)
        t_1d = Tensor(np.array([1.0, 2.0]), TensorConfig((2,), DType.Float32, None))
        assert _apply_causal_mask_eager(t_1d) is t_1d
        t_1x1 = Tensor(np.array([[1.0]]), TensorConfig((1, 1), DType.Float32, None))
        assert _apply_causal_mask_eager(t_1x1) is t_1x1
        assert _infer_attention_output_shape(1, 2) == ()
        assert _infer_attention_output_shape(q_t, 2) == (1, 4, 3, 8)
        assert MultiHeadAttention().infer_shape(q_t, k_t, v_t) == (1, 4, 3, 8)
        assert MultiHeadAttention().infer_shape(q_t) == (1, 4, 3, 8)
        assert GroupedQueryAttention().infer_shape(q_t, k_t, v_t) == (1, 4, 3, 8)
        assert GroupedQueryAttention().infer_shape(q_t) == (1, 4, 3, 8)
    finally:
        config.eager_mode = prev_eager
        config.backend = prev_backend


def test_grouped_query_and_multi_head_attention_traced() -> None:
    """Verify traced ``grouped_query_attention`` and ``multi_head_attention`` pass ``prove_fully_verified``."""
    prev_eager = config.eager_mode
    config.eager_mode = False
    try:
        with TracerSession(name="AttnTrace") as session:
            q_p = _make_traced_input(session, "q", (1, 4, 3, 8))
            k_p = _make_traced_input(session, "k", (1, 2, 3, 8))
            v_p = _make_traced_input(session, "v", (1, 2, 3, 8))
            m_p = _make_traced_input(session, "mask", (1, 1, 3, 3))
            y_gqa = grouped_query_attention(
                q_p, k_p, v_p, m_p, causal=True, soft_cap=30.0, normalize_qk=True, scale=0.25
            )
            y_gqa_plain = grouped_query_attention(q_p, k_p, v_p)
            y_mha = multi_head_attention(q_p, q_p, q_p, causal=True, normalize_qk=True, scale=0.25)
            y_mha_plain = multi_head_attention(q_p, q_p, q_p)
            assert isinstance(y_gqa.data, ProxyTensor) and tuple(y_gqa.shape) == (1, 4, 3, 8)
            assert isinstance(y_gqa_plain.data, ProxyTensor) and tuple(y_gqa_plain.shape) == (1, 4, 3, 8)
            assert isinstance(y_mha.data, ProxyTensor) and tuple(y_mha.shape) == (1, 4, 3, 8)
            assert isinstance(y_mha_plain.data, ProxyTensor) and tuple(y_mha_plain.shape) == (1, 4, 3, 8)
            session.graph.outputs = [y_gqa.data.id, y_gqa_plain.data.id, y_mha.data.id, y_mha_plain.data.id]
        verified_attn = prove_fully_verified(session.graph)
        assert isinstance(verified_attn, Ok)
    finally:
        config.eager_mode = prev_eager


class _WrappedFrontendTensor:
    """Minimal frontend tensor wrapper for testing ``tensor_iso`` lifting in ``_resolve_traced_output_id``."""

    def __init__(self, inner: Tensor) -> None:
        """Initialize wrapper around a compiler ``Tensor``.

        Args:
            inner (Tensor): Wrapped compiler tensor.
        """
        self.inner = inner


class _ToyLinearModule:
    """Minimal stateful module for testing ``trace_functionalized_module_to_proven_graph``."""

    def __init__(self, mode: str = "ok") -> None:
        """Initialize toy module with selectable behavior mode.

        Args:
            mode (str): One of ``'ok'``, ``'split_err'``, ``'fwd_exc'``, ``'fwd_err'``, ``'empty_out'``,
                ``'concrete_out'``, or ``'unverified_op'``.
        """
        self.mode = mode
        self.w = Tensor(np.ones((2, 2), dtype=np.float32), TensorConfig((2, 2), DType.Float32, Device(DeviceType.CPU)))
        self.b = Tensor(np.zeros((2, 2), dtype=np.float32), TensorConfig((2, 2), DType.Float32, Device(DeviceType.CPU)))


def _make_toy_contract() -> FrontendDialectContract[_WrappedFrontendTensor, str, str, _ToyLinearModule, int]:
    """Construct a minimal ``FrontendDialectContract`` for tracing tests.

    Returns:
        FrontendDialectContract[_WrappedFrontendTensor, str, str, _ToyLinearModule, int]: Toy dialect contract.
    """
    tensor_iso = CheckedIso[_WrappedFrontendTensor, Tensor](
        to_target=lambda ft: Ok(ft.inner),
        from_target=lambda t: Ok(_WrappedFrontendTensor(t)),
    )
    dtype_codec = Codec[DType, str](encode=lambda s: DType(s), decode=lambda d: Ok(d.value))
    device_codec = Codec[Device, str](encode=lambda _s: Device(DeviceType.CPU), decode=lambda d: Ok(str(d)))

    def _functionalize(mod: _ToyLinearModule) -> Result[CompilerDomainError, FunctionalizedModule[_ToyLinearModule]]:
        """Functionalize ``_ToyLinearModule`` into trainable params, buffers, and ``pure_forward``.

        Args:
            mod (_ToyLinearModule): Toy module instance.

        Returns:
            Result[CompilerDomainError, FunctionalizedModule[_ToyLinearModule]]: Functionalized module witness.
        """
        if mod.mode == "split_err":
            return Err(FrontendLiftFault(source_span=None, node_type="Toy", reason="split failed"))

        def _pure_forward(
            params: TensorTree,
            buffers: TensorTree,
            inputs: tuple[Tensor, ...],
        ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
            """Run pure forward pass over proxy parameters, buffers, and inputs.

            Args:
                params (TensorTree): Trainable parameter tree.
                buffers (TensorTree): Non-trainable buffer tree.
                inputs (tuple[Tensor, ...]): Positional input tensors.

            Returns:
                Result[CompilerDomainError, tuple[TensorTree, TensorTree]]: Output tensor tree and updated buffers.

            Raises:
                RuntimeError: When ``mod.mode == 'fwd_exc'``.
            """
            if mod.mode == "fwd_exc":
                raise RuntimeError("boom in forward")
            if mod.mode == "fwd_err":
                return Err(FrontendLiftFault(source_span=None, node_type="Toy", reason="forward returned Err"))
            if mod.mode == "empty_out":
                return Ok(([], buffers))
            if mod.mode == "concrete_out":
                return Ok((mod.w, buffers))
            if mod.mode == "unverified_op":
                bad = TracingNodeBuilder.emit_tracing_node("TotallyUngroundedOpXYZ", inputs[0])
                return Ok((bad, buffers))
            assert isinstance(params, dict)
            w_pair = params["weights"]
            assert isinstance(w_pair, tuple) and isinstance(w_pair[0], Tensor)
            out_t = add(inputs[0], w_pair[0])
            assert isinstance(out_t, Tensor)
            return Ok((out_t, buffers))

        return Ok(
            FunctionalizedModule(
                trainable_params={"weights": (mod.w,)},
                non_trainable_buffers=[mod.b],
                pure_forward=_pure_forward,
                reconstruct=lambda _p, _b: Ok(mod),
            )
        )

    rng_witness = RNGDisciplineWitness[int](
        split_key=lambda k, n: Ok(tuple(k + i for i in range(n))),
        to_canonical_seed=lambda k: Ok(Tensor(np.array([k]), TensorConfig((1,), DType.Int64, None))),
        from_canonical_seed=lambda _t: Ok(0),
    )
    return FrontendDialectContract(
        dialect_name="toy",
        spatial_layout=SpatialLayout.NHWC,
        state_paradigm=StateParadigm.STATEFUL_OOP,
        tensor_iso=tensor_iso,
        dtype_codec=dtype_codec,
        device_codec=device_codec,
        functionalize_module=_functionalize,
        rng_discipline=rng_witness,
    )


def test_trace_functionalized_module_and_resolve_traced_output_id() -> None:
    """Verify ``trace_functionalized_module_to_proven_graph`` and ``_resolve_traced_output_id`` with ``tensor_iso``."""
    contract = _make_toy_contract()
    specs = [TensorSpec(shape=(2, 2), dtype=IRDType("float32"))]

    ok_res = trace_functionalized_module_to_proven_graph(contract, _ToyLinearModule("ok"), specs, name="ToyOk")
    assert isinstance(ok_res, Ok)
    assert len(ok_res.value.ordered_nodes) >= 1

    for err_mode in ("split_err", "fwd_exc", "fwd_err", "empty_out", "concrete_out", "unverified_op"):
        err_res = trace_functionalized_module_to_proven_graph(contract, _ToyLinearModule(err_mode), specs)
        assert isinstance(err_res, Err), f"Expected Err for mode={err_mode}"

    proxy_t = Tensor(ProxyTensor("n_out", (2, 2), "float32"), TensorConfig((2, 2), DType.Float32, None))
    concrete_t = Tensor(np.ones((2, 2)), TensorConfig((2, 2), DType.Float32, None))
    assert _resolve_traced_output_id(_WrappedFrontendTensor(proxy_t), tensor_iso=contract.tensor_iso) == Ok("n_out")
    assert isinstance(
        _resolve_traced_output_id(_WrappedFrontendTensor(concrete_t), tensor_iso=contract.tensor_iso), Err
    )
    failing_iso = CheckedIso[_WrappedFrontendTensor, Tensor](
        to_target=lambda _ft: Err(FrontendLiftFault(source_span=None, node_type="Wrap", reason="iso fail")),
        from_target=lambda t: Ok(_WrappedFrontendTensor(t)),
    )
    assert isinstance(_resolve_traced_output_id(_WrappedFrontendTensor(proxy_t), tensor_iso=failing_iso), Err)
    assert isinstance(_resolve_traced_output_id(_WrappedFrontendTensor(concrete_t)), Err)
    assert isinstance(_resolve_traced_output_id(concrete_t), Err)

    conv_res = convert_between_dialects(
        contract,
        contract,
        _ToyLinearModule("ok"),
        lambda _p, _b: Ok(_ToyLinearModule("ok")),
        proven_graph=ok_res.value,
    )
    assert isinstance(conv_res, Ok)
    assert conv_res.value.proven_graph is not None
    assert _parse_single_dim_spec("XYZ", is_rhs=False, rank=4) == (0, 1, (2, 3))
    assert _infer_activation_broadcast_shape((2, 3), 1.0) == (2, 3)


def test_convert_between_dialects_reprove_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``convert_between_dialects`` preserves original ``proven_graph`` if re-proving fails.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    contract = _make_toy_contract()
    specs = [TensorSpec(shape=(2, 2), dtype=IRDType("float32"))]
    ok_res = trace_functionalized_module_to_proven_graph(contract, _ToyLinearModule("ok"), specs, name="ToyFallback")
    assert isinstance(ok_res, Ok)
    monkeypatch.setattr(
        "ml_switcheroo_compiler.contracts.conversion_pipeline.prove_acyclic_sorted",
        lambda _g: Err(GraphCycleDiagnosticError(cycle_nodes=(), message="synthetic")),
    )
    conv_res = convert_between_dialects(
        contract,
        contract,
        _ToyLinearModule("ok"),
        lambda _p, _b: Ok(_ToyLinearModule("ok")),
        proven_graph=ok_res.value,
    )
    assert isinstance(conv_res, Ok)
    assert conv_res.value.proven_graph is ok_res.value
