"""Comprehensive tests for v0.0.6 EagerExecutionScope, SpatialLayouts, VerificationError, and verification API."""

from __future__ import annotations

import dataclasses
import os

import pytest
from ml_switcheroo_ir import Codec, Err, LogicalGraph, LogicalNode, Ok, Result

from ml_switcheroo_compiler import (
    COMPILER_DOMAIN_ERROR_EQ,
    ConvKernelLayout,
    EagerExecutionScope,
    SpatialLayout,
    VerificationError,
    VerificationFailureKind,
    format_compiler_domain_error,
    to_compiler_boundary_exception,
)
from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    StateParadigm,
    TensorTree,
    dialect_default_conv_kernel_layout,
    dialect_default_spatial_layout,
    permute_4d_activation,
    permute_4d_conv_kernel,
    permute_flattened_spatial_linear_weight,
)
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerDomainError, EvaluationError
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.dispatcher import dispatch_op
from ml_switcheroo_compiler.verification import (
    EQUIVALENCE_VERDICT_MONOID,
    IrSemanticContract,
    append_mse_loss_to_proven_graph,
    are_tensor_values_finite,
    build_float_tensor,
    build_seeded_tensor_archive,
    check_tensor_equivalence,
    coerce_interpreter_value_to_tensor,
    extract_tensor_concrete_shape,
    extract_tensor_floats,
    generate_seeded_floats,
    generate_seeded_int_tensor,
    generate_seeded_tensor,
    lower_and_verify_backend,
    materialize_archive_tensors,
    run_eager_with_ir_audit,
    trace_and_verify_module,
    upgrade_logical_graph_to_fully_verified,
    verify_cross_dialect_alignment,
    verify_grad_graph,
    verify_lossless_json_roundtrip,
)


@dataclasses.dataclass(frozen=True)
class _LinearDemoModule:
    """Minimal pure linear+bias module ``x @ w + b`` for dialect verification tests."""

    w: Tensor
    b: Tensor


def _make_demo_contract(
    dialect_name: str, layout: SpatialLayout
) -> FrontendDialectContract[Tensor, DType, Device, _LinearDemoModule, int]:
    """Construct a ``FrontendDialectContract`` over ``_LinearDemoModule`` for testing.

    Args:
        dialect_name (str): Dialect name tag.
        layout (SpatialLayout): Declared spatial layout.

    Returns:
        FrontendDialectContract[Tensor, DType, Device, _LinearDemoModule, int]: Test dialect contract.
    """

    def _functionalize(mod: _LinearDemoModule) -> Result[CompilerDomainError, FunctionalizedModule[_LinearDemoModule]]:
        """Decompose ``_LinearDemoModule`` into parameter ``TensorTree`` and pure forward function.

        Args:
            mod (_LinearDemoModule): Demo linear module.

        Returns:
            Result[CompilerDomainError, FunctionalizedModule[_LinearDemoModule]]: Functionalized module.
        """
        params: dict[str, TensorTree] = {"b": mod.b, "w": mod.w}
        buffers: dict[str, TensorTree] = {}

        def _pure_fwd(
            p_tree: TensorTree,
            b_tree: TensorTree,
            inputs: tuple[Tensor, ...],
        ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
            """Compute ``inputs[0] @ p_tree['w'] + p_tree['b']``.

            Args:
                p_tree (TensorTree): Parameter mapping.
                b_tree (TensorTree): Buffer mapping.
                inputs (tuple[Tensor, ...]): Single input tensor tuple.

            Returns:
                Result[CompilerDomainError, tuple[TensorTree, TensorTree]]: Output and buffer pair.
            """
            assert isinstance(p_tree, dict)
            w_t = p_tree["w"]
            b_t = p_tree["b"]
            assert isinstance(w_t, Tensor) and isinstance(b_t, Tensor)
            mm = dispatch_op("MatMul", inputs[0], w_t)
            out = dispatch_op("Add", mm, b_t)
            return Ok((out, b_tree))

        def _reconstruct(
            p_tree: TensorTree,
            _b_tree: TensorTree,
        ) -> Result[CompilerDomainError, _LinearDemoModule]:
            """Rebuild ``_LinearDemoModule`` from ``p_tree``.

            Args:
                p_tree (TensorTree): Parameter mapping.
                _b_tree (TensorTree): Buffer mapping.

            Returns:
                Result[CompilerDomainError, _LinearDemoModule]: Rebuilt module.
            """
            assert isinstance(p_tree, dict)
            w_t = p_tree["w"]
            b_t = p_tree["b"]
            assert isinstance(w_t, Tensor) and isinstance(b_t, Tensor)
            return Ok(_LinearDemoModule(w=w_t, b=b_t))

        return Ok(
            FunctionalizedModule(
                trainable_params=params,
                non_trainable_buffers=buffers,
                pure_forward=_pure_fwd,
                reconstruct=_reconstruct,
            )
        )

    return FrontendDialectContract(
        dialect_name=dialect_name,
        spatial_layout=layout,
        state_paradigm=StateParadigm.PURE_PYTREE,
        tensor_iso=CheckedIso(to_target=lambda t: Ok(t), from_target=lambda t: Ok(t)),
        dtype_codec=Codec(encode=lambda d: d, decode=lambda d: Ok(d)),
        device_codec=Codec(encode=lambda d: d, decode=lambda d: Ok(d)),
        functionalize_module=_functionalize,
        rng_discipline=RNGDisciplineWitness(
            split_key=lambda k, n: Ok(tuple(k + i + 1 for i in range(n))),
            to_canonical_seed=lambda k: Ok(build_float_tensor([float(k)], (1,))),
            from_canonical_seed=lambda t: Ok(int(extract_tensor_floats(t)[0])),
        ),
    )


def _read_eager_flag() -> bool:
    """Read ``config.eager_mode`` via a function boundary to prevent static property narrowing.

    Returns:
        bool: Current resolved eager mode flag.
    """
    return config.eager_mode


def test_eager_execution_scope_and_verification_error_adt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify EagerExecutionScope overrides SWITCHEROO_EAGER_MODE and VerificationError projects cleanly.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest environment monkeypatch fixture.
    """
    monkeypatch.setenv("SWITCHEROO_EAGER_MODE", "1")
    assert _read_eager_flag() is True
    with EagerExecutionScope(False):
        assert _read_eager_flag() is False
        with EagerExecutionScope(True):
            assert _read_eager_flag() is True
        assert _read_eager_flag() is False
    assert os.environ.get("SWITCHEROO_EAGER_MODE") == "1"

    verr = VerificationError(
        kind=VerificationFailureKind.GRADIENT_FD_MISMATCH,
        workload="mlp",
        dialect_or_backend="jax",
        reason="max_abs_diff=0.2",
    )
    assert COMPILER_DOMAIN_ERROR_EQ.eq(verr, verr)
    rendered = format_compiler_domain_error(verr)
    assert "gradient_fd_mismatch" in rendered and "mlp" in rendered
    exc = to_compiler_boundary_exception(verr)
    assert isinstance(exc, EvaluationError) and exc.domain_error == verr


def test_spatial_and_conv_kernel_layout_permutations() -> None:
    """Verify 4D activation, 4D conv kernel, and flattened spatial linear weight permutations."""
    assert dialect_default_spatial_layout("zero-pytorch") is SpatialLayout.NCHW
    assert dialect_default_spatial_layout("zero-jax") is SpatialLayout.NHWC
    assert dialect_default_conv_kernel_layout("pytorch") is ConvKernelLayout.OIHW
    assert dialect_default_conv_kernel_layout("zero-mlx") is ConvKernelLayout.OHWI
    assert dialect_default_conv_kernel_layout("zero-keras") is ConvKernelLayout.HWIO

    act_nhwc = generate_seeded_tensor((1, 2, 3, 4), seed=5)
    assert permute_4d_activation(act_nhwc, SpatialLayout.NHWC, SpatialLayout.NHWC) is act_nhwc
    act_nchw = permute_4d_activation(act_nhwc, SpatialLayout.NHWC, SpatialLayout.NCHW)
    assert extract_tensor_concrete_shape(act_nchw) == (1, 4, 2, 3)
    round_act = permute_4d_activation(act_nchw, SpatialLayout.NCHW, SpatialLayout.NHWC)
    assert isinstance(check_tensor_equivalence(round_act, act_nhwc), Ok)

    ker_hwio = generate_seeded_tensor((3, 3, 2, 5), seed=6)
    assert permute_4d_conv_kernel(ker_hwio, ConvKernelLayout.HWIO, ConvKernelLayout.HWIO) is ker_hwio
    ker_oihw = permute_4d_conv_kernel(ker_hwio, ConvKernelLayout.HWIO, ConvKernelLayout.OIHW)
    assert extract_tensor_concrete_shape(ker_oihw) == (5, 2, 3, 3)
    ker_ohwi = permute_4d_conv_kernel(ker_oihw, ConvKernelLayout.OIHW, ConvKernelLayout.OHWI)
    assert extract_tensor_concrete_shape(ker_ohwi) == (5, 3, 3, 2)
    round_ker = permute_4d_conv_kernel(ker_ohwi, ConvKernelLayout.OHWI, ConvKernelLayout.HWIO)
    assert isinstance(check_tensor_equivalence(round_ker, ker_hwio), Ok)

    # Flattened Conv -> Flatten -> Linear correspondence: (N, H, W, C) @ W_nhwc == (N, C, H, W) @ W_nchw
    feat_nhwc = generate_seeded_tensor((2, 2, 3, 4), seed=7)
    feat_nchw = permute_4d_activation(feat_nhwc, SpatialLayout.NHWC, SpatialLayout.NCHW)
    w_in_out = generate_seeded_tensor((24, 5), seed=8)
    w_nchw = permute_flattened_spatial_linear_weight(w_in_out, (2, 3, 4), SpatialLayout.NHWC, SpatialLayout.NCHW)
    w_round = permute_flattened_spatial_linear_weight(w_nchw, (2, 3, 4), SpatialLayout.NCHW, SpatialLayout.NHWC)
    assert isinstance(check_tensor_equivalence(w_round, w_in_out), Ok)

    with EagerExecutionScope(True):
        f1 = dispatch_op("Reshape", feat_nhwc, newshape=(2, 24))
        f2 = dispatch_op("Reshape", feat_nchw, newshape=(2, 24))
        y1 = dispatch_op("MatMul", f1, w_in_out)
        y2 = dispatch_op("MatMul", f2, w_nchw)
        assert isinstance(check_tensor_equivalence(y1, y2, rtol=1e-5, atol=1e-5), Ok)

    # Also cover (out_features, in_features) PyTorch nn.Linear weight orientation and no-op branches
    w_out_in = generate_seeded_tensor((5, 24), seed=9)
    w_oi_nchw = permute_flattened_spatial_linear_weight(w_out_in, (2, 3, 4), SpatialLayout.NHWC, SpatialLayout.NCHW)
    w_oi_back = permute_flattened_spatial_linear_weight(w_oi_nchw, (2, 3, 4), SpatialLayout.NCHW, SpatialLayout.NHWC)
    assert isinstance(check_tensor_equivalence(w_oi_back, w_out_in), Ok)
    assert (
        permute_flattened_spatial_linear_weight(w_out_in, (2, 3, 4), SpatialLayout.NHWC, SpatialLayout.NHWC) is w_out_in
    )
    assert (
        permute_flattened_spatial_linear_weight(w_out_in, (9, 9, 9), SpatialLayout.NHWC, SpatialLayout.NCHW) is w_out_in
    )


def test_seeded_fixtures_archive_and_equivalence_branches() -> None:
    """Verify deterministic SplitMix64/Box-Muller fixtures, archive materialization, and equivalence errors."""
    f1 = generate_seeded_floats(5, seed=123, scale=0.3)
    f2 = generate_seeded_floats(5, seed=123, scale=0.3)
    assert f1 == f2 and len(f1) == 5

    sc_f = generate_seeded_tensor((), seed=1)
    assert extract_tensor_concrete_shape(sc_f) == ()
    sc_i = generate_seeded_int_tensor((), seed=2, low=3, high=8)
    assert 3 <= int(extract_tensor_floats(sc_i)[0]) < 8
    mat_i = generate_seeded_int_tensor((2, 3), seed=3, low=0, high=5)
    assert extract_tensor_concrete_shape(mat_i) == (2, 3)
    with pytest.raises(ValueError, match="high > low"):
        generate_seeded_int_tensor((2,), seed=1, low=5, high=5)

    specs = {"w": (2, 3), "b": (3,)}
    arch1 = build_seeded_tensor_archive(specs, seed=42)
    arch2 = build_seeded_tensor_archive(specs, seed=42)
    assert arch1 == arch2
    tensors = materialize_archive_tensors(arch1, specs)
    assert extract_tensor_concrete_shape(tensors["w"]) == (2, 3)
    assert extract_tensor_concrete_shape(tensors["b"]) == (3,)

    # Equivalence & monoid & failure branches
    v_ok = check_tensor_equivalence(tensors["b"], tensors["b"])
    assert isinstance(v_ok, Ok)
    combined = EQUIVALENCE_VERDICT_MONOID.mconcat([v_ok.value, v_ok.value])
    assert combined.matched and combined.compared_elements == 6

    assert isinstance(check_tensor_equivalence(tensors["w"], tensors["b"]), Err)
    drifted = build_float_tensor([v + 10.0 for v in extract_tensor_floats(tensors["b"])], (3,))
    assert isinstance(check_tensor_equivalence(drifted, tensors["b"]), Err)
    nan_t = build_float_tensor([float("nan"), 1.0, 2.0], (3,))
    assert are_tensor_values_finite(nan_t) is False
    assert isinstance(check_tensor_equivalence(nan_t, tensors["b"]), Err)
    assert isinstance(coerce_interpreter_value_to_tensor("invalid_str"), Err)
    assert isinstance(coerce_interpreter_value_to_tensor([1.0, 2.0], (3,)), Err)


def test_end_to_end_verification_pipeline_grad_and_backends() -> None:
    """Verify run_eager_with_ir_audit, trace_and_verify_module, cross-dialect, MSE, gradcheck, and backends."""
    w = generate_seeded_tensor((3, 2), seed=10, scale=0.4)
    b = generate_seeded_tensor((2,), seed=20, scale=0.2)
    x = generate_seeded_tensor((4, 3), seed=30, scale=0.5)
    target = generate_seeded_tensor((4, 2), seed=40, scale=0.5)

    mod = _LinearDemoModule(w=w, b=b)
    c_jax = _make_demo_contract("jax", SpatialLayout.NHWC)
    c_torch = _make_demo_contract("pytorch", SpatialLayout.NCHW)
    sem = IrSemanticContract(
        workload="demo_linear",
        required_op_families=(frozenset({"MatMul"}), frozenset({"Add"})),
        forbidden_op_patterns=("conv3d",),
        min_input_arity=3,
        min_node_count=2,
        max_node_count=20,
        expected_output_shape=(4, 2),
    )

    b_jax = trace_and_verify_module(c_jax, mod, [x], workload_name="demo_linear", semantic_contract=sem)
    b_torch = trace_and_verify_module(c_torch, mod, [x], workload_name="demo_linear", semantic_contract=sem)
    assert isinstance(b_jax, Ok) and isinstance(b_torch, Ok)

    align_res = verify_cross_dialect_alignment([b_jax.value, b_torch.value])
    assert isinstance(align_res, Ok) and align_res.value.matched

    # MSE loss wrapping + grad_proven + FD gradcheck (both with explicit target and auto-wrapped non-scalar)
    mse_res = append_mse_loss_to_proven_graph(b_jax.value, target)
    assert isinstance(mse_res, Ok)
    assert extract_tensor_concrete_shape(mse_res.value.aot_interpreted_output) == ()
    assert isinstance(append_mse_loss_to_proven_graph(b_jax.value, x), Err)

    grad_with_tgt = verify_grad_graph(b_jax.value, target=target)
    assert isinstance(grad_with_tgt, Ok) and grad_with_tgt.value.verdict.matched
    grad_auto = verify_grad_graph(b_jax.value)
    assert isinstance(grad_auto, Ok) and grad_auto.value.verdict.matched
    grad_already_scalar = verify_grad_graph(mse_res.value)
    assert isinstance(grad_already_scalar, Ok) and grad_already_scalar.value.verdict.matched

    # Lower and verify across native, Python, and edge backends
    for backend_name in (
        "pure_python",
        "numpy",
        "llvm_cpp",
        "edge_onnx",
        "edge_stablehlo",
        "edge_wasm_simd",
        "webgpu",
        "edge_webgl",
        "cuda",
        "rocm",
    ):
        brep = lower_and_verify_backend(b_jax.value, backend_name, rtol=1e-3, atol=1e-3)
        assert isinstance(brep, Ok), f"Backend {backend_name} failed: {brep}"
        assert brep.value.artifact_byte_length > 0
        if backend_name in ("edge_onnx", "edge_stablehlo", "edge_wasm_simd", "webgpu", "edge_webgl"):
            assert brep.value.edge_validation is not None and brep.value.edge_validation.signature_valid

    assert isinstance(lower_and_verify_backend(b_jax.value, "unregistered_backend_xyz"), Err)


def _identity_tensor_fn(*inputs: Tensor) -> Tensor:
    """Return ``inputs[0]`` unchanged without dispatching any IR operations.

    Args:
        *inputs (Tensor): Positional input tensors.

    Returns:
        Tensor: First input tensor.
    """
    return inputs[0]


def _nan_tensor_fn(*_inputs: Tensor) -> Tensor:
    """Return a 1-element ``NaN`` tensor for non-finite audit failure testing.

    Args:
        *_inputs (Tensor): Ignored positional input tensors.

    Returns:
        Tensor: Single-element ``NaN`` tensor.
    """
    return build_float_tensor([float("nan")], (1,))


def test_verification_pipeline_failure_branches() -> None:
    """Cover failure branches in run_eager_with_ir_audit, semantic contract checks, and upgrade."""
    x = generate_seeded_tensor((2, 2), seed=1)

    # Zero IR steps failure
    zero_step_res = run_eager_with_ir_audit(_identity_tensor_fn, [x], require_ir_steps=True)
    assert isinstance(zero_step_res, Err)

    # Non-finite eager output failure
    nan_res = run_eager_with_ir_audit(
        _nan_tensor_fn,
        [x],
        require_ir_steps=False,
    )
    assert isinstance(nan_res, Err)

    # Expected shape mismatch failure
    bad_shape_c = IrSemanticContract(workload="bad_s", expected_output_shape=(9, 9))
    shape_res = run_eager_with_ir_audit(_identity_tensor_fn, [x], require_ir_steps=False, contract=bad_shape_c)
    assert isinstance(shape_res, Err)

    # Empty cross-dialect alignment & mismatched workload names
    assert isinstance(verify_cross_dialect_alignment([]), Err)
    mod = _LinearDemoModule(w=generate_seeded_tensor((2, 2), seed=2), b=generate_seeded_tensor((2,), seed=3))
    c_demo = _make_demo_contract("jax", SpatialLayout.NHWC)
    b1 = trace_and_verify_module(c_demo, mod, [x], workload_name="w1")
    b2 = trace_and_verify_module(c_demo, mod, [x], workload_name="w2")
    assert isinstance(b1, Ok) and isinstance(b2, Ok)
    assert isinstance(verify_cross_dialect_alignment([b1.value, b2.value]), Err)

    # Semantic contract violations: missing op family, forbidden op, arity, node count
    assert isinstance(
        trace_and_verify_module(
            c_demo,
            mod,
            [x],
            semantic_contract=IrSemanticContract(workload="m_op", required_op_families=(frozenset({"Conv"}),)),
        ),
        Err,
    )
    assert isinstance(
        trace_and_verify_module(
            c_demo,
            mod,
            [x],
            semantic_contract=IrSemanticContract(workload="f_op", forbidden_op_patterns=("matmul",)),
        ),
        Err,
    )
    assert isinstance(
        trace_and_verify_module(
            c_demo,
            mod,
            [x],
            semantic_contract=IrSemanticContract(workload="ar", min_input_arity=99),
        ),
        Err,
    )
    assert isinstance(
        trace_and_verify_module(
            c_demo,
            mod,
            [x],
            semantic_contract=IrSemanticContract(workload="nc", max_node_count=1),
        ),
        Err,
    )

    # Hallucinated op and cyclic graph in upgrade_logical_graph_to_fully_verified
    g_halluc = LogicalGraph(
        name="halluc",
        inputs=["x"],
        outputs=["y"],
        nodes=[
            LogicalNode(id="x", op_type="Input", domain="ai.onnx"),
            LogicalNode(id="y", op_type="CompletelyFakeHallucinatedOpXYZ", domain="ai.onnx", inputs=["x"]),
        ],
    )
    assert isinstance(upgrade_logical_graph_to_fully_verified(g_halluc, workload="h", dialect="jax"), Err)

    g_cyc = LogicalGraph(
        name="cyc",
        inputs=["x"],
        outputs=["b"],
        nodes=[
            LogicalNode(id="a", op_type="Add", domain="ai.onnx", inputs=["b", "b"]),
            LogicalNode(id="b", op_type="Add", domain="ai.onnx", inputs=["a", "a"]),
        ],
    )
    assert isinstance(upgrade_logical_graph_to_fully_verified(g_cyc, workload="c", dialect="jax"), Err)
    assert verify_lossless_json_roundtrip(b1.value.proven_graph.thaw()) is True


class _ZeroRankItemReader:
    """Zero-rank scalar reader exposing ``.shape`` and ``.item()`` without ``.tolist()``."""

    def __init__(self, v: float | str) -> None:
        """Initialize scalar value.

        Args:
            v (float | str): Scalar float or string value.
        """
        self.shape: tuple[int, ...] = ()
        self._v = v

    def item(self) -> float | str:
        """Return scalar item.

        Returns:
            float | str: Stored scalar value.
        """
        return self._v


def test_verification_equivalence_and_upgrade_error_branches() -> None:
    """Cover remaining defensive branches across _verification_equivalence and upgrade/topology helpers."""
    from unittest.mock import patch

    from ml_switcheroo_ir import FullyVerifiedPhase, Invalid, NodeId, NonEmpty, ProvenGraph, freeze_graph

    from ml_switcheroo_compiler.backends.pure_python.types import PurePythonTensor
    from ml_switcheroo_compiler.contracts._verification_equivalence import _flatten_nested_scalars
    from ml_switcheroo_compiler.contracts._verification_pipeline import _check_semantic_contract_topology
    from ml_switcheroo_compiler.core.tensor import TensorConfig

    w2d = generate_seeded_tensor((4, 4), seed=1)
    assert permute_flattened_spatial_linear_weight(w2d, (0, 2, 2), SpatialLayout.NHWC, SpatialLayout.NCHW) is w2d

    assert _flatten_nested_scalars(_ZeroRankItemReader(2.5)) == [2.5]
    assert _flatten_nested_scalars(_ZeroRankItemReader("bad")) == []
    assert _flatten_nested_scalars([w2d]) == list(extract_tensor_floats(w2d))
    assert _flatten_nested_scalars(PurePythonTensor([1.25, 2.5])) == [1.25, 2.5]

    sym_t = Tensor(w2d.data, TensorConfig(shape=("N", 4), dtype="float32", device="cpu"))
    assert extract_tensor_concrete_shape(sym_t) == (4, 4)
    sym_holder = type("SymShapeData", (), {"shape": ("N",)})()
    sym_data_t = Tensor(sym_holder, TensorConfig(shape=("N",), dtype="float32", device="cpu"))
    assert extract_tensor_concrete_shape(sym_data_t) == ()
    sym_no_shape = Tensor([1.0, 2.0], TensorConfig(shape=("N",), dtype="float32", device="cpu"))
    assert extract_tensor_concrete_shape(sym_no_shape) == ()

    assert coerce_interpreter_value_to_tensor(w2d).is_ok()
    assert coerce_interpreter_value_to_tensor(3.5).is_ok()
    bad_elem_lhs = Tensor([1.0, 2.0], TensorConfig(shape=(3,), dtype="float32", device="cpu"))
    assert check_tensor_equivalence(bad_elem_lhs, generate_seeded_tensor((3,), seed=2)).is_err()

    g_simple = LogicalGraph(
        name="s",
        inputs=["x"],
        outputs=["y"],
        nodes=[
            LogicalNode(id="x", op_type="Input", domain="ai.onnx"),
            LogicalNode(id="y", op_type="Relu", domain="ai.onnx", inputs=["x"]),
        ],
    )
    with patch(
        "ml_switcheroo_compiler.contracts._verification_pipeline.graph_from_json_result",
        return_value=Err("bad_json"),
    ):
        assert verify_lossless_json_roundtrip(g_simple) is False
    calls: list[int] = []

    def _fail_second_json(txt: str) -> Result[str, LogicalGraph]:
        """Succeed on first ``graph_from_json_result`` call and fail on second.

        Args:
            txt (str): JSON string.

        Returns:
            Result[str, LogicalGraph]: ``Ok`` then ``Err``.
        """
        calls.append(1)
        return Ok(g_simple) if len(calls) == 1 else Err(txt)

    with patch(
        "ml_switcheroo_compiler.contracts._verification_pipeline.graph_from_json_result",
        side_effect=_fail_second_json,
    ):
        assert verify_lossless_json_roundtrip(g_simple) is False

    with patch(
        "ml_switcheroo_compiler.contracts._verification_pipeline.upgrade_to_sharding_valid",
        return_value=Invalid(NonEmpty(head="bad_shard", tail=())),
    ):
        assert upgrade_logical_graph_to_fully_verified(g_simple, workload="w", dialect="jax").is_err()

    fake_rep = type("Rep", (), {"hallucination_score": 0.5, "diagnostics": [type("D", (), {"message": "halluc"})()]})()
    with patch("ml_switcheroo_compiler.contracts._verification_pipeline.audit_graph_grounding", return_value=fake_rep):
        assert upgrade_logical_graph_to_fully_verified(g_simple, workload="w", dialect="jax").is_err()

    verified_ok = upgrade_logical_graph_to_fully_verified(g_simple, workload="w", dialect="jax")
    assert isinstance(verified_ok, Ok)
    with patch(
        "ml_switcheroo_compiler.contracts._verification_pipeline.verify_lossless_json_roundtrip",
        return_value=False,
    ):
        assert _check_semantic_contract_topology(verified_ok.value, IrSemanticContract(workload="w"), "jax").is_err()

    dangling_g = LogicalGraph(
        name="d",
        inputs=[],
        outputs=["y"],
        nodes=[LogicalNode(id="y", op_type="Relu", domain="ai.onnx", inputs=["unseen_input"])],
    )
    dangling_pg: ProvenGraph[FullyVerifiedPhase] = ProvenGraph(
        freeze_graph(dangling_g, ordered_node_ids=(NodeId("y"),)),
        (NodeId("y"),),
    )
    assert _check_semantic_contract_topology(
        dangling_pg,
        IrSemanticContract(workload="w", min_input_arity=0),
        "jax",
    ).is_err()


def test_verification_pipeline_module_trace_and_drift_error_branches() -> None:
    """Cover remaining error branches in run_eager_with_ir_audit, trace_and_verify_module, and alignment."""
    from unittest.mock import patch

    from ml_switcheroo_compiler.contracts._verification_pipeline import _evaluate_proven_primary_output
    from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerError

    def _raise_comp_err(*_ins: Tensor) -> Tensor:
        """Raise ``CompilerError`` during eager execution.

        Args:
            *_ins (Tensor): Ignored tensors.

        Returns:
            Tensor: Never returns.

        Raises:
            CompilerError: Always raised for error-branch testing.
        """
        raise CompilerError(domain_error=BackendEmitFault(backend="numpy", node_id=None, op_type=None, reason="boom"))

    x = generate_seeded_tensor((2, 2), seed=4)
    assert run_eager_with_ir_audit(_raise_comp_err, [x]).is_err()

    g_simple = LogicalGraph(
        name="s2",
        inputs=["x"],
        outputs=["y"],
        nodes=[
            LogicalNode(id="x", op_type="Input", domain="ai.onnx"),
            LogicalNode(id="y", op_type="Relu", domain="ai.onnx", inputs=["x"]),
        ],
    )
    verified_ok = upgrade_logical_graph_to_fully_verified(g_simple, workload="w", dialect="jax")
    assert isinstance(verified_ok, Ok)
    ce_err = CompilerError(domain_error=BackendEmitFault(backend="numpy", node_id=None, op_type=None, reason="ce"))
    with patch(
        "ml_switcheroo_compiler.contracts._verification_pipeline.evaluate_graph",
        side_effect=ce_err,
    ):
        assert _evaluate_proven_primary_output(verified_ok.value, {}, (2,), workload="w", dialect="jax").is_err()
    with patch(
        "ml_switcheroo_compiler.contracts._verification_pipeline.evaluate_graph",
        side_effect=RuntimeError("eval_boom"),
    ):
        assert _evaluate_proven_primary_output(verified_ok.value, {}, (2,), workload="w", dialect="jax").is_err()

    c_demo = _make_demo_contract("jax", SpatialLayout.NHWC)
    mod = _LinearDemoModule(w=generate_seeded_tensor((2, 2), seed=5), b=generate_seeded_tensor((2,), seed=6))
    c_err = dataclasses.replace(
        c_demo,
        functionalize_module=lambda _m: Err(BackendEmitFault("np", None, None, "f_err")),
    )
    assert trace_and_verify_module(c_err, mod, [x]).is_err()
    assert trace_and_verify_module(
        c_demo,
        mod,
        [x],
        semantic_contract=IrSemanticContract(workload="bad_sh", expected_output_shape=(9, 9)),
    ).is_err()

    orig_func = c_demo.functionalize_module

    def _func_with_buf(m: _LinearDemoModule) -> Result[CompilerDomainError, FunctionalizedModule[_LinearDemoModule]]:
        """Wrap ``orig_func`` attaching a non-trainable buffer tensor.

        Args:
            m (_LinearDemoModule): Demo module.

        Returns:
            Result[CompilerDomainError, FunctionalizedModule[_LinearDemoModule]]: Functionalized module with buffer.
        """
        base_r = orig_func(m)
        assert isinstance(base_r, Ok)
        fm = base_r.value
        return Ok(
            FunctionalizedModule(
                trainable_params=fm.trainable_params,
                non_trainable_buffers={"running_mean": generate_seeded_tensor((2,), seed=7)},
                pure_forward=fm.pure_forward,
                reconstruct=fm.reconstruct,
            )
        )

    c_buf = dataclasses.replace(c_demo, functionalize_module=_func_with_buf)
    b_buf = trace_and_verify_module(c_buf, mod, [x])
    assert isinstance(b_buf, Ok) and "buffer_0" in b_buf.value.bound_inputs

    for target_sym, ret_val in (
        ("trace_functionalized_module_to_proven_graph", Err(BackendEmitFault("np", None, None, "tr_err"))),
        ("upgrade_logical_graph_to_fully_verified", Err(BackendEmitFault("np", None, None, "up_err"))),
        ("_evaluate_proven_primary_output", Err(BackendEmitFault("np", None, None, "aot_err"))),
        ("_evaluate_proven_primary_output", Ok(generate_seeded_tensor((2, 2), seed=999))),
    ):
        with patch(f"ml_switcheroo_compiler.contracts._verification_pipeline.{target_sym}", return_value=ret_val):
            assert trace_and_verify_module(c_demo, mod, [x]).is_err()

    b_drifted = dataclasses.replace(b_buf.value, eager_reference_output=generate_seeded_tensor((2, 2), seed=888))
    assert verify_cross_dialect_alignment([b_buf.value, b_drifted]).is_err()


def test_verification_grad_exhaustive_error_branches() -> None:
    """Cover remaining error branches in append_mse_loss_to_proven_graph and verify_grad_graph."""
    from unittest.mock import patch

    from ml_switcheroo_compiler.contracts._verification_grad_backend import (
        _compare_analytic_and_fd_grads,
        _compare_single_wrt_grad,
        _compute_central_fd_gradient,
    )
    from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerError

    x = generate_seeded_tensor((2, 2), seed=11)
    tgt = generate_seeded_tensor((2, 2), seed=12)
    mod = _LinearDemoModule(w=generate_seeded_tensor((2, 2), seed=13), b=generate_seeded_tensor((2,), seed=14))
    b_ok = trace_and_verify_module(_make_demo_contract("jax", SpatialLayout.NHWC), mod, [x], workload_name="gb_err")
    assert isinstance(b_ok, Ok)
    bundle = b_ok.value

    mse1 = append_mse_loss_to_proven_graph(bundle, tgt)
    assert isinstance(mse1, Ok)
    scalar_b = mse1.value
    assert append_mse_loss_to_proven_graph(scalar_b, build_float_tensor([1.0], ())).is_ok()
    for sym in ("upgrade_logical_graph_to_fully_verified", "_evaluate_proven_primary_output"):
        with patch(
            f"ml_switcheroo_compiler.contracts._verification_grad_backend.{sym}",
            return_value=Err(BackendEmitFault("np", None, None, "err")),
        ):
            assert append_mse_loss_to_proven_graph(bundle, tgt).is_err()

    fd_calls: list[int] = []

    def _coerce_fail_second(raw: Tensor, *a: tuple[int, ...], **kw: str) -> Result[CompilerDomainError, Tensor]:
        """Succeed on ``out_plus`` and fail on ``out_minus``.

        Args:
            raw (Tensor): Raw value.
            *a (tuple[int, ...]): Shape args.
            **kw (str): Keyword args.

        Returns:
            Result[CompilerDomainError, Tensor]: ``Ok`` then ``Err``.
        """
        _ = (raw, a, kw)
        fd_calls.append(1)
        return Ok(build_float_tensor([1.0], ())) if len(fd_calls) == 1 else Err(BackendEmitFault("np", None, None, "e"))

    with patch(
        "ml_switcheroo_compiler.contracts._verification_grad_backend.coerce_interpreter_value_to_tensor",
        return_value=Err(BackendEmitFault("np", None, None, "plus_err")),
    ):
        assert _compute_central_fd_gradient(scalar_b, "param_0", 1e-3).is_err()
    with patch(
        "ml_switcheroo_compiler.contracts._verification_grad_backend.coerce_interpreter_value_to_tensor",
        side_effect=_coerce_fail_second,
    ):
        assert _compute_central_fd_gradient(scalar_b, "param_0", 1e-3).is_err()

    assert verify_grad_graph(bundle, target=build_float_tensor([1.0], (1,))).is_err()
    assert verify_grad_graph(scalar_b, wrt=()).is_err()
    assert verify_grad_graph(dataclasses.replace(scalar_b, trainable_param_ids=())).is_ok()
    for sym in ("grad_proven", "upgrade_logical_graph_to_fully_verified"):
        with patch(
            f"ml_switcheroo_compiler.contracts._verification_grad_backend.{sym}",
            return_value=Err(BackendEmitFault("np", None, None, "g_err")),
        ):
            assert verify_grad_graph(scalar_b).is_err()

    assert _compare_single_wrt_grad(
        scalar_b, build_float_tensor([float("nan"), 0.0], (2,)), "param_0", 1e-3, 1e-2, 1e-2
    ).is_err()
    with patch(
        "ml_switcheroo_compiler.contracts._verification_grad_backend._compute_central_fd_gradient",
        return_value=Err(BackendEmitFault("np", None, None, "fd_err")),
    ):
        g_seed = generate_seeded_tensor((2,), seed=1)
        assert _compare_single_wrt_grad(scalar_b, g_seed, "param_0", 1e-3, 1e-2, 1e-2).is_err()
    assert _compare_single_wrt_grad(
        scalar_b, build_float_tensor([999.0, -999.0], (2,)), "param_0", 1e-3, 1e-5, 1e-5
    ).is_err()

    grad_ok = verify_grad_graph(scalar_b)
    assert isinstance(grad_ok, Ok)
    bwd_pg = grad_ok.value.grad_proven_graph
    for side in (CompilerError(domain_error=BackendEmitFault("np", None, None, "ce")), RuntimeError("rt")):
        with patch("ml_switcheroo_compiler.contracts._verification_grad_backend.evaluate_graph", side_effect=side):
            assert _compare_analytic_and_fd_grads(
                scalar_b, bwd_pg, ("param_0",), eps=1e-3, rtol=1e-2, atol=1e-2
            ).is_err()
    for sym in ("coerce_interpreter_value_to_tensor", "_compare_single_wrt_grad"):
        with patch(
            f"ml_switcheroo_compiler.contracts._verification_grad_backend.{sym}",
            return_value=Err(BackendEmitFault("np", None, None, "err")),
        ):
            assert _compare_analytic_and_fd_grads(
                scalar_b, bwd_pg, ("param_0",), eps=1e-3, rtol=1e-2, atol=1e-2
            ).is_err()


def test_verification_backend_lowering_exhaustive_error_branches() -> None:
    """Cover remaining error branches in lower_and_verify_backend."""
    from unittest.mock import MagicMock, patch

    from ml_switcheroo_compiler.backends._base_generator_support import CompiledArtifact
    from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerError

    x = generate_seeded_tensor((2, 2), seed=15)
    mod = _LinearDemoModule(w=generate_seeded_tensor((2, 2), seed=16), b=generate_seeded_tensor((2,), seed=17))
    b_ok = trace_and_verify_module(_make_demo_contract("jax", SpatialLayout.NHWC), mod, [x], workload_name="bk_err")
    assert isinstance(b_ok, Ok)
    bundle = b_ok.value

    for side in (CompilerError(domain_error=BackendEmitFault("np", None, None, "ce")), RuntimeError("comp_fail")):
        with patch("ml_switcheroo_compiler.backends.registry.BackendRegistry.get", side_effect=side):
            assert lower_and_verify_backend(bundle, "numpy").is_err()

    empty_gen_cls = MagicMock()
    empty_gen_cls.return_value.generate.return_value = ""
    with patch("ml_switcheroo_compiler.backends.registry.BackendRegistry.get", return_value=empty_gen_cls):
        assert lower_and_verify_backend(bundle, "numpy").is_err()

    with patch(
        "ml_switcheroo_compiler.contracts._verification_grad_backend.validate_edge_artifact",
        return_value=Err(BackendEmitFault("webgpu", None, None, "bad_edge")),
    ):
        assert lower_and_verify_backend(bundle, "webgpu").is_err()

    for aot_side in (CompilerError(domain_error=BackendEmitFault("np", None, None, "aot_ce")), RuntimeError("aot_rt")):
        aot_cls = MagicMock()
        aot_cls.return_value.generate.return_value = "def f(): pass"
        aot_cls.return_value.compile_aot.side_effect = aot_side
        with patch("ml_switcheroo_compiler.backends.registry.BackendRegistry.get", return_value=aot_cls):
            assert lower_and_verify_backend(bundle, "numpy").is_err()

    bad_exec_art = CompiledArtifact(callable_fn=lambda *_a: (_ for _ in ()).throw(RuntimeError("exec_fail")))
    exec_err_cls = MagicMock()
    exec_err_cls.return_value.generate.return_value = "def f(): pass"
    exec_err_cls.return_value.compile_aot.return_value = bad_exec_art
    with patch("ml_switcheroo_compiler.backends.registry.BackendRegistry.get", return_value=exec_err_cls):
        assert lower_and_verify_backend(bundle, "numpy").is_err()

    wrong_out_art = CompiledArtifact(callable_fn=lambda *_a: build_float_tensor([999.0, 999.0, 999.0, 999.0], (2, 2)))
    wrong_cls = MagicMock()
    wrong_cls.return_value.generate.return_value = "def f(): pass"
    wrong_cls.return_value.compile_aot.return_value = wrong_out_art
    with patch("ml_switcheroo_compiler.backends.registry.BackendRegistry.get", return_value=wrong_cls):
        assert lower_and_verify_backend(bundle, "numpy").is_err()
