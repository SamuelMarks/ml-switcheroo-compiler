"""Workstream 5 end-to-end verification: eager-via-IR, zoo forward+grad_proven, and 23-backend lowering."""

from __future__ import annotations

import numpy as np
import pytest
from ml_switcheroo_ir import (
    DType,
    IRGraph,
    LogicalGraph,
    LogicalNode,
    Ok,
    ProvenGraph,
    TensorSpec,
    prove_fully_verified,
)

from ml_switcheroo_compiler import __version__
from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    graph_needs_lowering,
    lower_graph_for_backend,
)
from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator, validate_onnx_model_bytes
from ml_switcheroo_compiler.backends.edge.stablehlo import StableHLOCodeGenerator, verify_stablehlo_mlir
from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator
from ml_switcheroo_compiler.backends.llvm_cpp.generator import CppGenerator
from ml_switcheroo_compiler.backends.pure_python.generator import PurePythonGenerator
from ml_switcheroo_compiler.backends.pure_python.types import PurePythonTensor
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.errors import BackendCapabilityFault, BackendEmitFault, UnimplementedMathError
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
)
from ml_switcheroo_compiler.ops.linalg.conv import conv_general_dilated
from ml_switcheroo_compiler.ops.linalg.matmul import matmul
from ml_switcheroo_compiler.ops.nn.activations import log_softmax, sigmoid, softmax
from ml_switcheroo_compiler.ops.nn.attention import grouped_query_attention, multi_head_attention
from ml_switcheroo_compiler.ops.nn.normalization import batch_normalization, layer_norm, rms_normalization
from ml_switcheroo_compiler.transforms.autodiff import grad_proven

ALL_23_BACKENDS: tuple[str, ...] = (
    "pure_python",
    "numpy",
    "jax",
    "pytorch",
    "tensorflow",
    "keras",
    "mlx",
    "dask",
    "cupy",
    "numba",
    "sparse",
    "awkward",
    "dpnp",
    "pyarrow_compute",
    "llvm_cpp",
    "cuda",
    "rocm",
    "metal",
    "webgpu",
    "edge_wasm_simd",
    "edge_webgl",
    "edge_onnx",
    "edge_stablehlo",
)


def _spec(shape: tuple[int, ...], dtype: DType = DType.float32) -> TensorSpec:
    """Create a ``TensorSpec`` with ``shape`` and ``dtype``.

    Args:
        shape (tuple[int, ...]): Concrete tensor dimensions.
        dtype (DType): Element data type.

    Returns:
        TensorSpec: Constructed specification.
    """
    return TensorSpec(shape=shape, dtype=dtype)


def _build_mlp_graph() -> LogicalGraph:
    """Build a verified 2-layer MLP forward graph.

    Returns:
        LogicalGraph: Canonical MLP forward graph.
    """
    g = LogicalGraph(
        name="zoo_mlp",
        inputs=["x", "w1", "b1", "w2"],
        outputs=["loss"],
        input_specs={
            "x": _spec((2, 4)),
            "w1": _spec((4, 8)),
            "b1": _spec((8,)),
            "w2": _spec((8, 2)),
        },
    )
    g.add_node(LogicalNode(id="h1", op_type="MatMul", domain="ai.onnx", inputs=["x", "w1"], shape_metadata=(2, 8)))
    g.add_node(LogicalNode(id="h2", op_type="Add", domain="ai.onnx", inputs=["h1", "b1"], shape_metadata=(2, 8)))
    g.add_node(LogicalNode(id="h3", op_type="Relu", domain="ai.onnx", inputs=["h2"], shape_metadata=(2, 8)))
    g.add_node(LogicalNode(id="logits", op_type="MatMul", domain="ai.onnx", inputs=["h3", "w2"], shape_metadata=(2, 2)))
    g.add_node(LogicalNode(id="loss", op_type="ReduceSum", domain="ai.onnx", inputs=["logits"], shape_metadata=()))
    return g


def _build_cnn_graph(nhwc: bool) -> LogicalGraph:
    """Build a verified CNN subgraph in NHWC/HWIO or NCHW/OIHW layout.

    Args:
        nhwc (bool): When ``True``, emit NHWC/HWIO ``ConvGeneralDilated``; else NCHW/OIHW.

    Returns:
        LogicalGraph: Canonical CNN forward graph.
    """
    x_shape = (1, 4, 4, 2) if nhwc else (1, 2, 4, 4)
    w_shape = (3, 3, 2, 4) if nhwc else (4, 2, 3, 3)
    c_shape = (1, 2, 2, 4) if nhwc else (1, 4, 2, 2)
    dim_nums = ["NHWC", "HWIO", "NHWC"] if nhwc else ["NCHW", "OIHW", "NCHW"]
    g = LogicalGraph(
        name="zoo_cnn_nhwc" if nhwc else "zoo_cnn_nchw",
        inputs=["x", "w", "gamma", "beta", "mean", "var"],
        outputs=["loss"],
        input_specs={
            "x": _spec(x_shape),
            "w": _spec(w_shape),
            "gamma": _spec((4,)),
            "beta": _spec((4,)),
            "mean": _spec((4,)),
            "var": _spec((4,)),
        },
    )
    g.add_node(
        LogicalNode(
            id="conv",
            op_type="ConvGeneralDilated",
            domain="ml.switcheroo.custom",
            inputs=["x", "w"],
            attributes={"window_strides": [1, 1], "padding": "VALID", "dimension_numbers": dim_nums},
            shape_metadata=c_shape,
        )
    )
    g.add_node(
        LogicalNode(
            id="bn",
            op_type="BatchNormalization",
            domain="ai.onnx",
            inputs=["conv", "gamma", "beta", "mean", "var"],
            shape_metadata=c_shape,
        )
    )
    g.add_node(LogicalNode(id="act", op_type="Relu", domain="ai.onnx", inputs=["bn"], shape_metadata=c_shape))
    g.add_node(
        LogicalNode(
            id="pool",
            op_type="ReduceWindow",
            domain="ml.switcheroo.custom",
            inputs=["act"],
            attributes={"window_dimensions": [1, 2, 2, 1] if nhwc else [1, 1, 2, 2], "computation": "max"},
            shape_metadata=(1, 1, 1, 4) if nhwc else (1, 4, 1, 1),
        )
    )
    g.add_node(LogicalNode(id="loss", op_type="ReduceSum", domain="ai.onnx", inputs=["pool"], shape_metadata=()))
    return g


def _build_nanogpt_graph() -> LogicalGraph:
    """Build a verified NanoGPT transformer block subgraph.

    Returns:
        LogicalGraph: Canonical NanoGPT forward graph.
    """
    g = LogicalGraph(
        name="zoo_nanogpt",
        inputs=["wte", "tokens", "ln_g", "ln_b", "w_out"],
        outputs=["loss"],
        input_specs={
            "wte": _spec((16, 4)),
            "tokens": _spec((2, 3), DType.int64),
            "ln_g": _spec((4,)),
            "ln_b": _spec((4,)),
            "w_out": _spec((4, 4)),
        },
    )
    g.add_node(
        LogicalNode(
            id="emb",
            op_type="Gather",
            domain="ai.onnx",
            inputs=["wte", "tokens"],
            attributes={"axis": 0},
            shape_metadata=(2, 3, 4),
        )
    )
    g.add_node(
        LogicalNode(
            id="ln",
            op_type="LayerNormalization",
            domain="ai.onnx",
            inputs=["emb", "ln_g", "ln_b"],
            shape_metadata=(2, 3, 4),
        )
    )
    g.add_node(
        LogicalNode(
            id="attn",
            op_type="MultiHeadAttention",
            domain="ml.switcheroo.custom",
            inputs=["ln", "ln", "ln"],
            attributes={"num_heads": 2, "causal": True},
            shape_metadata=(2, 3, 4),
        )
    )
    g.add_node(LogicalNode(id="act", op_type="Gelu", domain="ai.onnx", inputs=["attn"], shape_metadata=(2, 3, 4)))
    g.add_node(
        LogicalNode(id="proj", op_type="MatMul", domain="ai.onnx", inputs=["act", "w_out"], shape_metadata=(2, 3, 4))
    )
    g.add_node(LogicalNode(id="loss", op_type="ReduceSum", domain="ai.onnx", inputs=["proj"], shape_metadata=()))
    return g


def _build_modern_llm_graph(name: str, ffn_op: str) -> LogicalGraph:
    """Build a verified Gemma 4 (``GeGLU``) or Qwen 3 (``SwiGLU``) transformer block subgraph.

    Args:
        name (str): Graph name identifier.
        ffn_op (str): Gated FFN operator (``'GeGLU'`` or ``'SwiGLU'``).

    Returns:
        LogicalGraph: Canonical LLM forward graph.
    """
    g = LogicalGraph(
        name=name,
        inputs=["x", "rms_w", "cos", "sin", "k", "v", "w_gate"],
        outputs=["loss"],
        input_specs={
            "x": _spec((1, 4, 4)),
            "rms_w": _spec((4,)),
            "cos": _spec((1, 4, 2)),
            "sin": _spec((1, 4, 2)),
            "k": _spec((1, 4, 4)),
            "v": _spec((1, 4, 4)),
            "w_gate": _spec((4, 4)),
        },
    )
    g.add_node(
        LogicalNode(
            id="norm",
            op_type="RMSNorm",
            domain="ml.switcheroo.custom",
            inputs=["x", "rms_w"],
            shape_metadata=(1, 4, 4),
        )
    )
    g.add_node(
        LogicalNode(
            id="q_rot",
            op_type="RoPE",
            domain="ml.switcheroo.custom",
            inputs=["norm", "cos", "sin"],
            shape_metadata=(1, 4, 4),
        )
    )
    g.add_node(
        LogicalNode(
            id="gqa",
            op_type="GroupedQueryAttention",
            domain="ml.switcheroo.custom",
            inputs=["q_rot", "k", "v"],
            attributes={"num_heads": 2, "num_kv_heads": 1, "causal": True},
            shape_metadata=(1, 4, 4),
        )
    )
    g.add_node(
        LogicalNode(
            id="ffn",
            op_type=ffn_op,
            domain="ml.switcheroo.custom",
            inputs=["gqa", "w_gate"],
            shape_metadata=(1, 4, 4),
        )
    )
    g.add_node(LogicalNode(id="loss", op_type="ReduceSum", domain="ai.onnx", inputs=["ffn"], shape_metadata=()))
    return g


def _mk_tensor(arr: np.ndarray[tuple[int, ...], np.dtype[np.float32]]) -> Tensor:
    """Wrap a NumPy float32 array in a compiler ``Tensor``.

    Args:
        arr (np.ndarray[tuple[int, ...], np.dtype[np.float32]]): Backing NumPy array.

    Returns:
        Tensor: Wrapped compiler tensor.
    """
    return Tensor(arr, TensorConfig(tuple(arr.shape), "float32", "cpu"))


def test_eager_ops_evaluate_proven_graphs_via_ir() -> None:
    """Verify eager ops construct and evaluate ProvenGraph[AcyclicAndSchemaPhase] via evaluate_eager_op_ir."""
    assert __version__ == "0.0.5"
    prev_eager = config.eager_mode
    config.eager_mode = True
    try:
        x = _mk_tensor(np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 0.5, 1.5]], dtype=np.float32))
        w = _mk_tensor(np.eye(4, dtype=np.float32))
        img = _mk_tensor(np.ones((1, 2, 4, 4), dtype=np.float32))
        ker = _mk_tensor(np.ones((2, 2, 2, 2), dtype=np.float32))
        q = _mk_tensor(np.ones((1, 2, 2, 4), dtype=np.float32))
        k_gqa = _mk_tensor(np.ones((1, 1, 2, 4), dtype=np.float32))
        scale = _mk_tensor(np.ones((4,), dtype=np.float32))
        bias = _mk_tensor(np.zeros((4,), dtype=np.float32))
        with eager_ir_audit_scope():
            _ = x + x
            _ = x * x
            _ = matmul(x, w)
            _ = sigmoid(x)
            _ = softmax(x)
            _ = log_softmax(x)
            _ = rms_normalization(x, scale)
            _ = layer_norm(x, (4,), scale, bias)
            _ = batch_normalization(x, bias, scale, axis=-1)
            _ = conv_general_dilated(img, ker, (1, 1), "VALID")
            _ = multi_head_attention(q, q, q, causal=True)
            _ = grouped_query_attention(q, k_gqa, k_gqa, num_kv_heads=1, causal=True, soft_cap=10.0)
            step_count = get_eager_ir_step_count()
            graphs = get_eager_ir_proven_graphs()
        assert step_count >= 12
        assert len(graphs) >= 1
        assert all(isinstance(pg, ProvenGraph) for pg in graphs)
    finally:
        config.eager_mode = prev_eager


def test_zoo_architectures_prove_fully_verified_and_grad_proven() -> None:
    """Verify MLP, CNN (NHWC/NCHW), NanoGPT, Gemma 4, and Qwen 3 pass prove_fully_verified and grad_proven."""
    arch_cases: list[tuple[LogicalGraph, list[str]]] = [
        (_build_mlp_graph(), ["x", "w1"]),
        (_build_cnn_graph(nhwc=True), ["x", "w"]),
        (_build_cnn_graph(nhwc=False), ["x", "w"]),
        (_build_nanogpt_graph(), ["wte", "ln_g"]),
        (_build_modern_llm_graph("zoo_gemma4", "GeGLU"), ["x", "rms_w"]),
        (_build_modern_llm_graph("zoo_qwen3", "SwiGLU"), ["x", "rms_w"]),
    ]
    for fwd_graph, wrt_list in arch_cases:
        proven_res = prove_fully_verified(fwd_graph)
        assert isinstance(proven_res, Ok), f"{fwd_graph.name} failed verification: {proven_res}"
        grad_res = grad_proven(proven_res.value, output_id="loss", wrt=wrt_list)
        assert isinstance(grad_res, Ok), f"{fwd_graph.name} failed grad_proven: {grad_res}"
        assert len(grad_res.value.graph.nodes) >= len(fwd_graph.nodes)


def test_zoo_architectures_lower_across_all_23_backends() -> None:
    """Verify all 23 registered backends lower zoo graphs cleanly without placeholder fallbacks."""
    zoo_graphs = [
        _build_mlp_graph(),
        _build_cnn_graph(nhwc=True),
        _build_cnn_graph(nhwc=False),
        _build_nanogpt_graph(),
        _build_modern_llm_graph("zoo_gemma4", "GeGLU"),
        _build_modern_llm_graph("zoo_qwen3", "SwiGLU"),
    ]
    for bname in ALL_23_BACKENDS:
        cls = BackendRegistry.get(bname)
        assert cls is not None, f"Backend {bname} missing from BackendRegistry"
        for g in zoo_graphs:
            gen = cls(g)
            out = gen.generate()
            assert len(out) > 0, f"{bname} emitted empty output for {g.name}"
            if bname == "edge_stablehlo":
                assert "stablehlo.custom_call" not in out, f"Unexpected custom_call in {g.name}"
                assert verify_stablehlo_mlir(out)
            elif bname == "edge_webgl":
                assert "#version 300 es" in out
            elif bname == "llvm_cpp":
                assert "compute_graph" in out
                assert "Fallback Unimplemented" not in out
            elif bname == "metal":
                assert "kernel void" in out
                assert "return a;" not in out
            elif bname in ("cuda", "rocm"):
                assert "__global__ void" in out
                assert "return a;" not in out
            elif bname == "webgpu":
                assert "shaderCode" in out
            elif bname == "edge_onnx":
                assert isinstance(gen, ONNXCodeGenerator)
                raw_bytes = gen.serialize_model_to_bytes(opset_version=18)
                meta = validate_onnx_model_bytes(raw_bytes)
                assert int(meta.get("opset_version", 0)) == 18


def test_workstream4d_new_branches_and_edge_cases() -> None:
    """Cover Workstream 4D helper branches, C++17 emitters, ONNX/StableHLO lowering, and pure_python AOT."""
    # graph_needs_lowering & lower_graph_for_backend branches
    g_prim = IRGraph(name="prim", inputs=["x"], outputs=["y"])
    g_prim.add_node(LogicalNode(id="y", op_type="Add", inputs=["x", "x"], shape_metadata=(2, 2)))
    assert not graph_needs_lowering(g_prim, "edge_onnx")
    assert lower_graph_for_backend(g_prim, "edge_onnx") is g_prim

    g_alias = IRGraph(name="alias", inputs=["x", "w"], outputs=["y"])
    g_alias.add_node(LogicalNode(id="y", op_type="Matmul", inputs=["x", "w"], shape_metadata=(2, 2)))
    assert graph_needs_lowering(g_alias, "edge_onnx")

    g_rw = IRGraph(name="rw", inputs=["x"], outputs=["y"])
    g_rw.add_node(LogicalNode(id="y", op_type="ReduceWindow", inputs=["x"], shape_metadata=(1, 2, 2, 1)))
    assert not graph_needs_lowering(g_rw, "edge_stablehlo")
    assert graph_needs_lowering(g_rw, "edge_onnx")

    g_comp = IRGraph(name="comp", inputs=["x", "g"], outputs=["y"])
    g_comp.add_node(LogicalNode(id="y", op_type="RMSNorm", inputs=["x", "g"], shape_metadata=(2, 4)))
    assert graph_needs_lowering(g_comp, "pure_python")
    lowered_pp = lower_graph_for_backend(g_comp, "pure_python")
    assert lowered_pp is not g_comp
    assert lowered_pp.nodes["y"].shape_metadata == (2, 4)

    # CppGenerator new emitters (Gather, Concat, Transpose explicit/bad/default perm, Reshape, Parameter, strict fault)
    g_cpp = IRGraph(name="cpp_4d", inputs=["a", "b", "idx"], outputs=["r"])
    g_cpp.input_specs = {"a": _spec((2, 4)), "b": _spec((2, 4)), "idx": _spec((2,))}
    g_cpp.add_node(LogicalNode(id="p0", op_type="Parameter", attributes={"value": 1.0}, shape_metadata=(2, 4)))
    g_cpp.add_node(LogicalNode(id="g0", op_type="Gather", inputs=["a", "idx"], shape_metadata=(2, 4)))
    g_cpp.add_node(LogicalNode(id="c0", op_type="Concat", inputs=["g0", "b"], shape_metadata=(4, 4)))
    g_cpp.add_node(
        LogicalNode(id="t1", op_type="Transpose", inputs=["c0"], attributes={"perm": [1, 0]}, shape_metadata=(4, 4))
    )
    g_cpp.add_node(
        LogicalNode(
            id="t2", op_type="Transpose", inputs=["t1"], attributes={"perm": ["bad", "bad"]}, shape_metadata=(4, 4)
        )
    )
    g_cpp.add_node(LogicalNode(id="t3", op_type="Transpose", inputs=["t2"], shape_metadata=(4, 4)))
    g_cpp.add_node(LogicalNode(id="r", op_type="Reshape", inputs=["t3"], shape_metadata=(16,)))
    cpp_src = CppGenerator(g_cpp, strict=True).generate()
    assert "g0_row" in cpp_src
    assert "c0_offset" in cpp_src
    assert "t1_perm" in cpp_src
    assert "NDArrayView<float> r({16});" in cpp_src

    g_bad_cpp = IRGraph(name="bad_cpp", inputs=["a"], outputs=["u"])
    g_bad_cpp.add_node(LogicalNode(id="u", op_type="TotallyUnsupportedCppOp", inputs=["a"]))
    with pytest.raises(UnimplementedMathError) as cpp_exc:
        CppGenerator(g_bad_cpp, strict=True).generate()
    assert isinstance(cpp_exc.value.domain_error, BackendEmitFault)

    # PurePython numerical execution on MLP graph
    mlp = _build_mlp_graph()
    mlp_runner = PurePythonGenerator(mlp).compile_aot(mlp)
    assert callable(mlp_runner)
    res = mlp_runner(
        PurePythonTensor([[1.0, 2.0, 3.0, 4.0], [0.5, 0.5, 0.5, 0.5]]),
        PurePythonTensor([[1.0] * 8 for _ in range(4)]),
        PurePythonTensor([0.0] * 8),
        PurePythonTensor([[1.0, 1.0] for _ in range(8)]),
    )
    assert isinstance(res, PurePythonTensor)
    assert res.to_flat_list()[0] > 0.0

    # Verify StableHLO graph.inputs without Input nodes (with and without input_specs)
    g_hlo = IRGraph(name="hlo_nospec", inputs=["x"], outputs=["y"])
    g_hlo.add_node(LogicalNode(id="y", op_type="Identity", inputs=["x"], shape_metadata=(2, 2)))
    hlo_code = StableHLOCodeGenerator(g_hlo).generate()
    assert "stablehlo.convert" in hlo_code
    assert "stablehlo.custom_call" not in hlo_code
    assert BackendCapabilityFault is not None


def test_workstream4d_wasm_where_and_onnx_opset_bounds() -> None:
    """Verify WASM SIMD ``Where`` emission and ONNX opset bounds validation."""
    g_where = IRGraph(name="wasm_where", inputs=["c", "a", "b"], outputs=["w"])
    g_where.input_specs = {"c": _spec((4,)), "a": _spec((4,)), "b": _spec((4,))}
    g_where.add_node(LogicalNode(id="w", op_type="Where", inputs=["c", "a", "b"], shape_metadata=(4,)))
    wasm_code = WasmCodeGenerator(g_where).generate()
    assert "buf_w[i] = (buf_c[i] != 0.0f) ? buf_a[i] : buf_b[i];" in wasm_code

    g_onnx = IRGraph(name="onnx_bad_opset", inputs=["x"], outputs=["y"])
    g_onnx.add_node(LogicalNode(id="y", op_type="Relu", inputs=["x"], shape_metadata=(4,)))
    with pytest.raises(ValueError, match="Unsupported ONNX opset_version"):
        ONNXCodeGenerator(g_onnx).serialize_model_to_bytes(opset_version=13)
