"""Comprehensive unit tests for ahead-of-time (AOT) backend compilation infrastructure."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ml_switcheroo_ir import IRGraph, IRNode, LogicalNode, NodeDict

from ml_switcheroo_compiler.backends.base_generator import CleanableResourceProtocol
from ml_switcheroo_compiler.backends.cupy.generator import CuPyGenerator, CupyGenerator
from ml_switcheroo_compiler.backends.dask.generator import DaskGenerator
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator
from ml_switcheroo_compiler.backends.edge.stablehlo import StableHLOCodeGenerator
from ml_switcheroo_compiler.backends.jax.generator import JAXCodeGenerator, JaxGenerator
from ml_switcheroo_compiler.backends.jax.generator_mixins import JaxDistributedVisitor
from ml_switcheroo_compiler.backends.mlx.generator import MLXCodeGenerator, MLXGenerator
from ml_switcheroo_compiler.backends.pytorch.generator import PyTorchCodeGenerator, PyTorchGenerator
from ml_switcheroo_compiler.backends.tensorflow.generator import TensorFlowCodeGenerator, TensorFlowGenerator
from ml_switcheroo_compiler.core.shape import TypedVariadicCallable, VariadicCallableProtocol
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from tests.testing_utils import MockTestStub, NumpyTestArray, adapt_backend_module, coerce_shape, extract_test_shape


def _as_aot_fn(val: BackendArg) -> TypedVariadicCallable[BackendArg]:
    """Narrow compiled AOT artifact or runner to `TypedVariadicCallable[BackendArg]`.

    Args:
        val (BackendArg): Compiled AOT callable object.

    Returns:
        TypedVariadicCallable[BackendArg]: Validated variadic callable.
    """
    assert isinstance(val, VariadicCallableProtocol)
    return val


def _to_tensor(
    arr: NumpyTestArray,
) -> Tensor:
    """Convert numpy array into a Tensor instance with valid TensorConfig.

    Args:
        arr (NumpyTestArray): Input numpy ndarray.

    Returns:
        Tensor: Wrapped Tensor.
    """
    cfg = TensorConfig(shape=tuple(arr.shape), dtype="float32", device="cpu")
    return Tensor(arr, cfg)


def _create_sample_graph() -> IRGraph:
    """Create a sample computation graph: out = exp(x).

    Returns:
        IRGraph: Test computational graph.
    """
    g = IRGraph()
    n_in = IRNode(id="x", op_type="Input", inputs=[], shape_metadata=[2, 2])
    n_exp = IRNode(id="exp_out", op_type="Exp", inputs=["x"], shape_metadata=[2, 2])
    g.nodes = NodeDict({"x": n_in, "exp_out": n_exp})
    g.inputs = ["x"]
    g.outputs = ["exp_out"]
    return g


def _create_multi_output_graph() -> IRGraph:
    """Create a sample computation graph with multiple outputs: y1 = exp(x), y2 = exp(x).

    Returns:
        IRGraph: Test computational graph with two outputs.
    """
    g = IRGraph()
    n_in = IRNode(id="x", op_type="Input", inputs=[], shape_metadata=[2, 2])
    n_exp1 = IRNode(id="exp1", op_type="Exp", inputs=["x"], shape_metadata=[2, 2])
    n_exp2 = IRNode(id="exp2", op_type="Exp", inputs=["x"], shape_metadata=[2, 2])
    g.nodes = NodeDict({"x": n_in, "exp1": n_exp1, "exp2": n_exp2})
    g.inputs = ["x"]
    g.outputs = ["exp1", "exp2"]
    return g


def _create_no_output_graph() -> IRGraph:
    """Create a sample computation graph without explicit outputs.

    Returns:
        IRGraph: Test computational graph with empty outputs list.
    """
    g = IRGraph()
    n_in = IRNode(id="x", op_type="Input", inputs=[], shape_metadata=[2, 2])
    g.nodes = NodeDict({"x": n_in})
    g.inputs = ["x"]
    g.outputs = []
    return g


def _create_multi_input_graph() -> IRGraph:
    """Create a sample computation graph with multiple inputs: out = exp(x).

    Returns:
        IRGraph: Test computational graph with two inputs.
    """
    g = IRGraph()
    n_x = IRNode(id="x", op_type="Input", inputs=[], shape_metadata=[2, 2])
    n_y = IRNode(id="y", op_type="Input", inputs=[], shape_metadata=[2, 2])
    n_exp = IRNode(id="exp_out", op_type="Exp", inputs=["x"], shape_metadata=[2, 2])
    g.nodes = NodeDict({"x": n_x, "y": n_y, "exp_out": n_exp})
    g.inputs = ["x", "y"]
    g.outputs = ["exp_out"]
    return g


def test_generator_aliases() -> None:
    """Verify backend generator alias exports."""
    assert JaxGenerator is JAXCodeGenerator
    assert PyTorchGenerator is PyTorchCodeGenerator
    assert MLXGenerator is MLXCodeGenerator
    assert CuPyGenerator is CupyGenerator
    assert TensorFlowGenerator is TensorFlowCodeGenerator


def test_jax_compile_aot_impl() -> None:
    """Verify JAX AOT compilation and execution with raw and Tensor arguments."""
    graph = _create_sample_graph()
    gen = JAXCodeGenerator(graph)

    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # 1. JIT compile fallback or execution
    callable_jit: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
    res_jit = callable_jit(inp)
    assert res_jit is not None
    np.testing.assert_allclose(np.asarray(res_jit), np.exp(inp), rtol=1e-4)

    # Call JIT executable with Tensor argument
    res_jit_tensor = callable_jit(_to_tensor(inp))
    assert res_jit_tensor is not None
    np.testing.assert_allclose(np.asarray(res_jit_tensor), np.exp(inp), rtol=1e-4)

    # 2. AOT compilation with sample inputs (both raw and Tensor)
    callable_aot: TypedVariadicCallable[BackendArg] = _as_aot_fn(
        gen._compile_aot_impl(graph, sample_inputs=[_to_tensor(inp)])
    )
    res_aot = callable_aot(inp)
    assert res_aot is not None
    np.testing.assert_allclose(np.asarray(res_aot), np.exp(inp), rtol=1e-4)

    res_aot_tensor = callable_aot(_to_tensor(inp))
    assert res_aot_tensor is not None
    np.testing.assert_allclose(np.asarray(res_aot_tensor), np.exp(inp), rtol=1e-4)

    # 3. Load / save / savez / savez_compressed methods
    mock_jax = MagicMock()
    ctx = (
        patch.dict(sys.modules, {"jax": mock_jax, "jax.numpy": mock_jax.numpy})
        if importlib.util.find_spec("jax") is None
        else MagicMock()
    )
    with ctx:
        with (
            patch("jax.numpy.load", return_value=inp, create=True),
            patch("jax.numpy.save", create=True),
            patch("jax.numpy.savez", create=True),
            patch("jax.numpy.savez_compressed", create=True),
        ):
            assert JAXCodeGenerator.load("dummy.npy") is not None
            JAXCodeGenerator.save("dummy.npy", inp)
            JAXCodeGenerator.savez("dummy.npz", inp, k=inp)
            JAXCodeGenerator.savez_compressed("dummy.npz", inp, k=inp)


def test_jax_compile_aot_fallback_and_missing_model() -> None:
    """Verify JAX AOT compilation exception fallback, multi-output, and missing apply_model."""
    graph = _create_sample_graph()
    gen = JAXCodeGenerator(graph)
    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # Missing apply_model triggers ValueError, handled by except Exception fallback
    with patch.object(gen, "generate", return_value=""):
        callable_fallback: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res_tensor = callable_fallback(_to_tensor(inp))
        np.testing.assert_allclose(np.asarray(res_tensor), np.exp(inp), rtol=1e-4)

    # Multi-output fallback
    multi_graph = _create_multi_output_graph()
    gen_multi = JAXCodeGenerator(multi_graph)
    with patch.object(gen_multi, "generate", return_value=""):
        callable_multi: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_multi._compile_aot_impl(multi_graph))
        res_multi = callable_multi(inp)
        assert isinstance(res_multi, tuple)
        assert len(res_multi) == 2
        np.testing.assert_allclose(np.asarray(res_multi[0]), np.exp(inp), rtol=1e-4)
        np.testing.assert_allclose(np.asarray(res_multi[1]), np.exp(inp), rtol=1e-4)

    # No-output fallback
    no_out_graph = _create_no_output_graph()
    gen_no_out = JAXCodeGenerator(no_out_graph)
    with patch.object(gen_no_out, "generate", return_value=""):
        callable_no_out: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_no_out._compile_aot_impl(no_out_graph))
        res_no_out = callable_no_out(inp)
        assert isinstance(res_no_out, dict)

    # Multi-input graph with fewer arguments provided
    multi_in_graph = _create_multi_input_graph()
    gen_multi_in = JAXCodeGenerator(multi_in_graph)
    with (
        patch.object(gen_multi_in, "generate", return_value=""),
        patch("ml_switcheroo_compiler.interpreter.evaluator.evaluate_graph", return_value={"exp_out": np.exp(inp)}),
    ):
        callable_few: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_multi_in._compile_aot_impl(multi_in_graph))
        res_few = callable_few(inp)
        assert res_few is not None


def test_jax_distributed_visitor_coverage() -> None:
    """Verify code lines extraction, token creation deduplication, shapes, and collective operations."""

    class DummyGenWithCode:
        """Dummy generator having code lines list."""

        code: list[str] = ["# existing"]

    class DummyVisitorWithGen(MockTestStub):
        """Dummy visitor wrapping generator with code lines."""

        generator: DummyGenWithCode = DummyGenWithCode()

    class DummyEmpty(MockTestStub):
        """Dummy target lacking code and generator."""

    class DummyTargetNonListCode(MockTestStub):
        """Dummy target whose generator code attribute is not a list."""

        class FakeGen:
            """Test class FakeGen."""

            code: str = "not a list"

        generator: FakeGen = FakeGen()

    # Test _extract_code_lines target traversal
    assert JaxDistributedVisitor._extract_code_lines(DummyVisitorWithGen()) == ["# existing"]
    assert JaxDistributedVisitor._extract_code_lines(DummyTargetNonListCode()) == []
    assert JaxDistributedVisitor._extract_code_lines(DummyEmpty()) == []

    gen = JAXCodeGenerator(IRGraph())
    vis = JaxDistributedVisitor(gen)

    # Test visit_Send when token already exists
    gen.code.append("    token = jax.lax.create_token()")
    n_send = LogicalNode(id="send_node", op_type="Send", inputs=["x"], attributes={"dst_rank": 1})
    vis.visit_Send(n_send, ["x"])
    token_creates = [line for line in gen.code if "jax.lax.create_token()" in line]
    assert len(token_creates) == 1

    # Test visit_Recv when token does NOT exist yet (fresh generator)
    gen_fresh = JAXCodeGenerator(IRGraph())
    vis_fresh = JaxDistributedVisitor(gen_fresh)
    n_recv0 = LogicalNode(id="recv_fresh", op_type="Recv", inputs=[], attributes={"src_rank": 1})
    vis_fresh.visit_Recv(n_recv0, [])
    assert any("token = jax.lax.create_token()" in line for line in gen_fresh.code)

    # Test visit_Recv when token already exists
    n_recv1 = LogicalNode(
        id="recv_shape_dict",
        op_type="Recv",
        inputs=[],
        attributes={"src_rank": 0, "shape": (3, 3), "dtype": "jnp.bfloat16"},
    )
    res_recv1 = vis.visit_Recv(n_recv1, [])
    assert res_recv1 == "v_recv_shape_dict"
    assert any("shape=(3, 3), dtype=jnp.bfloat16" in line for line in gen.code)

    # Test visit_Recv with scalar integer shape metadata
    n_recv2 = LogicalNode(id="recv_scalar_shape", op_type="Recv", inputs=[], attributes={"src_rank": 2})
    n_recv2.shape_metadata = coerce_shape(8)
    res_recv2 = vis.visit_Recv(n_recv2, [])
    assert res_recv2 == "v_recv_scalar_shape"
    assert any("shape=(8,)" in line for line in gen.code)

    # Test visit_AllGather
    n_ag = LogicalNode(id="ag", op_type="AllGather", inputs=["x"], attributes={"axis_name": "'data'"})
    assert vis.visit_AllGather(n_ag, ["x"]) == "jax.lax.all_gather(x, axis_name='data')"

    # Test visit_ReduceScatter
    n_rs = LogicalNode(
        id="rs",
        op_type="ReduceScatter",
        inputs=["x"],
        attributes={"axis": 1, "axis_name": "'proc'", "op": "jax.lax.pmax"},
    )
    assert (
        vis.visit_ReduceScatter(n_rs, ["x"])
        == "jax.lax.reduce_scatter(x, jax.lax.pmax, scatter_dimension=1, axis_name='proc')"
    )

    # Test visit_AllReduce
    n_ar = LogicalNode(id="ar", op_type="AllReduce", inputs=["x"], attributes={"axis_name": "'mesh'", "op": "pmean"})
    assert vis.visit_AllReduce(n_ar, ["x"]) == "jax.lax.pmean(x, axis_name='mesh')"


def test_pytorch_compile_aot_impl() -> None:
    """Verify PyTorch AOT compilation via torch.compile and torch.jit."""
    graph = _create_sample_graph()
    gen = PyTorchCodeGenerator(graph)

    inp = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)

    # Mock torch.compile
    mock_torch = MagicMock()
    mock_compiled_fn = MagicMock(return_value=np.exp(inp))
    mock_torch.compile.return_value = mock_compiled_fn
    mock_torch.as_tensor.side_effect = lambda x: x

    with patch.dict("sys.modules", {"torch": mock_torch}):
        runner: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res = runner(inp)
        assert tuple(extract_test_shape(res)) == (2, 2)

        # Call with Tensor instance
        res_tensor = runner(_to_tensor(inp))
        assert tuple(extract_test_shape(res_tensor)) == (2, 2)

    # Traced mode
    mock_traced_fn = MagicMock(return_value=np.exp(inp))
    mock_torch_no_compile = MagicMock(spec=["jit", "as_tensor"])
    mock_torch_no_compile.jit.trace.return_value = mock_traced_fn
    mock_torch_no_compile.as_tensor.side_effect = lambda x: x

    with patch.dict("sys.modules", {"torch": mock_torch_no_compile}):
        runner_traced: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph, sample_inputs=[inp]))
        res_traced = runner_traced(inp)
        assert tuple(extract_test_shape(res_traced)) == (2, 2)

        res_traced_tensor = runner_traced(_to_tensor(inp))
        assert tuple(extract_test_shape(res_traced_tensor)) == (2, 2)


def test_pytorch_compile_aot_fallbacks() -> None:
    """Verify PyTorch GraphModule execution, torch.compile failure fallback, and multi-output."""
    inp = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)

    # Fallback to GraphModule when torch.compile fails and sample_inputs is provided
    graph = _create_sample_graph()
    gen = PyTorchCodeGenerator(graph)

    mock_torch = MagicMock()
    mock_torch.compile.side_effect = RuntimeError("Inductor unsupported")
    mock_traced_fn = MagicMock(return_value=np.exp(inp))
    mock_torch.jit.trace.return_value = mock_traced_fn
    mock_torch.as_tensor.side_effect = lambda x: x

    with patch.dict("sys.modules", {"torch": mock_torch}):
        runner_traced: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph, sample_inputs=[inp]))
        res = runner_traced(inp)
        assert res is not None
        assert mock_torch.jit.trace.called

    # When torch has no compile and sample_inputs is None, returns GraphModule directly
    mock_torch_bare = MagicMock(spec=["as_tensor"])
    with patch.dict("sys.modules", {"torch": mock_torch_bare}):
        mod: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res_mod = mod(_to_tensor(inp))
        np.testing.assert_allclose(np.asarray(res_mod), np.exp(inp), rtol=1e-4)

    # Outer exception fallback returns GraphModule
    with patch.dict("sys.modules", {"torch": None}):
        mod_fallback: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res_fb = mod_fallback(inp)
        np.testing.assert_allclose(np.asarray(res_fb), np.exp(inp), rtol=1e-4)

    # Multi-output and no-output GraphModule execution
    multi_graph = _create_multi_output_graph()
    gen_multi = PyTorchCodeGenerator(multi_graph)
    with patch.dict("sys.modules", {"torch": None}):
        mod_multi: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_multi._compile_aot_impl(multi_graph))
        res_multi = mod_multi(inp)
        assert isinstance(res_multi, tuple)
        assert len(res_multi) == 2

    no_out_graph = _create_no_output_graph()
    gen_no_out = PyTorchCodeGenerator(no_out_graph)
    with patch.dict("sys.modules", {"torch": None}):
        mod_no_out: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_no_out._compile_aot_impl(no_out_graph))
        res_no_out = mod_no_out(inp)
        assert isinstance(res_no_out, dict)

    # Multi-input graph with fewer arguments provided
    multi_in_graph = _create_multi_input_graph()
    gen_in = PyTorchCodeGenerator(multi_in_graph)
    with (
        patch.dict("sys.modules", {"torch": None}),
        patch("ml_switcheroo_compiler.interpreter.evaluator.evaluate_graph", return_value={"exp_out": np.exp(inp)}),
    ):
        mod_in: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_in._compile_aot_impl(multi_in_graph))
        res_in = mod_in(inp)
        assert res_in is not None


def test_pytorch_compile_aot_without_jit_trace() -> None:
    """Verify PyTorch 2.16+ AOT fallback when torch.compile fails and torch.jit lacks trace."""
    inp = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    graph = _create_sample_graph()
    gen = PyTorchCodeGenerator(graph)

    mock_torch_216 = MagicMock(spec=["compile", "jit", "as_tensor"])
    mock_torch_216.compile.side_effect = RuntimeError("Inductor unsupported")
    mock_torch_216.jit = MagicMock(spec=[])
    mock_torch_216.as_tensor.side_effect = lambda x: x

    with patch.dict("sys.modules", {"torch": mock_torch_216}):
        mod_216: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph, sample_inputs=[inp]))
        res_216 = mod_216(inp)
        np.testing.assert_allclose(np.asarray(res_216), np.exp(inp), rtol=1e-4)


def test_mlx_compile_aot_impl() -> None:
    """Verify MLX AOT compilation via mx.compile with raw and Tensor arguments."""
    graph = _create_sample_graph()
    gen = MLXCodeGenerator(graph)

    inp = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    runner_shapeless: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph, shapeless=True))
    res_shapeless = runner_shapeless(inp)
    assert res_shapeless is not None
    np.testing.assert_allclose(np.asarray(res_shapeless), np.exp(inp), rtol=1e-4)

    runner_static: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph, shapeless=False))
    res_static = runner_static(_to_tensor(inp))
    assert res_static is not None
    np.testing.assert_allclose(np.asarray(res_static), np.exp(inp), rtol=1e-4)

    # Load / save / savez / savez_compressed methods
    mock_mlx = MagicMock()
    try:
        import mlx.core as _real_mx

        _has_mlx_core = _real_mx is not None
    except Exception:
        _has_mlx_core = False
    ctx = patch.dict(sys.modules, {"mlx": mock_mlx, "mlx.core": mock_mlx.core}) if not _has_mlx_core else MagicMock()
    with ctx:
        with (
            patch("mlx.core.load", return_value=inp),
            patch("mlx.core.save"),
            patch("mlx.core.save_safetensors"),
        ):
            assert MLXCodeGenerator.load("dummy.safetensors") is not None
            MLXCodeGenerator.save("dummy.npy", inp)
            MLXCodeGenerator.savez("dummy.safetensors", inp, k=inp)
            MLXCodeGenerator.savez_compressed("dummy.safetensors", inp, k=inp)


def test_mlx_compile_aot_fallbacks() -> None:
    """Verify MLX AOT compilation missing CompiledModel, multi-output, and fallback runner."""
    graph = _create_sample_graph()
    gen = MLXCodeGenerator(graph)
    inp = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    # Missing CompiledModel raises ValueError, handled by except Exception fallback
    with patch.object(gen, "generate", return_value=""):
        callable_fb: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res = callable_fb(_to_tensor(inp))
        np.testing.assert_allclose(np.asarray(res), np.exp(inp), rtol=1e-4)

    # Multi-output fallback
    multi_graph = _create_multi_output_graph()
    gen_multi = MLXCodeGenerator(multi_graph)
    with patch.object(gen_multi, "generate", return_value=""):
        callable_multi: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_multi._compile_aot_impl(multi_graph))
        res_multi = callable_multi(inp)
        assert isinstance(res_multi, tuple)
        assert len(res_multi) == 2

    # No-output fallback
    no_out_graph = _create_no_output_graph()
    gen_no_out = MLXCodeGenerator(no_out_graph)
    with patch.object(gen_no_out, "generate", return_value=""):
        callable_no_out: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_no_out._compile_aot_impl(no_out_graph))
        res_no_out = callable_no_out(inp)
        assert isinstance(res_no_out, dict)

    # Multi-input graph with fewer arguments provided
    multi_in_graph = _create_multi_input_graph()
    gen_in = MLXCodeGenerator(multi_in_graph)
    with (
        patch.object(gen_in, "generate", return_value=""),
        patch("ml_switcheroo_compiler.interpreter.evaluator.evaluate_graph", return_value={"exp_out": np.exp(inp)}),
    ):
        callable_in: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_in._compile_aot_impl(multi_in_graph))
        res_in = callable_in(inp)
        assert res_in is not None


def test_cupy_compile_aot_impl() -> None:
    """Verify CuPy AOT compilation with CUDA graph recording, Tensor inputs, and fallback."""
    graph = _create_sample_graph()
    gen = CupyGenerator(graph)

    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # Runner without CUDA graph
    mock_cp = MagicMock(spec=["asarray"])
    mock_cp.asarray.side_effect = lambda x: x
    with patch.dict("sys.modules", {"cupy": mock_cp}):
        runner: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res = runner(inp)
        assert res is not None

        res_tensor = runner(_to_tensor(inp))
        assert res_tensor is not None

    # CUDA graph capture mode
    mock_cp_graph = MagicMock()
    mock_instance = MagicMock()
    mock_cp_graph.cuda.Graph.return_value.instantiate.return_value = mock_instance
    with patch.dict("sys.modules", {"cupy": mock_cp_graph}):
        runner_graph: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph, sample_inputs=[inp]))
        res_graph = runner_graph(inp)
        assert res_graph is not None
        assert mock_instance.launch.called


def test_cupy_compile_aot_fallbacks() -> None:
    """Verify CuPy forward_fn multi-output, fewer args, and exception fallback."""
    graph = _create_sample_graph()
    gen = CupyGenerator(graph)
    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # Exception in try block falls back to forward_fn
    with patch.dict("sys.modules", {"cupy": None}):
        fallback_fn: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res = fallback_fn(_to_tensor(inp))
        np.testing.assert_allclose(np.asarray(res), np.exp(inp), rtol=1e-4)

    # Multi-output forward_fn
    multi_graph = _create_multi_output_graph()
    gen_multi = CupyGenerator(multi_graph)
    with patch.dict("sys.modules", {"cupy": None}):
        fallback_multi: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_multi._compile_aot_impl(multi_graph))
        res_multi = fallback_multi(inp)
        assert isinstance(res_multi, tuple)
        assert len(res_multi) == 2

    # No-output forward_fn
    no_out_graph = _create_no_output_graph()
    gen_no_out = CupyGenerator(no_out_graph)
    with patch.dict("sys.modules", {"cupy": None}):
        fallback_no_out: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_no_out._compile_aot_impl(no_out_graph))
        res_no_out = fallback_no_out(inp)
        assert isinstance(res_no_out, dict)

    # Multi-input graph with fewer arguments provided
    multi_in_graph = _create_multi_input_graph()
    gen_in = CupyGenerator(multi_in_graph)
    with (
        patch.dict("sys.modules", {"cupy": None}),
        patch("ml_switcheroo_compiler.interpreter.evaluator.evaluate_graph", return_value={"exp_out": np.exp(inp)}),
    ):
        fallback_in: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_in._compile_aot_impl(multi_in_graph))
        res_in = fallback_in(inp)
        assert res_in is not None


def test_tensorflow_compile_aot_impl() -> None:
    """Verify TensorFlow AOT compilation via tf.function(jit_compile=True)."""
    graph = _create_sample_graph()
    gen = TensorFlowCodeGenerator(graph)

    inp = np.array([[0.5, 1.5], [2.5, 3.5]], dtype=np.float32)

    mock_tf = MagicMock()
    mock_compiled_fn = MagicMock(return_value=np.exp(inp))
    mock_tf.function.return_value = mock_compiled_fn
    mock_tf.convert_to_tensor.side_effect = lambda x: x

    with patch.dict("sys.modules", {"tensorflow": mock_tf}):
        runner: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph, jit_compile=True))
        res = runner(inp)
        assert res is not None
        assert mock_tf.function.called


def test_onnx_compile_aot_impl() -> None:
    """Verify ONNX AOT compilation constructing ModelProto and ReferenceEvaluator."""
    graph = _create_sample_graph()
    gen = ONNXCodeGenerator(graph)

    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # Mock onnx.reference ReferenceEvaluator
    mock_ref = MagicMock()
    mock_session = MagicMock()
    mock_session.run.return_value = [np.exp(inp)]
    mock_ref.ReferenceEvaluator.return_value = mock_session
    mock_onnx = MagicMock()
    mock_onnx.reference = mock_ref

    with patch.dict(sys.modules, {"onnx": mock_onnx, "onnx.reference": mock_ref}):
        with patch("onnx.reference.ReferenceEvaluator", mock_ref.ReferenceEvaluator):
            runner: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph, opset_version=18))
            res = runner(inp)
            assert res is not None
            assert mock_session.run.called

        # Fallback runner when ReferenceEvaluator fails
        with patch("onnx.reference.ReferenceEvaluator", side_effect=RuntimeError("ReferenceEvaluator unavailable")):
            runner_fallback: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
            res_fallback = runner_fallback(inp)
            assert res_fallback is not None


def test_stablehlo_compile_aot_impl() -> None:
    """Verify StableHLO AOT compilation producing .mlirbc module artifact."""
    graph = _create_sample_graph()
    gen = StableHLOCodeGenerator(graph)

    artifact: TypedVariadicCallable[BackendArg] | BackendArg = gen._compile_aot_impl(graph)
    assert adapt_backend_module(artifact).has_symbol("bytecode")
    assert adapt_backend_module(artifact).has_symbol("mlir")
    assert len(adapt_backend_module(artifact).require_symbol("bytecode")) > 0
    assert "module" in adapt_backend_module(artifact).require_symbol("mlir")

    # Execute artifact
    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert callable(artifact)
    res = artifact(inp)
    assert res is not None


def test_dask_compile_aot_impl() -> None:
    """Verify Dask AOT compilation constructing delayed task graph and compute with raw and Tensor args."""
    graph = _create_sample_graph()
    gen = DaskGenerator(graph)

    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    mock_dask = MagicMock()
    mock_da = MagicMock()
    mock_da.from_array.side_effect = lambda x: x
    mock_dask.delayed.return_value = lambda *args: "dask_task"
    mock_dask.compute.return_value = [np.exp(inp)]

    with patch.dict("sys.modules", {"dask": mock_dask, "dask.array": mock_da}):
        runner: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res = runner(inp)
        assert res is not None
        assert mock_dask.compute.called

        res_tensor = runner(_to_tensor(inp))
        assert res_tensor is not None


def test_dask_compile_aot_fallbacks() -> None:
    """Verify Dask forward_fn multi-output, fewer args, exception fallback, and import handling."""
    graph = _create_sample_graph()
    gen = DaskGenerator(graph)
    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # Exception in try block falls back to forward_fn
    with patch.dict("sys.modules", {"dask": None}):
        fallback_fn: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen._compile_aot_impl(graph))
        res = fallback_fn(_to_tensor(inp))
        np.testing.assert_allclose(np.asarray(res), np.exp(inp), rtol=1e-4)

    # Multi-output forward_fn
    multi_graph = _create_multi_output_graph()
    gen_multi = DaskGenerator(multi_graph)
    with patch.dict("sys.modules", {"dask": None}):
        fallback_multi: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_multi._compile_aot_impl(multi_graph))
        res_multi = fallback_multi(inp)
        assert isinstance(res_multi, tuple)
        assert len(res_multi) == 2

    # No-output forward_fn
    no_out_graph = _create_no_output_graph()
    gen_no_out = DaskGenerator(no_out_graph)
    with patch.dict("sys.modules", {"dask": None}):
        fallback_no_out: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_no_out._compile_aot_impl(no_out_graph))
        res_no_out = fallback_no_out(inp)
        assert isinstance(res_no_out, dict)

    # Multi-input graph with fewer arguments provided
    multi_in_graph = _create_multi_input_graph()
    gen_in = DaskGenerator(multi_in_graph)
    with (
        patch.dict("sys.modules", {"dask": None}),
        patch("ml_switcheroo_compiler.interpreter.evaluator.evaluate_graph", return_value={"exp_out": np.exp(inp)}),
    ):
        fallback_in: TypedVariadicCallable[BackendArg] = _as_aot_fn(gen_in._compile_aot_impl(multi_in_graph))
        res_in = fallback_in(inp)
        assert res_in is not None

    # Module top-level import error branch
    with patch.dict(sys.modules, {"dask.array": None}):
        import ml_switcheroo_compiler.backends.dask.generator as dask_gen_mod

        importlib.reload(dask_gen_mod)
        assert dask_gen_mod.da is None

    # Restore dask_gen_mod
    importlib.reload(dask_gen_mod)


def test_compiled_artifact_and_base_generator_caching() -> None:
    """Verify CompiledArtifact lifecycle, execution, and BaseGenerator.compile_aot caching."""
    from ml_switcheroo_compiler.backends.base_generator import BaseGenerator, CompiledArtifact

    # CompiledArtifact with callable
    called = []

    def dummy_fn(*a: BackendArg, **k: BackendArg) -> BackendArg:
        """Record call arguments and return 42.

        Args:
            a: Test parameter `a`.
            k: Test parameter `k`.

        Returns:
            BackendArg: Computed output value from `dummy_fn`.
        """
        called.append((a, k))
        return 42

    artifact = CompiledArtifact(callable_fn=dummy_fn, binary_bytes=b"test", source_code="code")
    assert artifact(1, x=2) == 42
    assert len(called) == 1

    # Cleanup with mock tempdir
    mock_tmp = MagicMock()
    tmp_res: CleanableResourceProtocol | None = mock_tmp
    artifact.temp_dir = tmp_res
    artifact.cleanup()
    mock_tmp.cleanup.assert_called_once()
    assert artifact.temp_dir is None

    # Error without callable
    empty_artifact = CompiledArtifact()
    with pytest.raises(RuntimeError, match="no executable callable bound"):
        empty_artifact()

    # BaseGenerator caching
    graph = _create_sample_graph()

    class TestCachingGen(BaseGenerator):
        """Test class TestCachingGen."""

        call_count = 0

        def _compile_aot_impl(self, graph: IRGraph, **kwargs: BackendArg) -> BackendArg:
            """Test function _compile_aot_impl.

            Args:
                graph: Test parameter `graph`.
                kwargs: Test parameter `kwargs`.

            Returns:
                BackendArg: Computed output value from `_compile_aot_impl`.
            """
            self.call_count += 1
            return CompiledArtifact(callable_fn=lambda *a: 100, binary_bytes=b"bin")

    gen_inst = TestCachingGen(graph)
    a1 = gen_inst.compile_aot(graph, opt=1)
    a2 = gen_inst.compile_aot(graph, opt=1)
    assert a1 is a2
    assert gen_inst.call_count == 1

    # Different kwargs misses cache
    a3 = gen_inst.compile_aot(graph, opt=2)
    assert a3 is not a1
    assert gen_inst.call_count == 2

    # Class method invocation
    a_class = TestCachingGen.compile_aot(graph, opt=3)
    assert a_class is not None


def test_native_aot_implementations_all_backends() -> None:
    """Verify AOT compilation execution for CUDA, ROCm, Metal, WebGL, Numba, Sparse, and Keras generators."""
    from ml_switcheroo_compiler.backends.cuda.cuda import CudaCodeGenerator
    from ml_switcheroo_compiler.backends.edge.webgl import WebGLCodeGenerator
    from ml_switcheroo_compiler.backends.keras.generator import KerasCodeGenerator
    from ml_switcheroo_compiler.backends.metal.metal import MetalCodeGenerator
    from ml_switcheroo_compiler.backends.numba.generator import NumbaGenerator
    from ml_switcheroo_compiler.backends.rocm.rocm import RocmCodeGenerator
    from ml_switcheroo_compiler.backends.sparse.generator import SparseGenerator

    graph = _create_sample_graph()
    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # 1. CUDA
    cuda_gen = CudaCodeGenerator(graph)
    cuda_art = cuda_gen.compile_aot(graph)
    assert callable(cuda_art)
    res_cuda = cuda_art(inp)
    assert res_cuda is not None

    # 2. ROCm
    rocm_gen = RocmCodeGenerator(graph)
    rocm_art = rocm_gen.compile_aot(graph)
    assert callable(rocm_art)
    res_rocm = rocm_art(inp)
    assert res_rocm is not None

    # 3. Metal
    metal_gen = MetalCodeGenerator(graph)
    metal_art = metal_gen.compile_aot(graph)
    assert callable(metal_art)
    res_metal = metal_art(inp)
    assert res_metal is not None

    # 4. WebGL
    webgl_gen = WebGLCodeGenerator(graph)
    webgl_art = webgl_gen.compile_aot(graph)
    assert callable(webgl_art)
    res_webgl = webgl_art(inp)
    assert res_webgl is not None

    # 5. Numba
    numba_gen = NumbaGenerator(graph)
    numba_art = numba_gen.compile_aot(graph)
    assert callable(numba_art)
    res_numba = numba_art(inp)
    assert res_numba is not None

    # 6. Sparse
    sparse_gen = SparseGenerator(graph)
    sparse_art = sparse_gen.compile_aot(graph)
    assert callable(sparse_art)
    res_sparse = sparse_art(inp)
    assert res_sparse is not None

    # 7. Keras
    keras_gen = KerasCodeGenerator(graph)
    keras_art = keras_gen.compile_aot(graph)
    assert callable(keras_art)
    res_keras = keras_art(inp)
    assert res_keras is not None


def test_hardware_compiler_syntax_validation() -> None:
    """Verify lexer-driven AST syntax validation across comments, strings, macros, and dialect qualifiers."""
    from ml_switcheroo_compiler.backends.hardware_compilers import (
        CUDACompiler,
        HIPCompiler,
        MetalCompiler,
        _check_delimiters,
        _check_preprocessor_directives,
        _strip_comments_and_strings,
    )

    cuda_cc = CUDACompiler()
    hip_cc = HIPCompiler()
    metal_cc = MetalCompiler()

    # Valid CUDA kernel with comments and strings
    valid_cuda = """
    #include <cuda_runtime.h>
    #ifdef TEST_MACRO
    // Single line comment with unmatched ( [ {
    /* Multi line comment
       with unmatched brackets ) ] }
    */
    extern "C" __global__ void my_kernel(const float* in, float* out, int N) {
        const char* debug = "string with unmatched ( [ { brackets";
        char q = '"';
        int idx = blockDim.x * blockIdx.x + threadIdx.x;
        if (idx < N) {
            out[idx] = in[idx] * 2.0f;
        }
    }
    #endif
    """
    assert cuda_cc._fallback_syntax_check(valid_cuda, ["void", "int"]) is True

    # Valid HIP kernel
    valid_hip = """
    #ifndef HIP_KERNEL_H
    #define HIP_KERNEL_H
    __global__ void hip_kernel(float* d) {
        // compute
    }
    #endif
    """
    assert hip_cc._fallback_syntax_check(valid_hip, ["void"]) is True

    # Valid Metal kernel
    valid_metal = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void metal_compute(device const float* in [[buffer(0)]], device float* out [[buffer(1)]]) {
        // Metal body
    }
    """
    assert metal_cc._fallback_syntax_check(valid_metal, ["void"]) is True

    # Unbalanced brackets rejection
    unbalanced_code = 'extern "C" __global__ void bad() { int x = (1 + 2; }'
    assert cuda_cc._fallback_syntax_check(unbalanced_code, ["void"]) is False

    # Unbalanced preprocessor directive rejection
    unbalanced_macro = '#ifdef TEST\n extern "C" __global__ void bad() {}\n'
    assert cuda_cc._fallback_syntax_check(unbalanced_macro, ["void"]) is False

    # Missing dialect qualifier rejection
    missing_qualifier = "void cpu_func() { int a = 1; }"
    assert cuda_cc._fallback_syntax_check(missing_qualifier, ["void"]) is False
    assert metal_cc._fallback_syntax_check(missing_qualifier, ["void"]) is False

    # Unclosed block comment rejection
    unclosed_comment = "/* never closed __global__ void test() {}"
    assert cuda_cc._fallback_syntax_check(unclosed_comment, ["void"]) is False

    # Unclosed quote rejection
    unclosed_quote = 'extern "C" __global__ void test() { const char* s = "unclosed; }'
    assert cuda_cc._fallback_syntax_check(unclosed_quote, ["void"]) is False

    # Helper direct tests
    assert _check_preprocessor_directives("#ifdef A\n#endif") is True
    assert _check_preprocessor_directives("#endif") is False
    assert _check_delimiters("(())") is True
    assert _check_delimiters("(()") is False
    assert _strip_comments_and_strings("// comment\n'c'")[1] is True
