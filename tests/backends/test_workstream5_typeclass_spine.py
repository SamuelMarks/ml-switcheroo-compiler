"""Unit tests for Workstream 5 unified typeclass interpreter, capability bundles, and CST/trace hooks."""

from __future__ import annotations

import numpy as np
import pytest
from ml_switcheroo_ir import (
    DType,
    Err,
    FullyVerifiedPhase,
    Invalid,
    IRGraph,
    IRNode,
    LogicalGraph,
    LogicalNode,
    NonEmpty,
    Ok,
    ProvenGraph,
    SymVar,
    TensorSpec,
    Valid,
    Validation,
    prove_acyclic_sorted,
)

from ml_switcheroo_compiler.backends.ast_to_ir import parse_ast_to_proven_ir
from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.dask.generator import DaskGenerator
from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.edge import (
    ONNXCodeGenerator,
    StableHLOCodeGenerator,
    WasmCodeGenerator,
    WebGLCodeGenerator,
    WebGPUCodeGenerator,
)
from ml_switcheroo_compiler.backends.hardware_compilers import (
    BaseHardwareCompiler,
    ClangCompiler,
    CUDACompiler,
    HardwareCompilationResult,
)
from ml_switcheroo_compiler.backends.ir_to_ast import (
    build_cst_code_emitter,
    emit_ir_to_ast,
    emit_ir_to_class,
    emit_ir_to_source_result,
)
from ml_switcheroo_compiler.backends.jax.generator import JAXCodeGenerator
from ml_switcheroo_compiler.backends.llvm_cpp.generator import CppGenerator
from ml_switcheroo_compiler.backends.numpy.generator import NumpyGenerator
from ml_switcheroo_compiler.backends.protocols import EagerBackendAdapter, StaticEagerBackendAdapter
from ml_switcheroo_compiler.backends.pure_python.generator import PurePythonGenerator
from ml_switcheroo_compiler.backends.pure_python.types import PurePythonTensor
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.backends.typeclass_verifier import _collect_live_typeclass_faults
from ml_switcheroo_compiler.backends.typeclasses import (
    BackendCapabilityBundle,
    CapabilityKind,
    GraphInputType,
    unwrap_proven_graph,
    verify_capability_bundle,
)
from ml_switcheroo_compiler.core.errors import (
    BackendEmitFault,
    CompilerDomainError,
    CompilerError,
    FrontendLiftFault,
    IrUpstreamFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter import (
    EvalEnv,
    build_tensor_core_eager_dictionary,
    evaluate_graph,
    evaluate_tensor_graph,
)
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
    eval_core_node_with_env,
    resolve_backend_core_eager_dict,
)
from ml_switcheroo_compiler.tracing import (
    OnDeviceTraceTensor,
    OnDeviceTraceTensorProtocol,
    TracerSession,
    trace_callable_to_proven_graph,
)
from ml_switcheroo_compiler.transforms.typeclasses import prove_full_graph_pipeline


def _build_simple_proven_graph() -> ProvenGraph[FullyVerifiedPhase]:
    """Build a FullyVerifiedPhase ProvenGraph for Add(x, x).

    Returns:
        ProvenGraph[FullyVerifiedPhase]: Fully verified ProvenGraph witness.
    """
    g = IRGraph(
        inputs=["x"],
        outputs=["y"],
        input_specs={"x": TensorSpec(shape=(2, 2), dtype=DType.float32)},
        nodes=[
            IRNode(id="x", op_type="Input", inputs=[], shape_metadata=(2, 2)),
            IRNode(id="y", op_type="Add", inputs=["x", "x"], shape_metadata=(2, 2)),
        ],
    )
    res = prove_full_graph_pipeline(g, snapshots_path={"ai.onnx": ["Input", "Add"]})
    assert isinstance(res, Ok)
    return res.value


def test_generator_proven_graph_and_capability_bundles() -> None:
    """Verify generators accept ProvenGraph witnesses and expose verified BackendCapabilityBundles."""
    proven = _build_simple_proven_graph()
    assert unwrap_proven_graph(proven) == proven.graph
    raw = IRGraph()
    assert unwrap_proven_graph(raw) is raw

    for gen_cls in (
        NumpyGenerator,
        PurePythonGenerator,
        JAXCodeGenerator,
        DaskGenerator,
        CppGenerator,
        ONNXCodeGenerator,
        StableHLOCodeGenerator,
        WasmCodeGenerator,
        WebGLCodeGenerator,
        WebGPUCodeGenerator,
    ):
        inst = gen_cls(proven)
        assert inst.graph is not None
        bundle = inst.capability_bundle()
        assert bundle.code_emitter is not None
        assert isinstance(bundle.code_emitter.generate(), str)
        assert bundle.aot_compiler is not None
        verified = gen_cls.verify_bundle(proven)
        assert isinstance(verified, Valid)

    np_art = NumpyGenerator.compile_aot(proven)
    out = np_art(np.ones((2, 2), dtype=np.float32))
    assert isinstance(out, Tensor) and np.allclose(np.asarray(out.numpy()), 2.0)

    pp_bundle = PurePythonGenerator.build_capability_bundle(proven)
    assert pp_bundle.aot_compiler is not None
    assert callable(pp_bundle.aot_compiler.compile_aot())
    assert pp_bundle.core_eager is not None
    pp_tc = pp_bundle.core_eager
    t2d = PurePythonTensor([[1.0, 2.0], [3.0, 4.0]], shape=(2, 2))
    tr_default = pp_tc.transpose(t2d, None)
    tr_perm = pp_tc.transpose(t2d, (1, 0))
    assert isinstance(tr_default, PurePythonTensor) and tr_default.shape == (2, 2)
    assert isinstance(tr_perm, PurePythonTensor) and tr_perm.shape == (2, 2)
    assert pp_tc.transpose(5.0, None) == 5.0
    assert (pp_tc.sum(t2d, None, False), pp_tc.sum(3.0, None, False)) == (10.0, 3.0)
    assert (pp_tc.mean(t2d, None, False), pp_tc.mean(4.0, None, False)) == (2.5, 4.0)


def test_capability_bundle_validation_and_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bundle validation failure branches, BaseGenerator fallbacks, and hardware bundles.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    empty_bundle: BackendCapabilityBundle[BackendOperand] = BackendCapabilityBundle(backend_name="empty")
    missing_res = verify_capability_bundle(
        empty_bundle,
        required_capabilities=frozenset({CapabilityKind.CODE_EMIT, CapabilityKind.AOT_COMPILE}),
    )
    assert isinstance(missing_res, Invalid) and len(missing_res.errors) == 2
    assert isinstance(verify_capability_bundle(empty_bundle), Valid)

    np_bundle = NumpyGenerator.build_capability_bundle()
    assert isinstance(verify_capability_bundle(np_bundle), Valid)
    with monkeypatch.context() as mp:
        mp.setattr(
            "ml_switcheroo_compiler.backends.typeclasses.verify_core_eager_typeclass",
            lambda _tc, backend_name="<backend>": missing_res,
        )
        assert isinstance(verify_capability_bundle(np_bundle), Invalid)

    class _MinimalNoCapsGen(BaseGenerator):
        """Test generator declaring empty capabilities."""

        DECLARED_CAPABILITIES = frozenset()

        def generate(self) -> str:
            """Return stub code.

            Returns:
                str: Empty string.
            """
            return ""

    assert _MinimalNoCapsGen(IRGraph()).capability_bundle().capabilities() == frozenset()

    class _RaisingEagerGen(BaseGenerator):
        """Test generator whose get_eager_adapter raises ImportError."""

        @classmethod
        def get_eager_adapter(cls) -> EagerBackendAdapter:
            """Raise simulated missing backend ImportError.

            Returns:
                EagerBackendAdapter: Never returns.

            Raises:
                ImportError: Simulated missing optional backend.
            """
            raise ImportError("missing backend")

        def generate(self) -> str:
            """Return stub code.

            Returns:
                str: Stub source.
            """
            return "ok"

    assert _RaisingEagerGen(IRGraph()).capability_bundle().core_eager is None

    class _NoneDictEagerGen(BaseGenerator):
        """Test generator returning StaticEagerBackendAdapter without typeclass_dict."""

        @classmethod
        def get_eager_adapter(cls) -> EagerBackendAdapter:
            """Return adapter with empty ops.

            Returns:
                EagerBackendAdapter: Adapter with None typeclass_dict.
            """
            return StaticEagerBackendAdapter(backend_name="none_dict", ops={})

        def generate(self) -> str:
            """Return stub code.

            Returns:
                str: Stub source.
            """
            return "ok"

    assert _NoneDictEagerGen(IRGraph()).capability_bundle().core_eager is None
    with monkeypatch.context() as mp:
        mp.setattr(
            "ml_switcheroo_compiler.backends.base_generator.verify_core_eager_candidate",
            lambda _c, backend_name="<backend>": missing_res,
        )
        assert NumpyGenerator(IRGraph()).capability_bundle().core_eager is None

    class _BrokenBundleGen(NumpyGenerator):
        """Generator subclass overriding verify_bundle with Invalid for verifier test."""

        @classmethod
        def verify_bundle(
            cls,
            graph: GraphInputType | None = None,
        ) -> Validation[NonEmpty[CompilerDomainError], BackendCapabilityBundle[BackendOperand]]:
            """Return Invalid bundle check.

            Args:
                graph (GraphInputType | None): Ignored graph.

            Returns:
                Validation[NonEmpty[CompilerDomainError], BackendCapabilityBundle[BackendOperand]]: Invalid bundle.
            """
            _ = graph
            return missing_res

    monkeypatch.setitem(BackendRegistry._registry, "broken_bundle_test", _BrokenBundleGen)
    assert len(_collect_live_typeclass_faults(("broken_bundle_test",))) >= 2

    base_res = BaseHardwareCompiler().compile("kernel")
    assert base_res.success is False
    for hc in (CUDACompiler(), ClangCompiler()):
        hc_valid = hc.verify_bundle("int main() { return 0; }")
        assert isinstance(hc_valid, Valid)
        hc_bundle = hc_valid.value
        assert hc_bundle.code_emitter is not None and "main" in hc_bundle.code_emitter.generate()
        assert hc_bundle.aot_compiler is not None
        assert isinstance(hc_bundle.aot_compiler.compile_aot()(), HardwareCompilationResult)


def test_unified_interpreter_and_tensor_core_eager_dictionary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify evaluate_graph, EvalEnv, and CoreEagerDictionary[Tensor] unify cleanly.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    tc_tensor = build_tensor_core_eager_dictionary()
    z_f32 = tc_tensor.zeros((2, 2), "float32")
    z_f64 = tc_tensor.zeros((2,), "float64")
    o_default = tc_tensor.ones((2, 2), None)
    assert (z_f32.shape, z_f64.shape, o_default.shape) == ((2, 2), (2,), (2, 2))

    t_in = Tensor(np.array([[1.0, 4.0], [9.0, 16.0]], dtype=np.float32), TensorConfig((2, 2), "float32", "cpu"))
    assert tc_tensor.array(t_in, None) is t_in
    assert tc_tensor.asarray(t_in, "float64").shape == (2, 2)
    assert tc_tensor.array([1.0, 2.0], "float32").shape == (2,)
    assert (tc_tensor.transpose(t_in, None).shape, tc_tensor.transpose(t_in, (1, 0)).shape) == ((2, 2), (2, 2))
    assert (
        tc_tensor.abs(t_in).shape,
        tc_tensor.exp(t_in).shape,
        tc_tensor.log(t_in).shape,
        tc_tensor.sin(t_in).shape,
        tc_tensor.cos(t_in).shape,
        tc_tensor.tanh(t_in).shape,
    ) == ((2, 2),) * 6
    assert (
        tc_tensor.add(t_in, t_in).shape,
        tc_tensor.subtract(t_in, t_in).shape,
        tc_tensor.multiply(t_in, t_in).shape,
        tc_tensor.divide(t_in, t_in).shape,
        tc_tensor.sum(t_in, None, False).shape,
    ) == ((2, 2), (2, 2), (2, 2), (2, 2), ())

    with monkeypatch.context() as mp:
        mp.setattr(
            "ml_switcheroo_compiler.interpreter.typeclass_evaluator.resolve_backend_core_eager_dict",
            lambda _b: None,
        )
        with pytest.raises(RuntimeError, match="CoreEagerTypeclass"):
            tc_tensor.zeros((2,), None)

    g = LogicalGraph(
        inputs=["x"],
        outputs=["out"],
        nodes=[
            LogicalNode(id="x", op_type="Input", inputs=[]),
            LogicalNode(id="s", op_type="Sqrt", inputs=["x"]),
            LogicalNode(id="m", op_type="MatMul", inputs=["s", "s"]),
            LogicalNode(id="r", op_type="Reshape", inputs=["m"], attributes={"shape": [4]}),
            LogicalNode(id="out", op_type="Mean", inputs=["r"], attributes={"axis": 0, "keepdims": False}),
        ],
    )
    t_res = evaluate_tensor_graph(g, {"x": t_in})
    assert isinstance(t_res, Ok) and np.allclose(np.asarray(t_res.value["out"].numpy()), 13.5)

    tri_res = eval_core_node_with_env(
        LogicalNode(id="tri", op_type="Add", inputs=["a", "b", "c"]),
        [t_in, t_in, t_in],
        EvalEnv(eager_dict=tc_tensor, inputs={}),
    )
    assert isinstance(tri_res, Err)

    proven_res = prove_acyclic_sorted(g)
    assert isinstance(proven_res, Ok)
    eval_out = evaluate_graph(proven_res.value, {"x": np.array([[1.0, 4.0], [9.0, 16.0]], dtype=np.float32)})
    assert np.allclose(np.asarray(eval_out["out"]), 13.5)

    np_tc = resolve_backend_core_eager_dict(NumpyGenerator)
    assert np_tc is not None
    assert resolve_backend_core_eager_dict(NumpyGenerator(IRGraph())) is not None
    assert resolve_backend_core_eager_dict(None) is None

    class _UnimplementedAdapterGen(BaseGenerator):
        """Generator that does not implement get_eager_adapter."""

        def generate(self) -> str:
            """Return stub source.

            Returns:
                str: Stub source.
            """
            return ""

    class _EmptyStaticAdapterGen(BaseGenerator):
        """Generator returning StaticEagerBackendAdapter with typeclass_dict=None."""

        @classmethod
        def get_eager_adapter(cls) -> EagerBackendAdapter:
            """Return empty adapter.

            Returns:
                EagerBackendAdapter: Empty adapter.
            """
            return StaticEagerBackendAdapter(backend_name="empty_static", ops={})

        def generate(self) -> str:
            """Return stub source.

            Returns:
                str: Stub source.
            """
            return ""

    class _RaisingAdapterGen(BaseGenerator):
        """Generator raising ImportError in get_eager_adapter."""

        @classmethod
        def get_eager_adapter(cls) -> EagerBackendAdapter:
            """Raise ImportError.

            Returns:
                EagerBackendAdapter: Never returns.

            Raises:
                ImportError: Always raised.
            """
            raise ImportError("missing")

        def generate(self) -> str:
            """Return stub source.

            Returns:
                str: Stub source.
            """
            return ""

    assert resolve_backend_core_eager_dict(_RaisingAdapterGen) is None
    assert resolve_backend_core_eager_dict(_EmptyStaticAdapterGen) is None
    with monkeypatch.context() as mp:
        mp.setattr(
            "ml_switcheroo_compiler.interpreter.typeclass_evaluator.verify_core_eager_candidate",
            lambda _c, backend_name="<backend>": verify_capability_bundle(
                BackendCapabilityBundle(backend_name="x"),
                required_capabilities=frozenset({CapabilityKind.CODE_EMIT}),
            ),
        )
        assert resolve_backend_core_eager_dict(NumpyGenerator) is None
    assert evaluate_graph(LogicalGraph(), {}, reader_env=EvalEnv(eager_dict=np_tc, inputs={})) == {}

    const_g = LogicalGraph(
        inputs=[],
        outputs=["y"],
        nodes=[
            LogicalNode(id="c", op_type="Constant", inputs=[], attributes={"value": 3.0}),
            LogicalNode(id="y", op_type="Add", inputs=["c", "c"]),
        ],
    )
    strict_out = evaluate_graph(const_g, {}, reader_env=EvalEnv(eager_dict=np_tc, inputs={}))
    assert np.allclose(np.asarray(strict_out["y"]), 6.0)

    bad_reshape_g = LogicalGraph(
        inputs=["x"],
        outputs=["y"],
        nodes=[
            LogicalNode(id="x", op_type="Input", inputs=[]),
            LogicalNode(id="y", op_type="Reshape", inputs=["x"], attributes={}),
        ],
    )
    with pytest.raises(CompilerError):
        evaluate_graph(
            bad_reshape_g,
            {"x": np.array([1.0, 2.0])},
            reader_env=EvalEnv(eager_dict=np_tc, inputs={"x": np.array([1.0, 2.0])}),
        )


def test_tracing_and_cst_ir_proven_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify OnDeviceTraceTensor, TracerSession, trace_callable_to_proven_graph, and CST<->IR hooks.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    with TracerSession("CustomSession") as sess:
        px = OnDeviceTraceTensor("px", (2, 3), dtype="custom_non_enum_dtype")
        assert isinstance(px, OnDeviceTraceTensorProtocol)
        sess._tape.stop_tracing()
    assert sess.graph.name == "CustomSession"

    def _single_out(*args: OnDeviceTraceTensor) -> Tensor:
        """Return x + x traced Tensor.

        Args:
            *args (OnDeviceTraceTensor): Input trace tensors.

        Returns:
            Tensor: Traced sum tensor.
        """
        return args[0] + args[0]

    def _multi_out(*args: OnDeviceTraceTensor) -> tuple[OnDeviceTraceTensor | Tensor, ...]:
        """Return tuple of traced outputs (both ProxyTensor and traced Tensor).

        Args:
            *args (OnDeviceTraceTensor): Input trace tensors.

        Returns:
            tuple[OnDeviceTraceTensor | Tensor, ...]: Pair of trace outputs.
        """
        return (args[0], args[0] - args[1])

    def _untraced_out(*_args: OnDeviceTraceTensor) -> Tensor:
        """Return an un-traced concrete Tensor to test FrontendLiftFault guard.

        Args:
            *_args (OnDeviceTraceTensor): Ignored args.

        Returns:
            Tensor: Concrete Tensor without ProxyTensor backing.
        """
        return Tensor(np.array([1.0], dtype=np.float32), TensorConfig((1,), "float32", "cpu"))

    def _raising_fn(*_args: OnDeviceTraceTensor) -> OnDeviceTraceTensor:
        """Raise ValueError inside trace body.

        Args:
            *_args (OnDeviceTraceTensor): Ignored args.

        Returns:
            OnDeviceTraceTensor: Never returns.

        Raises:
            ValueError: Always raised for error path testing.
        """
        raise ValueError("boom in trace")

    res_single = trace_callable_to_proven_graph(
        _single_out,
        {"x": TensorSpec(shape=(SymVar("B"), 4), dtype=DType.float32)},
    )
    assert isinstance(res_single, Ok) and len(res_single.value.graph.outputs) == 1

    res_multi = trace_callable_to_proven_graph(
        _multi_out,
        {
            "a": TensorSpec(shape=(2, 2), dtype=DType.float32),
            "b": TensorSpec(shape=(2, 2), dtype=DType.float32),
        },
    )
    assert isinstance(res_multi, Ok) and len(res_multi.value.graph.outputs) == 2

    res_untraced = trace_callable_to_proven_graph(_untraced_out, {"x": TensorSpec(shape=(1,), dtype=DType.float32)})
    assert isinstance(res_untraced, Err) and isinstance(res_untraced.error, FrontendLiftFault)
    res_err = trace_callable_to_proven_graph(_raising_fn, {"x": TensorSpec(shape=(2,), dtype=DType.float32)})
    assert isinstance(res_err, Err) and isinstance(res_err.error, FrontendLiftFault)

    def _inject_cycle(*args: OnDeviceTraceTensor) -> OnDeviceTraceTensor:
        """Inject a cycle into active graph to test IrUpstreamFault handling.

        Args:
            *args (OnDeviceTraceTensor): Input trace tensors.

        Returns:
            OnDeviceTraceTensor: First input tensor.
        """
        from ml_switcheroo_compiler.tracing import global_tracing_state

        ag = global_tracing_state.active_graph
        assert ag is not None
        ag.nodes["c1"] = LogicalNode(id="c1", op_type="Add", inputs=["c2", "c2"])
        ag.nodes["c2"] = LogicalNode(id="c2", op_type="Add", inputs=["c1", "c1"])
        return args[0]

    res_cycle = trace_callable_to_proven_graph(_inject_cycle, {"x": TensorSpec(shape=(2,), dtype=DType.float32)})
    assert isinstance(res_cycle, Err) and isinstance(res_cycle.error, IrUpstreamFault)

    parsed_ok = parse_ast_to_proven_ir("y = x + 1")
    assert isinstance(parsed_ok, Ok)
    parsed_bad = parse_ast_to_proven_ir("def broken(:")
    assert isinstance(parsed_bad, Err) and isinstance(parsed_bad.error, FrontendLiftFault)

    cyclic_ir = IRGraph(
        nodes=[
            IRNode(id="a", op_type="Add", inputs=["b"]),
            IRNode(id="b", op_type="Add", inputs=["a"]),
        ]
    )
    monkeypatch.setattr("ml_switcheroo_compiler.backends.ast_to_ir.parse_ast_to_ir", lambda _src: cyclic_ir)
    parsed_cycle = parse_ast_to_proven_ir("x = 1")
    assert isinstance(parsed_cycle, Err) and isinstance(parsed_cycle.error, IrUpstreamFault)

    proven_g = parsed_ok.value
    assert emit_ir_to_ast(proven_g, "numpy") is not None
    assert emit_ir_to_class(proven_g, "pytorch", class_name="MyNet").name.value == "MyNet"
    empty_err = emit_ir_to_source_result(proven_g, "   ")
    assert isinstance(empty_err, Err) and isinstance(empty_err.error, BackendEmitFault)
    flat_src = emit_ir_to_source_result(proven_g, "numpy")
    cls_src = emit_ir_to_source_result(proven_g, "jax", class_name="JaxModule")
    assert isinstance(flat_src, Ok) and isinstance(cls_src, Ok) and "JaxModule" in cls_src.value
    assert isinstance(build_cst_code_emitter(proven_g, "numpy").generate(), str)
    assert "TorchMod" in build_cst_code_emitter(proven_g, "pytorch", class_name="TorchMod").generate()
