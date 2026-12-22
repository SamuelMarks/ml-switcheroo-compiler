"""Unit tests for v0.0.6 backend lowering, marshaling, edge artifact validation, and runtime probing."""

from __future__ import annotations

import ctypes
import shutil
import struct
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Err, LogicalGraph, LogicalNode, Ok, TensorSpec

from ml_switcheroo_compiler.backends._base_generator_support import CompiledArtifact
from ml_switcheroo_compiler.backends.aot_marshaling import execute_compiled_artifact_tensors
from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    graph_needs_lowering,
    lower_graph_for_backend,
    normalize_graph_input_nodes,
    sanitize_graph_node_identifiers,
)
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.edge import (
    ONNXCodeGenerator,
    StableHLOCodeGenerator,
    WasmCodeGenerator,
    WebGLCodeGenerator,
    WebGPUCodeGenerator,
    validate_edge_artifact,
)
from ml_switcheroo_compiler.backends.edge._onnx_serializer import _pack_onnx_tensor_raw_bytes
from ml_switcheroo_compiler.backends.llvm_cpp.generator import CppGenerator, align_elementwise_ranks_for_cpp
from ml_switcheroo_compiler.backends.pure_python.types import PurePythonTensor
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.core.errors import CompilationError
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.transforms.passes.strip_offline_nodes import strip_offline_diagnostic_nodes_pass
from ml_switcheroo_compiler.verification import extract_tensor_floats, generate_seeded_tensor


class _DummyComputePayload:
    """Test double exposing ``.compute()`` returning a dense list."""

    def compute(self) -> BackendArg:
        """Return materialized numeric sequence.

        Returns:
            BackendArg: Materialized sequence.
        """
        return [1.5, 2.5]


class _DummySparsePayload:
    """Test double exposing ``.todense()`` returning a NumPy array."""

    def todense(self) -> BackendArg:
        """Return dense NumPy array.

        Returns:
            BackendArg: Dense float32 array.
        """
        return np.array([3.0, 4.0], dtype=np.float32)


class _DummyArrowPayload:
    """Test double exposing ``.to_pylist()`` with optional ``None`` entries."""

    def to_pylist(self) -> list[float | int | bool | None]:
        """Return columnar scalar list.

        Returns:
            list[float | int | bool | None]: Scalar list with ``None``.
        """
        return [5.0, None]


def test_strip_chex_and_backend_lowering_identifier_sanitization() -> None:
    """Verify chex node stripping, shader Cast/Where(Greater)->Max lowering, and C identifier sanitization."""
    g = LogicalGraph(
        name="dirty_graph",
        inputs=["0-in.a", "clean_in"],
        outputs=["where-out:0"],
        initializers={"1.init": [1.0, 2.0]},
        input_specs={
            "0-in.a": TensorSpec(shape=(2, 3), dtype=IRDType("float32")),
            "clean_in": TensorSpec(shape=(3, 2), dtype=IRDType("float32")),
        },
        nodes=[
            LogicalNode(id="chex_dead", op_type="assert_shape", domain="chex", inputs=["0-in.a"]),
            LogicalNode(
                id="perm-1",
                op_type="Permute",
                inputs=["clean_in"],
                outputs=["perm-1"],
                attributes={"dims": [1, 0]},
                shape_metadata=(2, 3),
            ),
            LogicalNode(
                id="cast.f32",
                op_type="Cast",
                inputs=["0-in.a"],
                outputs=["cast.f32"],
                attributes={"to": 1},
                shape_metadata=(2, 3),
            ),
            LogicalNode(
                id="gt/node",
                op_type="Greater",
                inputs=["cast.f32", "perm-1"],
                outputs=["gt/node"],
                shape_metadata=(2, 3),
            ),
            LogicalNode(
                id="where-out",
                op_type="Where",
                inputs=["gt/node:0", "cast.f32", "perm-1"],
                outputs=["where-out"],
                shape_metadata=(2, 3),
            ),
        ],
    )
    assert graph_needs_lowering(g, "webgpu") is True
    stripped = strip_offline_diagnostic_nodes_pass(g.clone())
    assert "chex_dead" not in stripped.nodes

    lowered = lower_graph_for_backend(g, "webgpu")
    assert "chex_dead" not in lowered.nodes
    assert not any(n.op_type == "Cast" for n in lowered.nodes.values())
    assert not any(n.op_type == "Greater" for n in lowered.nodes.values())
    assert any(n.op_type == "Max" for n in lowered.nodes.values())

    sanitized = sanitize_graph_node_identifiers(lowered)
    assert all(nid.isidentifier() for nid in sanitized.nodes)
    # Second pass on already-clean identifiers takes fast return
    sanitized_twice = sanitize_graph_node_identifiers(sanitized)
    assert list(sanitized_twice.nodes.keys()) == list(sanitized.nodes.keys())

    with_inputs = normalize_graph_input_nodes(sanitized)
    input_nodes = [n for n in with_inputs.nodes.values() if n.op_type == "Input"]
    assert len(input_nodes) == 2


def test_llvm_cpp_rank_alignment_multielem_constants_and_buffer_runner() -> None:
    """Verify llvm_cpp rank padding, multi-element Constant C++ emission, and Tensor/ctypes execution."""
    empty_g = LogicalGraph()
    assert align_elementwise_ranks_for_cpp(empty_g) is empty_g

    g = LogicalGraph(
        name="cpp_bcast",
        inputs=["x"],
        outputs=["y"],
        input_specs={"x": TensorSpec(shape=(2, 3), dtype=IRDType("float32"))},
        nodes=[
            LogicalNode(id="x", op_type="Input", shape_metadata=(2, 3)),
            LogicalNode(
                id="bias",
                op_type="Constant",
                attributes={"value": [10.0, 20.0, 30.0]},
                shape_metadata=(3,),
            ),
            LogicalNode(
                id="y",
                op_type="Add",
                inputs=["x", "bias"],
                outputs=["y"],
                shape_metadata=(2, 3),
            ),
        ],
    )
    cpp_code = CppGenerator(g).generate()
    assert "_init_bias" in cpp_code
    assert "bcast_pad_0" in cpp_code

    avail = BackendRegistry.detect_runtime_availability("llvm_cpp")
    if avail.native_execution_available:
        art = CppGenerator(g).compile_aot(g)
        try:
            assert art() == "Execution successful"
            x_t = generate_seeded_tensor((2, 3), seed=7, scale=1.0)
            res_t = art.execute_tensors([x_t], backend="llvm_cpp", expected_output_shapes=[(2, 3)])
            assert isinstance(res_t, Ok)
            x_vals = extract_tensor_floats(x_t)
            out_vals = extract_tensor_floats(res_t.value[0])
            expected = [
                x_vals[0] + 10.0,
                x_vals[1] + 20.0,
                x_vals[2] + 30.0,
                x_vals[3] + 10.0,
                x_vals[4] + 20.0,
                x_vals[5] + 30.0,
            ]
            np.testing.assert_allclose(out_vals, expected, rtol=1e-5, atol=1e-5)

            # Raw ctypes pointer 1-arg / 2-arg / 3-arg calls
            c_buf = (ctypes.c_float * 6)(*x_vals)
            ptr_t = ctypes.POINTER(ctypes.c_float)
            blk = (ptr_t * 1)(ctypes.pointer(ctypes.c_float.from_buffer(c_buf)))
            assert art(blk) == "Execution successful"
            assert art(blk, blk) == "Execution successful"
            assert art(blk, blk, None) == "Execution successful"
        finally:
            art.cleanup()


def test_edge_multielem_constants_and_wasm_scoping() -> None:
    """Verify multi-element Constants on ONNX/WebGPU/WebGL, StableHLO, and multi-MatMul WASM scoping."""
    g_edge = LogicalGraph(
        name="edge_multi_const",
        inputs=["x"],
        outputs=["mm2"],
        input_specs={"x": TensorSpec(shape=(2, 2), dtype=IRDType("float32"))},
        nodes=[
            LogicalNode(id="x", op_type="Input", shape_metadata=(2, 2)),
            LogicalNode(
                id="w1",
                op_type="Constant",
                attributes={"value": [[1.0, 0.0], [0.0, 2.0]]},
                shape_metadata=(2, 2),
            ),
            LogicalNode(
                id="mm1",
                op_type="MatMul",
                inputs=["x", "w1"],
                outputs=["mm1"],
                shape_metadata=(2, 2),
            ),
            LogicalNode(
                id="mm2",
                op_type="MatMul",
                inputs=["mm1", "w1"],
                outputs=["mm2"],
                shape_metadata=(2, 2),
            ),
        ],
    )

    assert _pack_onnx_tensor_raw_bytes(1, []) == b""
    assert len(_pack_onnx_tensor_raw_bytes(7, [1.0, 2.0])) == 16
    assert len(_pack_onnx_tensor_raw_bytes(6, [1.0, 2.0])) == 8
    assert len(_pack_onnx_tensor_raw_bytes(11, [1.0, 2.0])) == 16
    assert len(_pack_onnx_tensor_raw_bytes(9, [1.0, 0.0])) == 2
    onnx_bytes = ONNXCodeGenerator(g_edge).serialize_model_to_bytes()
    onnx_rep = validate_edge_artifact("edge_onnx", onnx_bytes)
    assert isinstance(onnx_rep, Ok) and onnx_rep.value.signature_valid

    wgsl_js = WebGPUCodeGenerator(g_edge).generate()
    assert "new Float32Array([1, 0, 0, 2])" in wgsl_js
    wgpu_rep = validate_edge_artifact("webgpu", wgsl_js)
    assert isinstance(wgpu_rep, Ok) and wgpu_rep.value.signature_valid

    webgl_js = WebGLCodeGenerator(g_edge).generate()
    assert "createTexture(gl, new Float32Array([" in webgl_js
    webgl_rep = validate_edge_artifact("edge_webgl", webgl_js)
    assert isinstance(webgl_rep, Ok) and webgl_rep.value.signature_valid

    shlo_txt = StableHLOCodeGenerator(g_edge).generate()
    shlo_rep = validate_edge_artifact("edge_stablehlo", {"source_code": shlo_txt})
    assert isinstance(shlo_rep, Ok) and shlo_rep.value.signature_valid

    wasm_cpp = WasmCodeGenerator(g_edge).generate()
    assert wasm_cpp.count("int M =") == 2
    wasm_rep = validate_edge_artifact("edge_wasm_simd", wasm_cpp)
    assert isinstance(wasm_rep, Ok) and wasm_rep.value.signature_valid


def test_edge_artifact_validation_error_and_wasm_aot_branches(tmp_path: Path) -> None:
    """Verify binary WASM validation, malformed edge rejection branches, and WasmCodeGenerator AOT guards.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    g_min = LogicalGraph(
        name="wasm_min",
        inputs=["x"],
        outputs=["y"],
        input_specs={"x": TensorSpec(shape=(2,), dtype=IRDType("float32"))},
        nodes=[
            LogicalNode(id="x", op_type="Input", shape_metadata=(2,)),
            LogicalNode(id="y", op_type="Relu", inputs=["x"], outputs=["y"], shape_metadata=(2,)),
        ],
    )
    wasm_gen = WasmCodeGenerator(g_min)
    minimal_wasm = b"\x00asm\x01\x00\x00\x00"
    bin_rep = validate_edge_artifact("edge_wasm_simd", minimal_wasm)
    assert isinstance(bin_rep, Ok) and bin_rep.value.signature_valid
    assert isinstance(validate_edge_artifact("edge_wasm_simd", b"\x00asm\x99"), Err)
    assert isinstance(validate_edge_artifact("edge_wasm_simd", "int bad_source() {}"), Err)
    assert isinstance(validate_edge_artifact("edge_onnx", b"bad"), Err)
    assert isinstance(validate_edge_artifact("edge_stablehlo", "not_mlir"), Err)
    assert isinstance(validate_edge_artifact("webgpu", "const x = 1;"), Err)
    assert isinstance(validate_edge_artifact("edge_webgl", "const shaderCode = ``; invalid js (((("), Err)
    assert isinstance(validate_edge_artifact("edge_onnx", b""), Err)
    assert isinstance(validate_edge_artifact("unknown_edge", "abc"), Err)

    bad_wasm_file = tmp_path / "kernel.wasm"
    bad_wasm_file.write_bytes(b"BAD!")
    with patch.object(WasmCodeGenerator, "compile_wasm", return_value=("", str(bad_wasm_file))):
        try:
            wasm_gen.compile_aot(output_dir=str(tmp_path))
            raised_bad = False
        except CompilationError:
            raised_bad = True
        assert raised_bad is True

    bad_wasm_file.write_bytes(b"\x00asm\x01\x00\x00\x00\xff\xff")
    if shutil.which("node") is not None:
        with patch.object(WasmCodeGenerator, "compile_wasm", return_value=("", str(bad_wasm_file))):
            try:
                wasm_gen.compile_aot(output_dir=str(tmp_path))
                raised_node = False
            except CompilationError:
                raised_node = True
            assert raised_node is True


def test_aot_marshaling_and_runtime_availability_all_23_backends() -> None:
    """Exercise execute_compiled_artifact_tensors payload branches and detect_runtime_availability."""
    t_in = generate_seeded_tensor((2,), seed=99)
    t_int = Tensor(np.array([1, 2], dtype=np.int32), TensorConfig((2,), "int32", "cpu"))

    # Lazy .compute(), sparse .todense(), arrow .to_pylist(), PurePythonTensor, bytes, scalar, multi-output
    art_compute = CompiledArtifact(callable_fn=lambda _x: _DummyComputePayload(), metadata={"backend": "pure_python"})
    assert isinstance(art_compute.execute_tensors([t_in], expected_output_shapes=[(2,)]), Ok)

    art_sparse = CompiledArtifact(callable_fn=lambda _x: _DummySparsePayload(), metadata={"backend": "sparse"})
    assert isinstance(art_sparse.execute_tensors([t_int]), Ok)

    art_arrow = CompiledArtifact(callable_fn=lambda _x: _DummyArrowPayload(), metadata={"backend": "pyarrow_compute"})
    assert isinstance(art_arrow.execute_tensors([t_in], expected_output_shapes=[(2,)]), Ok)

    art_pp = CompiledArtifact(
        callable_fn=lambda _x: PurePythonTensor([7.0, 8.0]),
        metadata={"generator_class": "PurePythonGenerator"},
    )
    assert isinstance(art_pp.execute_tensors([t_in], expected_output_shapes=[(2,)]), Ok)

    packed = struct.pack("<2f", 1.25, -2.5)
    art_metal = CompiledArtifact(callable_fn=lambda _b: packed, metadata={"backend": "metal"})
    res_metal = execute_compiled_artifact_tensors(art_metal, [t_in], expected_output_shapes=[(2,)])
    assert isinstance(res_metal, Ok)

    art_bad_bytes = CompiledArtifact(callable_fn=lambda _b: b"\x01\x02\x03", metadata={"backend": "cuda"})
    assert isinstance(art_bad_bytes.execute_tensors([t_in]), Err)

    art_scalar = CompiledArtifact(callable_fn=lambda _x: 3.25, metadata={"backend": "numpy"})
    res_sc = art_scalar.execute_tensors([t_in])
    assert isinstance(res_sc, Ok) and res_sc.value[0].shape == ()

    art_multi = CompiledArtifact(
        callable_fn=lambda x: ([1.0, 2.0], Tensor(x, TensorConfig((2,), "float32", "cpu"))),
        metadata={"backend": "pure_python"},
    )
    res_m = art_multi.execute_tensors([t_in], expected_output_shapes=[(2,), (2,)])
    assert isinstance(res_m, Ok) and len(res_m.value) == 2

    art_wasm_tup = CompiledArtifact(
        callable_fn=("k.js", "k.wasm"),
        metadata={
            "backend": "edge_wasm_simd",
            "graph": LogicalGraph(
                inputs=["x"],
                outputs=["x"],
                nodes=[LogicalNode(id="x", op_type="Input", shape_metadata=(2,))],
            ),
        },
    )
    assert isinstance(art_wasm_tup.execute_tensors([t_in]), Ok)

    art_err = CompiledArtifact(
        callable_fn=lambda _x: (_ for _ in ()).throw(RuntimeError("boom")),
        metadata={"backend": "pure_python"},
    )
    assert isinstance(art_err.execute_tensors([t_in]), Err)

    # Probe all 23 registered backends + aliases + unknown
    all_23 = (
        "pure_python",
        "numpy",
        "jax",
        "pytorch",
        "tensorflow",
        "keras",
        "mlx",
        "dask",
        "numba",
        "cupy",
        "sparse",
        "awkward",
        "dpnp",
        "pyarrow_compute",
        "llvm_cpp",
        "cuda",
        "rocm",
        "metal",
        "edge_onnx",
        "edge_wasm_simd",
        "webgpu",
        "edge_webgl",
        "edge_stablehlo",
    )
    for bname in all_23:
        rep = BackendRegistry.detect_runtime_availability(bname)
        assert rep.registered is True
        assert rep.codegen_available is True
        assert rep.mode in ("native_execution", "codegen_only")

    assert BackendRegistry.detect_runtime_availability("torch").backend == "pytorch"
    assert BackendRegistry.detect_runtime_availability("webgl").backend == "edge_webgl"
    unk = BackendRegistry.detect_runtime_availability("nonexistent_xyz_target")
    assert unk.registered is False and unk.mode == "unavailable"
    _ = subprocess


class _UnstructuredRuntimeDummy:
    """Minimal GeneratorRuntimeMixin host without ``.generate()`` to cover non-source tuple AOT branch."""


class _DummySymShapeHolder:
    """Payload exposing symbolic ``.shape = ('N',)`` to test shape probing fallback."""

    def __init__(self) -> None:
        """Initialize symbolic shape tuple."""
        self.shape: tuple[str, ...] = ("N",)


def test_backends_remaining_edge_cpp_and_helpers_branches(tmp_path: Path) -> None:
    """Cover remaining branches across edge serializers, cpp helpers, runtime mixin, and domain_eager_helpers.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    import sys

    from ml_switcheroo_compiler.backends.edge._onnx_serializer import _flatten_onnx_constant_value
    from ml_switcheroo_compiler.backends.edge._webgpu_js_orchestrator import _flatten_wgsl_constant_floats
    from ml_switcheroo_compiler.backends.edge.webgl import _flatten_webgl_constant_floats
    from ml_switcheroo_compiler.backends.llvm_cpp._cpp_runner import (
        _flatten_arg_to_c_floats,
        _nest_c_floats,
        _parse_output_shapes_kwarg,
    )
    from ml_switcheroo_compiler.backends.llvm_cpp.generator import (
        _extract_cpp_concrete_shape,
        _flatten_cpp_constant_floats,
    )
    from ml_switcheroo_compiler.transforms.passes.decompose_composite_nn import canonicalize_op_names_pass

    g_keep_gt = LogicalGraph(
        inputs=["x", "z"],
        outputs=["gt", "w"],
        nodes=[
            LogicalNode(id="x", op_type="Input"),
            LogicalNode(id="z", op_type="Constant", attributes={"value": 0.0}),
            LogicalNode(id="gt", op_type="Greater", inputs=["x", "z"]),
            LogicalNode(id="w", op_type="Where", inputs=["gt", "x", "z"]),
        ],
    )
    c_keep = canonicalize_op_names_pass(g_keep_gt, target_backend="webgpu")
    assert "gt" in c_keep.nodes and c_keep.nodes["w"].op_type == "Max"

    g_dirty = LogicalGraph(
        inputs=["a.b", "a_b", "v_0"],
        initializers={"init_w": [1.0]},
        outputs=["a.b"],
        nodes=[LogicalNode(id="a.b", op_type="Input")],
    )
    assert "v_1" in sanitize_graph_node_identifiers(g_dirty).inputs
    g_in_norm = LogicalGraph(
        inputs=["already_in", "init_only"],
        initializers={"init_only": [1.0]},
        outputs=["already_in"],
        nodes=[
            LogicalNode(id="already_in", op_type="Input"),
            LogicalNode(id="other", op_type="Relu", inputs=["already_in"]),
        ],
    )
    assert list(normalize_graph_input_nodes(g_in_norm).nodes.keys()) == ["already_in", "other"]

    assert _flatten_onnx_constant_value(True) == ([1.0], [])
    assert _flatten_onnx_constant_value([]) == ([], [0])
    assert _flatten_onnx_constant_value("2.5") == ([2.5], [])
    assert _flatten_wgsl_constant_floats([True, "2.5"]) == [1.0, 2.5]
    assert _flatten_webgl_constant_floats([True, "other"]) == [1.0, 0.0]
    assert _extract_cpp_concrete_shape(("N", 2)) == ()
    assert _flatten_cpp_constant_floats([True, "bad"]) == [1.0]
    assert _flatten_arg_to_c_floats(PurePythonTensor([1.5, 2.5])) == [1.5, 2.5]
    assert _flatten_arg_to_c_floats("non_numeric") == [0.0]
    assert _nest_c_floats([4.5], ()) == 4.5
    assert _parse_output_shapes_kwarg([123]) == ((1,),)
    assert _parse_output_shapes_kwarg(None) == ((1,),)
    assert CppGenerator.execute_collective("AllReduce", None) is None

    good_wasm = tmp_path / "ok.wasm"
    good_wasm.write_bytes(b"\x00asm\x01\x00\x00\x00")
    w_gen = WasmCodeGenerator(
        LogicalGraph(
            inputs=["x"],
            outputs=["x"],
            nodes=[LogicalNode(id="x", op_type="Input", shape_metadata=(2,))],
        )
    )
    with patch("shutil.which", return_value=None):
        with patch.object(WasmCodeGenerator, "compile_wasm", return_value=("", str(good_wasm))):
            assert w_gen.compile_aot(output_dir=str(tmp_path)).binary_bytes.startswith(b"\x00asm")
        assert BackendRegistry.detect_runtime_availability("metal").registered is True
    with patch.object(sys, "platform", "linux"):
        assert BackendRegistry.detect_runtime_availability("mlx").native_execution_available is False


def test_cross_platform_wasm_node_and_apple_runtime_probes(tmp_path: Path) -> None:
    """Verify deterministic Linux/macOS parity across WASM `node` validation and Apple Metal/MLX probes.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    import sys

    from ml_switcheroo_compiler.backends.metal.metal import MetalRunner
    from ml_switcheroo_compiler.backends.registry import _has_macos_metal_cli

    good_wasm = tmp_path / "valid_empty.wasm"
    good_wasm.write_bytes(b"\x00asm\x01\x00\x00\x00")
    wasm_graph = LogicalGraph(
        inputs=["x"],
        outputs=["x"],
        nodes=[LogicalNode(id="x", op_type="Input", shape_metadata=(2,))],
    )
    w_gen_ok = WasmCodeGenerator(wasm_graph)
    with (
        patch("shutil.which", return_value="/usr/bin/node"),
        patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(args=["node"], returncode=0, stdout=b"", stderr=b""),
        ),
        patch.object(WasmCodeGenerator, "compile_wasm", return_value=("", str(good_wasm))),
    ):
        assert w_gen_ok.compile_aot(output_dir=str(tmp_path)).binary_bytes.startswith(b"\x00asm")

    w_gen_fail = WasmCodeGenerator(wasm_graph)
    with (
        patch("shutil.which", return_value="/usr/bin/node"),
        patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(args=["node"], returncode=2, stdout=b"", stderr=b"invalid wasm"),
        ),
        patch.object(WasmCodeGenerator, "compile_wasm", return_value=("", str(good_wasm))),
        pytest.raises(CompilationError, match="Node WebAssembly.validate failed"),
    ):
        w_gen_fail.compile_aot(output_dir=str(tmp_path))

    metal_runner = MetalRunner()
    metal_runner.device = None
    assert metal_runner.reduce_sum([1.0, 2.5]) == 3.5

    with patch("shutil.which", return_value=None):
        assert _has_macos_metal_cli() is False
    with (
        patch("shutil.which", return_value="/usr/bin/xcrun"),
        patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=["xcrun"], returncode=0, stdout=b"/usr/bin/metal", stderr=b""
            ),
        ),
    ):
        assert _has_macos_metal_cli() is True
    with (
        patch("shutil.which", return_value="/usr/bin/xcrun"),
        patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(args=["xcrun"], returncode=1, stdout=b"", stderr=b""),
        ),
    ):
        assert _has_macos_metal_cli() is False

    with (
        patch.object(sys, "platform", "darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("ml_switcheroo_compiler.backends.registry._has_all_python_packages", return_value=True),
    ):
        assert BackendRegistry.detect_runtime_availability("mlx").native_execution_available is True
    with (
        patch.object(sys, "platform", "darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("ml_switcheroo_compiler.backends.registry._has_all_python_packages", return_value=False),
    ):
        assert BackendRegistry.detect_runtime_availability("mlx").native_execution_available is False
    with (
        patch.object(sys, "platform", "darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("ml_switcheroo_compiler.backends.registry._has_macos_metal_cli", return_value=True),
        patch("ml_switcheroo_compiler.backends.metal.metal.MetalRunner.is_available", return_value=True),
    ):
        assert BackendRegistry.detect_runtime_availability("metal").native_execution_available is True


def test_aot_marshaling_remaining_defensive_branches() -> None:
    """Cover remaining payload, metadata shape inference, and error branches in aot_marshaling."""
    from ml_switcheroo_compiler.backends.aot_marshaling import (
        _extract_flat_floats_from_payload,
        _flatten_backend_scalars,
        _nest_scalars_by_shape,
        _probe_candidate_shape,
        _unwrap_lazy_or_sparse_payload,
    )
    from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerError

    t_in = generate_seeded_tensor((2,), seed=7)
    assert CompiledArtifact(callable_fn=lambda x: x).execute_tensors([t_in]).is_ok()
    g_spec_out = LogicalGraph(
        inputs=["x"],
        outputs=["x", "unk", "sym_node", "untracked_out"],
        input_specs={
            "x": TensorSpec(shape=(2,), dtype=IRDType("float32")),
            "unk": TensorSpec(shape=("N",), dtype=IRDType("float32")),
        },
        nodes=[LogicalNode(id="sym_node", op_type="Input", shape_metadata=("N",))],
    )
    assert CompiledArtifact(callable_fn=lambda x: x, metadata={"graph": g_spec_out}).execute_tensors([t_in]).is_ok()
    g_spec_ok = LogicalGraph(
        inputs=["x"],
        outputs=["x"],
        input_specs={"x": TensorSpec(shape=(2,), dtype=IRDType("float32"))},
    )
    assert CompiledArtifact(callable_fn=lambda x: x, metadata={"graph": g_spec_ok}).execute_tensors([t_in]).is_ok()

    assert _flatten_backend_scalars(PurePythonTensor([3.0])) == [3.0]
    assert _flatten_backend_scalars(None) == []
    assert _nest_scalars_by_shape([], (), as_integers=True) == 0
    assert isinstance(_extract_flat_floats_from_payload(None, "numpy"), Err)
    assert _unwrap_lazy_or_sparse_payload(_UnstructuredRuntimeDummy()) is None
    assert _probe_candidate_shape(_DummySymShapeHolder()) is None

    art_cpp = CompiledArtifact(callable_fn=lambda _x: [1.0, 2.0], metadata={"backend": "llvm_cpp"})
    assert art_cpp.execute_tensors([t_in]).is_ok()
    art_w_nog = CompiledArtifact(callable_fn=("a.js", "b.wasm"), metadata={"backend": "edge_wasm_simd"})
    assert art_w_nog.execute_tensors([t_in]).is_err()
    g_two_out = LogicalGraph(
        inputs=["x"],
        outputs=["x", "x"],
        nodes=[LogicalNode(id="x", op_type="Input", shape_metadata=(2,))],
    )
    assert (
        CompiledArtifact(callable_fn=("a.js", "b.wasm"), metadata={"backend": "edge_wasm_simd", "graph": g_two_out})
        .execute_tensors([t_in])
        .is_ok()
    )

    def _raise_ce(_x: BackendArg) -> BackendArg:
        """Raise ``CompilerError`` to test domain error catch branch in marshaling.

        Args:
            _x (BackendArg): Ignored input.

        Returns:
            BackendArg: Never returns.

        Raises:
            CompilerError: Always raised for error-branch testing.
        """
        raise CompilerError(domain_error=BackendEmitFault(backend="numpy", node_id=None, op_type=None, reason="ce"))

    assert CompiledArtifact(callable_fn=_raise_ce, metadata={"backend": "numpy"}).execute_tensors([t_in]).is_err()
    art_wrap = CompiledArtifact(callable_fn=lambda _x: [t_in], metadata={"backend": "pure_python"})
    assert art_wrap.execute_tensors([t_in]).is_ok()
    assert (
        CompiledArtifact(callable_fn=lambda _x: 1.0, metadata={"backend": "numpy"})
        .execute_tensors([t_in], expected_output_shapes=[(), ()])
        .is_ok()
    )


def test_edge_artifact_validation_mocked_runtimes_and_emcc() -> None:
    """Cover mocked onnx/onnxruntime checker branches in artifact_validation."""
    g_short_const = LogicalGraph(
        inputs=["x"],
        outputs=["c_short"],
        input_specs={"x": TensorSpec(shape=(2, 2), dtype=IRDType("float32"))},
        nodes=[
            LogicalNode(id="x", op_type="Input", shape_metadata=()),
            LogicalNode(id="c_short", op_type="Constant", attributes={"value": [1.0, 2.0]}, shape_metadata=(4,)),
            LogicalNode(id="c_empty", op_type="Constant", attributes={"value": []}, shape_metadata=(1,)),
            LogicalNode(id="c_wgl", op_type="Constant", attributes={"value": [1.0, 2.0]}),
        ],
    )
    onnx_bytes = ONNXCodeGenerator(g_short_const).serialize_model_to_bytes()
    assert "createTexture" in WebGLCodeGenerator(g_short_const).generate()
    assert "NDArrayView<float> c_empty" in CppGenerator(g_short_const).generate()

    assert isinstance(validate_edge_artifact("edge_stablehlo", {"binary_bytes": b"module { invalid_op }"}), Err)
    assert isinstance(validate_edge_artifact("edge_wasm_simd", b"\x00asm\x01\x00\x00\x00\xff\xff"), Err)
    assert isinstance(
        validate_edge_artifact("webgpu", "const shaderCode = `@compute @workgroup_size(1)`; bad js ((("),
        Err,
    )
    wasm_cpp_src = '#include <wasm_simd128.h>\nextern "C" void main_kernel() {}'
    with patch("shutil.which", return_value=None):
        assert isinstance(validate_edge_artifact("edge_wasm_simd", b"\x00asm\x01\x00\x00\x00"), Ok)
        assert isinstance(validate_edge_artifact("edge_wasm_simd", wasm_cpp_src), Ok)
        assert isinstance(validate_edge_artifact("webgpu", "@compute @workgroup_size(64)"), Ok)

    with patch.object(BackendRegistry, "try_load_optional_module", return_value=_UnstructuredRuntimeDummy()):
        assert validate_edge_artifact("edge_onnx", onnx_bytes).is_ok()

    class _CheckerStub:
        """Typed ``onnx.checker`` stub."""

        def __init__(self, should_fail: bool) -> None:
            """Configure whether ``check_model`` raises ``ValueError``.

            Args:
                should_fail (bool): Whether to raise ``ValueError``.
            """
            self._fail = should_fail

        def check_model(self, model_bytes: bytes) -> None:
            """Validate ``model_bytes`` or raise ``ValueError``.

            Args:
                model_bytes (bytes): Serialized model bytes.

            Raises:
                ValueError: When ``self._fail`` is ``True``.
            """
            if self._fail or not model_bytes:
                raise ValueError("bad model")

    class _OnnxStub:
        """Typed ``onnx`` stub."""

        def __init__(self, should_fail: bool) -> None:
            """Initialize ``checker`` attribute.

            Args:
                should_fail (bool): Whether ``checker.check_model`` fails.
            """
            self.checker = _CheckerStub(should_fail)

        def load_from_string(self, raw: bytes) -> bytes:
            """Return ``raw`` unchanged.

            Args:
                raw (bytes): Wire bytes.

            Returns:
                bytes: Unmodified wire bytes.
            """
            return raw

    class _OrtStub:
        """Typed ``onnxruntime`` stub."""

        def __init__(self, should_fail: bool) -> None:
            """Configure whether ``InferenceSession`` raises ``RuntimeError``.

            Args:
                should_fail (bool): Whether to raise ``RuntimeError``.
            """
            self._fail = should_fail

        def InferenceSession(self, raw: bytes, providers: list[str] | None = None) -> list[str]:
            """Simulate ``onnxruntime.InferenceSession`` constructor.

            Args:
                raw (bytes): Model bytes.
                providers (list[str] | None): Execution provider names.

            Returns:
                list[str]: Provider list.

            Raises:
                RuntimeError: When ``self._fail`` is ``True``.
            """
            if self._fail or not raw:
                raise RuntimeError("ort fail")
            return providers or []

    with patch.object(
        BackendRegistry,
        "try_load_optional_module",
        side_effect=lambda name: _OnnxStub(False) if name == "onnx" else _OrtStub(False),
    ):
        ok_onnx_res = validate_edge_artifact("edge_onnx", onnx_bytes)
        assert isinstance(ok_onnx_res, Ok)
        assert ok_onnx_res.value.runtime_validated is True
        assert "onnx.checker.check_model=ok" in ok_onnx_res.value.detail
        assert "onnxruntime.InferenceSession=ok" in ok_onnx_res.value.detail

    with patch.object(BackendRegistry, "try_load_optional_module", return_value=_OnnxStub(True)):
        assert validate_edge_artifact("edge_onnx", onnx_bytes).is_err()

    with patch.object(
        BackendRegistry,
        "try_load_optional_module",
        side_effect=lambda name: None if name == "onnx" else _OrtStub(True),
    ):
        assert validate_edge_artifact("edge_onnx", onnx_bytes).is_err()


def test_edge_artifact_validation_mocked_emcc() -> None:
    """Cover mocked emcc/node compilation and validation outcomes in artifact_validation."""
    wasm_cpp_src = '#include <wasm_simd128.h>\nextern "C" void main_kernel() {}'
    with patch("shutil.which", side_effect=lambda cmd: "/usr/bin/fake" if cmd in ("emcc", "node") else None):
        with patch("subprocess.run", return_value=subprocess.CompletedProcess(args=[], returncode=1, stderr=b"fail")):
            assert validate_edge_artifact("edge_wasm_simd", wasm_cpp_src).is_err()

        def _fake_emcc_then_node(cmd: list[str], **_kw: BackendArg) -> subprocess.CompletedProcess[bytes]:
            """Simulate ``emcc`` writing ``wasm_bytes_payload`` and ``node`` returning ``0`` or ``2``.

            Args:
                cmd (list[str]): Subprocess command list.
                **_kw (BackendArg): Subprocess options.

            Returns:
                subprocess.CompletedProcess[bytes]: CompletedProcess result.
            """
            if "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).write_bytes(wasm_bytes_payload)
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"", stderr=b"")
            rc = 0 if wasm_bytes_payload == b"\x00asm\x01\x00\x00\x00" else 2
            return subprocess.CompletedProcess(args=cmd, returncode=rc, stdout=b"", stderr=b"bad")

        wasm_bytes_payload = b"BAD_HDR!"
        with patch("subprocess.run", side_effect=_fake_emcc_then_node):
            assert validate_edge_artifact("edge_wasm_simd", wasm_cpp_src).is_err()
        wasm_bytes_payload = b"\x00asm\x01\x00\x00\x00\xff"
        with patch("subprocess.run", side_effect=_fake_emcc_then_node):
            assert validate_edge_artifact("edge_wasm_simd", wasm_cpp_src).is_err()
        wasm_bytes_payload = b"\x00asm\x01\x00\x00\x00"
        with patch("subprocess.run", side_effect=_fake_emcc_then_node):
            assert validate_edge_artifact("edge_wasm_simd", wasm_cpp_src).is_ok()
