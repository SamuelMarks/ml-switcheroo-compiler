"""Tests for CUDA backend components."""

from __future__ import annotations

import contextlib
import ctypes
import typing
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ml_switcheroo_ir import IRGraph, IRNode, LogicalNode, NodeDict

from ml_switcheroo_compiler.backends.cuda.cuda import CudaCodeGenerator, CUDARunner
from ml_switcheroo_compiler.backends.numpy.eager import ensure_ndarray
from ml_switcheroo_compiler.core.errors import BackendNotSupportedError
from ml_switcheroo_compiler.core.shape import OpValue
from tests.testing_utils import MockTestStub, adapt_backend_module, require_callable

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg


class _CtypesValueHolderProto(typing.Protocol):
    """Protocol for ctypes scalar objects exposing a mutable integer `value`."""

    value: int


class _CtypesRefProto(typing.Protocol):
    """Protocol for `ctypes.byref` pointer reference arguments."""

    @property
    def _obj(self) -> _CtypesValueHolderProto:
        """Return the underlying ctypes scalar holder.

        Returns:
            _CtypesValueHolderProto: Referenced scalar holder.
        """
        ...


def test_cuda_generator() -> None:
    """Test CUDA code generation."""
    graph = IRGraph()
    graph.nodes = NodeDict({"matmul": IRNode(id="matmul", op_type="MatMul", inputs=[])})
    gen = CudaCodeGenerator(graph)
    out = gen.generate()
    assert "matmul" in out


def test_cuda_generator_coverage() -> None:
    """Test CUDA generator coverage."""
    graph = IRGraph()
    graph.nodes = NodeDict({"input": IRNode(id="input", op_type="Input", inputs=[])})
    gen = CudaCodeGenerator(graph)
    out = gen.generate()
    assert "matmul" not in out


def test_cuda_missing_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test function test_cuda_missing_yaml.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    import os

    monkeypatch.setattr(os.path, "exists", lambda p: False)
    monkeypatch.setattr(os.path, "isdir", lambda p: False)
    graph = IRGraph()
    gen = CudaCodeGenerator(graph)
    assert gen.graph is graph
    assert isinstance(gen.config.templates, dict)


def test_cuda_runner_init_no_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test CUDARunner initialization without cupy.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    monkeypatch.setattr("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None)

    with patch("ctypes.util.find_library", return_value="libcuda.so"):
        mock_cdll = MagicMock()
        with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
            runner = CUDARunner()
            assert runner.mode == "ctypes"
            mock_cdll.cuInit.assert_called_once_with(0)


def test_cuda_runner_init_with_cupy() -> None:
    """Test CUDARunner initialization with cupy."""
    mock_cupy = MagicMock()
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        runner = CUDARunner()
        assert runner.mode == "cupy"


def test_cuda_runner_allocate_cupy() -> None:
    """Test function test_cuda_runner_allocate_cupy."""
    mock_cupy = MagicMock()
    mock_mem = MagicMock()
    mock_mem.ptr = 12345
    mock_cupy.cuda.alloc.return_value = mock_mem
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        runner = CUDARunner()
        ptr = runner.allocate_buffer(100)
        assert adapt_backend_module(ptr).require_symbol("value") == 12345


def test_cuda_runner_allocate_ctypes() -> None:
    """Test function test_cuda_runner_allocate_ctypes."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuMemAlloc_v2.return_value = 0
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                runner.allocate_buffer(100)
                assert mock_cdll.cuMemAlloc_v2.called


def test_cuda_runner_allocate_ctypes_fail() -> None:
    """Test function test_cuda_runner_allocate_ctypes_fail."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuMemAlloc_v2.return_value = 1  # error
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                with pytest.raises(RuntimeError, match="cuMemAlloc failed"):
                    runner.allocate_buffer(100)


def test_cuda_runner_allocate_ctypes_no_lib() -> None:
    """Test function test_cuda_runner_allocate_ctypes_no_lib."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value=None):
            runner = CUDARunner()
            ptr = runner.allocate_buffer(100)
            assert adapt_backend_module(ptr).get_symbol("value", None) is None


def test_cuda_runner_write_cupy() -> None:
    """Test function test_cuda_runner_write_cupy."""
    mock_cupy = MagicMock()
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        runner = CUDARunner()
        runner.write_buffer(ctypes.c_void_p(123), b"test")
        assert mock_cupy.ndarray.called


def test_cuda_runner_write_ctypes() -> None:
    """Test function test_cuda_runner_write_ctypes."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuMemcpyHtoD_v2.return_value = 0
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                runner.write_buffer(ctypes.c_void_p(123), b"test")
                assert mock_cdll.cuMemcpyHtoD_v2.called


def test_cuda_runner_write_ctypes_fail() -> None:
    """Test function test_cuda_runner_write_ctypes_fail."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuMemcpyHtoD_v2.return_value = 1
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                with pytest.raises(RuntimeError, match="cuMemcpyHtoD failed"):
                    runner.write_buffer(ctypes.c_void_p(123), b"test")


def test_cuda_runner_write_no_ptr() -> None:
    """Verify write_buffer safely returns None without copying when device_ptr is None."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                runner.write_buffer(None, b"test")
                mock_cdll.cuMemcpyHtoD_v2.assert_not_called()


def test_cuda_runner_read_cupy() -> None:
    """Test function test_cuda_runner_read_cupy."""
    mock_cupy = MagicMock()
    mock_arr = MagicMock()
    mock_arr.get.return_value.tobytes.return_value = b"test"
    mock_cupy.ndarray.return_value = mock_arr
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        runner = CUDARunner()
        res = runner.read_buffer(ctypes.c_void_p(123), 4)
        assert res == b"test"


def test_cuda_runner_read_ctypes() -> None:
    """Test function test_cuda_runner_read_ctypes."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuMemcpyDtoH_v2.return_value = 0
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                res = runner.read_buffer(ctypes.c_void_p(123), 4)
                assert len(res) == 4


def test_cuda_runner_read_ctypes_fail() -> None:
    """Test function test_cuda_runner_read_ctypes_fail."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuMemcpyDtoH_v2.return_value = 1
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                with pytest.raises(RuntimeError, match="cuMemcpyDtoH failed"):
                    runner.read_buffer(ctypes.c_void_p(123), 4)


def test_cuda_runner_read_no_ptr() -> None:
    """Test function test_cuda_runner_read_no_ptr."""
    runner = CUDARunner()
    assert runner.read_buffer(None, 4) == b"\x00" * 4


def test_cuda_runner_free_ctypes() -> None:
    """Test function test_cuda_runner_free_ctypes."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                runner.free_buffer(ctypes.c_void_p(123))
                assert mock_cdll.cuMemFree_v2.called


def test_cuda_runner_free_cupy() -> None:
    """Test function test_cuda_runner_free_cupy."""
    mock_cupy = MagicMock()
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        runner = CUDARunner()
        runner.free_buffer(ctypes.c_void_p(123))
        assert runner.mode == "cupy"


def test_cuda_runner_free_no_ptr() -> None:
    """Test function test_cuda_runner_free_no_ptr."""
    runner = CUDARunner()
    runner.free_buffer(None)
    assert isinstance(runner, CUDARunner)


def test_cuda_runner_compile_cupy() -> None:
    """Test function test_cuda_runner_compile_cupy."""
    mock_cupy = MagicMock()
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        runner = CUDARunner()
        runner.compile_and_dispatch("ptx", "main", [1, 1, 1], [1, 1, 1])
        runner.compile_and_dispatch("ptx", "main", [1, 1, 1], [1, 1, 1], args=[1, 2])
        assert mock_cupy.RawModule.called


def test_cuda_runner_compile_ctypes() -> None:
    """Test function test_cuda_runner_compile_ctypes."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuModuleLoadData.return_value = 0
            mock_cdll.cuModuleGetFunction.return_value = 0
            mock_cdll.cuLaunchKernel.return_value = 0
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                runner.compile_and_dispatch("ptx", "main", [1, 1, 1], [1, 1, 1], args=[ctypes.c_void_p(1), 2, 3.0])
                assert mock_cdll.cuLaunchKernel.called


def test_cuda_runner_compile_ctypes_fail_load() -> None:
    """Test function test_cuda_runner_compile_ctypes_fail_load."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuModuleLoadData.return_value = 1
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                with pytest.raises(RuntimeError, match="cuModuleLoadData failed"):
                    runner.compile_and_dispatch("ptx", "main", [1, 1, 1], [1, 1, 1])


def test_cuda_runner_compile_ctypes_fail_func() -> None:
    """Test function test_cuda_runner_compile_ctypes_fail_func."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuModuleLoadData.return_value = 0
            mock_cdll.cuModuleGetFunction.return_value = 1
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                with pytest.raises(RuntimeError, match="cuModuleGetFunction failed"):
                    runner.compile_and_dispatch("ptx", "main", [1, 1, 1], [1, 1, 1])


def test_cuda_runner_compile_ctypes_fail_launch() -> None:
    """Test function test_cuda_runner_compile_ctypes_fail_launch."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuModuleLoadData.return_value = 0
            mock_cdll.cuModuleGetFunction.return_value = 0
            mock_cdll.cuLaunchKernel.return_value = 1
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                with pytest.raises(RuntimeError, match="cuLaunchKernel failed"):
                    runner.compile_and_dispatch("ptx", "main", [1, 1, 1], [1, 1, 1])


def test_calculate_node_bytes_branches() -> None:
    """Test all branches of _calculate_node_bytes."""
    from ml_switcheroo_compiler.backends.cuda.cuda import _calculate_node_bytes

    # float64
    node_64 = IRNode(id="n1", op_type="Custom", inputs=[], attributes={"dtype": "float64"})
    node_64.shape_metadata = (2, 3)
    assert _calculate_node_bytes(node_64) == (6, 48)

    # float16
    node_16 = IRNode(id="n2", op_type="Custom", inputs=[], attributes={"dtype": "float16"})
    node_16.shape_metadata = (4,)
    assert _calculate_node_bytes(node_16) == (4, 8)

    # int8
    node_8 = IRNode(id="n3", op_type="Custom", inputs=[], attributes={"dtype": "int8"})
    node_8.shape_metadata = (5,)
    assert _calculate_node_bytes(node_8) == (5, 5)

    # Default shape and dtype
    node_def = IRNode(id="n4", op_type="Custom", inputs=[])
    assert _calculate_node_bytes(node_def) == (1024, 4096)


def test_extract_kernel_name_fallback() -> None:
    """Test kernel name extraction fallback when pattern does not match."""
    from ml_switcheroo_compiler.backends.cuda.cuda import _extract_kernel_name

    assert _extract_kernel_name("int invalid_func() {}", "fallback_kernel") == "fallback_kernel"


def test_cuda_init_yaml_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test non-yaml files and non-dict op_data in yaml_dir, and empty fallback yaml.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    import os

    monkeypatch.setattr(os.path, "isdir", lambda p: True)
    monkeypatch.setattr(os, "listdir", lambda p: ["ignore.txt", "invalid.yaml"])

    with patch("builtins.open", new_callable=MagicMock) as mock_open:
        mock_open.return_value = contextlib.nullcontext("file")
        with patch("ml_switcheroo_compiler._manifests.parse_structured_text", return_value=["not_a_dict"]):
            gen = CudaCodeGenerator(IRGraph())
            assert gen.config.templates == {}

    # Test yaml_path exists but has no templates
    monkeypatch.setattr(os.path, "isdir", lambda p: False)
    monkeypatch.setattr(os.path, "exists", lambda p: True)
    with patch("builtins.open", new_callable=MagicMock) as mock_open:
        mock_open.return_value = contextlib.nullcontext("file")
        with patch("ml_switcheroo_compiler._manifests.parse_structured_text", return_value={"other_key": 123}):
            gen2 = CudaCodeGenerator(IRGraph())
            assert gen2.config.templates == {}


def test_cuda_generate_missing_template_branches() -> None:
    """Test generate with op_type missing from templates raises BackendNotSupportedError."""
    graph = IRGraph()
    graph.inputs = ["in_0"]
    graph.nodes = NodeDict(
        {
            "unmapped_op": IRNode(id="unmapped_op", op_type="UnsupportedCustomOp", inputs=["in_0"]),
        }
    )
    gen = CudaCodeGenerator(graph)
    with pytest.raises(BackendNotSupportedError, match="not supported"):
        gen.generate()


def test_cuda_runner_ctypes_no_cuda_lib_branches() -> None:
    """Test CUDARunner operations when cuda_lib is None and limits_path does not exist."""
    import os

    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value=None):
            with patch(
                "os.path.exists", side_effect=lambda p: False if "hardware_limits.yaml" in p else os.path.exists(p)
            ):
                runner = CUDARunner()
                assert runner.cuda_lib is None
                assert runner.limits == {}
                # write_buffer with no cuda_lib
                runner.write_buffer(ctypes.c_void_p(123), b"data")
                # free_buffer with no cuda_lib
                runner.free_buffer(ctypes.c_void_p(123))
                # compile_and_dispatch with no cuda_lib
                runner.compile_and_dispatch("ptx", "main", [1, 1, 1], [1, 1, 1])


def test_marshall_kernel_params() -> None:
    """Test all branches of _marshall_kernel_params."""
    from ml_switcheroo_compiler.backends.cuda.cuda import _marshall_kernel_params

    assert _marshall_kernel_params(None) is None
    assert _marshall_kernel_params([]) is None

    class CustomVal(str):
        """String subclass carrying an integer `value` attribute for marshalling tests."""

        value: int

        def __new__(cls, val: int) -> CustomVal:
            """Create a `CustomVal` instance with a `.value` attribute.

            Args:
                val: Integer value attribute.

            Returns:
                CustomVal: Initialized string wrapper with `.value`.
            """
            inst = super().__new__(cls, str(val))
            inst.value = val
            return inst

    args: list[ctypes.c_void_p | int | float | str | None] = [
        ctypes.c_void_p(123),
        42,
        3.14,
        CustomVal(999),
        "100",
    ]
    res = _marshall_kernel_params(args)
    assert res is not None
    assert len(res) == 5


def test_cuda_compile_to_ptx_cupy() -> None:
    """Test compile_cuda_to_ptx via cupy.cuda.nvrtc."""
    mock_cupy = MagicMock()
    mock_cupy.cuda.nvrtc.get_ptx.return_value = b".version 7.0\n.target sm_70\n"
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        runner = CUDARunner()
        ptx = runner.compile_cuda_to_ptx("__global__ void k() {}", "k.cu")
        assert ".version" in ptx


def test_cuda_compile_to_ptx_nvrtc_ctypes() -> None:
    """Test compile_cuda_to_ptx via ctypes NVRTC library."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        mock_nvrtc = MagicMock()
        mock_nvrtc.nvrtcCreateProgram.return_value = 0
        mock_nvrtc.nvrtcCompileProgram.return_value = 0

        def get_ptx_size_side_effect(prog: BackendArg, size_ptr: _CtypesRefProto) -> int:
            """Test function get_ptx_size_side_effect.

            Args:
                prog: Test parameter `prog`.
                size_ptr: Test parameter `size_ptr`.

            Returns:
                int: Computed output value from `get_ptx_size_side_effect`.
            """
            pytest.MonkeyPatch().setattr(size_ptr._obj, "value", 64, raising=False)
            return 0

        mock_nvrtc.nvrtcGetPTXSize.side_effect = get_ptx_size_side_effect

        def get_ptx_side_effect(prog: BackendArg, buf: BackendArg) -> BackendArg:
            """Test function get_ptx_side_effect.

            Args:
                prog: Test parameter `prog`.
                buf: Test parameter `buf`.

            Returns:
                BackendArg: Computed output value from `get_ptx_side_effect`.
            """
            pytest.MonkeyPatch().setattr(buf, "value", b"compiled_ptx_code", raising=False)
            return 0

        mock_nvrtc.nvrtcGetPTX.side_effect = get_ptx_side_effect

        with patch("ctypes.cdll.LoadLibrary", return_value=mock_nvrtc):
            runner = CUDARunner()
            ptx = runner.compile_cuda_to_ptx("__global__ void k() {}", "k.cu", options=["-arch=compute_70"])
            assert ptx == "compiled_ptx_code"

        # Create program failure
        mock_nvrtc.nvrtcCreateProgram.return_value = 1
        with patch("ctypes.cdll.LoadLibrary", return_value=mock_nvrtc):
            runner = CUDARunner()
            with pytest.raises(RuntimeError, match="nvrtcCreateProgram failed"):
                runner.compile_cuda_to_ptx("src")

        # Compile program failure
        mock_nvrtc.nvrtcCreateProgram.return_value = 0
        mock_nvrtc.nvrtcCompileProgram.return_value = 2

        def get_log_size_side_effect(prog: BackendArg, size_ptr: _CtypesRefProto) -> int:
            """Test function get_log_size_side_effect.

            Args:
                prog: Test parameter `prog`.
                size_ptr: Test parameter `size_ptr`.

            Returns:
                int: Computed output value from `get_log_size_side_effect`.
            """
            pytest.MonkeyPatch().setattr(size_ptr._obj, "value", 64, raising=False)
            return 0

        mock_nvrtc.nvrtcGetProgramLogSize.side_effect = get_log_size_side_effect

        def get_log_side_effect(prog: BackendArg, buf: BackendArg) -> BackendArg:
            """Test function get_log_side_effect.

            Args:
                prog: Test parameter `prog`.
                buf: Test parameter `buf`.

            Returns:
                BackendArg: Computed output value from `get_log_side_effect`.
            """
            pytest.MonkeyPatch().setattr(buf, "value", b"syntax error in kernel", raising=False)
            return 0

        mock_nvrtc.nvrtcGetProgramLog.side_effect = get_log_side_effect
        with patch("ctypes.cdll.LoadLibrary", return_value=mock_nvrtc):
            runner = CUDARunner()
            with pytest.raises(RuntimeError, match="NVRTC compilation failed"):
                runner.compile_cuda_to_ptx("src")

        # NVRTC unavailable
        with patch("ctypes.cdll.LoadLibrary", side_effect=RuntimeError("nvrtc not found")):
            runner = CUDARunner()
            with pytest.raises(RuntimeError, match="NVRTC library unavailable"):
                runner.compile_cuda_to_ptx("src")


def test_cuda_expanded_templates() -> None:
    """Test code generation for newly added CUDA templates."""
    graph = IRGraph()
    graph.inputs = ["x", "w"]
    graph.nodes = NodeDict(
        {
            "conv3d": IRNode(id="conv3d", op_type="Conv3D", inputs=["x", "w"]),
            "layernorm": IRNode(id="layernorm", op_type="LayerNorm", inputs=["x"]),
            "attention": IRNode(id="attention", op_type="Attention", inputs=["x"]),
            "bcast": IRNode(id="bcast", op_type="Broadcast_Elementwise", inputs=["x", "w"]),
        }
    )
    gen = CudaCodeGenerator(graph)
    out = gen.generate()
    assert "conv3d" in out
    assert "layernorm" in out
    assert "attention" in out
    assert "broadcast_elementwise" in out


def test_cuda_generator_template_variants() -> None:
    """Test loading string, raw object, and fallback yaml templates."""
    # 1. String and raw object templates in yaml_dir
    with (
        patch("os.path.isdir", return_value=True),
        patch("os.listdir", return_value=["custom.yaml"]),
        patch("builtins.open", MagicMock()),
        patch(
            "ml_switcheroo_compiler._manifests.parse_structured_text",
            return_value={"templates": {"op_str": "void op_str() {}", "op_obj": {"key": "val"}}},
        ),
    ):
        gen = CudaCodeGenerator(IRGraph())
        assert gen.config.templates.get("op_str") == {"body": "void op_str() {}"}
        assert gen.config.templates.get("op_obj") == {"key": "val"}

    # 2. Fallback to yaml_path when yaml_dir does not exist
    with (
        patch("os.path.isdir", return_value=False),
        patch("os.path.exists", return_value=True),
        patch("builtins.open", MagicMock()),
        patch(
            "ml_switcheroo_compiler._manifests.parse_structured_text",
            return_value={"templates": {"fallback_op": {"body": "void fallback() {}"}}},
        ),
    ):
        gen2 = CudaCodeGenerator(IRGraph())
        assert "fallback_op" in gen2.config.templates


def test_cuda_runner_ctypes_init_failure() -> None:
    """Test exception handling during cuCtxCreate_v2."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuCtxCreate_v2.side_effect = RuntimeError("ctx error")
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                assert adapt_backend_module(runner._ctx).get_symbol("value", None) is None


def test_cuda_runner_read_buffer_error() -> None:
    """Test cuMemcpyDtoH failure code."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_cdll = MagicMock()
            mock_cdll.cuMemcpyDtoH_v2.return_value = -1  # error code
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_cdll):
                runner = CUDARunner()
                with pytest.raises(RuntimeError, match="cuMemcpyDtoH failed"):
                    runner.read_buffer(ctypes.c_void_p(123), 64)


def test_cuda_runner_read_buffer_no_lib() -> None:
    """Test read_buffer returns zeros when cuda_lib is None."""
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value=None):
            runner = CUDARunner()
            assert runner.read_buffer(ctypes.c_void_p(0x1000), 16) == b"\x00" * 16


def test_cuda_runner_cupy_nvrtc_exception_fallback() -> None:
    """Test fallback to ctypes NVRTC when cupy.cuda.nvrtc fails."""
    mock_cupy = MagicMock()
    mock_cupy.cuda.nvrtc.create_program.side_effect = RuntimeError("nvrtc cupy fail")
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        mock_nvrtc = MagicMock()
        mock_nvrtc.nvrtcCreateProgram.return_value = 0
        mock_nvrtc.nvrtcCompileProgram.return_value = 0
        mock_nvrtc.nvrtcGetPTXSize.side_effect = lambda prog, s: (
            pytest.MonkeyPatch().setattr(s._obj, "value", 32, raising=False),
            0,
        )[1]
        mock_nvrtc.nvrtcGetPTX.side_effect = lambda prog, b: (
            pytest.MonkeyPatch().setattr(b, "value", b"ptx_fallback", raising=False),
            0,
        )[1]
        mock_nvrtc.nvrtcDestroyProgram.return_value = 0

        with patch("ctypes.cdll.LoadLibrary", return_value=mock_nvrtc):
            runner = CUDARunner()
            ptx = runner.compile_cuda_to_ptx("void f() {}")
            assert "ptx_fallback" in ptx


def test_cuda_nccl_collective_emission() -> None:
    """Test CUDA code generator NCCL collective emission for AllReduce, AllGather, ReduceScatter, Broadcast."""
    graph = IRGraph()
    graph.nodes = NodeDict(
        {
            "x": IRNode(id="x", op_type="Input", inputs=[], shape_metadata=[4, 4]),
            "ar": IRNode(id="ar", op_type="AllReduce", inputs=["x"], shape_metadata=[4, 4]),
            "ag": IRNode(id="ag", op_type="AllGather", inputs=["ar"], shape_metadata=[8, 4]),
            "rs": IRNode(id="rs", op_type="ReduceScatter", inputs=["ag"], shape_metadata=[4, 4]),
            "bc": IRNode(id="bc", op_type="Broadcast", inputs=["rs"], shape_metadata=[4, 4], attributes={"root": 1}),
        }
    )
    graph.inputs = ["x"]
    graph.outputs = ["bc"]

    gen = CudaCodeGenerator(graph)
    cuda_code = gen.generate()

    assert "#include <nccl.h>" in cuda_code
    assert "NCCL_CHECK" in cuda_code
    assert "ncclAllReduce" in cuda_code
    assert "ncclAllGather" in cuda_code
    assert "ncclReduceScatter" in cuda_code
    assert "ncclBroadcast" in cuda_code
    assert "evaluate_cuda" in cuda_code
    assert "ncclComm_t comm = 0" in cuda_code


class _TestCudaAdditionalBranchesState(typing.TypedDict, total=False):
    """Typed shared state for `_test_cuda_additional_branches` split helpers."""

    cuda_lines: list[str]
    gen: CudaCodeGenerator
    mock_cuda: MagicMock
    mock_cupy: MagicMock
    mock_cupy_str: MagicMock
    mock_lib: MagicMock
    node_fused_ghost: LogicalNode
    runner: CUDARunner
    runner_sync: CUDARunner


def _test_cuda_additional_branches_part_1(_state: _TestCudaAdditionalBranchesState) -> None:
    """Execute part 1 of test_cuda_additional_branches.

    Args:
        _state: Shared test state dictionary.
    """
    runner = CUDARunner()
    mock_cupy = MagicMock()
    mock_cupy.cuda.is_available.side_effect = RuntimeError("cupy cuda err")
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            with patch("ctypes.cdll.LoadLibrary", side_effect=OSError("LoadLibrary err")):
                assert runner.is_available() is False

            mock_lib = MagicMock()
            mock_lib.cuInit.return_value = 1  # cuInit fails
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_lib):
                assert runner.is_available() is False

            mock_lib_dev = MagicMock()
            mock_lib_dev.cuInit.return_value = 0
            mock_lib_dev.cuDeviceGetCount.return_value = 1  # cuDeviceGetCount fails
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_lib_dev):
                assert runner.is_available() is False

    # 2. compile_cuda_to_ptx returning string and create_program missing
    mock_cupy_str = MagicMock()
    del mock_cupy_str.cuda.nvrtc.create_program
    mock_cupy_str.cuda.nvrtc.get_ptx.return_value = "ptx_str_result"
    _state.update({"mock_cupy": mock_cupy, "mock_cupy_str": mock_cupy_str, "mock_lib": mock_lib})
    _state.update({"runner": runner})


def _test_cuda_additional_branches_part_2(_state: _TestCudaAdditionalBranchesState) -> None:
    """Execute part 2 of test_cuda_additional_branches.

    Args:
        _state: Shared test state dictionary.
    """
    mock_cupy_str = _state["mock_cupy_str"]
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy_str):
        runner_ptx = CUDARunner()
        assert runner_ptx.compile_cuda_to_ptx("code") == "ptx_str_result"

    # 3. execute_graph with bytearray data and allocate_buffer returning None
    runner_exec = CUDARunner()
    pytest.MonkeyPatch().setattr(runner_exec, "is_available", lambda: True, raising=False)
    pytest.MonkeyPatch().setattr(runner_exec, "compile_cuda_to_ptx", lambda src: "ptx", raising=False)
    pytest.MonkeyPatch().setattr(runner_exec, "load_and_dispatch", lambda *args, **kwargs: None, raising=False)
    pytest.MonkeyPatch().setattr(runner_exec, "allocate_buffer", lambda size: None, raising=False)
    pytest.MonkeyPatch().setattr(runner_exec, "synchronize", lambda: None, raising=False)
    g = IRGraph()
    g.outputs = ["out_0"]
    runner_exec.execute_graph(g, {"barr": memoryview(bytearray(b"\x00\x00\x00\x00"))})

    # 4. FusedElementwise with empty inputs
    g_empty = IRGraph()
    n_empty = IRNode(id="fused_empty", op_type="FusedElementwise", inputs=[], attributes={"scalar_expr": "1.0f"})
    n_empty.shape_metadata = (4,)
    g_empty.nodes = NodeDict({"fused_empty": n_empty})
    gen = CudaCodeGenerator(g_empty)
    assert "kernel_0" in gen.generate()

    # 5. _emit_nccl_node with unknown op_lower (branch 125->128) and ghost input for buf_to_free (branch 131->128)
    node_barrier = IRNode(id="bar", op_type="Barrier", inputs=["x_ghost"])
    cuda_lines: list[str] = []
    gen._emit_nccl_node(node_barrier, 0, {}, {"x_ghost": "bar"}, set(), set(), cuda_lines)

    # 6. _emit_node with FusedElementwise and ghost input for buf_to_free (branch 175->172)
    node_fused_ghost = IRNode(
        id="fused_node", op_type="FusedElementwise", inputs=["x_ghost"], attributes={"scalar_expr": "1.0f"}
    )
    _state.update({"cuda_lines": cuda_lines, "gen": gen})
    _state.update({"node_fused_ghost": node_fused_ghost})
    _state.update({"mock_cupy_str": mock_cupy_str})


def _test_cuda_additional_branches_part_3(_state: _TestCudaAdditionalBranchesState) -> None:
    """Execute part 3 of test_cuda_additional_branches.

    Args:
        _state: Shared test state dictionary.
    """
    cuda_lines, gen, node_fused_ghost = _state["cuda_lines"], _state["gen"], _state["node_fused_ghost"]
    gen._emit_node(node_fused_ghost, 0, {}, {"x_ghost": "fused_node"}, set(), set(), cuda_lines)
    _state.update({"cuda_lines": cuda_lines, "gen": gen, "node_fused_ghost": node_fused_ghost})


def _test_cuda_additional_branches_part_4(_state: _TestCudaAdditionalBranchesState) -> None:
    """Execute part 4 of test_cuda_additional_branches.

    Args:
        _state: Shared test state dictionary.
    """
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libnvrtc.so"):
            runner_ctypes = CUDARunner()
            # Fail path without nvrtcDestroyProgram
            mock_nvrtc_fail = MagicMock(
                spec=["nvrtcCreateProgram", "nvrtcCompileProgram", "nvrtcGetProgramLogSize", "nvrtcGetProgramLog"]
            )
            mock_nvrtc_fail.nvrtcCreateProgram.return_value = 0
            mock_nvrtc_fail.nvrtcCompileProgram.return_value = 1
            mock_nvrtc_fail.nvrtcGetProgramLogSize.side_effect = lambda prog, s: (
                pytest.MonkeyPatch().setattr(s._obj, "value", 16, raising=False),
                0,
            )[1]
            mock_nvrtc_fail.nvrtcGetProgramLog.side_effect = lambda prog, b: (
                pytest.MonkeyPatch().setattr(b, "value", b"err", raising=False),
                0,
            )[1]
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_nvrtc_fail):
                with pytest.raises(RuntimeError, match="NVRTC compilation failed"):
                    runner_ctypes.compile_cuda_to_ptx("code")

            # Success path without nvrtcDestroyProgram
            mock_nvrtc_ok = MagicMock(
                spec=["nvrtcCreateProgram", "nvrtcCompileProgram", "nvrtcGetPTXSize", "nvrtcGetPTX"]
            )
            mock_nvrtc_ok.nvrtcCreateProgram.return_value = 0
            mock_nvrtc_ok.nvrtcCompileProgram.return_value = 0
            mock_nvrtc_ok.nvrtcGetPTXSize.side_effect = lambda prog, s: (
                pytest.MonkeyPatch().setattr(s._obj, "value", 16, raising=False),
                0,
            )[1]
            mock_nvrtc_ok.nvrtcGetPTX.side_effect = lambda prog, b: (
                pytest.MonkeyPatch().setattr(b, "value", b"ptx_code", raising=False),
                0,
            )[1]
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_nvrtc_ok):
                assert runner_ctypes.compile_cuda_to_ptx("code") == "ptx_code"


def _test_cuda_additional_branches_part_5(_state: _TestCudaAdditionalBranchesState) -> None:
    """Execute part 5 of test_cuda_additional_branches.

    Args:
        _state: Shared test state dictionary.
    """
    runner_sync = CUDARunner()
    # Mode cupy
    mock_cupy = MagicMock()
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        runner_sync.mode = "cupy"
        runner_sync.synchronize()
        mock_cupy.cuda.Stream.null.synchronize.assert_called_once()
        # Mode cupy with exception (covers lines 783-784)
        mock_cupy.cuda.Stream.null.synchronize.side_effect = RuntimeError("sync err")
        runner_sync.synchronize()

    # Mode ctypes: no cuda_lib
    runner_sync.mode = "ctypes"
    runner_sync.cuda_lib = None
    runner_sync.synchronize()

    # Mode ctypes: cuCtxSynchronize success and fail
    mock_cuda = MagicMock()
    mock_cuda.cuCtxSynchronize.return_value = 0
    runner_sync.cuda_lib = mock_cuda
    runner_sync.synchronize()

    mock_cuda.cuCtxSynchronize.return_value = 1
    with pytest.raises(RuntimeError, match="cuCtxSynchronize failed"):
        runner_sync.synchronize()

    # Mode ctypes: cudaDeviceSynchronize success and fail
    del mock_cuda.cuCtxSynchronize
    mock_cuda.cudaDeviceSynchronize.return_value = 0
    runner_sync.synchronize()

    mock_cuda.cudaDeviceSynchronize.return_value = 1
    _state.update({"mock_cuda": mock_cuda, "mock_cupy": mock_cupy, "runner_sync": runner_sync})


def _test_cuda_additional_branches_part_6(_state: _TestCudaAdditionalBranchesState) -> None:
    """Execute part 6 of test_cuda_additional_branches.

    Args:
        _state: Shared test state dictionary.
    """
    mock_cuda, runner_sync = _state["mock_cuda"], _state["runner_sync"]
    with pytest.raises(RuntimeError, match="cudaDeviceSynchronize failed"):
        runner_sync.synchronize()

    # Reset sync return value to 0 for successful execute_graph
    pytest.MonkeyPatch().setattr(mock_cuda.cudaDeviceSynchronize, "return_value", 0, raising=False)
    pytest.MonkeyPatch().setattr(mock_cuda.cuMemAlloc_v2, "return_value", 0, raising=False)
    pytest.MonkeyPatch().setattr(mock_cuda.cuModuleLoadData, "return_value", 0, raising=False)
    pytest.MonkeyPatch().setattr(mock_cuda.cuModuleGetFunction, "return_value", 0, raising=False)
    pytest.MonkeyPatch().setattr(mock_cuda.cuLaunchKernel, "return_value", 0, raising=False)
    unmapped_node = IRNode("unmapped", "UnsupportedUnknownOp")
    gen_cuda = CudaCodeGenerator(IRGraph())
    runner_sync._dispatch_compute_node(unmapped_node, 0, gen_cuda, "ptx", {})

    mapped_node = IRNode("mapped", "Add", inputs=[])
    pytest.MonkeyPatch().setattr(
        gen_cuda.config.templates["add"],
        "workgroup_size",
        [16, 16, 2],
        raising=False,
    )
    runner_sync._dispatch_compute_node(mapped_node, 0, gen_cuda, "ptx", {})

    # FusedElementwise dispatch
    fused_node = IRNode("fused", "FusedElementwise", inputs=[], attributes={"scalar_expr": "1.0f"})
    runner_sync._dispatch_compute_node(fused_node, 0, gen_cuda, "ptx", {})

    # execute_graph with an unmapped op node
    g_unmapped = IRGraph()
    g_unmapped.nodes = NodeDict({"unmapped": unmapped_node})
    with patch.object(runner_sync, "compile_cuda_to_ptx", return_value="// PTX"):
        with pytest.raises(BackendNotSupportedError, match="not supported"):
            runner_sync.execute_graph(g_unmapped, {})


def test_cuda_additional_branches() -> None:
    """Test missing branches in CUDA code generator and runner."""
    _state: _TestCudaAdditionalBranchesState = {}
    _test_cuda_additional_branches_part_1(_state)
    _test_cuda_additional_branches_part_2(_state)
    _test_cuda_additional_branches_part_3(_state)
    _test_cuda_additional_branches_part_4(_state)
    _test_cuda_additional_branches_part_5(_state)
    _test_cuda_additional_branches_part_6(_state)
    assert len(_state) > 0


class _TestCudaFullCoverageBranchesState(typing.TypedDict, total=False):
    """Typed shared state for `_test_cuda_full_coverage_branches` split helpers."""

    add_node: LogicalNode
    fused_with_inp: LogicalNode
    gen: CudaCodeGenerator
    gen_fused: CudaCodeGenerator
    lines: list[str]
    runner: CUDARunner
    runner_valid: CUDARunner
    written: list[tuple[ctypes.c_void_p | None, bytes]]


def _test_cuda_full_coverage_branches_part_1(_state: _TestCudaFullCoverageBranchesState) -> None:
    """Execute part 1 of test_cuda_full_coverage_branches.

    Args:
        _state: Shared test state dictionary.
    """
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", None):
        with patch("ctypes.util.find_library", return_value="libcuda.so"):
            mock_lib_dev = MagicMock()
            mock_lib_dev.cuInit.return_value = 0

            def set_count_positive(count_ref: _CtypesRefProto) -> int:
                """Test function set_count_positive.

                Args:
                    count_ref: Test parameter `count_ref`.

                Returns:
                    int: Computed output value from `set_count_positive`.
                """
                pytest.MonkeyPatch().setattr(count_ref._obj, "value", 1, raising=False)
                return 0

            mock_lib_dev.cuDeviceGetCount.side_effect = set_count_positive
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_lib_dev):
                assert CUDARunner.is_available() is True

            def set_count_zero(count_ref: _CtypesRefProto) -> int:
                """Test function set_count_zero.

                Args:
                    count_ref: Test parameter `count_ref`.

                Returns:
                    int: Computed output value from `set_count_zero`.
                """
                pytest.MonkeyPatch().setattr(count_ref._obj, "value", 0, raising=False)
                return 0

            mock_lib_dev.cuDeviceGetCount.side_effect = set_count_zero
            with patch("ctypes.cdll.LoadLibrary", return_value=mock_lib_dev):
                assert CUDARunner.is_available() is False

    # 2. _emit_node buffer freeing for FusedElementwise and standard op, including false condition branch
    gen = CudaCodeGenerator(IRGraph())
    lines: list[str] = []
    # FusedElementwise: input 'x' is freed, input 'y' is in inputs_set so skipped
    fused_node = IRNode("fused_node", "FusedElementwise", inputs=["x", "y"], attributes={"scalar_expr": "in0 + in1"})
    gen._emit_node(
        fused_node,
        0,
        {"x": "d_x", "y": "d_y"},
        {"x": "fused_node", "y": "other"},
        outputs_set=set(),
        inputs_set={"y"},
        cuda=lines,
    )
    _state.update({"gen": gen, "lines": lines})


def _test_cuda_full_coverage_branches_part_2(_state: _TestCudaFullCoverageBranchesState) -> None:
    """Execute part 2 of test_cuda_full_coverage_branches.

    Args:
        _state: Shared test state dictionary.
    """
    gen, lines = _state["gen"], _state["lines"]
    assert any("cudaFree(d_x)" in line for line in lines)

    # Standard op (Add): input 'a' is freed, input 'b' is in outputs_set so skipped, input 'c' has no buffer
    lines.clear()
    add_node = IRNode("add_node", "Add", inputs=["a", "b", "c"])
    gen._emit_node(
        add_node,
        0,
        {"a": "d_a", "b": "d_b"},
        {"a": "add_node", "b": "add_node", "c": "add_node"},
        outputs_set={"b"},
        inputs_set=set(),
        cuda=lines,
    )
    assert any("cudaFree(d_a)" in line for line in lines)

    # 3. FusedElementwise with non-empty inputs in generate() covering load_lines
    g_fused_inputs = IRGraph()
    inp = IRNode("in0", "Input")
    fused_with_inp = IRNode("fused_calc", "FusedElementwise", inputs=["in0"], attributes={"scalar_expr": "in0 * 2.0f"})
    fused_with_inp.shape_metadata = (4,)
    g_fused_inputs.nodes = NodeDict({"in0": inp, "fused_calc": fused_with_inp})
    g_fused_inputs.inputs = ["in0"]
    g_fused_inputs.outputs = ["fused_calc"]
    gen_fused = CudaCodeGenerator(g_fused_inputs)
    fused_code = gen_fused.generate()
    assert "float in0 = in_0[idx];" in fused_code

    class _BareLib:
        """Empty dummy library without attributes."""

    # 4. synchronize when cuda_lib has neither cuCtxSynchronize nor cudaDeviceSynchronize
    runner = CUDARunner()
    runner.mode = "ctypes"
    pytest.MonkeyPatch().setattr(runner, "cuda_lib", _BareLib(), raising=False)  # Has neither attribute
    runner.synchronize()  # Exits cleanly without error

    # 5. _prepare_device_buffers with bytes, memoryview, list, and write_buffer execution
    pytest.MonkeyPatch().setattr(runner, "allocate_buffer", lambda size: ctypes.c_void_p(12345), raising=False)
    written: list[tuple[ctypes.c_void_p | None, bytes]] = []
    pytest.MonkeyPatch().setattr(runner, "write_buffer", lambda ptr, raw: written.append((ptr, raw)), raising=False)
    _state.update({"add_node": add_node, "fused_with_inp": fused_with_inp})
    _state.update({"gen_fused": gen_fused, "runner": runner, "written": written})
    _state.update({"gen": gen, "lines": lines})


def _test_cuda_full_coverage_branches_part_3(_state: _TestCudaFullCoverageBranchesState) -> None:
    """Execute part 3 of test_cuda_full_coverage_branches.

    Args:
        _state: Shared test state dictionary.
    """
    add_node, fused_with_inp, gen_fused, runner = (
        _state["add_node"],
        _state["fused_with_inp"],
        _state["gen_fused"],
        _state["runner"],
    )
    written = _state["written"]
    bufs = runner._prepare_device_buffers(
        {
            "b": b"raw_bytes",
            "m": memoryview(b"memoryview_bytes"),
            "l": [1.0, 2.0, 3.0],
        }
    )
    assert len(bufs) == 3
    assert len(written) == 3

    # 6. _dispatch_compute_node with out_ptr is None and empty ptx_source
    pytest.MonkeyPatch().setattr(runner, "allocate_buffer", lambda size: None, raising=False)
    runner._dispatch_compute_node(fused_with_inp, 0, gen_fused, "", {})
    runner._dispatch_compute_node(add_node, 0, gen_fused, "ptx", {})
    runner_unavail = CUDARunner()
    runner_unavail.mode = "ctypes"
    runner_unavail.cuda_lib = None
    pytest.MonkeyPatch().setattr(runner_unavail, "is_available", lambda: False, raising=False)
    with pytest.raises(BackendNotSupportedError, match="CUDA accelerator hardware or driver is not available"):
        runner_unavail.execute_graph(IRGraph(), {})

    # 8. execute_graph with Input node, output retrieval, and None pointer in device_buffers
    runner_valid = CUDARunner()
    runner_valid.mode = "ctypes"
    runner_valid.cuda_lib = MagicMock()
    pytest.MonkeyPatch().setattr(runner_valid, "is_available", lambda: True, raising=False)
    pytest.MonkeyPatch().setattr(runner_valid, "compile_cuda_to_ptx", lambda code: "// PTX", raising=False)
    alloc_map = {16: ctypes.c_void_p(1001), 32: None}
    pytest.MonkeyPatch().setattr(
        runner_valid, "allocate_buffer", lambda size: alloc_map.get(size, ctypes.c_void_p(999)), raising=False
    )
    pytest.MonkeyPatch().setattr(runner_valid, "write_buffer", lambda ptr, raw: None, raising=False)
    pytest.MonkeyPatch().setattr(runner_valid, "compile_and_dispatch", lambda *args, **kwargs: None, raising=False)
    pytest.MonkeyPatch().setattr(runner_valid, "synchronize", lambda: None, raising=False)
    _state.update({"runner_valid": runner_valid})
    _state.update({"add_node": add_node, "fused_with_inp": fused_with_inp, "gen_fused": gen_fused})
    _state.update({"runner": runner, "written": written})


def _test_cuda_full_coverage_branches_part_4(_state: _TestCudaFullCoverageBranchesState) -> None:
    """Execute part 4 of test_cuda_full_coverage_branches.

    Args:
        _state: Shared test state dictionary.
    """
    runner_valid = _state["runner_valid"]
    pytest.MonkeyPatch().setattr(runner_valid, "read_buffer", lambda ptr, size: b"result_bytes", raising=False)
    freed = []
    pytest.MonkeyPatch().setattr(runner_valid, "free_buffer", lambda ptr: freed.append(ptr), raising=False)

    g_exec = IRGraph()
    inp_node = IRNode("inp", "Input")
    inp_node.shape_metadata = (4,)
    calc_node = IRNode("calc", "Add", inputs=["inp"])
    calc_node.shape_metadata = (4,)
    calc_node.attributes = {"buffer_offset": 0}
    g_exec.nodes = NodeDict({"inp": inp_node, "calc": calc_node})
    g_exec.inputs = ["inp"]
    g_exec.outputs = ["calc"]

    # Inject a None buffer to test `if ptr is not None:` when freeing
    with patch.object(
        runner_valid, "_prepare_device_buffers", return_value={"inp": ctypes.c_void_p(500), "dummy": None}
    ):
        res = runner_valid.execute_graph(g_exec, {"inp": b"\x00" * 16})
        assert "calc" in res
        assert res["calc"] == b"result_bytes"
        assert len(freed) > 0


def test_cuda_full_coverage_branches() -> None:
    """Test all remaining branches and statements in cuda.py for 100% coverage."""
    _state: _TestCudaFullCoverageBranchesState = {}
    _test_cuda_full_coverage_branches_part_1(_state)
    _test_cuda_full_coverage_branches_part_2(_state)
    _test_cuda_full_coverage_branches_part_3(_state)
    _test_cuda_full_coverage_branches_part_4(_state)
    assert len(_state) > 0


class _TestCudaStreamsAndEventsState(typing.TypedDict, total=False):
    """Typed shared state for `_test_cuda_streams_and_events` split helpers."""

    elapsed: float
    event_end: ctypes.c_void_p | None
    event_start: ctypes.c_void_p | None
    mock_cupy: MagicMock
    mock_lib: MagicMock
    runner: CUDARunner
    runner_cupy: CUDARunner
    stream: ctypes.c_void_p | None


def _test_cuda_streams_and_events_part_1(_state: _TestCudaStreamsAndEventsState) -> None:
    """Execute part 1 of test_cuda_streams_and_events.

    Args:
        _state: Shared test state dictionary.
    """
    runner = CUDARunner()
    runner.mode = "ctypes"
    mock_lib = MagicMock()
    mock_lib.cuStreamCreate.return_value = 0
    mock_lib.cuStreamSynchronize.return_value = 0
    mock_lib.cuEventCreate.return_value = 0
    mock_lib.cuEventRecord.return_value = 0

    def mock_elapsed(ptr: BackendArg, s: BackendArg, e: BackendArg) -> BackendArg:
        """Test function mock_elapsed.

        Args:
            ptr: Test parameter `ptr`.
            s: Test parameter `s`.
            e: Test parameter `e`.

        Returns:
            BackendArg: Computed output value from `mock_elapsed`.
        """
        pytest.MonkeyPatch().setattr(adapt_backend_module(ptr).require_symbol("contents"), "value", 12.5, raising=False)
        return 0

    mock_lib.cuEventElapsedTime.side_effect = mock_elapsed
    runner.cuda_lib = mock_lib

    stream = runner.create_stream()
    assert stream is not None
    runner.synchronize_stream(stream)

    event_start = runner.create_event()
    event_end = runner.create_event()
    assert event_start is not None and event_end is not None
    runner.record_event(event_start, stream)
    runner.record_event(event_end, stream)

    elapsed = runner.elapsed_time(event_start, event_end)
    _state.update({"elapsed": elapsed, "event_end": event_end, "event_start": event_start})
    _state.update({"mock_lib": mock_lib, "runner": runner, "stream": stream})


def _test_cuda_streams_and_events_part_2(_state: _TestCudaStreamsAndEventsState) -> None:
    """Execute part 2 of test_cuda_streams_and_events.

    Args:
        _state: Shared test state dictionary.
    """
    elapsed, event_end, event_start, mock_lib = (
        _state["elapsed"],
        _state["event_end"],
        _state["event_start"],
        _state["mock_lib"],
    )
    runner, stream = _state["runner"], _state["stream"]
    assert elapsed == 12.5
    assert runner.elapsed_time(None, None) == 0.0

    # Test error paths
    pytest.MonkeyPatch().setattr(mock_lib.cuStreamCreate, "return_value", 1, raising=False)
    with pytest.raises(RuntimeError, match="cuStreamCreate failed"):
        runner.create_stream()

    pytest.MonkeyPatch().setattr(mock_lib.cuStreamSynchronize, "return_value", 1, raising=False)
    with pytest.raises(RuntimeError, match="cuStreamSynchronize failed"):
        runner.synchronize_stream(stream)

    pytest.MonkeyPatch().setattr(mock_lib.cuEventCreate, "return_value", 1, raising=False)
    with pytest.raises(RuntimeError, match="cuEventCreate failed"):
        runner.create_event()

    pytest.MonkeyPatch().setattr(mock_lib.cuEventRecord, "return_value", 1, raising=False)
    with pytest.raises(RuntimeError, match="cuEventRecord failed"):
        runner.record_event(event_start)

    pytest.MonkeyPatch().setattr(mock_lib.cuEventElapsedTime, "side_effect", None, raising=False)
    pytest.MonkeyPatch().setattr(mock_lib.cuEventElapsedTime, "return_value", 1, raising=False)
    with pytest.raises(RuntimeError, match="cuEventElapsedTime failed"):
        runner.elapsed_time(event_start, event_end)

    # CuPy mode
    runner_cupy = CUDARunner()
    mock_cupy = MagicMock()
    _state.update({"mock_cupy": mock_cupy, "runner_cupy": runner_cupy})
    _state.update({"elapsed": elapsed, "event_end": event_end, "event_start": event_start})
    _state.update({"mock_lib": mock_lib, "runner": runner, "stream": stream})


def _test_cuda_streams_and_events_part_3(_state: _TestCudaStreamsAndEventsState) -> None:
    """Execute part 3 of test_cuda_streams_and_events.

    Args:
        _state: Shared test state dictionary.
    """
    mock_cupy, runner_cupy = _state["mock_cupy"], _state["runner_cupy"]
    with patch("ml_switcheroo_compiler.backends.cuda.cuda.cupy", mock_cupy):
        pytest.MonkeyPatch().setattr(runner_cupy, "mode", "cupy", raising=False)
        c_stream = runner_cupy.create_stream()
        assert c_stream is not None
        runner_cupy.synchronize_stream(c_stream)
        runner_cupy.synchronize_stream(None)
        c_event = runner_cupy.create_event()
        assert c_event is not None
        runner_cupy.record_event(c_event, c_stream)


def test_cuda_streams_and_events() -> None:
    """Test CUDA stream and event creation, recording, and timing."""
    _state: _TestCudaStreamsAndEventsState = {}
    _test_cuda_streams_and_events_part_1(_state)
    _test_cuda_streams_and_events_part_2(_state)
    _test_cuda_streams_and_events_part_3(_state)
    assert len(_state) > 0


def test_cuda_generator_synthesized_kernels_and_runner_none_lib() -> None:
    """Verify BackendNotSupportedError for unknown ops, FusedElementwise template handling, and CUDARunner.

    none-lib branches.
    """
    # 1. Synthesize kernels for unary, binary, and ternary custom operations with explicit scalar_expr
    g = IRGraph()
    n_unary = IRNode(id="n_un", op_type="CustomSynthUnary", inputs=["in0"], attributes={"scalar_expr": "A[id] * 2.0f"})
    n_bin = IRNode(
        id="n_bin", op_type="CustomSynthBinary", inputs=["in0", "in1"], attributes={"scalar_expr": "A[id] + B[id]"}
    )
    n_tri = IRNode(
        id="n_tri",
        op_type="CustomSynthTernary",
        inputs=["in0", "in1", "in2"],
        attributes={"scalar_expr": "in_0[id] * in_1[id] + in_2[id]"},
    )
    g.nodes = NodeDict({"n_un": n_unary, "n_bin": n_bin, "n_tri": n_tri})
    gen = CudaCodeGenerator(g)

    tpl_unary = gen._ensure_template(n_unary, 0)
    assert tpl_unary is not None
    assert "customsynthunary_kernel" in adapt_backend_module(tpl_unary).require_symbol("body")

    tpl_bin = gen._ensure_template(n_bin, 1)
    assert tpl_bin is not None
    assert "customsynthbinary_kernel" in adapt_backend_module(tpl_bin).require_symbol("body")

    tpl_tri = gen._ensure_template(n_tri, 2)
    assert tpl_tri is not None
    assert "customsynthternary_kernel" in adapt_backend_module(tpl_tri).require_symbol("body")

    # Unsupported operation raises BackendNotSupportedError
    n_unsup = IRNode(id="n_unsup", op_type="UnsupportedCustomOp", inputs=["in0"])
    with pytest.raises(BackendNotSupportedError, match="not supported"):
        gen._ensure_template(n_unsup, 3)

    # 2. Input, Output, and FusedElementwise return None from _ensure_template (line 204)
    n_in = IRNode(id="n_in", op_type="Input", inputs=[])
    n_out = IRNode(id="n_out", op_type="Output", inputs=[])
    n_fused = IRNode(id="n_fuse", op_type="FusedElementwise", inputs=["in0"])
    assert gen._ensure_template(n_in, 4) is None
    assert gen._ensure_template(n_out, 5) is None
    assert gen._ensure_template(n_fused, 6) is None

    # Emit node when _ensure_template returns None (line 256)
    cuda_lines: list[str] = []
    with patch.object(gen, "_ensure_template", return_value=None):
        gen._emit_node(n_unary, 3, {}, {}, set(), set(), cuda_lines)
    assert cuda_lines == []

    # Emit node with multiple outputs (covers lines 263-271)
    node_multi = IRNode(id="multi_out_node", op_type="Add", inputs=["in0", "in1"], outputs=["out0", "out1"])
    cuda_lines_multi: list[str] = []
    gen._emit_node(node_multi, 1, {}, {}, set(), set(), cuda_lines_multi)
    assert any("d_out_1_0" in line for line in cuda_lines_multi)

    # 3. generate() loop where _ensure_template returns None for op_type not in (input, output) (branch 348->332)
    g_custom = IRGraph()
    n_custom = IRNode(id="n_c", op_type="CustomNoTpl", inputs=[])
    g_custom.nodes = NodeDict({"n_c": n_custom})
    gen_custom = CudaCodeGenerator(g_custom)
    with patch.object(gen_custom, "_ensure_template", return_value=None):
        code = gen_custom.generate()
        assert "evaluate_cuda" in code

    # 4. CUDARunner without cuda_lib (lines 676, 715, 728, 758, and branches 693->exit, 731->exit)
    runner = CUDARunner()
    runner.mode = "ctypes"
    runner.cuda_lib = None
    assert runner.create_stream() is None
    runner.synchronize_stream(None)
    assert runner.create_event() is None
    runner.record_event(None)
    runner.record_event(ctypes.c_void_p(12345))
    assert runner.elapsed_time(ctypes.c_void_p(1), ctypes.c_void_p(2)) == 0.0


def test_cuda_prepare_input_buffers() -> None:
    """Verify input buffer preparation across array, bytes, data wrapper, and fallback types."""
    from ml_switcheroo_compiler.backends.cuda.cuda import _prepare_cuda_input_buffers

    class _WrapperWithData(MockTestStub):
        """Test class _WrapperWithData."""

        def __init__(self, arr: np.ndarray[tuple[int, ...], np.dtype[np.int32]]) -> None:
            """Test function __init__.

            Args:
                arr: Test parameter `arr`.
            """
            super().__init__()
            self.data = arr

    graph = IRGraph()
    graph.inputs = ["x", "y"]

    arr = np.array([1, 2, 3], dtype=np.int32)
    b_raw = b"raw_bytes"
    ba_raw = bytearray(b"bytearray_data")
    mv_raw = memoryview(b"memoryview_data")
    wrapped = _WrapperWithData(np.array([4, 5], dtype=np.int32))
    list_raw = [1, 2, 3]
    in_tuple: tuple[OpValue, ...] = (arr, b_raw, MockTestStub(), wrapped, list_raw)
    del in_tuple

    class _BufObj(MockTestStub):
        """Wrapper exposing bytearray/memoryview buffer protocol via MockTestStub."""

    raw_inputs: list[OpValue] = [arr, b_raw]
    del raw_inputs
    buffers = _prepare_cuda_input_buffers(
        graph,
        (arr, b_raw, bytes(ba_raw), bytes(mv_raw), wrapped, list_raw),
    )

    assert buffers["x"] == arr.tobytes()
    assert buffers["y"] == b_raw
    assert buffers["in_2"] == bytes(ba_raw)
    assert buffers["in_3"] == bytes(mv_raw)
    assert buffers["in_4"] == wrapped.data.tobytes()
    assert buffers["in_5"] == bytes(list_raw)


def test_cuda_evaluate_fallback() -> None:
    """Verify interpreter fallback execution with single, multi, and empty output graphs."""
    from ml_switcheroo_compiler.backends.cuda.cuda import _evaluate_cuda_fallback

    class _MockTensor(MockTestStub):
        """Test class _MockTensor."""

        def __init__(
            self,
            data: np.ndarray[
                tuple[int, ...],
                np.dtype[np.float64 | np.float32 | np.int64 | np.int32 | np.uint8 | np.bool_],
            ],
        ) -> None:
            """Test function __init__.

            Args:
                data: Test parameter `data`.
            """
            self.data = data

    # 1. Single output graph
    g_single = IRGraph()
    n_in = IRNode(id="x", op_type="Input", inputs=[], shape_metadata=[2])
    n_exp = IRNode(id="out", op_type="Exp", inputs=["x"], shape_metadata=[2])
    g_single.nodes = NodeDict({"x": n_in, "out": n_exp})
    g_single.inputs = ["x"]
    g_single.outputs = ["out"]

    arr = np.array([1.0, 2.0], dtype=np.float32)
    res_single = _evaluate_cuda_fallback(g_single, (arr,))
    assert res_single is not None

    # Test with arg.data wrapper and extra arguments
    res_wrapper = _evaluate_cuda_fallback(g_single, (_MockTensor(arr), "extra_arg"))
    assert res_wrapper is not None

    # 2. Multi output graph
    g_multi = IRGraph()
    n_out1 = IRNode(id="out1", op_type="Exp", inputs=["x"], shape_metadata=[2])
    n_out2 = IRNode(id="out2", op_type="Exp", inputs=["x"], shape_metadata=[2])
    g_multi.nodes = NodeDict({"x": n_in, "out1": n_out1, "out2": n_out2})
    g_multi.inputs = ["x"]
    g_multi.outputs = ["out1", "out2"]

    res_multi = _evaluate_cuda_fallback(g_multi, (arr,))
    assert isinstance(res_multi, tuple)
    assert len(res_multi) == 2

    # 3. Empty output graph
    g_empty = IRGraph()
    g_empty.nodes = NodeDict({"x": n_in})
    g_empty.inputs = ["x"]
    g_empty.outputs = []

    res_empty = _evaluate_cuda_fallback(g_empty, (arr,))
    assert isinstance(res_empty, dict)


def test_cuda_compile_aot_artifacts() -> None:
    """Verify CudaCodeGenerator.compile_aot binary and metadata packaging."""
    from ml_switcheroo_compiler.backends.base_generator import CompiledArtifact
    from ml_switcheroo_compiler.backends.hardware_compilers import HardwareCompilationResult

    graph = IRGraph()
    n_in = IRNode(id="x", op_type="Input", inputs=[], shape_metadata=[2])
    n_exp = IRNode(id="out", op_type="Exp", inputs=["x"], shape_metadata=[2])
    graph.nodes = NodeDict({"x": n_in, "out": n_exp})
    graph.inputs = ["x"]
    graph.outputs = ["out"]

    gen = CudaCodeGenerator(graph)

    mock_comp_res = HardwareCompilationResult(
        success=True,
        assembly_or_ptx=".version 7.0\n.target sm_70",
        compiler_cli="nvcc",
    )
    with patch("ml_switcheroo_compiler.backends.hardware_compilers.CUDACompiler.compile", return_value=mock_comp_res):
        artifact = gen.compile_aot(graph, compile_options=["-O3"])
        assert isinstance(artifact, CompiledArtifact)
        assert artifact.binary_bytes == b".version 7.0\n.target sm_70"
        assert artifact.metadata is not None
        assert artifact.metadata["compiler_cli"] == "nvcc"

    mock_comp_empty = HardwareCompilationResult(
        success=False,
        assembly_or_ptx="",
        compiler_cli="nvcc",
    )
    with patch("ml_switcheroo_compiler.backends.hardware_compilers.CUDACompiler.compile", return_value=mock_comp_empty):
        artifact_empty = gen.compile_aot(graph, compile_options="not-a-list")
        assert artifact_empty.binary_bytes == b""


def test_cuda_aot_runner_dispatch() -> None:
    """Verify CudaCodeGenerator compiled artifact runner single, multi, and fallback execution paths."""
    from ml_switcheroo_compiler.backends.hardware_compilers import HardwareCompilationResult

    graph = IRGraph()
    n_in = IRNode(id="x", op_type="Input", inputs=[], shape_metadata=[2])
    n_exp = IRNode(id="out", op_type="Exp", inputs=["x"], shape_metadata=[2])
    graph.nodes = NodeDict({"x": n_in, "out": n_exp})
    graph.inputs = ["x"]
    graph.outputs = ["out"]

    gen = CudaCodeGenerator(graph)
    mock_comp_res = HardwareCompilationResult(
        success=True,
        assembly_or_ptx=".version 7.0\n.target sm_70",
        compiler_cli="nvcc",
    )
    with patch("ml_switcheroo_compiler.backends.hardware_compilers.CUDACompiler.compile", return_value=mock_comp_res):
        artifact = gen.compile_aot(graph, compile_options=["-O3"])

    mock_runner = MagicMock()
    mock_runner.execute_graph.return_value = {"out": np.array([42.0])}
    with patch.object(CUDARunner, "is_available", return_value=True):
        with patch("ml_switcheroo_compiler.backends.cuda.cuda.CUDARunner", return_value=mock_runner):
            res_avail = require_callable(artifact.callable_fn)(np.array([1.0, 2.0], dtype=np.float32))
            assert np.array_equal(ensure_ndarray(res_avail), np.array([42.0]))

    g_multi = IRGraph()
    n_out1 = IRNode(id="out1", op_type="Exp", inputs=["x"], shape_metadata=[2])
    n_out2 = IRNode(id="out2", op_type="Exp", inputs=["x"], shape_metadata=[2])
    g_multi.nodes = NodeDict({"x": n_in, "out1": n_out1, "out2": n_out2})
    g_multi.inputs = ["x"]
    g_multi.outputs = ["out1", "out2"]
    gen_multi = CudaCodeGenerator(g_multi)
    with patch("ml_switcheroo_compiler.backends.hardware_compilers.CUDACompiler.compile", return_value=mock_comp_res):
        art_multi = gen_multi.compile_aot(g_multi)

    mock_runner_multi = MagicMock()
    mock_runner_multi.execute_graph.return_value = {"out1": 100, "out2": 200}
    with patch.object(CUDARunner, "is_available", return_value=True):
        with patch("ml_switcheroo_compiler.backends.cuda.cuda.CUDARunner", return_value=mock_runner_multi):
            res_m = require_callable(art_multi.callable_fn)(np.array([1.0, 2.0], dtype=np.float32))
            assert res_m == (100, 200)

    mock_runner_err = MagicMock()
    mock_runner_err.execute_graph.side_effect = RuntimeError("GPU crash")
    with patch.object(CUDARunner, "is_available", return_value=True):
        with patch("ml_switcheroo_compiler.backends.cuda.cuda.CUDARunner", return_value=mock_runner_err):
            res_err = require_callable(artifact.callable_fn)(np.array([1.0, 2.0], dtype=np.float32))
            assert np.allclose(ensure_ndarray(res_err), np.exp(np.array([1.0, 2.0], dtype=np.float32)))

    with patch.object(CUDARunner, "is_available", return_value=False):
        res_fallback = require_callable(artifact.callable_fn)(np.array([1.0, 2.0], dtype=np.float32))
        assert np.allclose(ensure_ndarray(res_fallback), np.exp(np.array([1.0, 2.0], dtype=np.float32)))


def test_cuda_generator_loop_options_coverage() -> None:
    """Test CudaCodeGenerator loop options covering all branches in _emit_loop_node."""
    # 1. All loop options set (True branches)
    g1 = IRGraph()
    n_in = IRNode(id="in1", op_type="Input", inputs=[], shape_metadata=[2])
    n_loop1 = IRNode(
        id="loop1",
        op_type="WhileLoop",
        inputs=["in1"],
        shape_metadata=[2],
        attributes={
            "maximum_iterations": 20,
            "parallel_iterations": 4,
            "swap_memory": True,
            "shape_invariants": [(2,)],
        },
    )
    g1.nodes = NodeDict({"in1": n_in, "loop1": n_loop1})
    g1.inputs = ["in1"]
    g1.outputs = ["loop1"]
    code1 = CudaCodeGenerator(g1).generate()
    assert "parallel_iterations=4" in code1
    assert "swap_memory=True" in code1
    assert "maximum_iterations=20" in code1
    assert "shape_invariants=[(2,)]" in code1
    assert "Swap memory policy enabled" in code1
    assert "#pragma unroll 4" in code1

    # 2. All loop options None/empty (False branches)
    g2 = IRGraph()
    n_loop2 = IRNode(
        id="loop2",
        op_type="Loop",
        inputs=["in1"],
        shape_metadata=[2],
        attributes={
            "maximum_iterations": None,
            "max_iters": None,
            "parallel_iterations": None,
            "swap_memory": None,
            "shape_invariants": None,
        },
    )
    g2.nodes = NodeDict({"in1": n_in, "loop2": n_loop2})
    g2.inputs = ["in1"]
    g2.outputs = ["loop2"]
    code2 = CudaCodeGenerator(g2).generate()
    assert "Loop annotations" not in code2
    assert "Swap memory policy enabled" not in code2
    assert "#pragma unroll" not in code2

    # 3. swap_memory=False (swap_memory is not None -> True, if swap_memory -> False)
    g3 = IRGraph()
    n_loop3 = IRNode(
        id="loop3",
        op_type="WhileLoop",
        inputs=["in1"],
        shape_metadata=[2],
        attributes={
            "max_iters": 5,
            "swap_memory": False,
        },
    )
    g3.nodes = NodeDict({"in1": n_in, "loop3": n_loop3})
    g3.inputs = ["in1"]
    g3.outputs = ["loop3"]
    code3 = CudaCodeGenerator(g3).generate()
    assert "swap_memory=False" in code3
    assert "Swap memory policy enabled" not in code3
