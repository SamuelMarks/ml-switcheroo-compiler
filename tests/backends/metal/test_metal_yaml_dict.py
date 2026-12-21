"""Tests for test_metal_yaml_dict."""

from __future__ import annotations

import contextlib
import typing

import pytest

from tests.testing_utils import MockTestStub

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg


def test_metal_load_yaml_dict_string(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test function test_metal_load_yaml_dict_string.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    import os
    from unittest.mock import MagicMock, patch

    from ml_switcheroo_ir import IRGraph

    from ml_switcheroo_compiler.backends.metal.metal import MetalCodeGenerator

    def mock_isdir(path: BackendArg) -> BackendArg:
        """Test function mock_isdir.

        Args:
            path: Test parameter `path`.

        Returns:
            BackendArg: Computed output value from `mock_isdir`.
        """
        return True

    def mock_listdir(path: BackendArg) -> BackendArg:
        """Test function mock_listdir.

        Args:
            path: Test parameter `path`.

        Returns:
            BackendArg: Computed output value from `mock_listdir`.
        """
        return ["test.yaml"]

    mock_data = {"templates": {"op1": "string body", "op2": ["not", "string", "or", "dict_with_body"]}}

    with patch("builtins.open", new_callable=MagicMock) as mock_open_func:
        mock_open_func.return_value = contextlib.nullcontext("mock_file")
        with patch("ml_switcheroo_compiler._manifests.parse_structured_text", return_value=mock_data):
            monkeypatch.setattr(os.path, "isdir", mock_isdir)
            monkeypatch.setattr(os, "listdir", mock_listdir)

            graph = IRGraph()
            gen = MetalCodeGenerator(graph)
            assert gen.config.templates["op1"] == {"body": "string body"}
            assert gen.config.templates["op2"] == ["not", "string", "or", "dict_with_body"]


def test_metal_load_fallback_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test function test_metal_load_fallback_yaml.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    import os
    from unittest.mock import MagicMock, patch

    from ml_switcheroo_ir import IRGraph

    from ml_switcheroo_compiler.backends.metal.metal import MetalCodeGenerator

    def mock_isdir(path: BackendArg) -> BackendArg:
        """Test function mock_isdir.

        Args:
            path: Test parameter `path`.

        Returns:
            BackendArg: Computed output value from `mock_isdir`.
        """
        return False

    def mock_exists(path: BackendArg) -> BackendArg:
        """Test function mock_exists.

        Args:
            path: Test parameter `path`.

        Returns:
            BackendArg: Computed output value from `mock_exists`.
        """
        return True

    mock_data = {"templates": {"op3": {"body": "test"}}}

    with patch("builtins.open", new_callable=MagicMock) as mock_open_func:
        mock_open_func.return_value = contextlib.nullcontext("mock_file")
        with patch("ml_switcheroo_compiler._manifests.parse_structured_text", return_value=mock_data):
            monkeypatch.setattr(os.path, "isdir", mock_isdir)
            monkeypatch.setattr(os.path, "exists", mock_exists)

            graph = IRGraph()
            gen = MetalCodeGenerator(graph)
            assert gen.config.templates["op3"] == {"body": "test"}


def test_metal_runner_init_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test function test_metal_runner_init_coverage.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    from unittest.mock import MagicMock, patch

    from ml_switcheroo_compiler.backends.metal.metal import MetalRunner

    with patch("ctypes.util.find_library", side_effect=["objc_lib", None]):
        with patch("ctypes.cdll.LoadLibrary", return_value=MagicMock()):
            runner = MetalRunner()
            assert runner.objc is not None
            assert runner.metal is None

    with patch("ctypes.util.find_library", side_effect=[None, "metal_lib"]):
        with patch("ctypes.cdll.LoadLibrary", return_value=MagicMock()):
            runner = MetalRunner()
            assert runner.objc is None
            assert runner.metal is not None

    with patch("ctypes.util.find_library", side_effect=RuntimeError("mock")):
        runner = MetalRunner()
        assert runner.objc is None
        assert runner.metal is None


def test_metal_runner_compile_dispatch() -> None:
    """Test function test_metal_runner_compile_dispatch."""
    import sys
    from unittest.mock import MagicMock, patch

    from ml_switcheroo_compiler.backends.metal.metal import MetalRunner

    with patch.dict(sys.modules, {"Metal": None}):
        with patch("ctypes.util.find_library", side_effect=[None, "metal_lib"]):
            with patch("ctypes.cdll.LoadLibrary", return_value=MagicMock()):
                runner = MetalRunner()
                runner.compile_and_dispatch("code", "entry", [1, 1, 1])
                assert runner.allocate_buffer(100) is None
                runner.write_buffer(None, b"test")


def test_metal_runner_ctypes_real_buffer_allocation() -> None:
    """Test function test_metal_runner_ctypes_real_buffer_allocation."""
    from unittest.mock import MagicMock

    from ml_switcheroo_compiler.backends.metal.metal import MetalRunner

    mock_objc = MagicMock()
    mock_metal = MagicMock()
    mock_metal.MTLCreateSystemDefaultDevice.return_value = 0x1000
    mock_objc.objc_msgSend.return_value = 0x2000

    runner = MetalRunner()
    runner.objc = mock_objc
    runner.metal = mock_metal
    runner.device = 0x1000

    buf = runner.allocate_buffer(256)
    assert buf is not None and buf.value == 0x2000


def test_metal_runner_methods() -> None:
    """Test function test_metal_runner_methods."""
    from ml_switcheroo_compiler.backends.metal.metal import MetalRunner

    runner = MetalRunner()
    runner.device = None
    runner.metal = None
    assert runner.allocate_buffer(100) is None
    assert runner.read_buffer(None, 4) == b""


class _AsBufContents(MockTestStub):
    """Stub contents object exposing ``as_buffer``."""

    def __init__(self, raw_mem: bytearray) -> None:
        """Initialize backing buffer reference.

        Args:
            raw_mem (bytearray): Backing mutable byte buffer.
        """
        super().__init__()
        self._raw_mem = raw_mem

    def as_buffer(self, size: int) -> bytearray:
        """Return writable bytearray view of length ``size``.

        Args:
            size (int): Requested byte length.

        Returns:
            bytearray: Backing mutable byte slice.
        """
        return self._raw_mem[:size] if size <= len(self._raw_mem) else bytearray(size)


class _BufStub(MockTestStub):
    """Stub Metal buffer returning ``_AsBufContents``."""

    def __init__(self, raw_mem: bytearray) -> None:
        """Initialize buffer stub.

        Args:
            raw_mem (bytearray): Backing mutable byte buffer.
        """
        super().__init__()
        self._raw_mem = raw_mem

    def contents(self) -> _AsBufContents:
        """Return buffer contents handle.

        Returns:
            _AsBufContents: Contents wrapper.
        """
        return _AsBufContents(self._raw_mem)


class _EncoderStub(MockTestStub):
    """Stub Metal compute command encoder."""

    def setComputePipelineState_(self, state: BackendArg) -> None:
        """Bind pipeline state.

        Args:
            state (BackendArg): Pipeline state.
        """
        _ = state

    def setBuffer_offset_atIndex_(self, buf: BackendArg, off: int, idx: int) -> None:
        """Bind buffer slot.

        Args:
            buf (BackendArg): Buffer object.
            off (int): Byte offset.
            idx (int): Slot index.
        """
        _ = (buf, off, idx)

    def dispatchThreads_threadsPerThreadgroup_(self, grid: BackendArg, tg: BackendArg) -> None:
        """Dispatch compute grid.

        Args:
            grid (BackendArg): Grid size.
            tg (BackendArg): Threadgroup size.
        """
        _ = (grid, tg)

    def endEncoding(self) -> None:
        """Finish encoding."""


class _CmdBufStub(MockTestStub):
    """Stub Metal command buffer."""

    def computeCommandEncoder(self) -> _EncoderStub:
        """Create compute encoder.

        Returns:
            _EncoderStub: Compute encoder stub.
        """
        return _EncoderStub()

    def commit(self) -> None:
        """Commit command buffer."""

    def waitUntilCompleted(self) -> None:
        """Wait for completion."""


class _QueueStub(MockTestStub):
    """Stub Metal command queue."""

    def commandBuffer(self) -> _CmdBufStub:
        """Create command buffer.

        Returns:
            _CmdBufStub: Command buffer stub.
        """
        return _CmdBufStub()


class _PipelineStub(MockTestStub):
    """Stub Metal compute pipeline state."""

    def threadExecutionWidth(self) -> int:
        """Return SIMD execution width.

        Returns:
            int: SIMD width.
        """
        return 32


class _LibraryStub(MockTestStub):
    """Stub Metal shader library."""

    def newFunctionWithName_(self, name: str) -> str:
        """Lookup shader function by name.

        Args:
            name (str): Entry point name.

        Returns:
            str: Function token.
        """
        return name


class _DeviceStub(MockTestStub):
    """Concrete non-mock Metal device stub."""

    def __init__(self, raw_mem: bytearray) -> None:
        """Initialize Metal device stub.

        Args:
            raw_mem (bytearray): Backing mutable byte buffer.
        """
        super().__init__()
        self._raw_mem = raw_mem

    def newBufferWithLength_options_(self, size: int, opts: int) -> _BufStub:
        """Allocate length buffer.

        Args:
            size (int): Buffer byte size.
            opts (int): Resource storage mode.

        Returns:
            _BufStub: Allocated buffer stub.
        """
        _ = (size, opts)
        return _BufStub(self._raw_mem)

    def newBufferWithBytes_length_options_(self, src: BackendArg, size: int, opts: int) -> _BufStub:
        """Allocate initialized buffer.

        Args:
            src (BackendArg): Source payload.
            size (int): Byte length.
            opts (int): Storage mode.

        Returns:
            _BufStub: Allocated buffer stub.
        """
        _ = (src, size, opts)
        return _BufStub(self._raw_mem)

    def newLibraryWithSource_options_error_(
        self, src: str, opts: BackendArg, err: BackendArg
    ) -> tuple[_LibraryStub, None]:
        """Compile shader source.

        Args:
            src (str): MSL source string.
            opts (BackendArg): Compile options.
            err (BackendArg): Error pointer placeholder.

        Returns:
            tuple[_LibraryStub, None]: Compiled library stub and ``None`` error.
        """
        _ = (src, opts, err)
        return (_LibraryStub(), None)

    def newComputePipelineStateWithFunction_error_(self, fn: BackendArg, err: BackendArg) -> tuple[_PipelineStub, None]:
        """Create compute pipeline state.

        Args:
            fn (BackendArg): Kernel function token.
            err (BackendArg): Error pointer placeholder.

        Returns:
            tuple[_PipelineStub, None]: Pipeline stub and ``None`` error.
        """
        _ = (fn, err)
        return (_PipelineStub(), None)

    def newCommandQueue(self) -> _QueueStub:
        """Create command queue.

        Returns:
            _QueueStub: Command queue stub.
        """
        return _QueueStub()


def _make_metal_device_stub(raw_mem: bytearray) -> BackendArg:
    """Build a non-mock Metal device stub whose buffers expose ``as_buffer``.

    Args:
        raw_mem (bytearray): Backing mutable byte buffer returned by ``as_buffer``.

    Returns:
        BackendArg: Instantiated Metal device stub.
    """
    return _DeviceStub(raw_mem)


def test_metal_aot_and_as_buffer_branches() -> None:
    """Cover Metal AOT runner fallbacks and PyObjC ``as_buffer`` buffer paths."""
    import struct
    import sys
    from unittest.mock import MagicMock, patch

    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.base_generator import CompiledArtifact
    from ml_switcheroo_compiler.backends.eager_registry import require_callable
    from ml_switcheroo_compiler.backends.metal.metal import MetalCodeGenerator, MetalRunner

    g1 = IRGraph(
        inputs=["x"],
        outputs=["y"],
        nodes=[
            IRNode("x", "Input", inputs=[], shape_metadata=(1,)),
            IRNode("y", "Relu", inputs=["x"], shape_metadata=(1,)),
        ],
    )
    g2 = IRGraph(
        inputs=["x"],
        outputs=["y", "z"],
        nodes=[
            IRNode("x", "Input", inputs=[], shape_metadata=(1,)),
            IRNode("y", "Relu", inputs=["x"], shape_metadata=(1,)),
            IRNode("z", "Relu", inputs=["x"], shape_metadata=(1,)),
        ],
    )
    g0 = IRGraph(inputs=["x"], outputs=[], nodes=[IRNode("x", "Input", inputs=[], shape_metadata=(1,))])

    fake_runner = MagicMock()
    fake_runner.device = MagicMock()
    fake_runner.execute_graph.return_value = {}

    with (
        patch.object(MetalRunner, "is_available", return_value=True),
        patch("ml_switcheroo_compiler.backends.metal.metal.MetalRunner", return_value=fake_runner),
        patch("ml_switcheroo_compiler.backends.metal.metal._evaluate_metal_fallback", return_value=[9.0]),
    ):
        for g_case in (g1, g2, g0):
            art = MetalCodeGenerator(g_case)._compile_aot_impl(g_case)
            assert isinstance(art, CompiledArtifact)
            assert require_callable(art.callable_fn)([1.0]) == [9.0]

    raw_mem = bytearray(struct.pack("<f", 3.5))
    fake_metal_mod = MagicMock()
    fake_metal_mod.MTLResourceStorageModeShared = 0
    fake_metal_mod.MTLCreateSystemDefaultDevice.side_effect = lambda: _make_metal_device_stub(raw_mem)

    runner = MetalRunner()
    runner.device = _make_metal_device_stub(raw_mem)
    assert runner.allocate_buffer(4) is not None

    with (
        patch.dict(sys.modules, {"Metal": fake_metal_mod}),
        patch.object(MetalRunner, "is_available", return_value=True),
    ):
        runner.device = _make_metal_device_stub(raw_mem)
        assert runner.execute_kernel("kernel [[buffer(2)]]", "k_main", [1.0]) == [3.5]

        runner.device = _make_metal_device_stub(raw_mem)
        g_out = runner.execute_graph(g1, {"x": [1.0]})
        assert "y" in g_out and len(g_out["y"]) == 4

        runner.device = _make_metal_device_stub(raw_mem)
        assert runner._execute_metal_reduction_passes([1.0], fallback=0.0) == 3.5
