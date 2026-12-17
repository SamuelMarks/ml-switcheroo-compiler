"""Native C++17 shared-library compiler and ctypes loader for LLVMCPPRunner."""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import typing
from collections.abc import Sequence

from ml_switcheroo_ir import is_non_bool_int

from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    EagerCallableProtocol,
    EagerTensorProtocol,
)
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module
from ml_switcheroo_compiler.core.shape import VariadicCallableProtocol
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig


@typing.runtime_checkable
class _FlatListBufferProto(typing.Protocol):
    """Protocol for pure-Python tensor buffers exposing ``.to_flat_list()``."""

    def to_flat_list(self) -> list[int | float]:
        """Return flattened numeric values.

        Returns:
            list[int | float]: Flattened numeric values.
        """
        ...


@typing.runtime_checkable
class _ToListBufferProto(typing.Protocol):
    """Protocol for dense array buffers exposing ``.tolist()``."""

    def tolist(self) -> BackendArg:
        """Return nested Python list or scalar representation.

        Returns:
            BackendArg: Python scalar or nested list representation.
        """
        ...


_BufferArgT = typing.TypeVar("_BufferArgT")


def _is_tensor_buffer_arg(arg: _BufferArgT) -> bool:
    """Return ``True`` when ``arg`` is a high-level ``Tensor``, array buffer, or numeric sequence.

    Args:
        arg (_BufferArgT): Positional argument supplied to a compiled C++ executable.

    Returns:
        bool: ``True`` when ``arg`` should be marshaled through ``ctypes.c_float`` buffers.
    """
    if arg is None or isinstance(arg, (ctypes._SimpleCData, ctypes.Array, ctypes._Pointer, str, bytes, bytearray)):
        return False
    return isinstance(arg, (Tensor, _FlatListBufferProto, _ToListBufferProto, Sequence))


def _flatten_arg_to_c_floats(arg: _BufferArgT) -> list[float]:
    """Extract row-major ``float`` values from a ``Tensor``, array, scalar, or nested sequence.

    Args:
        arg (_BufferArgT): High-level tensor, array, or Python sequence input.

    Returns:
        list[float]: Row-major float values.
    """
    if isinstance(arg, Tensor):
        return _flatten_arg_to_c_floats(arg.data)
    if isinstance(arg, _FlatListBufferProto):
        return [float(v) for v in arg.to_flat_list()]
    if isinstance(arg, _ToListBufferProto):
        return _flatten_arg_to_c_floats(arg.tolist())
    if isinstance(arg, (int, float, bool)):
        return [float(arg)]
    if isinstance(arg, Sequence) and not isinstance(arg, (str, bytes, bytearray)):
        acc: list[float] = []
        for item in arg:
            acc.extend(_flatten_arg_to_c_floats(item))
        return acc
    return [0.0]


def _nest_c_floats(flat_vals: Sequence[float], shape: tuple[int, ...]) -> BackendArg:
    """Reshape a flat C++ output float buffer into a nested Python list (or scalar for ``()``).

    Args:
        flat_vals (Sequence[float]): Flat ``c_float`` readback values.
        shape (tuple[int, ...]): Target output shape tuple.

    Returns:
        BackendArg: Scalar ``float`` for ``()`` or nested ``list[float]``.
    """
    if len(shape) == 0:
        return float(flat_vals[0]) if flat_vals else 0.0
    if len(shape) == 1:
        return [float(v) for v in flat_vals[: shape[0]]]
    head = shape[0]
    tail = shape[1:]
    stride = 1
    for dim in tail:
        stride *= dim
    return [_nest_c_floats(flat_vals[idx * stride : (idx + 1) * stride], tail) for idx in range(head)]


def _parse_output_shapes_kwarg(raw_shapes: BackendArg) -> tuple[tuple[int, ...], ...]:
    """Normalize ``output_shapes`` keyword argument into concrete integer shape tuples.

    Args:
        raw_shapes (BackendArg): Sequence of output shape tuples or ``None``.

    Returns:
        tuple[tuple[int, ...], ...]: Normalized output shapes (defaults to ``((1,),)``).
    """
    if isinstance(raw_shapes, Sequence) and not isinstance(raw_shapes, (str, bytes)):
        parsed: list[tuple[int, ...]] = []
        for item in raw_shapes:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                parsed.append(tuple(int(d) for d in item if is_non_bool_int(d)))
        if parsed:
            return tuple(parsed)
    return ((1,),)


def _execute_tensor_buffers_on_cdll(
    compute_func: EagerCallableProtocol | EagerTensorProtocol | ctypes._NamedFuncPointer,
    args: Sequence[BackendArg],
    output_shapes: tuple[tuple[int, ...], ...],
) -> Tensor | tuple[Tensor, ...]:
    """Allocate ``ctypes.c_float`` input/output blocks, invoke ``compute_func``, and wrap ``Tensor`` outputs.

    Args:
        compute_func (EagerCallableProtocol | EagerTensorProtocol | ctypes._NamedFuncPointer): Native entry symbol.
        args (Sequence[BackendArg]): High-level ``Tensor`` or numeric inputs.
        output_shapes (tuple[tuple[int, ...], ...]): Concrete shapes for each graph output.

    Returns:
        Tensor | tuple[Tensor, ...]: Materialized output ``Tensor`` or tuple of ``Tensor``s.
    """
    from ml_switcheroo_compiler.backends.registry import get_active_backend

    float_ptr_type = ctypes.POINTER(ctypes.c_float)
    in_arrays: list[ctypes.Array[ctypes.c_float]] = []
    for arg in args:
        vals = _flatten_arg_to_c_floats(arg)
        buf_type = ctypes.c_float * max(len(vals), 1)
        in_arrays.append(buf_type(*(vals or [0.0])))
    in_ptrs = [ctypes.pointer(ctypes.c_float.from_buffer(arr)) for arr in in_arrays]
    c_in_block = (float_ptr_type * max(len(in_ptrs), 1))(*in_ptrs)

    out_arrays: list[tuple[ctypes.Array[ctypes.c_float], int, tuple[int, ...]]] = []
    out_ptrs: list[ctypes._Pointer[ctypes.c_float]] = []
    for shp in output_shapes:
        elems = 1
        for dim in shp:
            elems *= dim
        out_buf = (ctypes.c_float * max(elems, 1))(*([0.0] * max(elems, 1)))
        out_arrays.append((out_buf, elems, shp))
        out_ptrs.append(ctypes.pointer(ctypes.c_float.from_buffer(out_buf)))
    c_out_block = (float_ptr_type * max(len(out_ptrs), 1))(*out_ptrs)

    compute_func(c_in_block, c_out_block, None)

    active_gen = get_active_backend()
    built_tensors: list[Tensor] = []
    for out_buf, elems, shp in out_arrays:
        out_floats = [float(out_buf[i]) for i in range(elems)]
        nested = _nest_c_floats(out_floats, shp)
        backend_buf = active_gen.array(nested, "float32")
        built_tensors.append(Tensor(backend_buf, TensorConfig(shape=shp, dtype="float32", device="cpu")))
    return built_tensors[0] if len(built_tensors) == 1 else tuple(built_tensors)


def _build_cdll_executable(
    compute_func: EagerCallableProtocol | EagerTensorProtocol | ctypes._NamedFuncPointer,
) -> VariadicCallableProtocol:
    """Wrap ``compute_func`` into an executable accepting raw ``ctypes`` pointers or ``Tensor`` buffers.

    Args:
        compute_func (EagerCallableProtocol | EagerTensorProtocol | ctypes._NamedFuncPointer): Native entry symbol.

    Returns:
        VariadicCallableProtocol: Callable wrapper for ``CompiledArtifact``.
    """

    def executable(*args: BackendArg, **kwargs: BackendArg) -> BackendArg:
        """Execute the compiled C++ graph with raw ``ctypes`` pointers or ``Tensor`` buffers.

        Args:
            *args (BackendArg): Raw ``(c_inputs, c_outputs, c_shapes)`` pointers or ``Tensor`` inputs.
            **kwargs (BackendArg): Optional ``output_shapes`` sequence when passing ``Tensor`` inputs.

        Returns:
            BackendArg: ``'Execution successful'`` for raw pointer calls, or ``Tensor``/``tuple[Tensor, ...]``.
        """
        if len(args) >= 1 and _is_tensor_buffer_arg(args[0]):
            out_shapes = _parse_output_shapes_kwarg(kwargs.get("output_shapes"))
            return _execute_tensor_buffers_on_cdll(compute_func, args, out_shapes)
        c_a0 = args[0] if len(args) >= 1 else None
        c_a1 = args[1] if len(args) >= 2 else None
        c_a2 = args[2] if len(args) >= 3 else None
        compute_func(c_a0, c_a1, c_a2)
        return "Execution successful"

    return executable


@typing.runtime_checkable
class _ComputeGraphCDLLProto(typing.Protocol):
    """Protocol for ctypes shared libraries exposing `compute_graph`."""

    @property
    def compute_graph(self) -> EagerCallableProtocol:
        """Return `compute_graph` entry point symbol.

        Returns:
            EagerCallableProtocol: Native C entry point callable.
        """
        ...


class LLVMCPPRunner:
    """Standalone execution runner compiling C++17 code via clang++/g++ and loading via ctypes."""

    def __init__(self, compiler: str | None = None) -> None:
        """Initialize LLVMCPPRunner with preferred compiler.

        Args:
            compiler (str | None): Path or executable name for C++ compiler.
        """
        import shutil

        if compiler:
            self.compiler: str = compiler
        elif shutil.which("clang++"):
            self.compiler = "clang++"
        elif shutil.which("g++"):
            self.compiler = "g++"
        else:
            self.compiler = "clang++"

    def compile_and_load(self, code: str, entry_point: str = "compute_graph") -> VariadicCallableProtocol:
        """Compile C++17 source code into a shared library and load via ctypes.

        Args:
            code (str): The C++ source code.
            entry_point (str): The exported C symbol name.

        Returns:
            VariadicCallableProtocol: Executable callable wrapper.

        Raises:
            RuntimeError: If compilation or library loading fails.
        """
        import shutil

        import ml_switcheroo_compiler.backends.llvm_cpp.generator as _cpp_mod

        temp_dir: str = _cpp_mod.tempfile.mkdtemp()
        src_file: str = _cpp_mod.os.path.join(temp_dir, "graph.cpp")
        lib_ext: str = (
            ".dylib" if _cpp_mod.os.name == "posix" and "darwin" in _cpp_mod.os.uname().sysname.lower() else ".so"
        )
        lib_file: str = _cpp_mod.os.path.join(temp_dir, f"graph{lib_ext}")

        with open(src_file, "w") as f:
            f.write(code)

        compile_cmd: list[str] = [self.compiler, "-std=c++17", "-O3", "-shared", "-fPIC", src_file, "-o", lib_file]
        try:
            _cpp_mod.subprocess.run(compile_cmd, check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raw_err = e.stderr if isinstance(e, subprocess.CalledProcessError) else None
            err_out = raw_err.decode() if isinstance(raw_err, bytes) else (str(raw_err) if raw_err else str(e))
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise RuntimeError(f"Compilation failed: {err_out}") from e

        try:
            lib: ctypes.CDLL = _cpp_mod.ctypes.CDLL(lib_file)
            if entry_point == "compute_graph" and isinstance(lib, _ComputeGraphCDLLProto):
                compute_func: EagerCallableProtocol | EagerTensorProtocol | ctypes._NamedFuncPointer = lib.compute_graph
            elif adapt_backend_module(lib).has_symbol(entry_point):
                compute_func = adapt_backend_module(lib).require_symbol(entry_point)
            else:
                try:
                    compute_func = lib[entry_point]
                except (AttributeError, KeyError, TypeError) as sym_err:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    raise RuntimeError(
                        f"Function '{entry_point}' not found in compiled library. "
                        'Ensure it is exported with extern "C".'
                    ) from sym_err
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError) as e:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise RuntimeError(f"Compilation or load failed: {e}") from e

        return _build_cdll_executable(compute_func)


__all__ = ["LLVMCPPRunner", "os", "subprocess", "tempfile"]
