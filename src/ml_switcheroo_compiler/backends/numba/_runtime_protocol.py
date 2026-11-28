"""Snapshot-grounded static runtime protocols and symbol tables for the Numba backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import numba as _rt_mod_0
import numba.core as _rt_mod_1
import numba.core.errors as _rt_mod_2

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class NumbaRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `numba` (<= 20 members)."""

    bool_: BackendOperand
    complex128: BackendOperand
    complex64: BackendOperand
    config: BackendOperand
    core: BackendOperand
    double: BackendOperand
    experimental: BackendOperand
    float32: BackendOperand
    float64: BackendOperand
    i1: BackendOperand
    i8: BackendOperand
    int16: BackendOperand
    int32: BackendOperand
    int64: BackendOperand
    int8: BackendOperand
    jit: BackendOperand
    numba: BackendOperand
    types: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numba`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "b1": _rt_mod_0.b1,
        "bool_": _rt_mod_0.bool_,
        "boolean": _rt_mod_0.boolean,
        "byte": _rt_mod_0.byte,
        "char": _rt_mod_0.char,
        "complex128": _rt_mod_0.complex128,
        "complex64": _rt_mod_0.complex64,
        "config": _rt_mod_0.config,
        "core": _rt_mod_0.core,
        "double": _rt_mod_0.double,
        "errors": _rt_mod_0.errors,
        "experimental": _rt_mod_0.experimental,
        "extending": _rt_mod_0.extending,
        "float32": _rt_mod_0.float32,
        "float64": _rt_mod_0.float64,
        "from_dtype": _rt_mod_0.from_dtype,
        "i1": _rt_mod_0.i1,
        "i8": _rt_mod_0.i8,
        "int16": _rt_mod_0.int16,
        "int32": _rt_mod_0.int32,
        "int64": _rt_mod_0.int64,
        "int8": _rt_mod_0.int8,
        "int_": _rt_mod_0.int_,
        "intc": _rt_mod_0.intc,
        "intp": _rt_mod_0.intp,
        "jit": _rt_mod_0.jit,
        "longlong": _rt_mod_0.longlong,
        "none": _rt_mod_0.none,
        "np": _rt_mod_0.np,
        "numba": _rt_mod_0.numba,
        "optional": _rt_mod_0.optional,
        "platform": _rt_mod_0.platform,
        "short": _rt_mod_0.short,
        "size_t": _rt_mod_0.size_t,
        "test": _rt_mod_0.test,
        "typed": _rt_mod_0.typed,
        "types": _rt_mod_0.types,
        "uint": _rt_mod_0.uint,
        "uint16": _rt_mod_0.uint16,
        "uint32": _rt_mod_0.uint32,
        "uint64": _rt_mod_0.uint64,
        "uint8": _rt_mod_0.uint8,
        "uintc": _rt_mod_0.uintc,
        "uintp": _rt_mod_0.uintp,
        "ulonglong": _rt_mod_0.ulonglong,
        "ushort": _rt_mod_0.ushort,
        "vectorize": _rt_mod_0.vectorize,
        "void": _rt_mod_0.void,
        "warnings": _rt_mod_0.warnings,
    }


def _build_table_1() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numba.core`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "analysis": _rt_mod_1.analysis,
        "base": _rt_mod_1.base,
        "bytecode": _rt_mod_1.bytecode,
        "caching": _rt_mod_1.caching,
        "compiler": _rt_mod_1.compiler,
        "config": _rt_mod_1.config,
        "consts": _rt_mod_1.consts,
        "cpu": _rt_mod_1.cpu,
        "dispatcher": _rt_mod_1.dispatcher,
        "errors": _rt_mod_1.errors,
        "event": _rt_mod_1.event,
        "extending": _rt_mod_1.extending,
        "intrinsics": _rt_mod_1.intrinsics,
        "ir": _rt_mod_1.ir,
        "options": _rt_mod_1.options,
        "registry": _rt_mod_1.registry,
        "runtime": _rt_mod_1.runtime,
        "serialize": _rt_mod_1.serialize,
        "tracing": _rt_mod_1.tracing,
        "transforms": _rt_mod_1.transforms,
        "types": _rt_mod_1.types,
        "typing": _rt_mod_1.typing,
        "unsafe": _rt_mod_1.unsafe,
        "utils": _rt_mod_1.utils,
    }


def _build_table_2() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numba.core.errors`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "CompilerError": _rt_mod_2.CompilerError,
        "InternalError": _rt_mod_2.InternalError,
        "LoweringError": _rt_mod_2.LoweringError,
        "NumbaError": _rt_mod_2.NumbaError,
        "NumbaRuntimeError": _rt_mod_2.NumbaRuntimeError,
        "NumbaTypeError": _rt_mod_2.NumbaTypeError,
        "NumbaValueError": _rt_mod_2.NumbaValueError,
        "NumbaWarning": _rt_mod_2.NumbaWarning,
        "TypingError": _rt_mod_2.TypingError,
        "UnsupportedError": _rt_mod_2.UnsupportedError,
    }


_TABLE_BUILDERS: dict[int, Callable[[], dict[str, BackendOperand | types.ModuleType]]] = {
    id(_rt_mod_0): _build_table_0,
    id(_rt_mod_1): _build_table_1,
    id(_rt_mod_2): _build_table_2,
}


def extract_numba_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `numba` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("numba", extract_numba_module_bindings)
register_module_binding_extractor("numba.core", extract_numba_module_bindings)
register_module_binding_extractor("numba.core.errors", extract_numba_module_bindings)

__all__ = ["NumbaRuntimeProtocol", "extract_numba_module_bindings"]
