"""Snapshot-grounded static runtime protocols for the CuPy backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Mapping

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class CupyRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `cupy` (<= 20 members)."""

    abs: BackendOperand
    add: BackendOperand
    array: BackendOperand
    asarray: BackendOperand
    cos: BackendOperand
    divide: BackendOperand
    empty: BackendOperand
    exp: BackendOperand
    log: BackendOperand
    matmul: BackendOperand
    mean: BackendOperand
    multiply: BackendOperand
    ones: BackendOperand
    reshape: BackendOperand
    sin: BackendOperand
    sqrt: BackendOperand
    subtract: BackendOperand
    sum: BackendOperand
    transpose: BackendOperand
    zeros: BackendOperand


def _extract_cupy_from_cand(
    cand: types.ModuleType | CupyRuntimeProtocol | bool,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Extract static symbol bindings when `cand` satisfies `CupyRuntimeProtocol`.

    Args:
        cand (types.ModuleType | CupyRuntimeProtocol | bool): Candidate module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    if not isinstance(cand, bool) and isinstance(cand, CupyRuntimeProtocol):
        return {
            "abs": cand.abs,
            "add": cand.add,
            "array": cand.array,
            "asarray": cand.asarray,
            "cos": cand.cos,
            "divide": cand.divide,
            "empty": cand.empty,
            "exp": cand.exp,
            "log": cand.log,
            "matmul": cand.matmul,
            "mean": cand.mean,
            "multiply": cand.multiply,
            "ones": cand.ones,
            "reshape": cand.reshape,
            "sin": cand.sin,
            "sqrt": cand.sqrt,
            "subtract": cand.subtract,
            "sum": cand.sum,
            "transpose": cand.transpose,
            "zeros": cand.zeros,
        }
    return {}


def extract_cupy_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Extract static symbol bindings from a `cupy` runtime module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    return _extract_cupy_from_cand(mod)


register_module_binding_extractor("cupy", extract_cupy_module_bindings)
register_module_binding_extractor("cupy.linalg", extract_cupy_module_bindings)
register_module_binding_extractor("cupy.fft", extract_cupy_module_bindings)
register_module_binding_extractor("cupy.random", extract_cupy_module_bindings)
register_module_binding_extractor("cupy.cuda", extract_cupy_module_bindings)

__all__ = ["CupyRuntimeProtocol", "extract_cupy_module_bindings"]
