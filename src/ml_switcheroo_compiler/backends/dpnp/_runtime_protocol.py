"""Snapshot-grounded static runtime protocols for the DPNP backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Mapping

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class DpnpRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `dpnp` (<= 20 members)."""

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


def _extract_dpnp_from_cand(
    cand: types.ModuleType | DpnpRuntimeProtocol | bool,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Extract static symbol bindings when `cand` satisfies `DpnpRuntimeProtocol`.

    Args:
        cand (types.ModuleType | DpnpRuntimeProtocol | bool): Candidate module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    if not isinstance(cand, bool) and isinstance(cand, DpnpRuntimeProtocol):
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


def extract_dpnp_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Extract static symbol bindings from a `dpnp` runtime module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    return _extract_dpnp_from_cand(mod)


register_module_binding_extractor("dpnp", extract_dpnp_module_bindings)
register_module_binding_extractor("dpnp.linalg", extract_dpnp_module_bindings)
register_module_binding_extractor("dpnp.fft", extract_dpnp_module_bindings)
register_module_binding_extractor("dpnp.random", extract_dpnp_module_bindings)

__all__ = ["DpnpRuntimeProtocol", "extract_dpnp_module_bindings"]
