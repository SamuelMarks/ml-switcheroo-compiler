"""Snapshot-grounded static runtime protocols and symbol tables for the Sparse COO backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import sparse as _rt_mod_0

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class SparseRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `sparse` (<= 20 members)."""

    abs: BackendOperand
    acos: BackendOperand
    acosh: BackendOperand
    add: BackendOperand
    all: BackendOperand
    any: BackendOperand
    argmax: BackendOperand
    argmin: BackendOperand
    argwhere: BackendOperand
    asarray: BackendOperand
    asin: BackendOperand
    asinh: BackendOperand
    asnumpy: BackendOperand
    astype: BackendOperand
    atan: BackendOperand
    atan2: BackendOperand
    atanh: BackendOperand
    bitwise_and: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `sparse`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "COO": _rt_mod_0.COO,
        "abs": _rt_mod_0.abs,
        "acos": _rt_mod_0.acos,
        "acosh": _rt_mod_0.acosh,
        "add": _rt_mod_0.add,
        "all": _rt_mod_0.all,
        "any": _rt_mod_0.any,
        "argmax": _rt_mod_0.argmax,
        "argmin": _rt_mod_0.argmin,
        "argwhere": _rt_mod_0.argwhere,
        "asarray": _rt_mod_0.asarray,
        "asin": _rt_mod_0.asin,
        "asinh": _rt_mod_0.asinh,
        "asnumpy": _rt_mod_0.asnumpy,
        "astype": _rt_mod_0.astype,
        "atan": _rt_mod_0.atan,
        "atan2": _rt_mod_0.atan2,
        "atanh": _rt_mod_0.atanh,
        "bitwise_and": _rt_mod_0.bitwise_and,
        "bitwise_invert": _rt_mod_0.bitwise_invert,
        "bitwise_left_shift": _rt_mod_0.bitwise_left_shift,
        "bitwise_not": _rt_mod_0.bitwise_not,
        "bitwise_or": _rt_mod_0.bitwise_or,
        "bitwise_right_shift": _rt_mod_0.bitwise_right_shift,
        "bitwise_xor": _rt_mod_0.bitwise_xor,
        "broadcast_arrays": _rt_mod_0.broadcast_arrays,
        "broadcast_to": _rt_mod_0.broadcast_to,
        "can_cast": _rt_mod_0.can_cast,
        "ceil": _rt_mod_0.ceil,
        "clip": _rt_mod_0.clip,
        "complex128": _rt_mod_0.complex128,
        "complex64": _rt_mod_0.complex64,
        "concat": _rt_mod_0.concat,
        "concatenate": _rt_mod_0.concatenate,
        "cos": _rt_mod_0.cos,
        "cosh": _rt_mod_0.cosh,
        "diagonal": _rt_mod_0.diagonal,
        "divide": _rt_mod_0.divide,
        "dot": _rt_mod_0.dot,
        "e": _rt_mod_0.e,
        "einsum": _rt_mod_0.einsum,
        "empty": _rt_mod_0.empty,
        "empty_like": _rt_mod_0.empty_like,
        "equal": _rt_mod_0.equal,
        "exp": _rt_mod_0.exp,
        "expm1": _rt_mod_0.expm1,
        "eye": _rt_mod_0.eye,
        "finfo": _rt_mod_0.finfo,
        "float16": _rt_mod_0.float16,
        "float32": _rt_mod_0.float32,
        "float64": _rt_mod_0.float64,
        "floor": _rt_mod_0.floor,
        "floor_divide": _rt_mod_0.floor_divide,
        "full": _rt_mod_0.full,
        "full_like": _rt_mod_0.full_like,
        "greater": _rt_mod_0.greater,
        "greater_equal": _rt_mod_0.greater_equal,
        "iinfo": _rt_mod_0.iinfo,
        "inf": _rt_mod_0.inf,
        "int16": _rt_mod_0.int16,
        "int32": _rt_mod_0.int32,
        "int64": _rt_mod_0.int64,
        "int8": _rt_mod_0.int8,
        "isfinite": _rt_mod_0.isfinite,
        "isinf": _rt_mod_0.isinf,
        "isnan": _rt_mod_0.isnan,
        "isneginf": _rt_mod_0.isneginf,
        "isposinf": _rt_mod_0.isposinf,
        "kron": _rt_mod_0.kron,
        "less": _rt_mod_0.less,
        "less_equal": _rt_mod_0.less_equal,
        "log": _rt_mod_0.log,
        "log10": _rt_mod_0.log10,
        "log1p": _rt_mod_0.log1p,
        "log2": _rt_mod_0.log2,
        "logaddexp": _rt_mod_0.logaddexp,
        "logical_and": _rt_mod_0.logical_and,
        "logical_not": _rt_mod_0.logical_not,
        "logical_or": _rt_mod_0.logical_or,
        "logical_xor": _rt_mod_0.logical_xor,
        "matmul": _rt_mod_0.matmul,
        "max": _rt_mod_0.max,
        "mean": _rt_mod_0.mean,
        "min": _rt_mod_0.min,
        "moveaxis": _rt_mod_0.moveaxis,
        "multiply": _rt_mod_0.multiply,
        "nan": _rt_mod_0.nan,
        "nanmax": _rt_mod_0.nanmax,
        "nanmean": _rt_mod_0.nanmean,
        "nanmin": _rt_mod_0.nanmin,
        "nanprod": _rt_mod_0.nanprod,
        "nansum": _rt_mod_0.nansum,
        "negative": _rt_mod_0.negative,
        "nonzero": _rt_mod_0.nonzero,
        "not_equal": _rt_mod_0.not_equal,
        "ones": _rt_mod_0.ones,
        "ones_like": _rt_mod_0.ones_like,
        "outer": _rt_mod_0.outer,
        "pad": _rt_mod_0.pad,
        "permute_dims": _rt_mod_0.permute_dims,
        "pi": _rt_mod_0.pi,
        "positive": _rt_mod_0.positive,
        "pow": _rt_mod_0.pow,
        "prod": _rt_mod_0.prod,
        "random": _rt_mod_0.random,
        "remainder": _rt_mod_0.remainder,
        "reshape": _rt_mod_0.reshape,
        "result_type": _rt_mod_0.result_type,
        "roll": _rt_mod_0.roll,
        "round": _rt_mod_0.round,
        "sign": _rt_mod_0.sign,
        "sin": _rt_mod_0.sin,
        "sinh": _rt_mod_0.sinh,
        "sqrt": _rt_mod_0.sqrt,
        "square": _rt_mod_0.square,
        "squeeze": _rt_mod_0.squeeze,
        "stack": _rt_mod_0.stack,
        "std": _rt_mod_0.std,
        "subtract": _rt_mod_0.subtract,
        "sum": _rt_mod_0.sum,
        "tan": _rt_mod_0.tan,
        "tanh": _rt_mod_0.tanh,
        "tensordot": _rt_mod_0.tensordot,
        "tril": _rt_mod_0.tril,
        "triu": _rt_mod_0.triu,
        "trunc": _rt_mod_0.trunc,
        "uint16": _rt_mod_0.uint16,
        "uint32": _rt_mod_0.uint32,
        "uint64": _rt_mod_0.uint64,
        "uint8": _rt_mod_0.uint8,
        "unique_counts": _rt_mod_0.unique_counts,
        "unique_values": _rt_mod_0.unique_values,
        "where": _rt_mod_0.where,
        "zeros": _rt_mod_0.zeros,
        "zeros_like": _rt_mod_0.zeros_like,
    }


_TABLE_BUILDERS: dict[int, Callable[[], dict[str, BackendOperand | types.ModuleType]]] = {
    id(_rt_mod_0): _build_table_0,
}


def extract_sparse_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `sparse` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("sparse", extract_sparse_module_bindings)

__all__ = ["SparseRuntimeProtocol", "extract_sparse_module_bindings"]
