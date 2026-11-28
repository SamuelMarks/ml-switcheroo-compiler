"""Snapshot-grounded static runtime protocols and symbol tables for the PyArrow Compute backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import pyarrow as _rt_mod_0
import pyarrow.compute as _rt_mod_1

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class PyarrowComputeRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `pyarrow` (<= 20 members)."""

    Array: BackendOperand
    Device: BackendOperand
    RecordBatch: BackendOperand
    Table: BackendOperand
    Tensor: BackendOperand
    arange: BackendOperand
    array: BackendOperand
    binary: BackendOperand
    bool_: BackendOperand
    chunked_array: BackendOperand
    compress: BackendOperand
    compute: BackendOperand
    field: BackendOperand
    float16: BackendOperand
    float32: BackendOperand
    float64: BackendOperand
    from_numpy_dtype: BackendOperand
    int16: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `pyarrow`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Array": _rt_mod_0.Array,
        "Buffer": _rt_mod_0.Buffer,
        "Device": _rt_mod_0.Device,
        "ListType": _rt_mod_0.ListType,
        "RecordBatch": _rt_mod_0.RecordBatch,
        "Scalar": _rt_mod_0.Scalar,
        "Table": _rt_mod_0.Table,
        "Tensor": _rt_mod_0.Tensor,
        "UnionType": _rt_mod_0.UnionType,
        "arange": _rt_mod_0.arange,
        "array": _rt_mod_0.array,
        "binary": _rt_mod_0.binary,
        "bool_": _rt_mod_0.bool_,
        "chunked_array": _rt_mod_0.chunked_array,
        "compress": _rt_mod_0.compress,
        "compute": _rt_mod_0.compute,
        "dictionary": _rt_mod_0.dictionary,
        "field": _rt_mod_0.field,
        "float16": _rt_mod_0.float16,
        "float32": _rt_mod_0.float32,
        "float64": _rt_mod_0.float64,
        "from_numpy_dtype": _rt_mod_0.from_numpy_dtype,
        "int16": _rt_mod_0.int16,
        "int32": _rt_mod_0.int32,
        "int64": _rt_mod_0.int64,
        "int8": _rt_mod_0.int8,
        "lib": _rt_mod_0.lib,
        "null": _rt_mod_0.null,
        "nulls": _rt_mod_0.nulls,
        "record_batch": _rt_mod_0.record_batch,
        "repeat": _rt_mod_0.repeat,
        "scalar": _rt_mod_0.scalar,
        "schema": _rt_mod_0.schema,
        "string": _rt_mod_0.string,
        "struct": _rt_mod_0.struct,
        "table": _rt_mod_0.table,
        "types": _rt_mod_0.types,
        "uint16": _rt_mod_0.uint16,
        "uint32": _rt_mod_0.uint32,
        "uint64": _rt_mod_0.uint64,
        "uint8": _rt_mod_0.uint8,
        "union": _rt_mod_0.union,
        "uuid": _rt_mod_0.uuid,
    }


def _build_table_1() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `pyarrow.compute`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Function": _rt_mod_1.Function,
        "abs": _rt_mod_1.abs,
        "acos": _rt_mod_1.acos,
        "acosh": _rt_mod_1.acosh,
        "add": _rt_mod_1.add,
        "all": _rt_mod_1.all,
        "and_": _rt_mod_1.and_,
        "any": _rt_mod_1.any,
        "approximate_median": _rt_mod_1.approximate_median,
        "ascii_capitalize": _rt_mod_1.ascii_capitalize,
        "ascii_lower": _rt_mod_1.ascii_lower,
        "ascii_title": _rt_mod_1.ascii_title,
        "ascii_upper": _rt_mod_1.ascii_upper,
        "asin": _rt_mod_1.asin,
        "asinh": _rt_mod_1.asinh,
        "atan": _rt_mod_1.atan,
        "atan2": _rt_mod_1.atan2,
        "atanh": _rt_mod_1.atanh,
        "bit_wise_and": _rt_mod_1.bit_wise_and,
        "bit_wise_not": _rt_mod_1.bit_wise_not,
        "bit_wise_or": _rt_mod_1.bit_wise_or,
        "bit_wise_xor": _rt_mod_1.bit_wise_xor,
        "call_function": _rt_mod_1.call_function,
        "ceil": _rt_mod_1.ceil,
        "choose": _rt_mod_1.choose,
        "cos": _rt_mod_1.cos,
        "cosh": _rt_mod_1.cosh,
        "count": _rt_mod_1.count,
        "cumulative_max": _rt_mod_1.cumulative_max,
        "cumulative_min": _rt_mod_1.cumulative_min,
        "cumulative_prod": _rt_mod_1.cumulative_prod,
        "cumulative_sum": _rt_mod_1.cumulative_sum,
        "day": _rt_mod_1.day,
        "dictionary_encode": _rt_mod_1.dictionary_encode,
        "divide": _rt_mod_1.divide,
        "drop_null": _rt_mod_1.drop_null,
        "equal": _rt_mod_1.equal,
        "exp": _rt_mod_1.exp,
        "expm1": _rt_mod_1.expm1,
        "field": _rt_mod_1.field,
        "fill_null": _rt_mod_1.fill_null,
        "fill_null_backward": _rt_mod_1.fill_null_backward,
        "fill_null_forward": _rt_mod_1.fill_null_forward,
        "filter": _rt_mod_1.filter,
        "first": _rt_mod_1.first,
        "floor": _rt_mod_1.floor,
        "greater": _rt_mod_1.greater,
        "greater_equal": _rt_mod_1.greater_equal,
        "if_else": _rt_mod_1.if_else,
        "index": _rt_mod_1.index,
        "indices_nonzero": _rt_mod_1.indices_nonzero,
        "invert": _rt_mod_1.invert,
        "is_finite": _rt_mod_1.is_finite,
        "is_inf": _rt_mod_1.is_inf,
        "is_nan": _rt_mod_1.is_nan,
        "is_null": _rt_mod_1.is_null,
        "is_valid": _rt_mod_1.is_valid,
        "last": _rt_mod_1.last,
        "less": _rt_mod_1.less,
        "less_equal": _rt_mod_1.less_equal,
        "list_element": _rt_mod_1.list_element,
        "list_flatten": _rt_mod_1.list_flatten,
        "list_parent_indices": _rt_mod_1.list_parent_indices,
        "list_slice": _rt_mod_1.list_slice,
        "ln": _rt_mod_1.ln,
        "log10": _rt_mod_1.log10,
        "log1p": _rt_mod_1.log1p,
        "log2": _rt_mod_1.log2,
        "make_struct": _rt_mod_1.make_struct,
        "match_substring": _rt_mod_1.match_substring,
        "match_substring_regex": _rt_mod_1.match_substring_regex,
        "max": _rt_mod_1.max,
        "max_element_wise": _rt_mod_1.max_element_wise,
        "mean": _rt_mod_1.mean,
        "min": _rt_mod_1.min,
        "min_element_wise": _rt_mod_1.min_element_wise,
        "mode": _rt_mod_1.mode,
        "multiply": _rt_mod_1.multiply,
        "negate": _rt_mod_1.negate,
        "not_equal": _rt_mod_1.not_equal,
        "or_": _rt_mod_1.or_,
        "partition_nth_indices": _rt_mod_1.partition_nth_indices,
        "power": _rt_mod_1.power,
        "product": _rt_mod_1.product,
        "quantile": _rt_mod_1.quantile,
        "random": _rt_mod_1.random,
        "rank": _rt_mod_1.rank,
        "replace_substring": _rt_mod_1.replace_substring,
        "replace_substring_regex": _rt_mod_1.replace_substring_regex,
        "replace_with_mask": _rt_mod_1.replace_with_mask,
        "round": _rt_mod_1.round,
        "scalar": _rt_mod_1.scalar,
        "scatter": _rt_mod_1.scatter,
        "second": _rt_mod_1.second,
        "shift_left": _rt_mod_1.shift_left,
        "shift_right": _rt_mod_1.shift_right,
        "sign": _rt_mod_1.sign,
        "sin": _rt_mod_1.sin,
        "sinh": _rt_mod_1.sinh,
        "sort_indices": _rt_mod_1.sort_indices,
        "split_pattern": _rt_mod_1.split_pattern,
        "split_pattern_regex": _rt_mod_1.split_pattern_regex,
        "sqrt": _rt_mod_1.sqrt,
        "stddev": _rt_mod_1.stddev,
        "struct_field": _rt_mod_1.struct_field,
        "subtract": _rt_mod_1.subtract,
        "sum": _rt_mod_1.sum,
        "take": _rt_mod_1.take,
        "tan": _rt_mod_1.tan,
        "tanh": _rt_mod_1.tanh,
        "trunc": _rt_mod_1.trunc,
        "unique": _rt_mod_1.unique,
        "utf8_length": _rt_mod_1.utf8_length,
        "utf8_lower": _rt_mod_1.utf8_lower,
        "utf8_upper": _rt_mod_1.utf8_upper,
        "value_counts": _rt_mod_1.value_counts,
        "variance": _rt_mod_1.variance,
        "warnings": _rt_mod_1.warnings,
        "xor": _rt_mod_1.xor,
    }


_TABLE_BUILDERS: dict[int, Callable[[], dict[str, BackendOperand | types.ModuleType]]] = {
    id(_rt_mod_0): _build_table_0,
    id(_rt_mod_1): _build_table_1,
}


def extract_pyarrow_compute_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `pyarrow` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("pyarrow", extract_pyarrow_compute_module_bindings)
register_module_binding_extractor("pyarrow.compute", extract_pyarrow_compute_module_bindings)

__all__ = ["PyarrowComputeRuntimeProtocol", "extract_pyarrow_compute_module_bindings"]
