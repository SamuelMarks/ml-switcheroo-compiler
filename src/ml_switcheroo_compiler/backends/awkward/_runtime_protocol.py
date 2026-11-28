"""Snapshot-grounded static runtime protocols and symbol tables for the Awkward Array backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import awkward as _rt_mod_0

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class AwkwardRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `awkward` (<= 20 members)."""

    Array: BackendOperand
    all: BackendOperand
    angle: BackendOperand
    any: BackendOperand
    argmax: BackendOperand
    argmin: BackendOperand
    argsort: BackendOperand
    awkward: BackendOperand
    backend: BackendOperand
    broadcast_arrays: BackendOperand
    broadcast_fields: BackendOperand
    cartesian: BackendOperand
    categories: BackendOperand
    combinations: BackendOperand
    concatenate: BackendOperand
    contents: BackendOperand
    copy: BackendOperand
    count: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `awkward`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Array": _rt_mod_0.Array,
        "all": _rt_mod_0.all,
        "angle": _rt_mod_0.angle,
        "any": _rt_mod_0.any,
        "argmax": _rt_mod_0.argmax,
        "argmin": _rt_mod_0.argmin,
        "argsort": _rt_mod_0.argsort,
        "array_equal": _rt_mod_0.array_equal,
        "awkward": _rt_mod_0.awkward,
        "backend": _rt_mod_0.backend,
        "behavior": _rt_mod_0.behavior,
        "broadcast_arrays": _rt_mod_0.broadcast_arrays,
        "broadcast_fields": _rt_mod_0.broadcast_fields,
        "cartesian": _rt_mod_0.cartesian,
        "categories": _rt_mod_0.categories,
        "combinations": _rt_mod_0.combinations,
        "concatenate": _rt_mod_0.concatenate,
        "contents": _rt_mod_0.contents,
        "copy": _rt_mod_0.copy,
        "count": _rt_mod_0.count,
        "count_nonzero": _rt_mod_0.count_nonzero,
        "drop_none": _rt_mod_0.drop_none,
        "errors": _rt_mod_0.errors,
        "fields": _rt_mod_0.fields,
        "fill_none": _rt_mod_0.fill_none,
        "firsts": _rt_mod_0.firsts,
        "flatten": _rt_mod_0.flatten,
        "from_arrow": _rt_mod_0.from_arrow,
        "from_dlpack": _rt_mod_0.from_dlpack,
        "from_iter": _rt_mod_0.from_iter,
        "from_numpy": _rt_mod_0.from_numpy,
        "from_regular": _rt_mod_0.from_regular,
        "full_like": _rt_mod_0.full_like,
        "imag": _rt_mod_0.imag,
        "index": _rt_mod_0.index,
        "is_none": _rt_mod_0.is_none,
        "is_valid": _rt_mod_0.is_valid,
        "isclose": _rt_mod_0.isclose,
        "jax": _rt_mod_0.jax,
        "local_index": _rt_mod_0.local_index,
        "mask": _rt_mod_0.mask,
        "materialize": _rt_mod_0.materialize,
        "max": _rt_mod_0.max,
        "mean": _rt_mod_0.mean,
        "min": _rt_mod_0.min,
        "moment": _rt_mod_0.moment,
        "nan_to_num": _rt_mod_0.nan_to_num,
        "nanargmax": _rt_mod_0.nanargmax,
        "nanargmin": _rt_mod_0.nanargmin,
        "nanmax": _rt_mod_0.nanmax,
        "nanmean": _rt_mod_0.nanmean,
        "nanmin": _rt_mod_0.nanmin,
        "nanprod": _rt_mod_0.nanprod,
        "nanstd": _rt_mod_0.nanstd,
        "nansum": _rt_mod_0.nansum,
        "nanvar": _rt_mod_0.nanvar,
        "num": _rt_mod_0.num,
        "numba": _rt_mod_0.numba,
        "numpy": _rt_mod_0.numpy,
        "ones_like": _rt_mod_0.ones_like,
        "operations": _rt_mod_0.operations,
        "pad_none": _rt_mod_0.pad_none,
        "parameters": _rt_mod_0.parameters,
        "prod": _rt_mod_0.prod,
        "ptp": _rt_mod_0.ptp,
        "ravel": _rt_mod_0.ravel,
        "real": _rt_mod_0.real,
        "record": _rt_mod_0.record,
        "round": _rt_mod_0.round,
        "run_lengths": _rt_mod_0.run_lengths,
        "singletons": _rt_mod_0.singletons,
        "softmax": _rt_mod_0.softmax,
        "sort": _rt_mod_0.sort,
        "std": _rt_mod_0.std,
        "sum": _rt_mod_0.sum,
        "to_arrow": _rt_mod_0.to_arrow,
        "to_layout": _rt_mod_0.to_layout,
        "to_list": _rt_mod_0.to_list,
        "to_numpy": _rt_mod_0.to_numpy,
        "to_regular": _rt_mod_0.to_regular,
        "transform": _rt_mod_0.transform,
        "type": _rt_mod_0.type,
        "types": _rt_mod_0.types,
        "unflatten": _rt_mod_0.unflatten,
        "unzip": _rt_mod_0.unzip,
        "var": _rt_mod_0.var,
        "where": _rt_mod_0.where,
        "with_field": _rt_mod_0.with_field,
        "without_field": _rt_mod_0.without_field,
        "zeros_like": _rt_mod_0.zeros_like,
        "zip": _rt_mod_0.zip,
    }


_TABLE_BUILDERS: dict[int, Callable[[], dict[str, BackendOperand | types.ModuleType]]] = {
    id(_rt_mod_0): _build_table_0,
}


def extract_awkward_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `awkward` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("awkward", extract_awkward_module_bindings)

__all__ = ["AwkwardRuntimeProtocol", "extract_awkward_module_bindings"]
