"""Snapshot-grounded static runtime protocols and symbol tables for the Dask Array backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import dask as _rt_mod_0
import dask.array as _rt_mod_1
import dask.array.fft as _rt_mod_3
import dask.array.linalg as _rt_mod_2
import dask.array.random as _rt_mod_4

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class DaskRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `dask` (<= 20 members)."""

    base: BackendOperand
    compute: BackendOperand
    config: BackendOperand
    core: BackendOperand
    get: BackendOperand
    optimize: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `dask`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "array": _rt_mod_0.array,
        "backends": _rt_mod_0.backends,
        "base": _rt_mod_0.base,
        "compute": _rt_mod_0.compute,
        "config": _rt_mod_0.config,
        "context": _rt_mod_0.context,
        "core": _rt_mod_0.core,
        "get": _rt_mod_0.get,
        "get_annotations": _rt_mod_0.get_annotations,
        "hashing": _rt_mod_0.hashing,
        "layers": _rt_mod_0.layers,
        "local": _rt_mod_0.local,
        "multiprocessing": _rt_mod_0.multiprocessing,
        "optimization": _rt_mod_0.optimization,
        "optimize": _rt_mod_0.optimize,
        "order": _rt_mod_0.order,
        "sizeof": _rt_mod_0.sizeof,
        "system": _rt_mod_0.system,
        "typing": _rt_mod_0.typing,
        "utils": _rt_mod_0.utils,
    }


def _build_table_1() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `dask.array`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Array": _rt_mod_1.Array,
        "abs": _rt_mod_1.abs,
        "absolute": _rt_mod_1.absolute,
        "add": _rt_mod_1.add,
        "all": _rt_mod_1.all,
        "allclose": _rt_mod_1.allclose,
        "angle": _rt_mod_1.angle,
        "any": _rt_mod_1.any,
        "append": _rt_mod_1.append,
        "apply_along_axis": _rt_mod_1.apply_along_axis,
        "apply_over_axes": _rt_mod_1.apply_over_axes,
        "arange": _rt_mod_1.arange,
        "arccos": _rt_mod_1.arccos,
        "arccosh": _rt_mod_1.arccosh,
        "arcsin": _rt_mod_1.arcsin,
        "arcsinh": _rt_mod_1.arcsinh,
        "arctan": _rt_mod_1.arctan,
        "arctan2": _rt_mod_1.arctan2,
        "arctanh": _rt_mod_1.arctanh,
        "argmax": _rt_mod_1.argmax,
        "argmin": _rt_mod_1.argmin,
        "argwhere": _rt_mod_1.argwhere,
        "around": _rt_mod_1.around,
        "array": _rt_mod_1.array,
        "asanyarray": _rt_mod_1.asanyarray,
        "asarray": _rt_mod_1.asarray,
        "atleast_1d": _rt_mod_1.atleast_1d,
        "atleast_2d": _rt_mod_1.atleast_2d,
        "atleast_3d": _rt_mod_1.atleast_3d,
        "average": _rt_mod_1.average,
        "backends": _rt_mod_1.backends,
        "bincount": _rt_mod_1.bincount,
        "bitwise_and": _rt_mod_1.bitwise_and,
        "bitwise_not": _rt_mod_1.bitwise_not,
        "bitwise_or": _rt_mod_1.bitwise_or,
        "bitwise_xor": _rt_mod_1.bitwise_xor,
        "block": _rt_mod_1.block,
        "broadcast_arrays": _rt_mod_1.broadcast_arrays,
        "broadcast_to": _rt_mod_1.broadcast_to,
        "cbrt": _rt_mod_1.cbrt,
        "ceil": _rt_mod_1.ceil,
        "choose": _rt_mod_1.choose,
        "chunk": _rt_mod_1.chunk,
        "clip": _rt_mod_1.clip,
        "compress": _rt_mod_1.compress,
        "compute": _rt_mod_1.compute,
        "concatenate": _rt_mod_1.concatenate,
        "conj": _rt_mod_1.conj,
        "copysign": _rt_mod_1.copysign,
        "core": _rt_mod_1.core,
        "corrcoef": _rt_mod_1.corrcoef,
        "cos": _rt_mod_1.cos,
        "cosh": _rt_mod_1.cosh,
        "count_nonzero": _rt_mod_1.count_nonzero,
        "cov": _rt_mod_1.cov,
        "creation": _rt_mod_1.creation,
        "cumprod": _rt_mod_1.cumprod,
        "cumsum": _rt_mod_1.cumsum,
        "deg2rad": _rt_mod_1.deg2rad,
        "degrees": _rt_mod_1.degrees,
        "delete": _rt_mod_1.delete,
        "diag": _rt_mod_1.diag,
        "diagonal": _rt_mod_1.diagonal,
        "diff": _rt_mod_1.diff,
        "digitize": _rt_mod_1.digitize,
        "dispatch": _rt_mod_1.dispatch,
        "divide": _rt_mod_1.divide,
        "divmod": _rt_mod_1.divmod,
        "dot": _rt_mod_1.dot,
        "dstack": _rt_mod_1.dstack,
        "ediff1d": _rt_mod_1.ediff1d,
        "einsum": _rt_mod_1.einsum,
        "empty": _rt_mod_1.empty,
        "empty_like": _rt_mod_1.empty_like,
        "equal": _rt_mod_1.equal,
        "exp": _rt_mod_1.exp,
        "exp2": _rt_mod_1.exp2,
        "expand_dims": _rt_mod_1.expand_dims,
        "expm1": _rt_mod_1.expm1,
        "extract": _rt_mod_1.extract,
        "eye": _rt_mod_1.eye,
        "fabs": _rt_mod_1.fabs,
        "fft": _rt_mod_1.fft,
        "fix": _rt_mod_1.fix,
        "flatnonzero": _rt_mod_1.flatnonzero,
        "flip": _rt_mod_1.flip,
        "fliplr": _rt_mod_1.fliplr,
        "flipud": _rt_mod_1.flipud,
        "float_power": _rt_mod_1.float_power,
        "floor": _rt_mod_1.floor,
        "floor_divide": _rt_mod_1.floor_divide,
        "fmax": _rt_mod_1.fmax,
        "fmin": _rt_mod_1.fmin,
        "fmod": _rt_mod_1.fmod,
        "frexp": _rt_mod_1.frexp,
        "from_array": _rt_mod_1.from_array,
        "fromfunction": _rt_mod_1.fromfunction,
        "frompyfunc": _rt_mod_1.frompyfunc,
        "full": _rt_mod_1.full,
        "full_like": _rt_mod_1.full_like,
        "gradient": _rt_mod_1.gradient,
        "greater": _rt_mod_1.greater,
        "greater_equal": _rt_mod_1.greater_equal,
        "histogram": _rt_mod_1.histogram,
        "histogram2d": _rt_mod_1.histogram2d,
        "histogramdd": _rt_mod_1.histogramdd,
        "hstack": _rt_mod_1.hstack,
        "hypot": _rt_mod_1.hypot,
        "i0": _rt_mod_1.i0,
        "imag": _rt_mod_1.imag,
        "indices": _rt_mod_1.indices,
        "insert": _rt_mod_1.insert,
        "invert": _rt_mod_1.invert,
        "isclose": _rt_mod_1.isclose,
        "iscomplex": _rt_mod_1.iscomplex,
        "isfinite": _rt_mod_1.isfinite,
        "isin": _rt_mod_1.isin,
        "isinf": _rt_mod_1.isinf,
        "isnan": _rt_mod_1.isnan,
        "isneginf": _rt_mod_1.isneginf,
        "isnull": _rt_mod_1.isnull,
        "isposinf": _rt_mod_1.isposinf,
        "isreal": _rt_mod_1.isreal,
        "ldexp": _rt_mod_1.ldexp,
        "left_shift": _rt_mod_1.left_shift,
        "less": _rt_mod_1.less,
        "less_equal": _rt_mod_1.less_equal,
        "lib": _rt_mod_1.lib,
        "linalg": _rt_mod_1.linalg,
        "linspace": _rt_mod_1.linspace,
        "log": _rt_mod_1.log,
        "log10": _rt_mod_1.log10,
        "log1p": _rt_mod_1.log1p,
        "log2": _rt_mod_1.log2,
        "logaddexp": _rt_mod_1.logaddexp,
        "logaddexp2": _rt_mod_1.logaddexp2,
        "logical_and": _rt_mod_1.logical_and,
        "logical_not": _rt_mod_1.logical_not,
        "logical_or": _rt_mod_1.logical_or,
        "logical_xor": _rt_mod_1.logical_xor,
        "ma": _rt_mod_1.ma,
        "map_blocks": _rt_mod_1.map_blocks,
        "matmul": _rt_mod_1.matmul,
        "max": _rt_mod_1.max,
        "maximum": _rt_mod_1.maximum,
        "mean": _rt_mod_1.mean,
        "median": _rt_mod_1.median,
        "meshgrid": _rt_mod_1.meshgrid,
        "min": _rt_mod_1.min,
        "minimum": _rt_mod_1.minimum,
        "mod": _rt_mod_1.mod,
        "modf": _rt_mod_1.modf,
        "moment": _rt_mod_1.moment,
        "moveaxis": _rt_mod_1.moveaxis,
        "multiply": _rt_mod_1.multiply,
        "nan_to_num": _rt_mod_1.nan_to_num,
        "nanargmax": _rt_mod_1.nanargmax,
        "nanargmin": _rt_mod_1.nanargmin,
        "nancumprod": _rt_mod_1.nancumprod,
        "nancumsum": _rt_mod_1.nancumsum,
        "nanmax": _rt_mod_1.nanmax,
        "nanmean": _rt_mod_1.nanmean,
        "nanmedian": _rt_mod_1.nanmedian,
        "nanmin": _rt_mod_1.nanmin,
        "nanprod": _rt_mod_1.nanprod,
        "nanstd": _rt_mod_1.nanstd,
        "nansum": _rt_mod_1.nansum,
        "nanvar": _rt_mod_1.nanvar,
        "ndim": _rt_mod_1.ndim,
        "negative": _rt_mod_1.negative,
        "nextafter": _rt_mod_1.nextafter,
        "nonzero": _rt_mod_1.nonzero,
        "not_equal": _rt_mod_1.not_equal,
        "ones": _rt_mod_1.ones,
        "ones_like": _rt_mod_1.ones_like,
        "optimization": _rt_mod_1.optimization,
        "optimize": _rt_mod_1.optimize,
        "outer": _rt_mod_1.outer,
        "pad": _rt_mod_1.pad,
        "percentile": _rt_mod_1.percentile,
        "piecewise": _rt_mod_1.piecewise,
        "positive": _rt_mod_1.positive,
        "power": _rt_mod_1.power,
        "prod": _rt_mod_1.prod,
        "ptp": _rt_mod_1.ptp,
        "rad2deg": _rt_mod_1.rad2deg,
        "radians": _rt_mod_1.radians,
        "random": _rt_mod_1.random,
        "ravel": _rt_mod_1.ravel,
        "ravel_multi_index": _rt_mod_1.ravel_multi_index,
        "real": _rt_mod_1.real,
        "reciprocal": _rt_mod_1.reciprocal,
        "reduction": _rt_mod_1.reduction,
        "reductions": _rt_mod_1.reductions,
        "remainder": _rt_mod_1.remainder,
        "repeat": _rt_mod_1.repeat,
        "reshape": _rt_mod_1.reshape,
        "result_type": _rt_mod_1.result_type,
        "right_shift": _rt_mod_1.right_shift,
        "rint": _rt_mod_1.rint,
        "roll": _rt_mod_1.roll,
        "rollaxis": _rt_mod_1.rollaxis,
        "rot90": _rt_mod_1.rot90,
        "round": _rt_mod_1.round,
        "searchsorted": _rt_mod_1.searchsorted,
        "select": _rt_mod_1.select,
        "shape": _rt_mod_1.shape,
        "shuffle": _rt_mod_1.shuffle,
        "sign": _rt_mod_1.sign,
        "signbit": _rt_mod_1.signbit,
        "sin": _rt_mod_1.sin,
        "sinc": _rt_mod_1.sinc,
        "sinh": _rt_mod_1.sinh,
        "slicing": _rt_mod_1.slicing,
        "spacing": _rt_mod_1.spacing,
        "sqrt": _rt_mod_1.sqrt,
        "square": _rt_mod_1.square,
        "squeeze": _rt_mod_1.squeeze,
        "stack": _rt_mod_1.stack,
        "std": _rt_mod_1.std,
        "store": _rt_mod_1.store,
        "subtract": _rt_mod_1.subtract,
        "sum": _rt_mod_1.sum,
        "swapaxes": _rt_mod_1.swapaxes,
        "take": _rt_mod_1.take,
        "tan": _rt_mod_1.tan,
        "tanh": _rt_mod_1.tanh,
        "tensordot": _rt_mod_1.tensordot,
        "tile": _rt_mod_1.tile,
        "topk": _rt_mod_1.topk,
        "trace": _rt_mod_1.trace,
        "transpose": _rt_mod_1.transpose,
        "tri": _rt_mod_1.tri,
        "tril": _rt_mod_1.tril,
        "tril_indices": _rt_mod_1.tril_indices,
        "tril_indices_from": _rt_mod_1.tril_indices_from,
        "triu": _rt_mod_1.triu,
        "triu_indices": _rt_mod_1.triu_indices,
        "triu_indices_from": _rt_mod_1.triu_indices_from,
        "true_divide": _rt_mod_1.true_divide,
        "trunc": _rt_mod_1.trunc,
        "ufunc": _rt_mod_1.ufunc,
        "union1d": _rt_mod_1.union1d,
        "unique": _rt_mod_1.unique,
        "unravel_index": _rt_mod_1.unravel_index,
        "utils": _rt_mod_1.utils,
        "var": _rt_mod_1.var,
        "vdot": _rt_mod_1.vdot,
        "vstack": _rt_mod_1.vstack,
        "warnings": _rt_mod_1.warnings,
        "where": _rt_mod_1.where,
        "wrap": _rt_mod_1.wrap,
        "zeros": _rt_mod_1.zeros,
        "zeros_like": _rt_mod_1.zeros_like,
    }


def _build_table_2() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `dask.array.linalg`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Array": _rt_mod_2.Array,
        "Number": _rt_mod_2.Number,
        "apply": _rt_mod_2.apply,
        "cholesky": _rt_mod_2.cholesky,
        "concatenate": _rt_mod_2.concatenate,
        "default_rng": _rt_mod_2.default_rng,
        "eye": _rt_mod_2.eye,
        "inv": _rt_mod_2.inv,
        "lstsq": _rt_mod_2.lstsq,
        "lu": _rt_mod_2.lu,
        "norm": _rt_mod_2.norm,
        "np": _rt_mod_2.np,
        "operator": _rt_mod_2.operator,
        "partial": _rt_mod_2.partial,
        "qr": _rt_mod_2.qr,
        "solve": _rt_mod_2.solve,
        "solve_triangular": _rt_mod_2.solve_triangular,
        "svd": _rt_mod_2.svd,
        "wait": _rt_mod_2.wait,
        "warnings": _rt_mod_2.warnings,
    }


def _build_table_3() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `dask.array.fft`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Sequence": _rt_mod_3.Sequence,
        "asarray": _rt_mod_3.asarray,
        "fft": _rt_mod_3.fft,
        "fft2": _rt_mod_3.fft2,
        "fftfreq": _rt_mod_3.fftfreq,
        "fftn": _rt_mod_3.fftn,
        "fftshift": _rt_mod_3.fftshift,
        "hfft": _rt_mod_3.hfft,
        "ifft": _rt_mod_3.ifft,
        "ifft2": _rt_mod_3.ifft2,
        "ifftn": _rt_mod_3.ifftn,
        "ifftshift": _rt_mod_3.ifftshift,
        "ihfft": _rt_mod_3.ihfft,
        "irfft": _rt_mod_3.irfft,
        "irfft2": _rt_mod_3.irfft2,
        "irfftn": _rt_mod_3.irfftn,
        "np": _rt_mod_3.np,
        "rfft": _rt_mod_3.rfft,
        "rfft2": _rt_mod_3.rfft2,
        "rfftfreq": _rt_mod_3.rfftfreq,
        "rfftn": _rt_mod_3.rfftn,
        "scipy": _rt_mod_3.scipy,
        "warnings": _rt_mod_3.warnings,
    }


def _build_table_4() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `dask.array.random`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Array": _rt_mod_4.Array,
        "Generator": _rt_mod_4.Generator,
        "arange": _rt_mod_4.arange,
        "asarray": _rt_mod_4.asarray,
        "beta": _rt_mod_4.beta,
        "binomial": _rt_mod_4.binomial,
        "broadcast_shapes": _rt_mod_4.broadcast_shapes,
        "broadcast_to": _rt_mod_4.broadcast_to,
        "chain": _rt_mod_4.chain,
        "chisquare": _rt_mod_4.chisquare,
        "choice": _rt_mod_4.choice,
        "default_rng": _rt_mod_4.default_rng,
        "exponential": _rt_mod_4.exponential,
        "f": _rt_mod_4.f,
        "gamma": _rt_mod_4.gamma,
        "geometric": _rt_mod_4.geometric,
        "getitem": _rt_mod_4.getitem,
        "gumbel": _rt_mod_4.gumbel,
        "laplace": _rt_mod_4.laplace,
        "logistic": _rt_mod_4.logistic,
        "lognormal": _rt_mod_4.lognormal,
        "multinomial": _rt_mod_4.multinomial,
        "normal": _rt_mod_4.normal,
        "np": _rt_mod_4.np,
        "numbers": _rt_mod_4.numbers,
        "pareto": _rt_mod_4.pareto,
        "permutation": _rt_mod_4.permutation,
        "poisson": _rt_mod_4.poisson,
        "power": _rt_mod_4.power,
        "product": _rt_mod_4.product,
        "randint": _rt_mod_4.randint,
        "random": _rt_mod_4.random,
        "rayleigh": _rt_mod_4.rayleigh,
        "seed": _rt_mod_4.seed,
        "standard_normal": _rt_mod_4.standard_normal,
        "triangular": _rt_mod_4.triangular,
        "typename": _rt_mod_4.typename,
        "uniform": _rt_mod_4.uniform,
        "wald": _rt_mod_4.wald,
    }


_TABLE_BUILDERS: dict[int, Callable[[], dict[str, BackendOperand | types.ModuleType]]] = {
    id(_rt_mod_0): _build_table_0,
    id(_rt_mod_1): _build_table_1,
    id(_rt_mod_2): _build_table_2,
    id(_rt_mod_3): _build_table_3,
    id(_rt_mod_4): _build_table_4,
}


def extract_dask_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `dask` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("dask", extract_dask_module_bindings)
register_module_binding_extractor("dask.array", extract_dask_module_bindings)
register_module_binding_extractor("dask.array.linalg", extract_dask_module_bindings)
register_module_binding_extractor("dask.array.fft", extract_dask_module_bindings)
register_module_binding_extractor("dask.array.random", extract_dask_module_bindings)

__all__ = ["DaskRuntimeProtocol", "extract_dask_module_bindings"]
