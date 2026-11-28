"""Snapshot-grounded static runtime protocols and symbol tables for the JAX backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import jax as _rt_mod_0
import jax.image as _rt_mod_11
import jax.lax as _rt_mod_4
import jax.nn as _rt_mod_5
import jax.numpy as _rt_mod_1
import jax.numpy.fft as _rt_mod_3
import jax.numpy.linalg as _rt_mod_2
import jax.random as _rt_mod_6
import jax.scipy as _rt_mod_7
import jax.scipy.cluster as _rt_mod_7_cluster
import jax.scipy.fft as _rt_mod_7_fft
import jax.scipy.interpolate as _rt_mod_7_interpolate
import jax.scipy.linalg as _rt_mod_9
import jax.scipy.signal as _rt_mod_10
import jax.scipy.sparse as _rt_mod_7_sparse
import jax.scipy.special as _rt_mod_8
import jax.scipy.stats as _rt_mod_7_stats

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class JaxRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `jax` (<= 20 members)."""

    Array: BackendOperand
    Device: BackendOperand
    block_until_ready: BackendOperand
    core: BackendOperand
    default_backend: BackendOperand
    devices: BackendOperand
    disable_jit: BackendOperand
    distributed: BackendOperand
    eval_shape: BackendOperand
    experimental: BackendOperand
    grad: BackendOperand
    image: BackendOperand
    jit: BackendOperand
    lax: BackendOperand
    lib: BackendOperand
    nn: BackendOperand
    numpy: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Array": _rt_mod_0.Array,
        "Device": _rt_mod_0.Device,
        "block_until_ready": _rt_mod_0.block_until_ready,
        "checkpoint": _rt_mod_0.checkpoint,
        "config": _rt_mod_0.config,
        "core": _rt_mod_0.core,
        "custom_gradient": _rt_mod_0.custom_gradient,
        "custom_vjp": _rt_mod_0.custom_vjp,
        "debug": _rt_mod_0.debug,
        "default_backend": _rt_mod_0.default_backend,
        "device_count": _rt_mod_0.device_count,
        "devices": _rt_mod_0.devices,
        "disable_jit": _rt_mod_0.disable_jit,
        "distributed": _rt_mod_0.distributed,
        "dtypes": _rt_mod_0.dtypes,
        "errors": _rt_mod_0.errors,
        "eval_shape": _rt_mod_0.eval_shape,
        "experimental": _rt_mod_0.experimental,
        "grad": _rt_mod_0.grad,
        "host_id": _rt_mod_0.host_id,
        "image": _rt_mod_0.image,
        "jacfwd": _rt_mod_0.jacfwd,
        "jacobian": _rt_mod_0.jacobian,
        "jacrev": _rt_mod_0.jacrev,
        "jit": _rt_mod_0.jit,
        "jvp": _rt_mod_0.jvp,
        "lax": _rt_mod_0.lax,
        "lib": _rt_mod_0.lib,
        "nn": _rt_mod_0.nn,
        "numpy": _rt_mod_0.numpy,
        "ops": _rt_mod_0.ops,
        "pmap": _rt_mod_0.pmap,
        "profiler": _rt_mod_0.profiler,
        "random": _rt_mod_0.random,
        "remat": _rt_mod_0.remat,
        "scipy": _rt_mod_0.scipy,
        "sharding": _rt_mod_0.sharding,
        "stages": _rt_mod_0.stages,
        "tree": _rt_mod_0.tree,
        "tree_util": _rt_mod_0.tree_util,
        "typing": _rt_mod_0.typing,
        "value_and_grad": _rt_mod_0.value_and_grad,
        "version": _rt_mod_0.version,
        "vjp": _rt_mod_0.vjp,
        "vmap": _rt_mod_0.vmap,
    }


def _build_table_1() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.numpy`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "ComplexWarning": _rt_mod_1.ComplexWarning,
        "abs": _rt_mod_1.abs,
        "absolute": _rt_mod_1.absolute,
        "acos": _rt_mod_1.acos,
        "acosh": _rt_mod_1.acosh,
        "add": _rt_mod_1.add,
        "all": _rt_mod_1.all,
        "allclose": _rt_mod_1.allclose,
        "amax": _rt_mod_1.amax,
        "amin": _rt_mod_1.amin,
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
        "argpartition": _rt_mod_1.argpartition,
        "argsort": _rt_mod_1.argsort,
        "argwhere": _rt_mod_1.argwhere,
        "around": _rt_mod_1.around,
        "array": _rt_mod_1.array,
        "array_equal": _rt_mod_1.array_equal,
        "array_equiv": _rt_mod_1.array_equiv,
        "array_repr": _rt_mod_1.array_repr,
        "array_split": _rt_mod_1.array_split,
        "array_str": _rt_mod_1.array_str,
        "asarray": _rt_mod_1.asarray,
        "asin": _rt_mod_1.asin,
        "asinh": _rt_mod_1.asinh,
        "astype": _rt_mod_1.astype,
        "atan": _rt_mod_1.atan,
        "atan2": _rt_mod_1.atan2,
        "atanh": _rt_mod_1.atanh,
        "atleast_1d": _rt_mod_1.atleast_1d,
        "atleast_2d": _rt_mod_1.atleast_2d,
        "atleast_3d": _rt_mod_1.atleast_3d,
        "average": _rt_mod_1.average,
        "bartlett": _rt_mod_1.bartlett,
        "bfloat16": _rt_mod_1.bfloat16,
        "bincount": _rt_mod_1.bincount,
        "bitwise_and": _rt_mod_1.bitwise_and,
        "bitwise_count": _rt_mod_1.bitwise_count,
        "bitwise_invert": _rt_mod_1.bitwise_invert,
        "bitwise_left_shift": _rt_mod_1.bitwise_left_shift,
        "bitwise_not": _rt_mod_1.bitwise_not,
        "bitwise_or": _rt_mod_1.bitwise_or,
        "bitwise_right_shift": _rt_mod_1.bitwise_right_shift,
        "bitwise_xor": _rt_mod_1.bitwise_xor,
        "blackman": _rt_mod_1.blackman,
        "block": _rt_mod_1.block,
        "bool_": _rt_mod_1.bool_,
        "broadcast_arrays": _rt_mod_1.broadcast_arrays,
        "broadcast_shapes": _rt_mod_1.broadcast_shapes,
        "broadcast_to": _rt_mod_1.broadcast_to,
        "c_": _rt_mod_1.c_,
        "can_cast": _rt_mod_1.can_cast,
        "cbrt": _rt_mod_1.cbrt,
        "cdouble": _rt_mod_1.cdouble,
        "ceil": _rt_mod_1.ceil,
        "character": _rt_mod_1.character,
        "choose": _rt_mod_1.choose,
        "clip": _rt_mod_1.clip,
        "column_stack": _rt_mod_1.column_stack,
        "complex128": _rt_mod_1.complex128,
        "complex64": _rt_mod_1.complex64,
        "complex_": _rt_mod_1.complex_,
        "complexfloating": _rt_mod_1.complexfloating,
        "compress": _rt_mod_1.compress,
        "concat": _rt_mod_1.concat,
        "concatenate": _rt_mod_1.concatenate,
        "conj": _rt_mod_1.conj,
        "conjugate": _rt_mod_1.conjugate,
        "convolve": _rt_mod_1.convolve,
        "copy": _rt_mod_1.copy,
        "copysign": _rt_mod_1.copysign,
        "corrcoef": _rt_mod_1.corrcoef,
        "correlate": _rt_mod_1.correlate,
        "cos": _rt_mod_1.cos,
        "cosh": _rt_mod_1.cosh,
        "count_nonzero": _rt_mod_1.count_nonzero,
        "cov": _rt_mod_1.cov,
        "cross": _rt_mod_1.cross,
        "csingle": _rt_mod_1.csingle,
        "cumprod": _rt_mod_1.cumprod,
        "cumsum": _rt_mod_1.cumsum,
        "cumulative_sum": _rt_mod_1.cumulative_sum,
        "deg2rad": _rt_mod_1.deg2rad,
        "degrees": _rt_mod_1.degrees,
        "delete": _rt_mod_1.delete,
        "diag": _rt_mod_1.diag,
        "diag_indices": _rt_mod_1.diag_indices,
        "diag_indices_from": _rt_mod_1.diag_indices_from,
        "diagflat": _rt_mod_1.diagflat,
        "diagonal": _rt_mod_1.diagonal,
        "diff": _rt_mod_1.diff,
        "digitize": _rt_mod_1.digitize,
        "divide": _rt_mod_1.divide,
        "divmod": _rt_mod_1.divmod,
        "dot": _rt_mod_1.dot,
        "double": _rt_mod_1.double,
        "dsplit": _rt_mod_1.dsplit,
        "dstack": _rt_mod_1.dstack,
        "dtype": _rt_mod_1.dtype,
        "e": _rt_mod_1.e,
        "ediff1d": _rt_mod_1.ediff1d,
        "einsum": _rt_mod_1.einsum,
        "einsum_path": _rt_mod_1.einsum_path,
        "empty": _rt_mod_1.empty,
        "empty_like": _rt_mod_1.empty_like,
        "equal": _rt_mod_1.equal,
        "euler_gamma": _rt_mod_1.euler_gamma,
        "exp": _rt_mod_1.exp,
        "exp2": _rt_mod_1.exp2,
        "expand_dims": _rt_mod_1.expand_dims,
        "expm1": _rt_mod_1.expm1,
        "extract": _rt_mod_1.extract,
        "eye": _rt_mod_1.eye,
        "fabs": _rt_mod_1.fabs,
        "fft": _rt_mod_1.fft,
        "fill_diagonal": _rt_mod_1.fill_diagonal,
        "finfo": _rt_mod_1.finfo,
        "flatnonzero": _rt_mod_1.flatnonzero,
        "flexible": _rt_mod_1.flexible,
        "flip": _rt_mod_1.flip,
        "fliplr": _rt_mod_1.fliplr,
        "flipud": _rt_mod_1.flipud,
        "float16": _rt_mod_1.float16,
        "float32": _rt_mod_1.float32,
        "float64": _rt_mod_1.float64,
        "float8_e4m3b11fnuz": _rt_mod_1.float8_e4m3b11fnuz,
        "float8_e4m3fn": _rt_mod_1.float8_e4m3fn,
        "float8_e4m3fnuz": _rt_mod_1.float8_e4m3fnuz,
        "float8_e5m2": _rt_mod_1.float8_e5m2,
        "float8_e5m2fnuz": _rt_mod_1.float8_e5m2fnuz,
        "float_": _rt_mod_1.float_,
        "float_power": _rt_mod_1.float_power,
        "floating": _rt_mod_1.floating,
        "floor": _rt_mod_1.floor,
        "floor_divide": _rt_mod_1.floor_divide,
        "fmax": _rt_mod_1.fmax,
        "fmin": _rt_mod_1.fmin,
        "fmod": _rt_mod_1.fmod,
        "frexp": _rt_mod_1.frexp,
        "from_dlpack": _rt_mod_1.from_dlpack,
        "frombuffer": _rt_mod_1.frombuffer,
        "fromfile": _rt_mod_1.fromfile,
        "fromfunction": _rt_mod_1.fromfunction,
        "fromiter": _rt_mod_1.fromiter,
        "fromstring": _rt_mod_1.fromstring,
        "full": _rt_mod_1.full,
        "full_like": _rt_mod_1.full_like,
        "gcd": _rt_mod_1.gcd,
        "generic": _rt_mod_1.generic,
        "geomspace": _rt_mod_1.geomspace,
        "get_printoptions": _rt_mod_1.get_printoptions,
        "gradient": _rt_mod_1.gradient,
        "greater": _rt_mod_1.greater,
        "greater_equal": _rt_mod_1.greater_equal,
        "hamming": _rt_mod_1.hamming,
        "hanning": _rt_mod_1.hanning,
        "heaviside": _rt_mod_1.heaviside,
        "histogram": _rt_mod_1.histogram,
        "histogram2d": _rt_mod_1.histogram2d,
        "histogram_bin_edges": _rt_mod_1.histogram_bin_edges,
        "histogramdd": _rt_mod_1.histogramdd,
        "hsplit": _rt_mod_1.hsplit,
        "hstack": _rt_mod_1.hstack,
        "hypot": _rt_mod_1.hypot,
        "i0": _rt_mod_1.i0,
        "identity": _rt_mod_1.identity,
        "iinfo": _rt_mod_1.iinfo,
        "imag": _rt_mod_1.imag,
        "indices": _rt_mod_1.indices,
        "inexact": _rt_mod_1.inexact,
        "inf": _rt_mod_1.inf,
        "inner": _rt_mod_1.inner,
        "insert": _rt_mod_1.insert,
        "int16": _rt_mod_1.int16,
        "int32": _rt_mod_1.int32,
        "int4": _rt_mod_1.int4,
        "int64": _rt_mod_1.int64,
        "int8": _rt_mod_1.int8,
        "int_": _rt_mod_1.int_,
        "integer": _rt_mod_1.integer,
        "interp": _rt_mod_1.interp,
        "intersect1d": _rt_mod_1.intersect1d,
        "invert": _rt_mod_1.invert,
        "isclose": _rt_mod_1.isclose,
        "iscomplex": _rt_mod_1.iscomplex,
        "iscomplexobj": _rt_mod_1.iscomplexobj,
        "isdtype": _rt_mod_1.isdtype,
        "isfinite": _rt_mod_1.isfinite,
        "isin": _rt_mod_1.isin,
        "isinf": _rt_mod_1.isinf,
        "isnan": _rt_mod_1.isnan,
        "isneginf": _rt_mod_1.isneginf,
        "isposinf": _rt_mod_1.isposinf,
        "isreal": _rt_mod_1.isreal,
        "isrealobj": _rt_mod_1.isrealobj,
        "isscalar": _rt_mod_1.isscalar,
        "issubdtype": _rt_mod_1.issubdtype,
        "iterable": _rt_mod_1.iterable,
        "ix_": _rt_mod_1.ix_,
        "kaiser": _rt_mod_1.kaiser,
        "kron": _rt_mod_1.kron,
        "lcm": _rt_mod_1.lcm,
        "ldexp": _rt_mod_1.ldexp,
        "left_shift": _rt_mod_1.left_shift,
        "less": _rt_mod_1.less,
        "less_equal": _rt_mod_1.less_equal,
        "lexsort": _rt_mod_1.lexsort,
        "linalg": _rt_mod_1.linalg,
        "linspace": _rt_mod_1.linspace,
        "load": _rt_mod_1.load,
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
        "logspace": _rt_mod_1.logspace,
        "mask_indices": _rt_mod_1.mask_indices,
        "matmul": _rt_mod_1.matmul,
        "matrix_transpose": _rt_mod_1.matrix_transpose,
        "max": _rt_mod_1.max,
        "maximum": _rt_mod_1.maximum,
        "mean": _rt_mod_1.mean,
        "median": _rt_mod_1.median,
        "meshgrid": _rt_mod_1.meshgrid,
        "mgrid": _rt_mod_1.mgrid,
        "min": _rt_mod_1.min,
        "minimum": _rt_mod_1.minimum,
        "mod": _rt_mod_1.mod,
        "modf": _rt_mod_1.modf,
        "moveaxis": _rt_mod_1.moveaxis,
        "multiply": _rt_mod_1.multiply,
        "nan": _rt_mod_1.nan,
        "nan_to_num": _rt_mod_1.nan_to_num,
        "nanargmax": _rt_mod_1.nanargmax,
        "nanargmin": _rt_mod_1.nanargmin,
        "nancumprod": _rt_mod_1.nancumprod,
        "nancumsum": _rt_mod_1.nancumsum,
        "nanmax": _rt_mod_1.nanmax,
        "nanmean": _rt_mod_1.nanmean,
        "nanmedian": _rt_mod_1.nanmedian,
        "nanmin": _rt_mod_1.nanmin,
        "nanpercentile": _rt_mod_1.nanpercentile,
        "nanprod": _rt_mod_1.nanprod,
        "nanquantile": _rt_mod_1.nanquantile,
        "nanstd": _rt_mod_1.nanstd,
        "nansum": _rt_mod_1.nansum,
        "nanvar": _rt_mod_1.nanvar,
        "ndarray": _rt_mod_1.ndarray,
        "ndim": _rt_mod_1.ndim,
        "negative": _rt_mod_1.negative,
        "nextafter": _rt_mod_1.nextafter,
        "nonzero": _rt_mod_1.nonzero,
        "not_equal": _rt_mod_1.not_equal,
        "number": _rt_mod_1.number,
        "object_": _rt_mod_1.object_,
        "ogrid": _rt_mod_1.ogrid,
        "ones": _rt_mod_1.ones,
        "ones_like": _rt_mod_1.ones_like,
        "outer": _rt_mod_1.outer,
        "packbits": _rt_mod_1.packbits,
        "pad": _rt_mod_1.pad,
        "partition": _rt_mod_1.partition,
        "percentile": _rt_mod_1.percentile,
        "permute_dims": _rt_mod_1.permute_dims,
        "pi": _rt_mod_1.pi,
        "piecewise": _rt_mod_1.piecewise,
        "place": _rt_mod_1.place,
        "poly": _rt_mod_1.poly,
        "polyadd": _rt_mod_1.polyadd,
        "polyder": _rt_mod_1.polyder,
        "polydiv": _rt_mod_1.polydiv,
        "polyfit": _rt_mod_1.polyfit,
        "polyint": _rt_mod_1.polyint,
        "polymul": _rt_mod_1.polymul,
        "polysub": _rt_mod_1.polysub,
        "polyval": _rt_mod_1.polyval,
        "positive": _rt_mod_1.positive,
        "pow": _rt_mod_1.pow,
        "power": _rt_mod_1.power,
        "printoptions": _rt_mod_1.printoptions,
        "prod": _rt_mod_1.prod,
        "promote_types": _rt_mod_1.promote_types,
        "ptp": _rt_mod_1.ptp,
        "put": _rt_mod_1.put,
        "quantile": _rt_mod_1.quantile,
        "r_": _rt_mod_1.r_,
        "rad2deg": _rt_mod_1.rad2deg,
        "radians": _rt_mod_1.radians,
        "ravel": _rt_mod_1.ravel,
        "ravel_multi_index": _rt_mod_1.ravel_multi_index,
        "real": _rt_mod_1.real,
        "reciprocal": _rt_mod_1.reciprocal,
        "remainder": _rt_mod_1.remainder,
        "repeat": _rt_mod_1.repeat,
        "reshape": _rt_mod_1.reshape,
        "resize": _rt_mod_1.resize,
        "result_type": _rt_mod_1.result_type,
        "right_shift": _rt_mod_1.right_shift,
        "rint": _rt_mod_1.rint,
        "roll": _rt_mod_1.roll,
        "rollaxis": _rt_mod_1.rollaxis,
        "roots": _rt_mod_1.roots,
        "rot90": _rt_mod_1.rot90,
        "round": _rt_mod_1.round,
        "save": _rt_mod_1.save,
        "savez": _rt_mod_1.savez,
        "searchsorted": _rt_mod_1.searchsorted,
        "select": _rt_mod_1.select,
        "set_printoptions": _rt_mod_1.set_printoptions,
        "setdiff1d": _rt_mod_1.setdiff1d,
        "setxor1d": _rt_mod_1.setxor1d,
        "shape": _rt_mod_1.shape,
        "sign": _rt_mod_1.sign,
        "signbit": _rt_mod_1.signbit,
        "signedinteger": _rt_mod_1.signedinteger,
        "sin": _rt_mod_1.sin,
        "sinc": _rt_mod_1.sinc,
        "single": _rt_mod_1.single,
        "sinh": _rt_mod_1.sinh,
        "size": _rt_mod_1.size,
        "sort": _rt_mod_1.sort,
        "sort_complex": _rt_mod_1.sort_complex,
        "split": _rt_mod_1.split,
        "sqrt": _rt_mod_1.sqrt,
        "square": _rt_mod_1.square,
        "squeeze": _rt_mod_1.squeeze,
        "stack": _rt_mod_1.stack,
        "std": _rt_mod_1.std,
        "subtract": _rt_mod_1.subtract,
        "sum": _rt_mod_1.sum,
        "swapaxes": _rt_mod_1.swapaxes,
        "take": _rt_mod_1.take,
        "take_along_axis": _rt_mod_1.take_along_axis,
        "tan": _rt_mod_1.tan,
        "tanh": _rt_mod_1.tanh,
        "tensordot": _rt_mod_1.tensordot,
        "tile": _rt_mod_1.tile,
        "trace": _rt_mod_1.trace,
        "transpose": _rt_mod_1.transpose,
        "trapezoid": _rt_mod_1.trapezoid,
        "tri": _rt_mod_1.tri,
        "tril": _rt_mod_1.tril,
        "tril_indices": _rt_mod_1.tril_indices,
        "tril_indices_from": _rt_mod_1.tril_indices_from,
        "trim_zeros": _rt_mod_1.trim_zeros,
        "triu": _rt_mod_1.triu,
        "triu_indices": _rt_mod_1.triu_indices,
        "triu_indices_from": _rt_mod_1.triu_indices_from,
        "true_divide": _rt_mod_1.true_divide,
        "trunc": _rt_mod_1.trunc,
        "uint": _rt_mod_1.uint,
        "uint16": _rt_mod_1.uint16,
        "uint32": _rt_mod_1.uint32,
        "uint4": _rt_mod_1.uint4,
        "uint64": _rt_mod_1.uint64,
        "uint8": _rt_mod_1.uint8,
        "union1d": _rt_mod_1.union1d,
        "unique": _rt_mod_1.unique,
        "unique_all": _rt_mod_1.unique_all,
        "unique_counts": _rt_mod_1.unique_counts,
        "unique_inverse": _rt_mod_1.unique_inverse,
        "unique_values": _rt_mod_1.unique_values,
        "unpackbits": _rt_mod_1.unpackbits,
        "unravel_index": _rt_mod_1.unravel_index,
        "unsignedinteger": _rt_mod_1.unsignedinteger,
        "unstack": _rt_mod_1.unstack,
        "unwrap": _rt_mod_1.unwrap,
        "vander": _rt_mod_1.vander,
        "var": _rt_mod_1.var,
        "vdot": _rt_mod_1.vdot,
        "vecdot": _rt_mod_1.vecdot,
        "vectorize": _rt_mod_1.vectorize,
        "vsplit": _rt_mod_1.vsplit,
        "vstack": _rt_mod_1.vstack,
        "where": _rt_mod_1.where,
        "zeros": _rt_mod_1.zeros,
        "zeros_like": _rt_mod_1.zeros_like,
    }


def _build_table_2() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.numpy.linalg`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "cholesky": _rt_mod_2.cholesky,
        "cond": _rt_mod_2.cond,
        "cross": _rt_mod_2.cross,
        "det": _rt_mod_2.det,
        "diagonal": _rt_mod_2.diagonal,
        "eig": _rt_mod_2.eig,
        "eigh": _rt_mod_2.eigh,
        "eigvals": _rt_mod_2.eigvals,
        "eigvalsh": _rt_mod_2.eigvalsh,
        "inv": _rt_mod_2.inv,
        "lstsq": _rt_mod_2.lstsq,
        "matmul": _rt_mod_2.matmul,
        "matrix_norm": _rt_mod_2.matrix_norm,
        "matrix_power": _rt_mod_2.matrix_power,
        "matrix_rank": _rt_mod_2.matrix_rank,
        "matrix_transpose": _rt_mod_2.matrix_transpose,
        "multi_dot": _rt_mod_2.multi_dot,
        "norm": _rt_mod_2.norm,
        "outer": _rt_mod_2.outer,
        "pinv": _rt_mod_2.pinv,
        "qr": _rt_mod_2.qr,
        "slogdet": _rt_mod_2.slogdet,
        "solve": _rt_mod_2.solve,
        "svd": _rt_mod_2.svd,
        "svdvals": _rt_mod_2.svdvals,
        "tensordot": _rt_mod_2.tensordot,
        "tensorinv": _rt_mod_2.tensorinv,
        "tensorsolve": _rt_mod_2.tensorsolve,
        "trace": _rt_mod_2.trace,
        "vecdot": _rt_mod_2.vecdot,
        "vector_norm": _rt_mod_2.vector_norm,
    }


def _build_table_3() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.numpy.fft`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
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
        "rfft": _rt_mod_3.rfft,
        "rfft2": _rt_mod_3.rfft2,
        "rfftfreq": _rt_mod_3.rfftfreq,
        "rfftn": _rt_mod_3.rfftn,
    }


def _build_table_4() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.lax`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "ConvDimensionNumbers": _rt_mod_4.ConvDimensionNumbers,
        "GatherDimensionNumbers": _rt_mod_4.GatherDimensionNumbers,
        "GatherScatterMode": _rt_mod_4.GatherScatterMode,
        "Precision": _rt_mod_4.Precision,
        "RandomAlgorithm": _rt_mod_4.RandomAlgorithm,
        "RoundingMethod": _rt_mod_4.RoundingMethod,
        "ScatterDimensionNumbers": _rt_mod_4.ScatterDimensionNumbers,
        "abs": _rt_mod_4.abs,
        "acos": _rt_mod_4.acos,
        "acosh": _rt_mod_4.acosh,
        "add": _rt_mod_4.add,
        "after_all": _rt_mod_4.after_all,
        "all_gather": _rt_mod_4.all_gather,
        "all_to_all": _rt_mod_4.all_to_all,
        "approx_max_k": _rt_mod_4.approx_max_k,
        "approx_min_k": _rt_mod_4.approx_min_k,
        "argmax": _rt_mod_4.argmax,
        "argmin": _rt_mod_4.argmin,
        "asin": _rt_mod_4.asin,
        "asinh": _rt_mod_4.asinh,
        "associative_scan": _rt_mod_4.associative_scan,
        "atan": _rt_mod_4.atan,
        "atan2": _rt_mod_4.atan2,
        "atanh": _rt_mod_4.atanh,
        "axis_index": _rt_mod_4.axis_index,
        "batch_matmul": _rt_mod_4.batch_matmul,
        "bessel_i0e": _rt_mod_4.bessel_i0e,
        "bessel_i1e": _rt_mod_4.bessel_i1e,
        "betainc": _rt_mod_4.betainc,
        "bitcast_convert_type": _rt_mod_4.bitcast_convert_type,
        "bitwise_and": _rt_mod_4.bitwise_and,
        "bitwise_not": _rt_mod_4.bitwise_not,
        "bitwise_or": _rt_mod_4.bitwise_or,
        "bitwise_xor": _rt_mod_4.bitwise_xor,
        "broadcast": _rt_mod_4.broadcast,
        "broadcast_in_dim": _rt_mod_4.broadcast_in_dim,
        "broadcast_shapes": _rt_mod_4.broadcast_shapes,
        "broadcast_to_rank": _rt_mod_4.broadcast_to_rank,
        "broadcasted_iota": _rt_mod_4.broadcasted_iota,
        "cbrt": _rt_mod_4.cbrt,
        "ceil": _rt_mod_4.ceil,
        "clamp": _rt_mod_4.clamp,
        "clz": _rt_mod_4.clz,
        "collapse": _rt_mod_4.collapse,
        "complex": _rt_mod_4.complex,
        "concatenate": _rt_mod_4.concatenate,
        "cond": _rt_mod_4.cond,
        "conj": _rt_mod_4.conj,
        "conv": _rt_mod_4.conv,
        "conv_dimension_numbers": _rt_mod_4.conv_dimension_numbers,
        "conv_general_dilated": _rt_mod_4.conv_general_dilated,
        "conv_general_dilated_local": _rt_mod_4.conv_general_dilated_local,
        "conv_general_dilated_patches": _rt_mod_4.conv_general_dilated_patches,
        "conv_general_permutations": _rt_mod_4.conv_general_permutations,
        "conv_general_shape_tuple": _rt_mod_4.conv_general_shape_tuple,
        "conv_shape_tuple": _rt_mod_4.conv_shape_tuple,
        "conv_transpose": _rt_mod_4.conv_transpose,
        "conv_transpose_shape_tuple": _rt_mod_4.conv_transpose_shape_tuple,
        "conv_with_general_padding": _rt_mod_4.conv_with_general_padding,
        "convert_element_type": _rt_mod_4.convert_element_type,
        "cos": _rt_mod_4.cos,
        "cosh": _rt_mod_4.cosh,
        "create_token": _rt_mod_4.create_token,
        "cumlogsumexp": _rt_mod_4.cumlogsumexp,
        "cummax": _rt_mod_4.cummax,
        "cummin": _rt_mod_4.cummin,
        "cumprod": _rt_mod_4.cumprod,
        "cumsum": _rt_mod_4.cumsum,
        "custom_linear_solve": _rt_mod_4.custom_linear_solve,
        "custom_root": _rt_mod_4.custom_root,
        "digamma": _rt_mod_4.digamma,
        "div": _rt_mod_4.div,
        "dot": _rt_mod_4.dot,
        "dot_general": _rt_mod_4.dot_general,
        "dtype": _rt_mod_4.dtype,
        "dynamic_index_in_dim": _rt_mod_4.dynamic_index_in_dim,
        "dynamic_slice": _rt_mod_4.dynamic_slice,
        "dynamic_slice_in_dim": _rt_mod_4.dynamic_slice_in_dim,
        "dynamic_update_index_in_dim": _rt_mod_4.dynamic_update_index_in_dim,
        "dynamic_update_slice": _rt_mod_4.dynamic_update_slice,
        "dynamic_update_slice_in_dim": _rt_mod_4.dynamic_update_slice_in_dim,
        "eq": _rt_mod_4.eq,
        "erf": _rt_mod_4.erf,
        "erf_inv": _rt_mod_4.erf_inv,
        "erfc": _rt_mod_4.erfc,
        "exp": _rt_mod_4.exp,
        "exp2": _rt_mod_4.exp2,
        "expand_dims": _rt_mod_4.expand_dims,
        "expm1": _rt_mod_4.expm1,
        "fft": _rt_mod_4.fft,
        "floor": _rt_mod_4.floor,
        "fori_loop": _rt_mod_4.fori_loop,
        "full": _rt_mod_4.full,
        "full_like": _rt_mod_4.full_like,
        "gather": _rt_mod_4.gather,
        "ge": _rt_mod_4.ge,
        "gt": _rt_mod_4.gt,
        "igamma": _rt_mod_4.igamma,
        "igamma_grad_a": _rt_mod_4.igamma_grad_a,
        "igammac": _rt_mod_4.igammac,
        "imag": _rt_mod_4.imag,
        "index_in_dim": _rt_mod_4.index_in_dim,
        "index_take": _rt_mod_4.index_take,
        "integer_pow": _rt_mod_4.integer_pow,
        "iota": _rt_mod_4.iota,
        "is_finite": _rt_mod_4.is_finite,
        "le": _rt_mod_4.le,
        "lgamma": _rt_mod_4.lgamma,
        "linalg": _rt_mod_4.linalg,
        "log": _rt_mod_4.log,
        "log1p": _rt_mod_4.log1p,
        "logistic": _rt_mod_4.logistic,
        "lt": _rt_mod_4.lt,
        "map": _rt_mod_4.map,
        "max": _rt_mod_4.max,
        "min": _rt_mod_4.min,
        "mul": _rt_mod_4.mul,
        "ne": _rt_mod_4.ne,
        "neg": _rt_mod_4.neg,
        "nextafter": _rt_mod_4.nextafter,
        "pad": _rt_mod_4.pad,
        "padtype_to_pads": _rt_mod_4.padtype_to_pads,
        "pbroadcast": _rt_mod_4.pbroadcast,
        "platform_dependent": _rt_mod_4.platform_dependent,
        "pmax": _rt_mod_4.pmax,
        "pmean": _rt_mod_4.pmean,
        "pmin": _rt_mod_4.pmin,
        "polygamma": _rt_mod_4.polygamma,
        "population_count": _rt_mod_4.population_count,
        "pow": _rt_mod_4.pow,
        "ppermute": _rt_mod_4.ppermute,
        "pshuffle": _rt_mod_4.pshuffle,
        "psum": _rt_mod_4.psum,
        "psum_scatter": _rt_mod_4.psum_scatter,
        "pswapaxes": _rt_mod_4.pswapaxes,
        "ragged_dot": _rt_mod_4.ragged_dot,
        "random_gamma_grad": _rt_mod_4.random_gamma_grad,
        "real": _rt_mod_4.real,
        "reciprocal": _rt_mod_4.reciprocal,
        "reduce": _rt_mod_4.reduce,
        "reduce_precision": _rt_mod_4.reduce_precision,
        "reduce_window": _rt_mod_4.reduce_window,
        "reduce_window_shape_tuple": _rt_mod_4.reduce_window_shape_tuple,
        "rem": _rt_mod_4.rem,
        "reshape": _rt_mod_4.reshape,
        "rev": _rt_mod_4.rev,
        "rng_bit_generator": _rt_mod_4.rng_bit_generator,
        "rng_uniform": _rt_mod_4.rng_uniform,
        "round": _rt_mod_4.round,
        "rsqrt": _rt_mod_4.rsqrt,
        "scan": _rt_mod_4.scan,
        "scatter": _rt_mod_4.scatter,
        "scatter_add": _rt_mod_4.scatter_add,
        "scatter_apply": _rt_mod_4.scatter_apply,
        "scatter_max": _rt_mod_4.scatter_max,
        "scatter_min": _rt_mod_4.scatter_min,
        "scatter_mul": _rt_mod_4.scatter_mul,
        "select": _rt_mod_4.select,
        "select_n": _rt_mod_4.select_n,
        "shift_left": _rt_mod_4.shift_left,
        "shift_right_arithmetic": _rt_mod_4.shift_right_arithmetic,
        "shift_right_logical": _rt_mod_4.shift_right_logical,
        "sign": _rt_mod_4.sign,
        "sin": _rt_mod_4.sin,
        "sinh": _rt_mod_4.sinh,
        "slice": _rt_mod_4.slice,
        "slice_in_dim": _rt_mod_4.slice_in_dim,
        "sort": _rt_mod_4.sort,
        "sort_key_val": _rt_mod_4.sort_key_val,
        "sqrt": _rt_mod_4.sqrt,
        "square": _rt_mod_4.square,
        "squeeze": _rt_mod_4.squeeze,
        "stop_gradient": _rt_mod_4.stop_gradient,
        "sub": _rt_mod_4.sub,
        "switch": _rt_mod_4.switch,
        "tan": _rt_mod_4.tan,
        "tanh": _rt_mod_4.tanh,
        "top_k": _rt_mod_4.top_k,
        "transpose": _rt_mod_4.transpose,
        "while_loop": _rt_mod_4.while_loop,
        "with_sharding_constraint": _rt_mod_4.with_sharding_constraint,
        "zeta": _rt_mod_4.zeta,
    }


def _build_table_5() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.nn`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "celu": _rt_mod_5.celu,
        "elu": _rt_mod_5.elu,
        "gelu": _rt_mod_5.gelu,
        "glu": _rt_mod_5.glu,
        "hard_sigmoid": _rt_mod_5.hard_sigmoid,
        "hard_silu": _rt_mod_5.hard_silu,
        "hard_swish": _rt_mod_5.hard_swish,
        "hard_tanh": _rt_mod_5.hard_tanh,
        "leaky_relu": _rt_mod_5.leaky_relu,
        "log_sigmoid": _rt_mod_5.log_sigmoid,
        "log_softmax": _rt_mod_5.log_softmax,
        "logsumexp": _rt_mod_5.logsumexp,
        "mish": _rt_mod_5.mish,
        "one_hot": _rt_mod_5.one_hot,
        "relu": _rt_mod_5.relu,
        "relu6": _rt_mod_5.relu6,
        "selu": _rt_mod_5.selu,
        "sigmoid": _rt_mod_5.sigmoid,
        "silu": _rt_mod_5.silu,
        "softmax": _rt_mod_5.softmax,
        "softplus": _rt_mod_5.softplus,
        "sparse_plus": _rt_mod_5.sparse_plus,
        "sparse_sigmoid": _rt_mod_5.sparse_sigmoid,
        "squareplus": _rt_mod_5.squareplus,
        "standardize": _rt_mod_5.standardize,
        "swish": _rt_mod_5.swish,
        "tanh": _rt_mod_5.tanh,
    }


def _build_table_6() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.random`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "PRNGKey": _rt_mod_6.PRNGKey,
        "ball": _rt_mod_6.ball,
        "bernoulli": _rt_mod_6.bernoulli,
        "beta": _rt_mod_6.beta,
        "binomial": _rt_mod_6.binomial,
        "bits": _rt_mod_6.bits,
        "categorical": _rt_mod_6.categorical,
        "cauchy": _rt_mod_6.cauchy,
        "chisquare": _rt_mod_6.chisquare,
        "choice": _rt_mod_6.choice,
        "clone": _rt_mod_6.clone,
        "dirichlet": _rt_mod_6.dirichlet,
        "double_sided_maxwell": _rt_mod_6.double_sided_maxwell,
        "exponential": _rt_mod_6.exponential,
        "f": _rt_mod_6.f,
        "gamma": _rt_mod_6.gamma,
        "generalized_normal": _rt_mod_6.generalized_normal,
        "geometric": _rt_mod_6.geometric,
        "gumbel": _rt_mod_6.gumbel,
        "key": _rt_mod_6.key,
        "key_data": _rt_mod_6.key_data,
        "key_impl": _rt_mod_6.key_impl,
        "laplace": _rt_mod_6.laplace,
        "loggamma": _rt_mod_6.loggamma,
        "logistic": _rt_mod_6.logistic,
        "lognormal": _rt_mod_6.lognormal,
        "maxwell": _rt_mod_6.maxwell,
        "multivariate_normal": _rt_mod_6.multivariate_normal,
        "normal": _rt_mod_6.normal,
        "orthogonal": _rt_mod_6.orthogonal,
        "pareto": _rt_mod_6.pareto,
        "permutation": _rt_mod_6.permutation,
        "poisson": _rt_mod_6.poisson,
        "rademacher": _rt_mod_6.rademacher,
        "randint": _rt_mod_6.randint,
        "rayleigh": _rt_mod_6.rayleigh,
        "split": _rt_mod_6.split,
        "t": _rt_mod_6.t,
        "triangular": _rt_mod_6.triangular,
        "truncated_normal": _rt_mod_6.truncated_normal,
        "uniform": _rt_mod_6.uniform,
        "wald": _rt_mod_6.wald,
        "weibull_min": _rt_mod_6.weibull_min,
        "wrap_key_data": _rt_mod_6.wrap_key_data,
    }


def _build_table_7() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.scipy`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "cluster": _rt_mod_7_cluster,
        "fft": _rt_mod_7_fft,
        "interpolate": _rt_mod_7_interpolate,
        "linalg": _rt_mod_9,
        "signal": _rt_mod_10,
        "sparse": _rt_mod_7_sparse,
        "special": _rt_mod_8,
        "stats": _rt_mod_7_stats,
    }


def _build_table_8() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.scipy.special`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "bernoulli": _rt_mod_8.bernoulli,
        "beta": _rt_mod_8.beta,
        "betainc": _rt_mod_8.betainc,
        "digamma": _rt_mod_8.digamma,
        "entr": _rt_mod_8.entr,
        "erf": _rt_mod_8.erf,
        "erfc": _rt_mod_8.erfc,
        "erfinv": _rt_mod_8.erfinv,
        "expit": _rt_mod_8.expit,
        "gamma": _rt_mod_8.gamma,
        "gammainc": _rt_mod_8.gammainc,
        "gammaincc": _rt_mod_8.gammaincc,
        "gammaln": _rt_mod_8.gammaln,
        "i0": _rt_mod_8.i0,
        "i0e": _rt_mod_8.i0e,
        "i1": _rt_mod_8.i1,
        "i1e": _rt_mod_8.i1e,
        "kl_div": _rt_mod_8.kl_div,
        "log_ndtr": _rt_mod_8.log_ndtr,
        "logit": _rt_mod_8.logit,
        "logsumexp": _rt_mod_8.logsumexp,
        "multigammaln": _rt_mod_8.multigammaln,
        "ndtr": _rt_mod_8.ndtr,
        "ndtri": _rt_mod_8.ndtri,
        "polygamma": _rt_mod_8.polygamma,
        "xlog1py": _rt_mod_8.xlog1py,
        "xlogy": _rt_mod_8.xlogy,
        "zeta": _rt_mod_8.zeta,
    }


def _build_table_9() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.scipy.linalg`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "cho_solve": _rt_mod_9.cho_solve,
        "cholesky": _rt_mod_9.cholesky,
        "det": _rt_mod_9.det,
        "eigh": _rt_mod_9.eigh,
        "eigh_tridiagonal": _rt_mod_9.eigh_tridiagonal,
        "expm": _rt_mod_9.expm,
        "hessenberg": _rt_mod_9.hessenberg,
        "inv": _rt_mod_9.inv,
        "lu": _rt_mod_9.lu,
        "lu_factor": _rt_mod_9.lu_factor,
        "lu_solve": _rt_mod_9.lu_solve,
        "polar": _rt_mod_9.polar,
        "qr": _rt_mod_9.qr,
        "schur": _rt_mod_9.schur,
        "solve": _rt_mod_9.solve,
        "solve_triangular": _rt_mod_9.solve_triangular,
        "sqrtm": _rt_mod_9.sqrtm,
        "svd": _rt_mod_9.svd,
    }


def _build_table_10() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.scipy.signal`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "convolve": _rt_mod_10.convolve,
        "convolve2d": _rt_mod_10.convolve2d,
        "correlate": _rt_mod_10.correlate,
        "detrend": _rt_mod_10.detrend,
        "fftconvolve": _rt_mod_10.fftconvolve,
        "istft": _rt_mod_10.istft,
        "stft": _rt_mod_10.stft,
        "welch": _rt_mod_10.welch,
    }


def _build_table_11() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `jax.image`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "resize": _rt_mod_11.resize,
    }


_TABLE_BUILDERS: dict[int, Callable[[], dict[str, BackendOperand | types.ModuleType]]] = {
    id(_rt_mod_0): _build_table_0,
    id(_rt_mod_1): _build_table_1,
    id(_rt_mod_2): _build_table_2,
    id(_rt_mod_3): _build_table_3,
    id(_rt_mod_4): _build_table_4,
    id(_rt_mod_5): _build_table_5,
    id(_rt_mod_6): _build_table_6,
    id(_rt_mod_7): _build_table_7,
    id(_rt_mod_8): _build_table_8,
    id(_rt_mod_9): _build_table_9,
    id(_rt_mod_10): _build_table_10,
    id(_rt_mod_11): _build_table_11,
}


def extract_jax_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `jax` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("jax", extract_jax_module_bindings)
register_module_binding_extractor("jax.numpy", extract_jax_module_bindings)
register_module_binding_extractor("jax.numpy.linalg", extract_jax_module_bindings)
register_module_binding_extractor("jax.numpy.fft", extract_jax_module_bindings)
register_module_binding_extractor("jax.lax", extract_jax_module_bindings)
register_module_binding_extractor("jax.nn", extract_jax_module_bindings)
register_module_binding_extractor("jax.random", extract_jax_module_bindings)
register_module_binding_extractor("jax.scipy", extract_jax_module_bindings)
register_module_binding_extractor("jax.scipy.special", extract_jax_module_bindings)
register_module_binding_extractor("jax.scipy.linalg", extract_jax_module_bindings)
register_module_binding_extractor("jax.scipy.signal", extract_jax_module_bindings)
register_module_binding_extractor("jax.image", extract_jax_module_bindings)

__all__ = ["JaxRuntimeProtocol", "extract_jax_module_bindings"]
