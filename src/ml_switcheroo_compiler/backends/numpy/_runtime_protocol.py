"""Snapshot-grounded static runtime protocols and symbol tables for the NumPy and SciPy backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import numpy as _rt_mod_0
import numpy.fft as _rt_mod_2
import numpy.lib as _rt_mod_5
import numpy.lib.stride_tricks as _rt_mod_6
import numpy.linalg as _rt_mod_1
import numpy.random as _rt_mod_3
import scipy as _rt_mod_7
import scipy.fft as _rt_mod_10
import scipy.linalg as _rt_mod_9
import scipy.ndimage as _rt_mod_12
import scipy.signal as _rt_mod_11
import scipy.special as _rt_mod_8

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class NumpyRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `numpy` (<= 20 members)."""

    abs: BackendOperand
    absolute: BackendOperand
    add: BackendOperand
    all: BackendOperand
    allclose: BackendOperand
    amax: BackendOperand
    amin: BackendOperand
    angle: BackendOperand
    any: BackendOperand
    append: BackendOperand
    apply_along_axis: BackendOperand
    apply_over_axes: BackendOperand
    arange: BackendOperand
    arccos: BackendOperand
    arccosh: BackendOperand
    arcsin: BackendOperand
    arcsinh: BackendOperand
    arctan: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numpy`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "False_": _rt_mod_0.False_,
        "ScalarType": _rt_mod_0.ScalarType,
        "True_": _rt_mod_0.True_,
        "abs": _rt_mod_0.abs,
        "absolute": _rt_mod_0.absolute,
        "add": _rt_mod_0.add,
        "all": _rt_mod_0.all,
        "allclose": _rt_mod_0.allclose,
        "amax": _rt_mod_0.amax,
        "amin": _rt_mod_0.amin,
        "angle": _rt_mod_0.angle,
        "any": _rt_mod_0.any,
        "append": _rt_mod_0.append,
        "apply_along_axis": _rt_mod_0.apply_along_axis,
        "apply_over_axes": _rt_mod_0.apply_over_axes,
        "arange": _rt_mod_0.arange,
        "arccos": _rt_mod_0.arccos,
        "arccosh": _rt_mod_0.arccosh,
        "arcsin": _rt_mod_0.arcsin,
        "arcsinh": _rt_mod_0.arcsinh,
        "arctan": _rt_mod_0.arctan,
        "arctan2": _rt_mod_0.arctan2,
        "arctanh": _rt_mod_0.arctanh,
        "argmax": _rt_mod_0.argmax,
        "argmin": _rt_mod_0.argmin,
        "argpartition": _rt_mod_0.argpartition,
        "argsort": _rt_mod_0.argsort,
        "argwhere": _rt_mod_0.argwhere,
        "around": _rt_mod_0.around,
        "array": _rt_mod_0.array,
        "array2string": _rt_mod_0.array2string,
        "array_equal": _rt_mod_0.array_equal,
        "array_equiv": _rt_mod_0.array_equiv,
        "array_repr": _rt_mod_0.array_repr,
        "array_split": _rt_mod_0.array_split,
        "array_str": _rt_mod_0.array_str,
        "asanyarray": _rt_mod_0.asanyarray,
        "asarray": _rt_mod_0.asarray,
        "ascontiguousarray": _rt_mod_0.ascontiguousarray,
        "asfortranarray": _rt_mod_0.asfortranarray,
        "asmatrix": _rt_mod_0.asmatrix,
        "atleast_1d": _rt_mod_0.atleast_1d,
        "atleast_2d": _rt_mod_0.atleast_2d,
        "atleast_3d": _rt_mod_0.atleast_3d,
        "average": _rt_mod_0.average,
        "bartlett": _rt_mod_0.bartlett,
        "base_repr": _rt_mod_0.base_repr,
        "binary_repr": _rt_mod_0.binary_repr,
        "bincount": _rt_mod_0.bincount,
        "bitwise_and": _rt_mod_0.bitwise_and,
        "bitwise_not": _rt_mod_0.bitwise_not,
        "bitwise_or": _rt_mod_0.bitwise_or,
        "bitwise_xor": _rt_mod_0.bitwise_xor,
        "blackman": _rt_mod_0.blackman,
        "block": _rt_mod_0.block,
        "bool_": _rt_mod_0.bool_,
        "broadcast": _rt_mod_0.broadcast,
        "broadcast_arrays": _rt_mod_0.broadcast_arrays,
        "broadcast_shapes": _rt_mod_0.broadcast_shapes,
        "broadcast_to": _rt_mod_0.broadcast_to,
        "busday_count": _rt_mod_0.busday_count,
        "busday_offset": _rt_mod_0.busday_offset,
        "busdaycalendar": _rt_mod_0.busdaycalendar,
        "byte": _rt_mod_0.byte,
        "c_": _rt_mod_0.c_,
        "can_cast": _rt_mod_0.can_cast,
        "cbrt": _rt_mod_0.cbrt,
        "cdouble": _rt_mod_0.cdouble,
        "ceil": _rt_mod_0.ceil,
        "char": _rt_mod_0.char,
        "character": _rt_mod_0.character,
        "choose": _rt_mod_0.choose,
        "clip": _rt_mod_0.clip,
        "column_stack": _rt_mod_0.column_stack,
        "complex128": _rt_mod_0.complex128,
        "complex64": _rt_mod_0.complex64,
        "complexfloating": _rt_mod_0.complexfloating,
        "compress": _rt_mod_0.compress,
        "concatenate": _rt_mod_0.concatenate,
        "conj": _rt_mod_0.conj,
        "conjugate": _rt_mod_0.conjugate,
        "convolve": _rt_mod_0.convolve,
        "copy": _rt_mod_0.copy,
        "copysign": _rt_mod_0.copysign,
        "copyto": _rt_mod_0.copyto,
        "core": _rt_mod_0.core,
        "corrcoef": _rt_mod_0.corrcoef,
        "correlate": _rt_mod_0.correlate,
        "cos": _rt_mod_0.cos,
        "cosh": _rt_mod_0.cosh,
        "count_nonzero": _rt_mod_0.count_nonzero,
        "cov": _rt_mod_0.cov,
        "cross": _rt_mod_0.cross,
        "csingle": _rt_mod_0.csingle,
        "cumprod": _rt_mod_0.cumprod,
        "cumsum": _rt_mod_0.cumsum,
        "datetime64": _rt_mod_0.datetime64,
        "datetime_as_string": _rt_mod_0.datetime_as_string,
        "deg2rad": _rt_mod_0.deg2rad,
        "degrees": _rt_mod_0.degrees,
        "delete": _rt_mod_0.delete,
        "diag": _rt_mod_0.diag,
        "diag_indices": _rt_mod_0.diag_indices,
        "diag_indices_from": _rt_mod_0.diag_indices_from,
        "diagflat": _rt_mod_0.diagflat,
        "diagonal": _rt_mod_0.diagonal,
        "diff": _rt_mod_0.diff,
        "digitize": _rt_mod_0.digitize,
        "divide": _rt_mod_0.divide,
        "divmod": _rt_mod_0.divmod,
        "dot": _rt_mod_0.dot,
        "double": _rt_mod_0.double,
        "dsplit": _rt_mod_0.dsplit,
        "dstack": _rt_mod_0.dstack,
        "dtype": _rt_mod_0.dtype,
        "dtypes": _rt_mod_0.dtypes,
        "e": _rt_mod_0.e,
        "ediff1d": _rt_mod_0.ediff1d,
        "einsum": _rt_mod_0.einsum,
        "einsum_path": _rt_mod_0.einsum_path,
        "empty": _rt_mod_0.empty,
        "empty_like": _rt_mod_0.empty_like,
        "equal": _rt_mod_0.equal,
        "errstate": _rt_mod_0.errstate,
        "euler_gamma": _rt_mod_0.euler_gamma,
        "exceptions": _rt_mod_0.exceptions,
        "exp": _rt_mod_0.exp,
        "exp2": _rt_mod_0.exp2,
        "expand_dims": _rt_mod_0.expand_dims,
        "expm1": _rt_mod_0.expm1,
        "extract": _rt_mod_0.extract,
        "eye": _rt_mod_0.eye,
        "fabs": _rt_mod_0.fabs,
        "fft": _rt_mod_0.fft,
        "fill_diagonal": _rt_mod_0.fill_diagonal,
        "finfo": _rt_mod_0.finfo,
        "fix": _rt_mod_0.fix,
        "flatnonzero": _rt_mod_0.flatnonzero,
        "flexible": _rt_mod_0.flexible,
        "flip": _rt_mod_0.flip,
        "fliplr": _rt_mod_0.fliplr,
        "flipud": _rt_mod_0.flipud,
        "float16": _rt_mod_0.float16,
        "float32": _rt_mod_0.float32,
        "float64": _rt_mod_0.float64,
        "float_power": _rt_mod_0.float_power,
        "floating": _rt_mod_0.floating,
        "floor": _rt_mod_0.floor,
        "floor_divide": _rt_mod_0.floor_divide,
        "fmax": _rt_mod_0.fmax,
        "fmin": _rt_mod_0.fmin,
        "fmod": _rt_mod_0.fmod,
        "format_float_positional": _rt_mod_0.format_float_positional,
        "format_float_scientific": _rt_mod_0.format_float_scientific,
        "frexp": _rt_mod_0.frexp,
        "from_dlpack": _rt_mod_0.from_dlpack,
        "frombuffer": _rt_mod_0.frombuffer,
        "fromfile": _rt_mod_0.fromfile,
        "fromfunction": _rt_mod_0.fromfunction,
        "fromiter": _rt_mod_0.fromiter,
        "frompyfunc": _rt_mod_0.frompyfunc,
        "fromregex": _rt_mod_0.fromregex,
        "fromstring": _rt_mod_0.fromstring,
        "full": _rt_mod_0.full,
        "full_like": _rt_mod_0.full_like,
        "gcd": _rt_mod_0.gcd,
        "generic": _rt_mod_0.generic,
        "genfromtxt": _rt_mod_0.genfromtxt,
        "geomspace": _rt_mod_0.geomspace,
        "get_printoptions": _rt_mod_0.get_printoptions,
        "getbufsize": _rt_mod_0.getbufsize,
        "geterr": _rt_mod_0.geterr,
        "geterrcall": _rt_mod_0.geterrcall,
        "gradient": _rt_mod_0.gradient,
        "greater": _rt_mod_0.greater,
        "greater_equal": _rt_mod_0.greater_equal,
        "half": _rt_mod_0.half,
        "hamming": _rt_mod_0.hamming,
        "hanning": _rt_mod_0.hanning,
        "heaviside": _rt_mod_0.heaviside,
        "histogram": _rt_mod_0.histogram,
        "histogram2d": _rt_mod_0.histogram2d,
        "histogram_bin_edges": _rt_mod_0.histogram_bin_edges,
        "histogramdd": _rt_mod_0.histogramdd,
        "hsplit": _rt_mod_0.hsplit,
        "hstack": _rt_mod_0.hstack,
        "hypot": _rt_mod_0.hypot,
        "i0": _rt_mod_0.i0,
        "identity": _rt_mod_0.identity,
        "iinfo": _rt_mod_0.iinfo,
        "imag": _rt_mod_0.imag,
        "indices": _rt_mod_0.indices,
        "inexact": _rt_mod_0.inexact,
        "inf": _rt_mod_0.inf,
        "info": _rt_mod_0.info,
        "inner": _rt_mod_0.inner,
        "insert": _rt_mod_0.insert,
        "int16": _rt_mod_0.int16,
        "int32": _rt_mod_0.int32,
        "int64": _rt_mod_0.int64,
        "int8": _rt_mod_0.int8,
        "int_": _rt_mod_0.int_,
        "intc": _rt_mod_0.intc,
        "integer": _rt_mod_0.integer,
        "interp": _rt_mod_0.interp,
        "intersect1d": _rt_mod_0.intersect1d,
        "intp": _rt_mod_0.intp,
        "invert": _rt_mod_0.invert,
        "is_busday": _rt_mod_0.is_busday,
        "isclose": _rt_mod_0.isclose,
        "iscomplex": _rt_mod_0.iscomplex,
        "iscomplexobj": _rt_mod_0.iscomplexobj,
        "isfinite": _rt_mod_0.isfinite,
        "isfortran": _rt_mod_0.isfortran,
        "isin": _rt_mod_0.isin,
        "isinf": _rt_mod_0.isinf,
        "isnan": _rt_mod_0.isnan,
        "isnat": _rt_mod_0.isnat,
        "isneginf": _rt_mod_0.isneginf,
        "isposinf": _rt_mod_0.isposinf,
        "isreal": _rt_mod_0.isreal,
        "isrealobj": _rt_mod_0.isrealobj,
        "isscalar": _rt_mod_0.isscalar,
        "issubdtype": _rt_mod_0.issubdtype,
        "iterable": _rt_mod_0.iterable,
        "ix_": _rt_mod_0.ix_,
        "kaiser": _rt_mod_0.kaiser,
        "kron": _rt_mod_0.kron,
        "lcm": _rt_mod_0.lcm,
        "ldexp": _rt_mod_0.ldexp,
        "left_shift": _rt_mod_0.left_shift,
        "less": _rt_mod_0.less,
        "less_equal": _rt_mod_0.less_equal,
        "lexsort": _rt_mod_0.lexsort,
        "lib": _rt_mod_0.lib,
        "linalg": _rt_mod_0.linalg,
        "linspace": _rt_mod_0.linspace,
        "load": _rt_mod_0.load,
        "loadtxt": _rt_mod_0.loadtxt,
        "log": _rt_mod_0.log,
        "log10": _rt_mod_0.log10,
        "log1p": _rt_mod_0.log1p,
        "log2": _rt_mod_0.log2,
        "logaddexp": _rt_mod_0.logaddexp,
        "logaddexp2": _rt_mod_0.logaddexp2,
        "logical_and": _rt_mod_0.logical_and,
        "logical_not": _rt_mod_0.logical_not,
        "logical_or": _rt_mod_0.logical_or,
        "logical_xor": _rt_mod_0.logical_xor,
        "logspace": _rt_mod_0.logspace,
        "longlong": _rt_mod_0.longlong,
        "ma": _rt_mod_0.ma,
        "mask_indices": _rt_mod_0.mask_indices,
        "matmul": _rt_mod_0.matmul,
        "matrix": _rt_mod_0.matrix,
        "max": _rt_mod_0.max,
        "maximum": _rt_mod_0.maximum,
        "may_share_memory": _rt_mod_0.may_share_memory,
        "mean": _rt_mod_0.mean,
        "median": _rt_mod_0.median,
        "memmap": _rt_mod_0.memmap,
        "meshgrid": _rt_mod_0.meshgrid,
        "mgrid": _rt_mod_0.mgrid,
        "min": _rt_mod_0.min,
        "min_scalar_type": _rt_mod_0.min_scalar_type,
        "minimum": _rt_mod_0.minimum,
        "mintypecode": _rt_mod_0.mintypecode,
        "mod": _rt_mod_0.mod,
        "modf": _rt_mod_0.modf,
        "moveaxis": _rt_mod_0.moveaxis,
        "multiply": _rt_mod_0.multiply,
        "nan": _rt_mod_0.nan,
        "nan_to_num": _rt_mod_0.nan_to_num,
        "nanargmax": _rt_mod_0.nanargmax,
        "nanargmin": _rt_mod_0.nanargmin,
        "nancumprod": _rt_mod_0.nancumprod,
        "nancumsum": _rt_mod_0.nancumsum,
        "nanmax": _rt_mod_0.nanmax,
        "nanmean": _rt_mod_0.nanmean,
        "nanmedian": _rt_mod_0.nanmedian,
        "nanmin": _rt_mod_0.nanmin,
        "nanpercentile": _rt_mod_0.nanpercentile,
        "nanprod": _rt_mod_0.nanprod,
        "nanquantile": _rt_mod_0.nanquantile,
        "nanstd": _rt_mod_0.nanstd,
        "nansum": _rt_mod_0.nansum,
        "nanvar": _rt_mod_0.nanvar,
        "ndarray": _rt_mod_0.ndarray,
        "ndenumerate": _rt_mod_0.ndenumerate,
        "ndim": _rt_mod_0.ndim,
        "ndindex": _rt_mod_0.ndindex,
        "nditer": _rt_mod_0.nditer,
        "negative": _rt_mod_0.negative,
        "nextafter": _rt_mod_0.nextafter,
        "nonzero": _rt_mod_0.nonzero,
        "not_equal": _rt_mod_0.not_equal,
        "number": _rt_mod_0.number,
        "object_": _rt_mod_0.object_,
        "ogrid": _rt_mod_0.ogrid,
        "ones": _rt_mod_0.ones,
        "ones_like": _rt_mod_0.ones_like,
        "outer": _rt_mod_0.outer,
        "packbits": _rt_mod_0.packbits,
        "pad": _rt_mod_0.pad,
        "partition": _rt_mod_0.partition,
        "percentile": _rt_mod_0.percentile,
        "pi": _rt_mod_0.pi,
        "piecewise": _rt_mod_0.piecewise,
        "place": _rt_mod_0.place,
        "poly": _rt_mod_0.poly,
        "poly1d": _rt_mod_0.poly1d,
        "polyadd": _rt_mod_0.polyadd,
        "polyder": _rt_mod_0.polyder,
        "polydiv": _rt_mod_0.polydiv,
        "polyfit": _rt_mod_0.polyfit,
        "polyint": _rt_mod_0.polyint,
        "polymul": _rt_mod_0.polymul,
        "polynomial": _rt_mod_0.polynomial,
        "polysub": _rt_mod_0.polysub,
        "polyval": _rt_mod_0.polyval,
        "positive": _rt_mod_0.positive,
        "power": _rt_mod_0.power,
        "printoptions": _rt_mod_0.printoptions,
        "prod": _rt_mod_0.prod,
        "promote_types": _rt_mod_0.promote_types,
        "ptp": _rt_mod_0.ptp,
        "put": _rt_mod_0.put,
        "put_along_axis": _rt_mod_0.put_along_axis,
        "putmask": _rt_mod_0.putmask,
        "quantile": _rt_mod_0.quantile,
        "r_": _rt_mod_0.r_,
        "rad2deg": _rt_mod_0.rad2deg,
        "radians": _rt_mod_0.radians,
        "random": _rt_mod_0.random,
        "ravel": _rt_mod_0.ravel,
        "ravel_multi_index": _rt_mod_0.ravel_multi_index,
        "real": _rt_mod_0.real,
        "recarray": _rt_mod_0.recarray,
        "reciprocal": _rt_mod_0.reciprocal,
        "record": _rt_mod_0.record,
        "remainder": _rt_mod_0.remainder,
        "repeat": _rt_mod_0.repeat,
        "require": _rt_mod_0.require,
        "reshape": _rt_mod_0.reshape,
        "resize": _rt_mod_0.resize,
        "result_type": _rt_mod_0.result_type,
        "right_shift": _rt_mod_0.right_shift,
        "rint": _rt_mod_0.rint,
        "roll": _rt_mod_0.roll,
        "rollaxis": _rt_mod_0.rollaxis,
        "roots": _rt_mod_0.roots,
        "rot90": _rt_mod_0.rot90,
        "round": _rt_mod_0.round,
        "save": _rt_mod_0.save,
        "savetxt": _rt_mod_0.savetxt,
        "savez": _rt_mod_0.savez,
        "savez_compressed": _rt_mod_0.savez_compressed,
        "searchsorted": _rt_mod_0.searchsorted,
        "select": _rt_mod_0.select,
        "set_printoptions": _rt_mod_0.set_printoptions,
        "setbufsize": _rt_mod_0.setbufsize,
        "setdiff1d": _rt_mod_0.setdiff1d,
        "seterr": _rt_mod_0.seterr,
        "seterrcall": _rt_mod_0.seterrcall,
        "setxor1d": _rt_mod_0.setxor1d,
        "shape": _rt_mod_0.shape,
        "shares_memory": _rt_mod_0.shares_memory,
        "short": _rt_mod_0.short,
        "sign": _rt_mod_0.sign,
        "signbit": _rt_mod_0.signbit,
        "signedinteger": _rt_mod_0.signedinteger,
        "sin": _rt_mod_0.sin,
        "sinc": _rt_mod_0.sinc,
        "single": _rt_mod_0.single,
        "sinh": _rt_mod_0.sinh,
        "size": _rt_mod_0.size,
        "sort": _rt_mod_0.sort,
        "sort_complex": _rt_mod_0.sort_complex,
        "spacing": _rt_mod_0.spacing,
        "split": _rt_mod_0.split,
        "sqrt": _rt_mod_0.sqrt,
        "square": _rt_mod_0.square,
        "squeeze": _rt_mod_0.squeeze,
        "stack": _rt_mod_0.stack,
        "std": _rt_mod_0.std,
        "str_": _rt_mod_0.str_,
        "subtract": _rt_mod_0.subtract,
        "sum": _rt_mod_0.sum,
        "swapaxes": _rt_mod_0.swapaxes,
        "take": _rt_mod_0.take,
        "take_along_axis": _rt_mod_0.take_along_axis,
        "tan": _rt_mod_0.tan,
        "tanh": _rt_mod_0.tanh,
        "tensordot": _rt_mod_0.tensordot,
        "test": _rt_mod_0.test,
        "tile": _rt_mod_0.tile,
        "timedelta64": _rt_mod_0.timedelta64,
        "trace": _rt_mod_0.trace,
        "transpose": _rt_mod_0.transpose,
        "tri": _rt_mod_0.tri,
        "tril": _rt_mod_0.tril,
        "tril_indices": _rt_mod_0.tril_indices,
        "tril_indices_from": _rt_mod_0.tril_indices_from,
        "trim_zeros": _rt_mod_0.trim_zeros,
        "triu": _rt_mod_0.triu,
        "triu_indices": _rt_mod_0.triu_indices,
        "triu_indices_from": _rt_mod_0.triu_indices_from,
        "true_divide": _rt_mod_0.true_divide,
        "trunc": _rt_mod_0.trunc,
        "typecodes": _rt_mod_0.typecodes,
        "typename": _rt_mod_0.typename,
        "typing": _rt_mod_0.typing,
        "ubyte": _rt_mod_0.ubyte,
        "ufunc": _rt_mod_0.ufunc,
        "uint": _rt_mod_0.uint,
        "uint16": _rt_mod_0.uint16,
        "uint32": _rt_mod_0.uint32,
        "uint64": _rt_mod_0.uint64,
        "uint8": _rt_mod_0.uint8,
        "uintc": _rt_mod_0.uintc,
        "uintp": _rt_mod_0.uintp,
        "ulonglong": _rt_mod_0.ulonglong,
        "union1d": _rt_mod_0.union1d,
        "unique": _rt_mod_0.unique,
        "unpackbits": _rt_mod_0.unpackbits,
        "unravel_index": _rt_mod_0.unravel_index,
        "unsignedinteger": _rt_mod_0.unsignedinteger,
        "unwrap": _rt_mod_0.unwrap,
        "ushort": _rt_mod_0.ushort,
        "vander": _rt_mod_0.vander,
        "var": _rt_mod_0.var,
        "vdot": _rt_mod_0.vdot,
        "vectorize": _rt_mod_0.vectorize,
        "version": _rt_mod_0.version,
        "void": _rt_mod_0.void,
        "vsplit": _rt_mod_0.vsplit,
        "vstack": _rt_mod_0.vstack,
        "where": _rt_mod_0.where,
        "zeros": _rt_mod_0.zeros,
        "zeros_like": _rt_mod_0.zeros_like,
    }


def _build_table_1() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numpy.linalg`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "LinAlgError": _rt_mod_1.LinAlgError,
        "cholesky": _rt_mod_1.cholesky,
        "cond": _rt_mod_1.cond,
        "det": _rt_mod_1.det,
        "eig": _rt_mod_1.eig,
        "eigh": _rt_mod_1.eigh,
        "eigvals": _rt_mod_1.eigvals,
        "eigvalsh": _rt_mod_1.eigvalsh,
        "inv": _rt_mod_1.inv,
        "lstsq": _rt_mod_1.lstsq,
        "matrix_power": _rt_mod_1.matrix_power,
        "matrix_rank": _rt_mod_1.matrix_rank,
        "multi_dot": _rt_mod_1.multi_dot,
        "norm": _rt_mod_1.norm,
        "pinv": _rt_mod_1.pinv,
        "qr": _rt_mod_1.qr,
        "slogdet": _rt_mod_1.slogdet,
        "solve": _rt_mod_1.solve,
        "svd": _rt_mod_1.svd,
        "tensorinv": _rt_mod_1.tensorinv,
        "tensorsolve": _rt_mod_1.tensorsolve,
    }


def _build_table_2() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numpy.fft`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "fft": _rt_mod_2.fft,
        "fft2": _rt_mod_2.fft2,
        "fftfreq": _rt_mod_2.fftfreq,
        "fftn": _rt_mod_2.fftn,
        "fftshift": _rt_mod_2.fftshift,
        "hfft": _rt_mod_2.hfft,
        "ifft": _rt_mod_2.ifft,
        "ifft2": _rt_mod_2.ifft2,
        "ifftn": _rt_mod_2.ifftn,
        "ifftshift": _rt_mod_2.ifftshift,
        "ihfft": _rt_mod_2.ihfft,
        "irfft": _rt_mod_2.irfft,
        "irfft2": _rt_mod_2.irfft2,
        "irfftn": _rt_mod_2.irfftn,
        "rfft": _rt_mod_2.rfft,
        "rfft2": _rt_mod_2.rfft2,
        "rfftfreq": _rt_mod_2.rfftfreq,
        "rfftn": _rt_mod_2.rfftn,
    }


def _build_table_3() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numpy.random`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Generator": _rt_mod_3.Generator,
        "Philox": _rt_mod_3.Philox,
        "beta": _rt_mod_3.beta,
        "binomial": _rt_mod_3.binomial,
        "bytes": _rt_mod_3.bytes,
        "chisquare": _rt_mod_3.chisquare,
        "choice": _rt_mod_3.choice,
        "default_rng": _rt_mod_3.default_rng,
        "dirichlet": _rt_mod_3.dirichlet,
        "exponential": _rt_mod_3.exponential,
        "f": _rt_mod_3.f,
        "gamma": _rt_mod_3.gamma,
        "geometric": _rt_mod_3.geometric,
        "gumbel": _rt_mod_3.gumbel,
        "laplace": _rt_mod_3.laplace,
        "logistic": _rt_mod_3.logistic,
        "lognormal": _rt_mod_3.lognormal,
        "multinomial": _rt_mod_3.multinomial,
        "multivariate_normal": _rt_mod_3.multivariate_normal,
        "normal": _rt_mod_3.normal,
        "pareto": _rt_mod_3.pareto,
        "permutation": _rt_mod_3.permutation,
        "poisson": _rt_mod_3.poisson,
        "power": _rt_mod_3.power,
        "rand": _rt_mod_3.rand,
        "randint": _rt_mod_3.randint,
        "randn": _rt_mod_3.randn,
        "random": _rt_mod_3.random,
        "rayleigh": _rt_mod_3.rayleigh,
        "sample": _rt_mod_3.sample,
        "seed": _rt_mod_3.seed,
        "shuffle": _rt_mod_3.shuffle,
        "standard_normal": _rt_mod_3.standard_normal,
        "triangular": _rt_mod_3.triangular,
        "uniform": _rt_mod_3.uniform,
        "wald": _rt_mod_3.wald,
    }


def _build_table_4() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numpy.lib`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "add_newdoc": _rt_mod_5.add_newdoc,
        "format": _rt_mod_5.format,
        "stride_tricks": _rt_mod_5.stride_tricks,
    }


def _build_table_5() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `numpy.lib.stride_tricks`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "as_strided": _rt_mod_6.as_strided,
    }


def _build_table_6() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `scipy`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "cluster": _rt_mod_7.cluster,
        "constants": _rt_mod_7.constants,
        "fft": _rt_mod_7.fft,
        "interpolate": _rt_mod_7.interpolate,
        "linalg": _rt_mod_7.linalg,
        "signal": _rt_mod_7.signal,
        "sparse": _rt_mod_7.sparse,
        "spatial": _rt_mod_7.spatial,
        "special": _rt_mod_7.special,
        "stats": _rt_mod_7.stats,
        "submodules": _rt_mod_7.submodules,
        "test": _rt_mod_7.test,
        "version": _rt_mod_7.version,
    }


def _build_table_7() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `scipy.special`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "bernoulli": _rt_mod_8.bernoulli,
        "beta": _rt_mod_8.beta,
        "betainc": _rt_mod_8.betainc,
        "binom": _rt_mod_8.binom,
        "cbrt": _rt_mod_8.cbrt,
        "digamma": _rt_mod_8.digamma,
        "entr": _rt_mod_8.entr,
        "erf": _rt_mod_8.erf,
        "erfc": _rt_mod_8.erfc,
        "erfcinv": _rt_mod_8.erfcinv,
        "erfcx": _rt_mod_8.erfcx,
        "erfinv": _rt_mod_8.erfinv,
        "errstate": _rt_mod_8.errstate,
        "eval_sh_chebyt": _rt_mod_8.eval_sh_chebyt,
        "eval_sh_chebyu": _rt_mod_8.eval_sh_chebyu,
        "exp2": _rt_mod_8.exp2,
        "expit": _rt_mod_8.expit,
        "expm1": _rt_mod_8.expm1,
        "gamma": _rt_mod_8.gamma,
        "gammainc": _rt_mod_8.gammainc,
        "gammaincc": _rt_mod_8.gammaincc,
        "gammaln": _rt_mod_8.gammaln,
        "geterr": _rt_mod_8.geterr,
        "i0": _rt_mod_8.i0,
        "i0e": _rt_mod_8.i0e,
        "i1": _rt_mod_8.i1,
        "i1e": _rt_mod_8.i1e,
        "j0": _rt_mod_8.j0,
        "j1": _rt_mod_8.j1,
        "jv": _rt_mod_8.jv,
        "jvp": _rt_mod_8.jvp,
        "k0": _rt_mod_8.k0,
        "k0e": _rt_mod_8.k0e,
        "k1": _rt_mod_8.k1,
        "k1e": _rt_mod_8.k1e,
        "kl_div": _rt_mod_8.kl_div,
        "kv": _rt_mod_8.kv,
        "log1p": _rt_mod_8.log1p,
        "log_ndtr": _rt_mod_8.log_ndtr,
        "log_softmax": _rt_mod_8.log_softmax,
        "loggamma": _rt_mod_8.loggamma,
        "logit": _rt_mod_8.logit,
        "logsumexp": _rt_mod_8.logsumexp,
        "multigammaln": _rt_mod_8.multigammaln,
        "ndtr": _rt_mod_8.ndtr,
        "ndtri": _rt_mod_8.ndtri,
        "orthogonal": _rt_mod_8.orthogonal,
        "perm": _rt_mod_8.perm,
        "polygamma": _rt_mod_8.polygamma,
        "psi": _rt_mod_8.psi,
        "round": _rt_mod_8.round,
        "seterr": _rt_mod_8.seterr,
        "sinc": _rt_mod_8.sinc,
        "softmax": _rt_mod_8.softmax,
        "test": _rt_mod_8.test,
        "xlog1py": _rt_mod_8.xlog1py,
        "xlogy": _rt_mod_8.xlogy,
        "y0": _rt_mod_8.y0,
        "y1": _rt_mod_8.y1,
        "zeta": _rt_mod_8.zeta,
    }


def _build_table_8() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `scipy.linalg`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "LinAlgError": _rt_mod_9.LinAlgError,
        "cho_solve": _rt_mod_9.cho_solve,
        "cholesky": _rt_mod_9.cholesky,
        "det": _rt_mod_9.det,
        "eig": _rt_mod_9.eig,
        "eigh": _rt_mod_9.eigh,
        "eigh_tridiagonal": _rt_mod_9.eigh_tridiagonal,
        "eigvals": _rt_mod_9.eigvals,
        "eigvalsh": _rt_mod_9.eigvalsh,
        "expm": _rt_mod_9.expm,
        "hessenberg": _rt_mod_9.hessenberg,
        "inv": _rt_mod_9.inv,
        "lstsq": _rt_mod_9.lstsq,
        "lu": _rt_mod_9.lu,
        "lu_factor": _rt_mod_9.lu_factor,
        "lu_solve": _rt_mod_9.lu_solve,
        "norm": _rt_mod_9.norm,
        "pinv": _rt_mod_9.pinv,
        "polar": _rt_mod_9.polar,
        "qr": _rt_mod_9.qr,
        "schur": _rt_mod_9.schur,
        "solve": _rt_mod_9.solve,
        "solve_banded": _rt_mod_9.solve_banded,
        "solve_triangular": _rt_mod_9.solve_triangular,
        "sqrtm": _rt_mod_9.sqrtm,
        "svd": _rt_mod_9.svd,
        "svdvals": _rt_mod_9.svdvals,
        "test": _rt_mod_9.test,
    }


def _build_table_9() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `scipy.fft`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "dst": _rt_mod_10.dst,
        "fft": _rt_mod_10.fft,
        "fft2": _rt_mod_10.fft2,
        "fftfreq": _rt_mod_10.fftfreq,
        "fftn": _rt_mod_10.fftn,
        "fftshift": _rt_mod_10.fftshift,
        "hfft": _rt_mod_10.hfft,
        "hfft2": _rt_mod_10.hfft2,
        "hfftn": _rt_mod_10.hfftn,
        "ifft": _rt_mod_10.ifft,
        "ifft2": _rt_mod_10.ifft2,
        "ifftn": _rt_mod_10.ifftn,
        "ifftshift": _rt_mod_10.ifftshift,
        "ihfft": _rt_mod_10.ihfft,
        "ihfft2": _rt_mod_10.ihfft2,
        "ihfftn": _rt_mod_10.ihfftn,
        "irfft": _rt_mod_10.irfft,
        "irfft2": _rt_mod_10.irfft2,
        "irfftn": _rt_mod_10.irfftn,
        "register_backend": _rt_mod_10.register_backend,
        "rfft": _rt_mod_10.rfft,
        "rfft2": _rt_mod_10.rfft2,
        "rfftfreq": _rt_mod_10.rfftfreq,
        "rfftn": _rt_mod_10.rfftn,
        "set_backend": _rt_mod_10.set_backend,
        "test": _rt_mod_10.test,
    }


def _build_table_10() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `scipy.signal`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "bessel": _rt_mod_11.bessel,
        "bilinear": _rt_mod_11.bilinear,
        "convolve": _rt_mod_11.convolve,
        "convolve2d": _rt_mod_11.convolve2d,
        "correlate": _rt_mod_11.correlate,
        "detrend": _rt_mod_11.detrend,
        "fftconvolve": _rt_mod_11.fftconvolve,
        "istft": _rt_mod_11.istft,
        "normalize": _rt_mod_11.normalize,
        "spectral": _rt_mod_11.spectral,
        "spectrogram": _rt_mod_11.spectrogram,
        "square": _rt_mod_11.square,
        "step": _rt_mod_11.step,
        "stft": _rt_mod_11.stft,
        "test": _rt_mod_11.test,
        "welch": _rt_mod_11.welch,
    }


def _build_table_11() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `scipy.ndimage`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "convolve": _rt_mod_12.convolve,
        "correlate": _rt_mod_12.correlate,
        "filters": _rt_mod_12.filters,
        "histogram": _rt_mod_12.histogram,
        "interpolation": _rt_mod_12.interpolation,
        "label": _rt_mod_12.label,
        "laplace": _rt_mod_12.laplace,
        "map_coordinates": _rt_mod_12.map_coordinates,
        "maximum": _rt_mod_12.maximum,
        "mean": _rt_mod_12.mean,
        "median": _rt_mod_12.median,
        "minimum": _rt_mod_12.minimum,
        "shift": _rt_mod_12.shift,
        "sum": _rt_mod_12.sum,
        "test": _rt_mod_12.test,
        "variance": _rt_mod_12.variance,
    }


_TABLE_BUILDERS: dict[int, Callable[[], dict[str, BackendOperand | types.ModuleType]]] = {
    id(_rt_mod_0): _build_table_0,
    id(_rt_mod_1): _build_table_1,
    id(_rt_mod_2): _build_table_2,
    id(_rt_mod_3): _build_table_3,
    id(_rt_mod_5): _build_table_4,
    id(_rt_mod_6): _build_table_5,
    id(_rt_mod_7): _build_table_6,
    id(_rt_mod_8): _build_table_7,
    id(_rt_mod_9): _build_table_8,
    id(_rt_mod_10): _build_table_9,
    id(_rt_mod_11): _build_table_10,
    id(_rt_mod_12): _build_table_11,
}


def extract_numpy_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `numpy` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("numpy", extract_numpy_module_bindings)
register_module_binding_extractor("numpy.linalg", extract_numpy_module_bindings)
register_module_binding_extractor("numpy.fft", extract_numpy_module_bindings)
register_module_binding_extractor("numpy.random", extract_numpy_module_bindings)
register_module_binding_extractor("numpy.lib", extract_numpy_module_bindings)
register_module_binding_extractor("numpy.lib.stride_tricks", extract_numpy_module_bindings)
register_module_binding_extractor("scipy", extract_numpy_module_bindings)
register_module_binding_extractor("scipy.special", extract_numpy_module_bindings)
register_module_binding_extractor("scipy.linalg", extract_numpy_module_bindings)
register_module_binding_extractor("scipy.fft", extract_numpy_module_bindings)
register_module_binding_extractor("scipy.signal", extract_numpy_module_bindings)
register_module_binding_extractor("scipy.ndimage", extract_numpy_module_bindings)

__all__ = ["NumpyRuntimeProtocol", "extract_numpy_module_bindings"]
