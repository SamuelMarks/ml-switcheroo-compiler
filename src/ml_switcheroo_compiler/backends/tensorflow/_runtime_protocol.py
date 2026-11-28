"""Snapshot-grounded static runtime protocols and symbol tables for the TensorFlow backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import tensorflow as _rt_mod_0
import tensorflow.bitwise as _rt_mod_7
import tensorflow.image as _rt_mod_5
import tensorflow.linalg as _rt_mod_2
import tensorflow.math as _rt_mod_1
import tensorflow.nn as _rt_mod_4
import tensorflow.random as _rt_mod_6
import tensorflow.signal as _rt_mod_3
import tensorflow.strings as _rt_mod_8

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class TensorflowRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `tensorflow` (<= 20 members)."""

    Assert: BackendOperand
    Graph: BackendOperand
    Module: BackendOperand
    Tensor: BackendOperand
    abs: BackendOperand
    acos: BackendOperand
    acosh: BackendOperand
    add: BackendOperand
    argmax: BackendOperand
    argmin: BackendOperand
    argsort: BackendOperand
    asin: BackendOperand
    asinh: BackendOperand
    atan: BackendOperand
    atan2: BackendOperand
    atanh: BackendOperand
    bool: BackendOperand
    broadcast_to: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Assert": _rt_mod_0.Assert,
        "DType": _rt_mod_0.DType,
        "Graph": _rt_mod_0.Graph,
        "Module": _rt_mod_0.Module,
        "Operation": _rt_mod_0.Operation,
        "Tensor": _rt_mod_0.Tensor,
        "Variable": _rt_mod_0.Variable,
        "abs": _rt_mod_0.abs,
        "acos": _rt_mod_0.acos,
        "acosh": _rt_mod_0.acosh,
        "add": _rt_mod_0.add,
        "add_n": _rt_mod_0.add_n,
        "argmax": _rt_mod_0.argmax,
        "argmin": _rt_mod_0.argmin,
        "argsort": _rt_mod_0.argsort,
        "as_string": _rt_mod_0.as_string,
        "asin": _rt_mod_0.asin,
        "asinh": _rt_mod_0.asinh,
        "assert_equal": _rt_mod_0.assert_equal,
        "atan": _rt_mod_0.atan,
        "atan2": _rt_mod_0.atan2,
        "atanh": _rt_mod_0.atanh,
        "audio": _rt_mod_0.audio,
        "autodiff": _rt_mod_0.autodiff,
        "bfloat16": _rt_mod_0.bfloat16,
        "bitcast": _rt_mod_0.bitcast,
        "bitwise": _rt_mod_0.bitwise,
        "bool": _rt_mod_0.bool,
        "boolean_mask": _rt_mod_0.boolean_mask,
        "broadcast_to": _rt_mod_0.broadcast_to,
        "case": _rt_mod_0.case,
        "clip_by_global_norm": _rt_mod_0.clip_by_global_norm,
        "complex": _rt_mod_0.complex,
        "complex128": _rt_mod_0.complex128,
        "complex64": _rt_mod_0.complex64,
        "concat": _rt_mod_0.concat,
        "cond": _rt_mod_0.cond,
        "config": _rt_mod_0.config,
        "constant": _rt_mod_0.constant,
        "conv": _rt_mod_0.conv,
        "convert_to_tensor": _rt_mod_0.convert_to_tensor,
        "cos": _rt_mod_0.cos,
        "cosh": _rt_mod_0.cosh,
        "cumsum": _rt_mod_0.cumsum,
        "custom_gradient": _rt_mod_0.custom_gradient,
        "data": _rt_mod_0.data,
        "device": _rt_mod_0.device,
        "divide": _rt_mod_0.divide,
        "double": _rt_mod_0.double,
        "dtypes": _rt_mod_0.dtypes,
        "dynamic_partition": _rt_mod_0.dynamic_partition,
        "dynamic_stitch": _rt_mod_0.dynamic_stitch,
        "edit_distance": _rt_mod_0.edit_distance,
        "eig": _rt_mod_0.eig,
        "eigvals": _rt_mod_0.eigvals,
        "einsum": _rt_mod_0.einsum,
        "equal": _rt_mod_0.equal,
        "errors": _rt_mod_0.errors,
        "exp": _rt_mod_0.exp,
        "expand_dims": _rt_mod_0.expand_dims,
        "experimental": _rt_mod_0.experimental,
        "extract_volume_patches": _rt_mod_0.extract_volume_patches,
        "eye": _rt_mod_0.eye,
        "fftnd": _rt_mod_0.fftnd,
        "fill": _rt_mod_0.fill,
        "float16": _rt_mod_0.float16,
        "float32": _rt_mod_0.float32,
        "float64": _rt_mod_0.float64,
        "floor": _rt_mod_0.floor,
        "function": _rt_mod_0.function,
        "gather": _rt_mod_0.gather,
        "gather_nd": _rt_mod_0.gather_nd,
        "gradients": _rt_mod_0.gradients,
        "greater": _rt_mod_0.greater,
        "greater_equal": _rt_mod_0.greater_equal,
        "group": _rt_mod_0.group,
        "half": _rt_mod_0.half,
        "identity": _rt_mod_0.identity,
        "ifftnd": _rt_mod_0.ifftnd,
        "image": _rt_mod_0.image,
        "int16": _rt_mod_0.int16,
        "int32": _rt_mod_0.int32,
        "int64": _rt_mod_0.int64,
        "int8": _rt_mod_0.int8,
        "irfftnd": _rt_mod_0.irfftnd,
        "is_tensor": _rt_mod_0.is_tensor,
        "keras": _rt_mod_0.keras,
        "less": _rt_mod_0.less,
        "less_equal": _rt_mod_0.less_equal,
        "linalg": _rt_mod_0.linalg,
        "linspace": _rt_mod_0.linspace,
        "logical_and": _rt_mod_0.logical_and,
        "logical_not": _rt_mod_0.logical_not,
        "logical_or": _rt_mod_0.logical_or,
        "lookup": _rt_mod_0.lookup,
        "losses": _rt_mod_0.losses,
        "matmul": _rt_mod_0.matmul,
        "maximum": _rt_mod_0.maximum,
        "meshgrid": _rt_mod_0.meshgrid,
        "metrics": _rt_mod_0.metrics,
        "minimum": _rt_mod_0.minimum,
        "mlir": _rt_mod_0.mlir,
        "multiply": _rt_mod_0.multiply,
        "negative": _rt_mod_0.negative,
        "nn": _rt_mod_0.nn,
        "norm": _rt_mod_0.norm,
        "not_equal": _rt_mod_0.not_equal,
        "one_hot": _rt_mod_0.one_hot,
        "ones": _rt_mod_0.ones,
        "ones_like": _rt_mod_0.ones_like,
        "pad": _rt_mod_0.pad,
        "pow": _rt_mod_0.pow,
        "print": _rt_mod_0.print,
        "profiler": _rt_mod_0.profiler,
        "qint16": _rt_mod_0.qint16,
        "qint32": _rt_mod_0.qint32,
        "qint8": _rt_mod_0.qint8,
        "quantization": _rt_mod_0.quantization,
        "queue": _rt_mod_0.queue,
        "quint16": _rt_mod_0.quint16,
        "quint8": _rt_mod_0.quint8,
        "ragged": _rt_mod_0.ragged,
        "random": _rt_mod_0.random,
        "range": _rt_mod_0.range,
        "rank": _rt_mod_0.rank,
        "reduce_all": _rt_mod_0.reduce_all,
        "reduce_any": _rt_mod_0.reduce_any,
        "reduce_max": _rt_mod_0.reduce_max,
        "reduce_mean": _rt_mod_0.reduce_mean,
        "reduce_min": _rt_mod_0.reduce_min,
        "reduce_prod": _rt_mod_0.reduce_prod,
        "reduce_sum": _rt_mod_0.reduce_sum,
        "repeat": _rt_mod_0.repeat,
        "reshape": _rt_mod_0.reshape,
        "reverse": _rt_mod_0.reverse,
        "rfftnd": _rt_mod_0.rfftnd,
        "roll": _rt_mod_0.roll,
        "round": _rt_mod_0.round,
        "saturate_cast": _rt_mod_0.saturate_cast,
        "scan": _rt_mod_0.scan,
        "scatter_nd": _rt_mod_0.scatter_nd,
        "searchsorted": _rt_mod_0.searchsorted,
        "sets": _rt_mod_0.sets,
        "shape": _rt_mod_0.shape,
        "sigmoid": _rt_mod_0.sigmoid,
        "sign": _rt_mod_0.sign,
        "signal": _rt_mod_0.signal,
        "sin": _rt_mod_0.sin,
        "sinh": _rt_mod_0.sinh,
        "size": _rt_mod_0.size,
        "slice": _rt_mod_0.slice,
        "sort": _rt_mod_0.sort,
        "space_to_batch": _rt_mod_0.space_to_batch,
        "space_to_batch_nd": _rt_mod_0.space_to_batch_nd,
        "sparse": _rt_mod_0.sparse,
        "split": _rt_mod_0.split,
        "sqrt": _rt_mod_0.sqrt,
        "square": _rt_mod_0.square,
        "squeeze": _rt_mod_0.squeeze,
        "stack": _rt_mod_0.stack,
        "stop_gradient": _rt_mod_0.stop_gradient,
        "strided_slice": _rt_mod_0.strided_slice,
        "string": _rt_mod_0.string,
        "strings": _rt_mod_0.strings,
        "subtract": _rt_mod_0.subtract,
        "tan": _rt_mod_0.tan,
        "tanh": _rt_mod_0.tanh,
        "tensordot": _rt_mod_0.tensordot,
        "test": _rt_mod_0.test,
        "tile": _rt_mod_0.tile,
        "tpu": _rt_mod_0.tpu,
        "train": _rt_mod_0.train,
        "transpose": _rt_mod_0.transpose,
        "truediv": _rt_mod_0.truediv,
        "truncatediv": _rt_mod_0.truncatediv,
        "truncatemod": _rt_mod_0.truncatemod,
        "tuple": _rt_mod_0.tuple,
        "types": _rt_mod_0.types,
        "uint16": _rt_mod_0.uint16,
        "uint32": _rt_mod_0.uint32,
        "uint64": _rt_mod_0.uint64,
        "uint8": _rt_mod_0.uint8,
        "unique": _rt_mod_0.unique,
        "unravel_index": _rt_mod_0.unravel_index,
        "unstack": _rt_mod_0.unstack,
        "variant": _rt_mod_0.variant,
        "vectorized_map": _rt_mod_0.vectorized_map,
        "version": _rt_mod_0.version,
        "where": _rt_mod_0.where,
        "while_loop": _rt_mod_0.while_loop,
        "zeros": _rt_mod_0.zeros,
        "zeros_like": _rt_mod_0.zeros_like,
    }


def _build_table_1() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow.math`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "abs": _rt_mod_1.abs,
        "accumulate_n": _rt_mod_1.accumulate_n,
        "acos": _rt_mod_1.acos,
        "acosh": _rt_mod_1.acosh,
        "add": _rt_mod_1.add,
        "add_n": _rt_mod_1.add_n,
        "angle": _rt_mod_1.angle,
        "approx_max_k": _rt_mod_1.approx_max_k,
        "approx_min_k": _rt_mod_1.approx_min_k,
        "argmax": _rt_mod_1.argmax,
        "argmin": _rt_mod_1.argmin,
        "asin": _rt_mod_1.asin,
        "asinh": _rt_mod_1.asinh,
        "atan": _rt_mod_1.atan,
        "atan2": _rt_mod_1.atan2,
        "atanh": _rt_mod_1.atanh,
        "bessel_i0": _rt_mod_1.bessel_i0,
        "bessel_i0e": _rt_mod_1.bessel_i0e,
        "bessel_i1": _rt_mod_1.bessel_i1,
        "bessel_i1e": _rt_mod_1.bessel_i1e,
        "betainc": _rt_mod_1.betainc,
        "bincount": _rt_mod_1.bincount,
        "ceil": _rt_mod_1.ceil,
        "confusion_matrix": _rt_mod_1.confusion_matrix,
        "conj": _rt_mod_1.conj,
        "cos": _rt_mod_1.cos,
        "cosh": _rt_mod_1.cosh,
        "count_nonzero": _rt_mod_1.count_nonzero,
        "cumprod": _rt_mod_1.cumprod,
        "cumsum": _rt_mod_1.cumsum,
        "cumulative_logsumexp": _rt_mod_1.cumulative_logsumexp,
        "digamma": _rt_mod_1.digamma,
        "divide": _rt_mod_1.divide,
        "divide_no_nan": _rt_mod_1.divide_no_nan,
        "equal": _rt_mod_1.equal,
        "erf": _rt_mod_1.erf,
        "erfc": _rt_mod_1.erfc,
        "erfcinv": _rt_mod_1.erfcinv,
        "erfinv": _rt_mod_1.erfinv,
        "exp": _rt_mod_1.exp,
        "expm1": _rt_mod_1.expm1,
        "floor": _rt_mod_1.floor,
        "floordiv": _rt_mod_1.floordiv,
        "floormod": _rt_mod_1.floormod,
        "greater": _rt_mod_1.greater,
        "greater_equal": _rt_mod_1.greater_equal,
        "igamma": _rt_mod_1.igamma,
        "igammac": _rt_mod_1.igammac,
        "imag": _rt_mod_1.imag,
        "in_top_k": _rt_mod_1.in_top_k,
        "invert_permutation": _rt_mod_1.invert_permutation,
        "is_finite": _rt_mod_1.is_finite,
        "is_inf": _rt_mod_1.is_inf,
        "is_nan": _rt_mod_1.is_nan,
        "is_non_decreasing": _rt_mod_1.is_non_decreasing,
        "is_strictly_increasing": _rt_mod_1.is_strictly_increasing,
        "l2_normalize": _rt_mod_1.l2_normalize,
        "lbeta": _rt_mod_1.lbeta,
        "less": _rt_mod_1.less,
        "less_equal": _rt_mod_1.less_equal,
        "lgamma": _rt_mod_1.lgamma,
        "log": _rt_mod_1.log,
        "log1p": _rt_mod_1.log1p,
        "log_sigmoid": _rt_mod_1.log_sigmoid,
        "log_softmax": _rt_mod_1.log_softmax,
        "logical_and": _rt_mod_1.logical_and,
        "logical_not": _rt_mod_1.logical_not,
        "logical_or": _rt_mod_1.logical_or,
        "logical_xor": _rt_mod_1.logical_xor,
        "maximum": _rt_mod_1.maximum,
        "minimum": _rt_mod_1.minimum,
        "mod": _rt_mod_1.mod,
        "multiply": _rt_mod_1.multiply,
        "multiply_no_nan": _rt_mod_1.multiply_no_nan,
        "ndtri": _rt_mod_1.ndtri,
        "negative": _rt_mod_1.negative,
        "nextafter": _rt_mod_1.nextafter,
        "not_equal": _rt_mod_1.not_equal,
        "polygamma": _rt_mod_1.polygamma,
        "polyval": _rt_mod_1.polyval,
        "pow": _rt_mod_1.pow,
        "real": _rt_mod_1.real,
        "reciprocal": _rt_mod_1.reciprocal,
        "reciprocal_no_nan": _rt_mod_1.reciprocal_no_nan,
        "reduce_all": _rt_mod_1.reduce_all,
        "reduce_any": _rt_mod_1.reduce_any,
        "reduce_euclidean_norm": _rt_mod_1.reduce_euclidean_norm,
        "reduce_max": _rt_mod_1.reduce_max,
        "reduce_mean": _rt_mod_1.reduce_mean,
        "reduce_min": _rt_mod_1.reduce_min,
        "reduce_prod": _rt_mod_1.reduce_prod,
        "reduce_std": _rt_mod_1.reduce_std,
        "reduce_sum": _rt_mod_1.reduce_sum,
        "reduce_variance": _rt_mod_1.reduce_variance,
        "rint": _rt_mod_1.rint,
        "round": _rt_mod_1.round,
        "rsqrt": _rt_mod_1.rsqrt,
        "segment_max": _rt_mod_1.segment_max,
        "segment_mean": _rt_mod_1.segment_mean,
        "segment_min": _rt_mod_1.segment_min,
        "segment_prod": _rt_mod_1.segment_prod,
        "segment_sum": _rt_mod_1.segment_sum,
        "sigmoid": _rt_mod_1.sigmoid,
        "sign": _rt_mod_1.sign,
        "sin": _rt_mod_1.sin,
        "sinh": _rt_mod_1.sinh,
        "sobol_sample": _rt_mod_1.sobol_sample,
        "softmax": _rt_mod_1.softmax,
        "softplus": _rt_mod_1.softplus,
        "softsign": _rt_mod_1.softsign,
        "special": _rt_mod_1.special,
        "sqrt": _rt_mod_1.sqrt,
        "square": _rt_mod_1.square,
        "squared_difference": _rt_mod_1.squared_difference,
        "subtract": _rt_mod_1.subtract,
        "tan": _rt_mod_1.tan,
        "tanh": _rt_mod_1.tanh,
        "top_k": _rt_mod_1.top_k,
        "truediv": _rt_mod_1.truediv,
        "xdivy": _rt_mod_1.xdivy,
        "xlog1py": _rt_mod_1.xlog1py,
        "xlogy": _rt_mod_1.xlogy,
        "zero_fraction": _rt_mod_1.zero_fraction,
        "zeta": _rt_mod_1.zeta,
    }


def _build_table_2() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow.linalg`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "LinearOperator": _rt_mod_2.LinearOperator,
        "LinearOperatorAdjoint": _rt_mod_2.LinearOperatorAdjoint,
        "LinearOperatorBlockDiag": _rt_mod_2.LinearOperatorBlockDiag,
        "LinearOperatorBlockLowerTriangular": _rt_mod_2.LinearOperatorBlockLowerTriangular,
        "LinearOperatorCirculant": _rt_mod_2.LinearOperatorCirculant,
        "LinearOperatorCirculant2D": _rt_mod_2.LinearOperatorCirculant2D,
        "LinearOperatorCirculant3D": _rt_mod_2.LinearOperatorCirculant3D,
        "LinearOperatorComposition": _rt_mod_2.LinearOperatorComposition,
        "LinearOperatorDiag": _rt_mod_2.LinearOperatorDiag,
        "LinearOperatorFullMatrix": _rt_mod_2.LinearOperatorFullMatrix,
        "LinearOperatorHouseholder": _rt_mod_2.LinearOperatorHouseholder,
        "LinearOperatorIdentity": _rt_mod_2.LinearOperatorIdentity,
        "LinearOperatorInversion": _rt_mod_2.LinearOperatorInversion,
        "LinearOperatorKronecker": _rt_mod_2.LinearOperatorKronecker,
        "LinearOperatorLowRankUpdate": _rt_mod_2.LinearOperatorLowRankUpdate,
        "LinearOperatorLowerTriangular": _rt_mod_2.LinearOperatorLowerTriangular,
        "LinearOperatorPermutation": _rt_mod_2.LinearOperatorPermutation,
        "LinearOperatorScaledIdentity": _rt_mod_2.LinearOperatorScaledIdentity,
        "LinearOperatorToeplitz": _rt_mod_2.LinearOperatorToeplitz,
        "LinearOperatorTridiag": _rt_mod_2.LinearOperatorTridiag,
        "LinearOperatorZeros": _rt_mod_2.LinearOperatorZeros,
        "adjoint": _rt_mod_2.adjoint,
        "band_part": _rt_mod_2.band_part,
        "banded_triangular_solve": _rt_mod_2.banded_triangular_solve,
        "cholesky": _rt_mod_2.cholesky,
        "cholesky_solve": _rt_mod_2.cholesky_solve,
        "cross": _rt_mod_2.cross,
        "det": _rt_mod_2.det,
        "diag": _rt_mod_2.diag,
        "eig": _rt_mod_2.eig,
        "eigh": _rt_mod_2.eigh,
        "eigh_tridiagonal": _rt_mod_2.eigh_tridiagonal,
        "eigvals": _rt_mod_2.eigvals,
        "eigvalsh": _rt_mod_2.eigvalsh,
        "einsum": _rt_mod_2.einsum,
        "experimental": _rt_mod_2.experimental,
        "expm": _rt_mod_2.expm,
        "eye": _rt_mod_2.eye,
        "inv": _rt_mod_2.inv,
        "l2_normalize": _rt_mod_2.l2_normalize,
        "logdet": _rt_mod_2.logdet,
        "lstsq": _rt_mod_2.lstsq,
        "lu": _rt_mod_2.lu,
        "lu_matrix_inverse": _rt_mod_2.lu_matrix_inverse,
        "lu_reconstruct": _rt_mod_2.lu_reconstruct,
        "lu_solve": _rt_mod_2.lu_solve,
        "matmul": _rt_mod_2.matmul,
        "matrix_rank": _rt_mod_2.matrix_rank,
        "matrix_transpose": _rt_mod_2.matrix_transpose,
        "matvec": _rt_mod_2.matvec,
        "norm": _rt_mod_2.norm,
        "normalize": _rt_mod_2.normalize,
        "pinv": _rt_mod_2.pinv,
        "qr": _rt_mod_2.qr,
        "slogdet": _rt_mod_2.slogdet,
        "solve": _rt_mod_2.solve,
        "sqrtm": _rt_mod_2.sqrtm,
        "svd": _rt_mod_2.svd,
        "tensordot": _rt_mod_2.tensordot,
        "trace": _rt_mod_2.trace,
        "triangular_solve": _rt_mod_2.triangular_solve,
        "tridiagonal_matmul": _rt_mod_2.tridiagonal_matmul,
        "tridiagonal_solve": _rt_mod_2.tridiagonal_solve,
    }


def _build_table_3() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow.signal`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "fft": _rt_mod_3.fft,
        "fftnd": _rt_mod_3.fftnd,
        "fftshift": _rt_mod_3.fftshift,
        "hamming_window": _rt_mod_3.hamming_window,
        "hann_window": _rt_mod_3.hann_window,
        "ifft": _rt_mod_3.ifft,
        "ifft2d": _rt_mod_3.ifft2d,
        "ifft3d": _rt_mod_3.ifft3d,
        "ifftnd": _rt_mod_3.ifftnd,
        "ifftshift": _rt_mod_3.ifftshift,
        "irfft": _rt_mod_3.irfft,
        "irfft2d": _rt_mod_3.irfft2d,
        "irfft3d": _rt_mod_3.irfft3d,
        "irfftnd": _rt_mod_3.irfftnd,
        "kaiser_window": _rt_mod_3.kaiser_window,
        "linear_to_mel_weight_matrix": _rt_mod_3.linear_to_mel_weight_matrix,
        "rfft": _rt_mod_3.rfft,
        "rfft2d": _rt_mod_3.rfft2d,
        "rfft3d": _rt_mod_3.rfft3d,
        "rfftnd": _rt_mod_3.rfftnd,
        "stft": _rt_mod_3.stft,
    }


def _build_table_4() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow.nn`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "RNNCellDeviceWrapper": _rt_mod_4.RNNCellDeviceWrapper,
        "RNNCellDropoutWrapper": _rt_mod_4.RNNCellDropoutWrapper,
        "RNNCellResidualWrapper": _rt_mod_4.RNNCellResidualWrapper,
        "approx_max_k": _rt_mod_4.approx_max_k,
        "approx_min_k": _rt_mod_4.approx_min_k,
        "avg_pool": _rt_mod_4.avg_pool,
        "avg_pool1d": _rt_mod_4.avg_pool1d,
        "avg_pool2d": _rt_mod_4.avg_pool2d,
        "avg_pool3d": _rt_mod_4.avg_pool3d,
        "batch_normalization": _rt_mod_4.batch_normalization,
        "bias_add": _rt_mod_4.bias_add,
        "conv1d": _rt_mod_4.conv1d,
        "conv2d": _rt_mod_4.conv2d,
        "conv2d_transpose": _rt_mod_4.conv2d_transpose,
        "conv3d": _rt_mod_4.conv3d,
        "conv_transpose": _rt_mod_4.conv_transpose,
        "convolution": _rt_mod_4.convolution,
        "ctc_loss": _rt_mod_4.ctc_loss,
        "depthwise_conv2d": _rt_mod_4.depthwise_conv2d,
        "dropout": _rt_mod_4.dropout,
        "elu": _rt_mod_4.elu,
        "experimental": _rt_mod_4.experimental,
        "fractional_avg_pool": _rt_mod_4.fractional_avg_pool,
        "fractional_max_pool": _rt_mod_4.fractional_max_pool,
        "gelu": _rt_mod_4.gelu,
        "in_top_k": _rt_mod_4.in_top_k,
        "l2_loss": _rt_mod_4.l2_loss,
        "l2_normalize": _rt_mod_4.l2_normalize,
        "leaky_relu": _rt_mod_4.leaky_relu,
        "log_softmax": _rt_mod_4.log_softmax,
        "max_pool": _rt_mod_4.max_pool,
        "max_pool1d": _rt_mod_4.max_pool1d,
        "max_pool2d": _rt_mod_4.max_pool2d,
        "max_pool3d": _rt_mod_4.max_pool3d,
        "moments": _rt_mod_4.moments,
        "pool": _rt_mod_4.pool,
        "relu": _rt_mod_4.relu,
        "relu6": _rt_mod_4.relu6,
        "selu": _rt_mod_4.selu,
        "sigmoid": _rt_mod_4.sigmoid,
        "silu": _rt_mod_4.silu,
        "softmax": _rt_mod_4.softmax,
        "softplus": _rt_mod_4.softplus,
        "softsign": _rt_mod_4.softsign,
        "space_to_batch": _rt_mod_4.space_to_batch,
        "swish": _rt_mod_4.swish,
        "tanh": _rt_mod_4.tanh,
        "top_k": _rt_mod_4.top_k,
        "zero_fraction": _rt_mod_4.zero_fraction,
    }


def _build_table_5() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow.image`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "decode_image": _rt_mod_5.decode_image,
        "draw_bounding_boxes": _rt_mod_5.draw_bounding_boxes,
        "extract_patches": _rt_mod_5.extract_patches,
        "psnr": _rt_mod_5.psnr,
        "resize": _rt_mod_5.resize,
        "rgb_to_grayscale": _rt_mod_5.rgb_to_grayscale,
        "rgb_to_yiq": _rt_mod_5.rgb_to_yiq,
        "rgb_to_yuv": _rt_mod_5.rgb_to_yuv,
        "rot90": _rt_mod_5.rot90,
        "transpose": _rt_mod_5.transpose,
        "yiq_to_rgb": _rt_mod_5.yiq_to_rgb,
        "yuv_to_rgb": _rt_mod_5.yuv_to_rgb,
    }


def _build_table_6() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow.random`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Generator": _rt_mod_6.Generator,
        "categorical": _rt_mod_6.categorical,
        "experimental": _rt_mod_6.experimental,
        "gamma": _rt_mod_6.gamma,
        "normal": _rt_mod_6.normal,
        "poisson": _rt_mod_6.poisson,
        "shuffle": _rt_mod_6.shuffle,
        "split": _rt_mod_6.split,
        "truncated_normal": _rt_mod_6.truncated_normal,
        "uniform": _rt_mod_6.uniform,
    }


def _build_table_7() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow.bitwise`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "bitwise_and": _rt_mod_7.bitwise_and,
        "bitwise_or": _rt_mod_7.bitwise_or,
        "bitwise_xor": _rt_mod_7.bitwise_xor,
        "invert": _rt_mod_7.invert,
        "left_shift": _rt_mod_7.left_shift,
        "right_shift": _rt_mod_7.right_shift,
    }


def _build_table_8() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `tensorflow.strings`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "as_string": _rt_mod_8.as_string,
        "format": _rt_mod_8.format,
        "join": _rt_mod_8.join,
        "length": _rt_mod_8.length,
        "lower": _rt_mod_8.lower,
        "ngrams": _rt_mod_8.ngrams,
        "split": _rt_mod_8.split,
        "strip": _rt_mod_8.strip,
        "upper": _rt_mod_8.upper,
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
}


def extract_tensorflow_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `tensorflow` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("tensorflow", extract_tensorflow_module_bindings)
register_module_binding_extractor("tensorflow.math", extract_tensorflow_module_bindings)
register_module_binding_extractor("tensorflow.linalg", extract_tensorflow_module_bindings)
register_module_binding_extractor("tensorflow.signal", extract_tensorflow_module_bindings)
register_module_binding_extractor("tensorflow.nn", extract_tensorflow_module_bindings)
register_module_binding_extractor("tensorflow.image", extract_tensorflow_module_bindings)
register_module_binding_extractor("tensorflow.random", extract_tensorflow_module_bindings)
register_module_binding_extractor("tensorflow.bitwise", extract_tensorflow_module_bindings)
register_module_binding_extractor("tensorflow.strings", extract_tensorflow_module_bindings)

__all__ = ["TensorflowRuntimeProtocol", "extract_tensorflow_module_bindings"]
