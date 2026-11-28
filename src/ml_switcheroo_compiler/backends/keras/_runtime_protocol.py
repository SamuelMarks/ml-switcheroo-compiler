"""Snapshot-grounded static runtime protocols and symbol tables for the Keras 3 backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import keras as _rt_mod_0
import keras.layers as _rt_mod_6
import keras.ops as _rt_mod_1
import keras.ops.image as _rt_mod_4
import keras.ops.linalg as _rt_mod_2
import keras.ops.nn as _rt_mod_3
import keras.random as _rt_mod_5

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class KerasRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `keras` (<= 20 members)."""

    Input: BackendOperand
    Model: BackendOperand
    activations: BackendOperand
    backend: BackendOperand
    config: BackendOperand
    device: BackendOperand
    layers: BackendOperand
    losses: BackendOperand
    ops: BackendOperand
    random: BackendOperand
    src: BackendOperand
    tree: BackendOperand


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `keras`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Function": _rt_mod_0.Function,
        "Initializer": _rt_mod_0.Initializer,
        "Input": _rt_mod_0.Input,
        "InputSpec": _rt_mod_0.InputSpec,
        "Layer": _rt_mod_0.Layer,
        "Loss": _rt_mod_0.Loss,
        "Metric": _rt_mod_0.Metric,
        "Model": _rt_mod_0.Model,
        "Operation": _rt_mod_0.Operation,
        "Optimizer": _rt_mod_0.Optimizer,
        "Sequential": _rt_mod_0.Sequential,
        "Variable": _rt_mod_0.Variable,
        "activations": _rt_mod_0.activations,
        "backend": _rt_mod_0.backend,
        "config": _rt_mod_0.config,
        "constraints": _rt_mod_0.constraints,
        "device": _rt_mod_0.device,
        "distribution": _rt_mod_0.distribution,
        "export": _rt_mod_0.export,
        "layers": _rt_mod_0.layers,
        "losses": _rt_mod_0.losses,
        "metrics": _rt_mod_0.metrics,
        "mixed_precision": _rt_mod_0.mixed_precision,
        "models": _rt_mod_0.models,
        "ops": _rt_mod_0.ops,
        "preprocessing": _rt_mod_0.preprocessing,
        "random": _rt_mod_0.random,
        "remat": _rt_mod_0.remat,
        "src": _rt_mod_0.src,
        "tree": _rt_mod_0.tree,
        "utils": _rt_mod_0.utils,
        "version": _rt_mod_0.version,
    }


def _build_table_1() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `keras.ops`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "abs": _rt_mod_1.abs,
        "absolute": _rt_mod_1.absolute,
        "add": _rt_mod_1.add,
        "all": _rt_mod_1.all,
        "amax": _rt_mod_1.amax,
        "amin": _rt_mod_1.amin,
        "angle": _rt_mod_1.angle,
        "any": _rt_mod_1.any,
        "append": _rt_mod_1.append,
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
        "array": _rt_mod_1.array,
        "associative_scan": _rt_mod_1.associative_scan,
        "average": _rt_mod_1.average,
        "average_pool": _rt_mod_1.average_pool,
        "bartlett": _rt_mod_1.bartlett,
        "batch_normalization": _rt_mod_1.batch_normalization,
        "binary_crossentropy": _rt_mod_1.binary_crossentropy,
        "bincount": _rt_mod_1.bincount,
        "bitwise_and": _rt_mod_1.bitwise_and,
        "bitwise_invert": _rt_mod_1.bitwise_invert,
        "bitwise_left_shift": _rt_mod_1.bitwise_left_shift,
        "bitwise_not": _rt_mod_1.bitwise_not,
        "bitwise_or": _rt_mod_1.bitwise_or,
        "bitwise_right_shift": _rt_mod_1.bitwise_right_shift,
        "bitwise_xor": _rt_mod_1.bitwise_xor,
        "blackman": _rt_mod_1.blackman,
        "broadcast_to": _rt_mod_1.broadcast_to,
        "categorical_crossentropy": _rt_mod_1.categorical_crossentropy,
        "ceil": _rt_mod_1.ceil,
        "celu": _rt_mod_1.celu,
        "cholesky": _rt_mod_1.cholesky,
        "clip": _rt_mod_1.clip,
        "concatenate": _rt_mod_1.concatenate,
        "cond": _rt_mod_1.cond,
        "conj": _rt_mod_1.conj,
        "conjugate": _rt_mod_1.conjugate,
        "conv": _rt_mod_1.conv,
        "conv_transpose": _rt_mod_1.conv_transpose,
        "convert_to_numpy": _rt_mod_1.convert_to_numpy,
        "convert_to_tensor": _rt_mod_1.convert_to_tensor,
        "copy": _rt_mod_1.copy,
        "correlate": _rt_mod_1.correlate,
        "cos": _rt_mod_1.cos,
        "cosh": _rt_mod_1.cosh,
        "count_nonzero": _rt_mod_1.count_nonzero,
        "cross": _rt_mod_1.cross,
        "ctc_decode": _rt_mod_1.ctc_decode,
        "ctc_loss": _rt_mod_1.ctc_loss,
        "cumprod": _rt_mod_1.cumprod,
        "cumsum": _rt_mod_1.cumsum,
        "custom_gradient": _rt_mod_1.custom_gradient,
        "depthwise_conv": _rt_mod_1.depthwise_conv,
        "det": _rt_mod_1.det,
        "diag": _rt_mod_1.diag,
        "diagflat": _rt_mod_1.diagflat,
        "diagonal": _rt_mod_1.diagonal,
        "diff": _rt_mod_1.diff,
        "digitize": _rt_mod_1.digitize,
        "divide": _rt_mod_1.divide,
        "divide_no_nan": _rt_mod_1.divide_no_nan,
        "dot": _rt_mod_1.dot,
        "dot_product_attention": _rt_mod_1.dot_product_attention,
        "dtype": _rt_mod_1.dtype,
        "eig": _rt_mod_1.eig,
        "eigh": _rt_mod_1.eigh,
        "einsum": _rt_mod_1.einsum,
        "elu": _rt_mod_1.elu,
        "empty": _rt_mod_1.empty,
        "equal": _rt_mod_1.equal,
        "erf": _rt_mod_1.erf,
        "erfinv": _rt_mod_1.erfinv,
        "exp": _rt_mod_1.exp,
        "exp2": _rt_mod_1.exp2,
        "expand_dims": _rt_mod_1.expand_dims,
        "expm1": _rt_mod_1.expm1,
        "extract_sequences": _rt_mod_1.extract_sequences,
        "eye": _rt_mod_1.eye,
        "fft": _rt_mod_1.fft,
        "fft2": _rt_mod_1.fft2,
        "flip": _rt_mod_1.flip,
        "floor": _rt_mod_1.floor,
        "floor_divide": _rt_mod_1.floor_divide,
        "fori_loop": _rt_mod_1.fori_loop,
        "full": _rt_mod_1.full,
        "full_like": _rt_mod_1.full_like,
        "gelu": _rt_mod_1.gelu,
        "get_item": _rt_mod_1.get_item,
        "glu": _rt_mod_1.glu,
        "greater": _rt_mod_1.greater,
        "greater_equal": _rt_mod_1.greater_equal,
        "hamming": _rt_mod_1.hamming,
        "hard_shrink": _rt_mod_1.hard_shrink,
        "hard_sigmoid": _rt_mod_1.hard_sigmoid,
        "hard_silu": _rt_mod_1.hard_silu,
        "hard_swish": _rt_mod_1.hard_swish,
        "hard_tanh": _rt_mod_1.hard_tanh,
        "histogram": _rt_mod_1.histogram,
        "hstack": _rt_mod_1.hstack,
        "identity": _rt_mod_1.identity,
        "ifft2": _rt_mod_1.ifft2,
        "imag": _rt_mod_1.imag,
        "image": _rt_mod_1.image,
        "in_top_k": _rt_mod_1.in_top_k,
        "inner": _rt_mod_1.inner,
        "inv": _rt_mod_1.inv,
        "irfft": _rt_mod_1.irfft,
        "is_tensor": _rt_mod_1.is_tensor,
        "isclose": _rt_mod_1.isclose,
        "isfinite": _rt_mod_1.isfinite,
        "isinf": _rt_mod_1.isinf,
        "isnan": _rt_mod_1.isnan,
        "istft": _rt_mod_1.istft,
        "leaky_relu": _rt_mod_1.leaky_relu,
        "left_shift": _rt_mod_1.left_shift,
        "less": _rt_mod_1.less,
        "less_equal": _rt_mod_1.less_equal,
        "linalg": _rt_mod_1.linalg,
        "linspace": _rt_mod_1.linspace,
        "log": _rt_mod_1.log,
        "log10": _rt_mod_1.log10,
        "log1p": _rt_mod_1.log1p,
        "log2": _rt_mod_1.log2,
        "log_sigmoid": _rt_mod_1.log_sigmoid,
        "log_softmax": _rt_mod_1.log_softmax,
        "logaddexp": _rt_mod_1.logaddexp,
        "logdet": _rt_mod_1.logdet,
        "logical_and": _rt_mod_1.logical_and,
        "logical_not": _rt_mod_1.logical_not,
        "logical_or": _rt_mod_1.logical_or,
        "logical_xor": _rt_mod_1.logical_xor,
        "logspace": _rt_mod_1.logspace,
        "logsumexp": _rt_mod_1.logsumexp,
        "lstsq": _rt_mod_1.lstsq,
        "lu_factor": _rt_mod_1.lu_factor,
        "map": _rt_mod_1.map,
        "matmul": _rt_mod_1.matmul,
        "max": _rt_mod_1.max,
        "max_pool": _rt_mod_1.max_pool,
        "maximum": _rt_mod_1.maximum,
        "mean": _rt_mod_1.mean,
        "median": _rt_mod_1.median,
        "meshgrid": _rt_mod_1.meshgrid,
        "min": _rt_mod_1.min,
        "minimum": _rt_mod_1.minimum,
        "mod": _rt_mod_1.mod,
        "moments": _rt_mod_1.moments,
        "moveaxis": _rt_mod_1.moveaxis,
        "multi_hot": _rt_mod_1.multi_hot,
        "multiply": _rt_mod_1.multiply,
        "nan_to_num": _rt_mod_1.nan_to_num,
        "ndim": _rt_mod_1.ndim,
        "negative": _rt_mod_1.negative,
        "nn": _rt_mod_1.nn,
        "nonzero": _rt_mod_1.nonzero,
        "norm": _rt_mod_1.norm,
        "normalize": _rt_mod_1.normalize,
        "not_equal": _rt_mod_1.not_equal,
        "numpy": _rt_mod_1.numpy,
        "one_hot": _rt_mod_1.one_hot,
        "ones": _rt_mod_1.ones,
        "ones_like": _rt_mod_1.ones_like,
        "outer": _rt_mod_1.outer,
        "pad": _rt_mod_1.pad,
        "polar": _rt_mod_1.polar,
        "power": _rt_mod_1.power,
        "prod": _rt_mod_1.prod,
        "psnr": _rt_mod_1.psnr,
        "qr": _rt_mod_1.qr,
        "quantile": _rt_mod_1.quantile,
        "ravel": _rt_mod_1.ravel,
        "real": _rt_mod_1.real,
        "reciprocal": _rt_mod_1.reciprocal,
        "relu": _rt_mod_1.relu,
        "relu6": _rt_mod_1.relu6,
        "repeat": _rt_mod_1.repeat,
        "reshape": _rt_mod_1.reshape,
        "rfft": _rt_mod_1.rfft,
        "right_shift": _rt_mod_1.right_shift,
        "rms_normalization": _rt_mod_1.rms_normalization,
        "roll": _rt_mod_1.roll,
        "rot90": _rt_mod_1.rot90,
        "round": _rt_mod_1.round,
        "rsqrt": _rt_mod_1.rsqrt,
        "saturate_cast": _rt_mod_1.saturate_cast,
        "scan": _rt_mod_1.scan,
        "scatter": _rt_mod_1.scatter,
        "scatter_update": _rt_mod_1.scatter_update,
        "searchsorted": _rt_mod_1.searchsorted,
        "segment_max": _rt_mod_1.segment_max,
        "segment_sum": _rt_mod_1.segment_sum,
        "select": _rt_mod_1.select,
        "selu": _rt_mod_1.selu,
        "separable_conv": _rt_mod_1.separable_conv,
        "shape": _rt_mod_1.shape,
        "sigmoid": _rt_mod_1.sigmoid,
        "sign": _rt_mod_1.sign,
        "signbit": _rt_mod_1.signbit,
        "silu": _rt_mod_1.silu,
        "sin": _rt_mod_1.sin,
        "sinh": _rt_mod_1.sinh,
        "size": _rt_mod_1.size,
        "slice": _rt_mod_1.slice,
        "slice_update": _rt_mod_1.slice_update,
        "slogdet": _rt_mod_1.slogdet,
        "soft_shrink": _rt_mod_1.soft_shrink,
        "softmax": _rt_mod_1.softmax,
        "softplus": _rt_mod_1.softplus,
        "softsign": _rt_mod_1.softsign,
        "solve": _rt_mod_1.solve,
        "solve_triangular": _rt_mod_1.solve_triangular,
        "sort": _rt_mod_1.sort,
        "sparse_categorical_crossentropy": _rt_mod_1.sparse_categorical_crossentropy,
        "sparse_plus": _rt_mod_1.sparse_plus,
        "sparse_sigmoid": _rt_mod_1.sparse_sigmoid,
        "sparsemax": _rt_mod_1.sparsemax,
        "split": _rt_mod_1.split,
        "sqrt": _rt_mod_1.sqrt,
        "square": _rt_mod_1.square,
        "squareplus": _rt_mod_1.squareplus,
        "squeeze": _rt_mod_1.squeeze,
        "stack": _rt_mod_1.stack,
        "std": _rt_mod_1.std,
        "stft": _rt_mod_1.stft,
        "stop_gradient": _rt_mod_1.stop_gradient,
        "subtract": _rt_mod_1.subtract,
        "sum": _rt_mod_1.sum,
        "svd": _rt_mod_1.svd,
        "swapaxes": _rt_mod_1.swapaxes,
        "swish": _rt_mod_1.swish,
        "switch": _rt_mod_1.switch,
        "take": _rt_mod_1.take,
        "take_along_axis": _rt_mod_1.take_along_axis,
        "tan": _rt_mod_1.tan,
        "tanh": _rt_mod_1.tanh,
        "tanh_shrink": _rt_mod_1.tanh_shrink,
        "tensordot": _rt_mod_1.tensordot,
        "threshold": _rt_mod_1.threshold,
        "tile": _rt_mod_1.tile,
        "top_k": _rt_mod_1.top_k,
        "trace": _rt_mod_1.trace,
        "transpose": _rt_mod_1.transpose,
        "tri": _rt_mod_1.tri,
        "tril": _rt_mod_1.tril,
        "triu": _rt_mod_1.triu,
        "true_divide": _rt_mod_1.true_divide,
        "trunc": _rt_mod_1.trunc,
        "unravel_index": _rt_mod_1.unravel_index,
        "unstack": _rt_mod_1.unstack,
        "var": _rt_mod_1.var,
        "vdot": _rt_mod_1.vdot,
        "vectorize": _rt_mod_1.vectorize,
        "vectorized_map": _rt_mod_1.vectorized_map,
        "view_as_complex": _rt_mod_1.view_as_complex,
        "view_as_real": _rt_mod_1.view_as_real,
        "vstack": _rt_mod_1.vstack,
        "where": _rt_mod_1.where,
        "while_loop": _rt_mod_1.while_loop,
        "zeros": _rt_mod_1.zeros,
        "zeros_like": _rt_mod_1.zeros_like,
    }


def _build_table_2() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `keras.ops.linalg`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "cholesky": _rt_mod_2.cholesky,
        "det": _rt_mod_2.det,
        "eig": _rt_mod_2.eig,
        "eigh": _rt_mod_2.eigh,
        "inv": _rt_mod_2.inv,
        "lstsq": _rt_mod_2.lstsq,
        "lu_factor": _rt_mod_2.lu_factor,
        "norm": _rt_mod_2.norm,
        "qr": _rt_mod_2.qr,
        "solve": _rt_mod_2.solve,
        "solve_triangular": _rt_mod_2.solve_triangular,
        "svd": _rt_mod_2.svd,
    }


def _build_table_3() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `keras.ops.nn`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "average_pool": _rt_mod_3.average_pool,
        "batch_normalization": _rt_mod_3.batch_normalization,
        "binary_crossentropy": _rt_mod_3.binary_crossentropy,
        "categorical_crossentropy": _rt_mod_3.categorical_crossentropy,
        "celu": _rt_mod_3.celu,
        "conv": _rt_mod_3.conv,
        "conv_transpose": _rt_mod_3.conv_transpose,
        "ctc_decode": _rt_mod_3.ctc_decode,
        "ctc_loss": _rt_mod_3.ctc_loss,
        "depthwise_conv": _rt_mod_3.depthwise_conv,
        "dot_product_attention": _rt_mod_3.dot_product_attention,
        "elu": _rt_mod_3.elu,
        "gelu": _rt_mod_3.gelu,
        "glu": _rt_mod_3.glu,
        "hard_shrink": _rt_mod_3.hard_shrink,
        "hard_sigmoid": _rt_mod_3.hard_sigmoid,
        "hard_silu": _rt_mod_3.hard_silu,
        "hard_swish": _rt_mod_3.hard_swish,
        "hard_tanh": _rt_mod_3.hard_tanh,
        "leaky_relu": _rt_mod_3.leaky_relu,
        "log_sigmoid": _rt_mod_3.log_sigmoid,
        "log_softmax": _rt_mod_3.log_softmax,
        "max_pool": _rt_mod_3.max_pool,
        "moments": _rt_mod_3.moments,
        "multi_hot": _rt_mod_3.multi_hot,
        "normalize": _rt_mod_3.normalize,
        "one_hot": _rt_mod_3.one_hot,
        "polar": _rt_mod_3.polar,
        "psnr": _rt_mod_3.psnr,
        "relu": _rt_mod_3.relu,
        "relu6": _rt_mod_3.relu6,
        "rms_normalization": _rt_mod_3.rms_normalization,
        "selu": _rt_mod_3.selu,
        "separable_conv": _rt_mod_3.separable_conv,
        "sigmoid": _rt_mod_3.sigmoid,
        "silu": _rt_mod_3.silu,
        "soft_shrink": _rt_mod_3.soft_shrink,
        "softmax": _rt_mod_3.softmax,
        "softplus": _rt_mod_3.softplus,
        "softsign": _rt_mod_3.softsign,
        "sparse_categorical_crossentropy": _rt_mod_3.sparse_categorical_crossentropy,
        "sparse_plus": _rt_mod_3.sparse_plus,
        "sparse_sigmoid": _rt_mod_3.sparse_sigmoid,
        "sparsemax": _rt_mod_3.sparsemax,
        "squareplus": _rt_mod_3.squareplus,
        "swish": _rt_mod_3.swish,
        "tanh_shrink": _rt_mod_3.tanh_shrink,
        "threshold": _rt_mod_3.threshold,
    }


def _build_table_4() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `keras.ops.image`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "elastic_transform": _rt_mod_4.elastic_transform,
        "extract_patches": _rt_mod_4.extract_patches,
        "gaussian_blur": _rt_mod_4.gaussian_blur,
        "map_coordinates": _rt_mod_4.map_coordinates,
        "resize": _rt_mod_4.resize,
        "rgb_to_grayscale": _rt_mod_4.rgb_to_grayscale,
    }


def _build_table_5() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `keras.random`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "SeedGenerator": _rt_mod_5.SeedGenerator,
        "beta": _rt_mod_5.beta,
        "binomial": _rt_mod_5.binomial,
        "categorical": _rt_mod_5.categorical,
        "dropout": _rt_mod_5.dropout,
        "gamma": _rt_mod_5.gamma,
        "normal": _rt_mod_5.normal,
        "randint": _rt_mod_5.randint,
        "shuffle": _rt_mod_5.shuffle,
        "truncated_normal": _rt_mod_5.truncated_normal,
        "uniform": _rt_mod_5.uniform,
    }


def _build_table_6() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `keras.layers`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "Activation": _rt_mod_6.Activation,
        "ActivityRegularization": _rt_mod_6.ActivityRegularization,
        "Add": _rt_mod_6.Add,
        "AdditiveAttention": _rt_mod_6.AdditiveAttention,
        "AlphaDropout": _rt_mod_6.AlphaDropout,
        "Attention": _rt_mod_6.Attention,
        "AugMix": _rt_mod_6.AugMix,
        "AutoContrast": _rt_mod_6.AutoContrast,
        "Average": _rt_mod_6.Average,
        "AveragePooling1D": _rt_mod_6.AveragePooling1D,
        "AveragePooling2D": _rt_mod_6.AveragePooling2D,
        "AveragePooling3D": _rt_mod_6.AveragePooling3D,
        "AvgPool1D": _rt_mod_6.AvgPool1D,
        "AvgPool2D": _rt_mod_6.AvgPool2D,
        "AvgPool3D": _rt_mod_6.AvgPool3D,
        "BatchNormalization": _rt_mod_6.BatchNormalization,
        "CategoryEncoding": _rt_mod_6.CategoryEncoding,
        "CenterCrop": _rt_mod_6.CenterCrop,
        "Concatenate": _rt_mod_6.Concatenate,
        "Conv1D": _rt_mod_6.Conv1D,
        "Conv1DTranspose": _rt_mod_6.Conv1DTranspose,
        "Conv2D": _rt_mod_6.Conv2D,
        "Conv2DTranspose": _rt_mod_6.Conv2DTranspose,
        "Conv3D": _rt_mod_6.Conv3D,
        "Conv3DTranspose": _rt_mod_6.Conv3DTranspose,
        "Convolution1D": _rt_mod_6.Convolution1D,
        "Convolution1DTranspose": _rt_mod_6.Convolution1DTranspose,
        "Convolution2D": _rt_mod_6.Convolution2D,
        "Convolution2DTranspose": _rt_mod_6.Convolution2DTranspose,
        "CutMix": _rt_mod_6.CutMix,
        "Dense": _rt_mod_6.Dense,
        "DepthwiseConv2D": _rt_mod_6.DepthwiseConv2D,
        "Discretization": _rt_mod_6.Discretization,
        "Dot": _rt_mod_6.Dot,
        "Dropout": _rt_mod_6.Dropout,
        "ELU": _rt_mod_6.ELU,
        "EinsumDense": _rt_mod_6.EinsumDense,
        "Embedding": _rt_mod_6.Embedding,
        "Equalization": _rt_mod_6.Equalization,
        "Flatten": _rt_mod_6.Flatten,
        "FlaxLayer": _rt_mod_6.FlaxLayer,
        "GRU": _rt_mod_6.GRU,
        "GRUCell": _rt_mod_6.GRUCell,
        "GaussianDropout": _rt_mod_6.GaussianDropout,
        "GaussianNoise": _rt_mod_6.GaussianNoise,
        "GlobalAveragePooling1D": _rt_mod_6.GlobalAveragePooling1D,
        "GlobalAveragePooling2D": _rt_mod_6.GlobalAveragePooling2D,
        "GlobalAveragePooling3D": _rt_mod_6.GlobalAveragePooling3D,
        "GlobalAvgPool1D": _rt_mod_6.GlobalAvgPool1D,
        "GlobalAvgPool2D": _rt_mod_6.GlobalAvgPool2D,
        "GlobalAvgPool3D": _rt_mod_6.GlobalAvgPool3D,
        "GlobalMaxPool1D": _rt_mod_6.GlobalMaxPool1D,
        "GlobalMaxPool2D": _rt_mod_6.GlobalMaxPool2D,
        "GlobalMaxPool3D": _rt_mod_6.GlobalMaxPool3D,
        "GlobalMaxPooling1D": _rt_mod_6.GlobalMaxPooling1D,
        "GlobalMaxPooling2D": _rt_mod_6.GlobalMaxPooling2D,
        "GlobalMaxPooling3D": _rt_mod_6.GlobalMaxPooling3D,
        "GroupNormalization": _rt_mod_6.GroupNormalization,
        "GroupQueryAttention": _rt_mod_6.GroupQueryAttention,
        "HashedCrossing": _rt_mod_6.HashedCrossing,
        "Hashing": _rt_mod_6.Hashing,
        "Identity": _rt_mod_6.Identity,
        "Input": _rt_mod_6.Input,
        "InputLayer": _rt_mod_6.InputLayer,
        "InputSpec": _rt_mod_6.InputSpec,
        "IntegerLookup": _rt_mod_6.IntegerLookup,
        "JaxLayer": _rt_mod_6.JaxLayer,
        "LSTM": _rt_mod_6.LSTM,
        "LSTMCell": _rt_mod_6.LSTMCell,
        "Lambda": _rt_mod_6.Lambda,
        "Layer": _rt_mod_6.Layer,
        "LayerNormalization": _rt_mod_6.LayerNormalization,
        "LeakyReLU": _rt_mod_6.LeakyReLU,
        "Masking": _rt_mod_6.Masking,
        "MaxNumBoundingBoxes": _rt_mod_6.MaxNumBoundingBoxes,
        "MaxPool1D": _rt_mod_6.MaxPool1D,
        "MaxPool2D": _rt_mod_6.MaxPool2D,
        "MaxPool3D": _rt_mod_6.MaxPool3D,
        "Maximum": _rt_mod_6.Maximum,
        "MelSpectrogram": _rt_mod_6.MelSpectrogram,
        "Minimum": _rt_mod_6.Minimum,
        "MixUp": _rt_mod_6.MixUp,
        "MultiHeadAttention": _rt_mod_6.MultiHeadAttention,
        "Multiply": _rt_mod_6.Multiply,
        "Normalization": _rt_mod_6.Normalization,
        "PReLU": _rt_mod_6.PReLU,
        "Permute": _rt_mod_6.Permute,
        "Pipeline": _rt_mod_6.Pipeline,
        "RMSNormalization": _rt_mod_6.RMSNormalization,
        "RNN": _rt_mod_6.RNN,
        "RandAugment": _rt_mod_6.RandAugment,
        "RandomBrightness": _rt_mod_6.RandomBrightness,
        "RandomColorDegeneration": _rt_mod_6.RandomColorDegeneration,
        "RandomColorJitter": _rt_mod_6.RandomColorJitter,
        "RandomContrast": _rt_mod_6.RandomContrast,
        "RandomCrop": _rt_mod_6.RandomCrop,
        "RandomElasticTransform": _rt_mod_6.RandomElasticTransform,
        "RandomErasing": _rt_mod_6.RandomErasing,
        "RandomFlip": _rt_mod_6.RandomFlip,
        "RandomGaussianBlur": _rt_mod_6.RandomGaussianBlur,
        "RandomGrayscale": _rt_mod_6.RandomGrayscale,
        "RandomHue": _rt_mod_6.RandomHue,
        "RandomInvert": _rt_mod_6.RandomInvert,
        "RandomPerspective": _rt_mod_6.RandomPerspective,
        "RandomPosterization": _rt_mod_6.RandomPosterization,
        "RandomRotation": _rt_mod_6.RandomRotation,
        "RandomSaturation": _rt_mod_6.RandomSaturation,
        "RandomSharpness": _rt_mod_6.RandomSharpness,
        "RandomShear": _rt_mod_6.RandomShear,
        "RandomTranslation": _rt_mod_6.RandomTranslation,
        "RandomZoom": _rt_mod_6.RandomZoom,
        "ReLU": _rt_mod_6.ReLU,
        "RepeatVector": _rt_mod_6.RepeatVector,
        "Rescaling": _rt_mod_6.Rescaling,
        "Reshape": _rt_mod_6.Reshape,
        "Resizing": _rt_mod_6.Resizing,
        "STFTSpectrogram": _rt_mod_6.STFTSpectrogram,
        "SeparableConv1D": _rt_mod_6.SeparableConv1D,
        "SeparableConv2D": _rt_mod_6.SeparableConv2D,
        "SeparableConvolution1D": _rt_mod_6.SeparableConvolution1D,
        "SeparableConvolution2D": _rt_mod_6.SeparableConvolution2D,
        "SimpleRNN": _rt_mod_6.SimpleRNN,
        "SimpleRNNCell": _rt_mod_6.SimpleRNNCell,
        "Softmax": _rt_mod_6.Softmax,
        "Solarization": _rt_mod_6.Solarization,
        "SpatialDropout1D": _rt_mod_6.SpatialDropout1D,
        "SpatialDropout2D": _rt_mod_6.SpatialDropout2D,
        "SpatialDropout3D": _rt_mod_6.SpatialDropout3D,
        "SpectralNormalization": _rt_mod_6.SpectralNormalization,
        "StackedRNNCells": _rt_mod_6.StackedRNNCells,
        "StringLookup": _rt_mod_6.StringLookup,
        "Subtract": _rt_mod_6.Subtract,
        "TFSMLayer": _rt_mod_6.TFSMLayer,
        "TextVectorization": _rt_mod_6.TextVectorization,
        "TimeDistributed": _rt_mod_6.TimeDistributed,
        "TorchModuleWrapper": _rt_mod_6.TorchModuleWrapper,
        "UnitNormalization": _rt_mod_6.UnitNormalization,
        "Wrapper": _rt_mod_6.Wrapper,
        "add": _rt_mod_6.add,
        "average": _rt_mod_6.average,
        "concatenate": _rt_mod_6.concatenate,
        "deserialize": _rt_mod_6.deserialize,
        "dot": _rt_mod_6.dot,
        "maximum": _rt_mod_6.maximum,
        "minimum": _rt_mod_6.minimum,
        "multiply": _rt_mod_6.multiply,
        "serialize": _rt_mod_6.serialize,
        "subtract": _rt_mod_6.subtract,
    }


_TABLE_BUILDERS: dict[int, Callable[[], dict[str, BackendOperand | types.ModuleType]]] = {
    id(_rt_mod_0): _build_table_0,
    id(_rt_mod_1): _build_table_1,
    id(_rt_mod_2): _build_table_2,
    id(_rt_mod_3): _build_table_3,
    id(_rt_mod_4): _build_table_4,
    id(_rt_mod_5): _build_table_5,
    id(_rt_mod_6): _build_table_6,
}


def extract_keras_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `keras` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("keras", extract_keras_module_bindings)
register_module_binding_extractor("keras.ops", extract_keras_module_bindings)
register_module_binding_extractor("keras.ops.linalg", extract_keras_module_bindings)
register_module_binding_extractor("keras.ops.nn", extract_keras_module_bindings)
register_module_binding_extractor("keras.ops.image", extract_keras_module_bindings)
register_module_binding_extractor("keras.random", extract_keras_module_bindings)
register_module_binding_extractor("keras.layers", extract_keras_module_bindings)

__all__ = ["KerasRuntimeProtocol", "extract_keras_module_bindings"]
