"""Snapshot-grounded static runtime protocols and symbol tables for the Apple MLX backend."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Mapping

import mlx as _rt_mod_0
import mlx.core as _rt_mod_1
import mlx.core.distributed as _rt_mod_6
import mlx.core.fast as _rt_mod_4
import mlx.core.fft as _rt_mod_3
import mlx.core.linalg as _rt_mod_2
import mlx.core.random as _rt_mod_5
import mlx.nn as _rt_mod_7

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendArg, BackendOperand
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor


@typing.runtime_checkable
class MlxRuntimeProtocol(typing.Protocol):
    """Snapshot-grounded core runtime protocol for `mlx` (<= 20 members)."""

    zeros: BackendOperand
    ones: BackendOperand
    add: BackendOperand


@typing.runtime_checkable
class MlxDTypeNamespaceProtocol(typing.Protocol):
    """Protocol for scalar `Dtype` descriptors exposed on `mlx.core`."""

    float16: BackendArg
    float32: BackendArg
    bfloat16: BackendArg
    int8: BackendArg
    int16: BackendArg
    int32: BackendArg
    int64: BackendArg
    uint8: BackendArg
    bool_: BackendArg
    complex64: BackendArg


def extract_mlx_dtypes(mx_mod: types.ModuleType | BackendArg) -> dict[str, BackendArg]:
    """Extract canonical dtype mappings from `mlx.core` via `MlxDTypeNamespaceProtocol`.

    Args:
        mx_mod (types.ModuleType | BackendArg): Imported `mlx.core` module or test stub.

    Returns:
        dict[str, BackendArg]: Mapping from canonical dtype names to MLX `Dtype` values.
    """
    cand: types.ModuleType | BackendArg | MlxDTypeNamespaceProtocol = mx_mod
    if isinstance(cand, MlxDTypeNamespaceProtocol):
        return {
            "float16": cand.float16,
            "float32": cand.float32,
            "bfloat16": cand.bfloat16,
            "int8": cand.int8,
            "int16": cand.int16,
            "int32": cand.int32,
            "int64": cand.int64,
            "uint8": cand.uint8,
            "bool": cand.bool_,
            "bool_": cand.bool_,
            "complex64": cand.complex64,
        }
    return {}


def _build_table_0() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `mlx`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "core": _rt_mod_0.core,
        "nn": _rt_mod_0.nn,
        "utils": _rt_mod_0.utils,
    }


def _build_table_1() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `mlx.core`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "ArrayAt": _rt_mod_1.ArrayAt,
        "ArrayIterator": _rt_mod_1.ArrayIterator,
        "ArrayLike": _rt_mod_1.ArrayLike,
        "Device": _rt_mod_1.Device,
        "DeviceType": _rt_mod_1.DeviceType,
        "Dtype": _rt_mod_1.Dtype,
        "DtypeCategory": _rt_mod_1.DtypeCategory,
        "FunctionExporter": _rt_mod_1.FunctionExporter,
        "Stream": _rt_mod_1.Stream,
        "StreamContext": _rt_mod_1.StreamContext,
        "abs": _rt_mod_1.abs,
        "add": _rt_mod_1.add,
        "addmm": _rt_mod_1.addmm,
        "all": _rt_mod_1.all,
        "allclose": _rt_mod_1.allclose,
        "any": _rt_mod_1.any,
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
        "array_equal": _rt_mod_1.array_equal,
        "as_strided": _rt_mod_1.as_strided,
        "atleast_1d": _rt_mod_1.atleast_1d,
        "atleast_2d": _rt_mod_1.atleast_2d,
        "atleast_3d": _rt_mod_1.atleast_3d,
        "bfloat16": _rt_mod_1.bfloat16,
        "bitwise_and": _rt_mod_1.bitwise_and,
        "bitwise_invert": _rt_mod_1.bitwise_invert,
        "bitwise_or": _rt_mod_1.bitwise_or,
        "bitwise_xor": _rt_mod_1.bitwise_xor,
        "bool_": _rt_mod_1.bool_,
        "broadcast_arrays": _rt_mod_1.broadcast_arrays,
        "broadcast_shapes": _rt_mod_1.broadcast_shapes,
        "broadcast_to": _rt_mod_1.broadcast_to,
        "ceil": _rt_mod_1.ceil,
        "checkpoint": _rt_mod_1.checkpoint,
        "clip": _rt_mod_1.clip,
        "compile": _rt_mod_1.compile,
        "complex64": _rt_mod_1.complex64,
        "complexfloating": _rt_mod_1.complexfloating,
        "concat": _rt_mod_1.concat,
        "concatenate": _rt_mod_1.concatenate,
        "conj": _rt_mod_1.conj,
        "conjugate": _rt_mod_1.conjugate,
        "contiguous": _rt_mod_1.contiguous,
        "conv1d": _rt_mod_1.conv1d,
        "conv2d": _rt_mod_1.conv2d,
        "conv3d": _rt_mod_1.conv3d,
        "conv_transpose1d": _rt_mod_1.conv_transpose1d,
        "conv_transpose2d": _rt_mod_1.conv_transpose2d,
        "conv_transpose3d": _rt_mod_1.conv_transpose3d,
        "convolve": _rt_mod_1.convolve,
        "cos": _rt_mod_1.cos,
        "cosh": _rt_mod_1.cosh,
        "cpu": _rt_mod_1.cpu,
        "cuda": _rt_mod_1.cuda,
        "cummax": _rt_mod_1.cummax,
        "cummin": _rt_mod_1.cummin,
        "cumprod": _rt_mod_1.cumprod,
        "cumsum": _rt_mod_1.cumsum,
        "default_stream": _rt_mod_1.default_stream,
        "degrees": _rt_mod_1.degrees,
        "depends": _rt_mod_1.depends,
        "dequantize": _rt_mod_1.dequantize,
        "diag": _rt_mod_1.diag,
        "diagonal": _rt_mod_1.diagonal,
        "distributed": _rt_mod_1.distributed,
        "divide": _rt_mod_1.divide,
        "divmod": _rt_mod_1.divmod,
        "e": _rt_mod_1.e,
        "einsum": _rt_mod_1.einsum,
        "einsum_path": _rt_mod_1.einsum_path,
        "equal": _rt_mod_1.equal,
        "erf": _rt_mod_1.erf,
        "erfinv": _rt_mod_1.erfinv,
        "euler_gamma": _rt_mod_1.euler_gamma,
        "eval": _rt_mod_1.eval,
        "exp": _rt_mod_1.exp,
        "expand_dims": _rt_mod_1.expand_dims,
        "expm1": _rt_mod_1.expm1,
        "export_function": _rt_mod_1.export_function,
        "exporter": _rt_mod_1.exporter,
        "eye": _rt_mod_1.eye,
        "fast": _rt_mod_1.fast,
        "fft": _rt_mod_1.fft,
        "finfo": _rt_mod_1.finfo,
        "flatten": _rt_mod_1.flatten,
        "float16": _rt_mod_1.float16,
        "float32": _rt_mod_1.float32,
        "float64": _rt_mod_1.float64,
        "floating": _rt_mod_1.floating,
        "floor": _rt_mod_1.floor,
        "floor_divide": _rt_mod_1.floor_divide,
        "full": _rt_mod_1.full,
        "generic": _rt_mod_1.generic,
        "get_active_memory": _rt_mod_1.get_active_memory,
        "get_peak_memory": _rt_mod_1.get_peak_memory,
        "gpu": _rt_mod_1.gpu,
        "grad": _rt_mod_1.grad,
        "greater": _rt_mod_1.greater,
        "greater_equal": _rt_mod_1.greater_equal,
        "identity": _rt_mod_1.identity,
        "iinfo": _rt_mod_1.iinfo,
        "imag": _rt_mod_1.imag,
        "inexact": _rt_mod_1.inexact,
        "inf": _rt_mod_1.inf,
        "inner": _rt_mod_1.inner,
        "int16": _rt_mod_1.int16,
        "int32": _rt_mod_1.int32,
        "int64": _rt_mod_1.int64,
        "int8": _rt_mod_1.int8,
        "integer": _rt_mod_1.integer,
        "is_available": _rt_mod_1.is_available,
        "isclose": _rt_mod_1.isclose,
        "isfinite": _rt_mod_1.isfinite,
        "isinf": _rt_mod_1.isinf,
        "isnan": _rt_mod_1.isnan,
        "isneginf": _rt_mod_1.isneginf,
        "isposinf": _rt_mod_1.isposinf,
        "issubdtype": _rt_mod_1.issubdtype,
        "jvp": _rt_mod_1.jvp,
        "kron": _rt_mod_1.kron,
        "left_shift": _rt_mod_1.left_shift,
        "less": _rt_mod_1.less,
        "less_equal": _rt_mod_1.less_equal,
        "linalg": _rt_mod_1.linalg,
        "linspace": _rt_mod_1.linspace,
        "load": _rt_mod_1.load,
        "log": _rt_mod_1.log,
        "log10": _rt_mod_1.log10,
        "log1p": _rt_mod_1.log1p,
        "log2": _rt_mod_1.log2,
        "logaddexp": _rt_mod_1.logaddexp,
        "logcumsumexp": _rt_mod_1.logcumsumexp,
        "logical_and": _rt_mod_1.logical_and,
        "logical_not": _rt_mod_1.logical_not,
        "logical_or": _rt_mod_1.logical_or,
        "logsumexp": _rt_mod_1.logsumexp,
        "matmul": _rt_mod_1.matmul,
        "max": _rt_mod_1.max,
        "maximum": _rt_mod_1.maximum,
        "mean": _rt_mod_1.mean,
        "meshgrid": _rt_mod_1.meshgrid,
        "metal": _rt_mod_1.metal,
        "min": _rt_mod_1.min,
        "minimum": _rt_mod_1.minimum,
        "moveaxis": _rt_mod_1.moveaxis,
        "multiply": _rt_mod_1.multiply,
        "nan": _rt_mod_1.nan,
        "nan_to_num": _rt_mod_1.nan_to_num,
        "negative": _rt_mod_1.negative,
        "not_equal": _rt_mod_1.not_equal,
        "number": _rt_mod_1.number,
        "ones": _rt_mod_1.ones,
        "ones_like": _rt_mod_1.ones_like,
        "outer": _rt_mod_1.outer,
        "pad": _rt_mod_1.pad,
        "partition": _rt_mod_1.partition,
        "permute_dims": _rt_mod_1.permute_dims,
        "pi": _rt_mod_1.pi,
        "power": _rt_mod_1.power,
        "prod": _rt_mod_1.prod,
        "put_along_axis": _rt_mod_1.put_along_axis,
        "quantize": _rt_mod_1.quantize,
        "radians": _rt_mod_1.radians,
        "random": _rt_mod_1.random,
        "real": _rt_mod_1.real,
        "reciprocal": _rt_mod_1.reciprocal,
        "remainder": _rt_mod_1.remainder,
        "repeat": _rt_mod_1.repeat,
        "reset_peak_memory": _rt_mod_1.reset_peak_memory,
        "reshape": _rt_mod_1.reshape,
        "right_shift": _rt_mod_1.right_shift,
        "roll": _rt_mod_1.roll,
        "round": _rt_mod_1.round,
        "rsqrt": _rt_mod_1.rsqrt,
        "save": _rt_mod_1.save,
        "save_gguf": _rt_mod_1.save_gguf,
        "save_safetensors": _rt_mod_1.save_safetensors,
        "savez": _rt_mod_1.savez,
        "savez_compressed": _rt_mod_1.savez_compressed,
        "set_default_device": _rt_mod_1.set_default_device,
        "set_default_stream": _rt_mod_1.set_default_stream,
        "set_memory_limit": _rt_mod_1.set_memory_limit,
        "set_wired_limit": _rt_mod_1.set_wired_limit,
        "sigmoid": _rt_mod_1.sigmoid,
        "sign": _rt_mod_1.sign,
        "signedinteger": _rt_mod_1.signedinteger,
        "sin": _rt_mod_1.sin,
        "sinh": _rt_mod_1.sinh,
        "slice": _rt_mod_1.slice,
        "slice_update": _rt_mod_1.slice_update,
        "softmax": _rt_mod_1.softmax,
        "sort": _rt_mod_1.sort,
        "split": _rt_mod_1.split,
        "sqrt": _rt_mod_1.sqrt,
        "square": _rt_mod_1.square,
        "squeeze": _rt_mod_1.squeeze,
        "stack": _rt_mod_1.stack,
        "std": _rt_mod_1.std,
        "stop_gradient": _rt_mod_1.stop_gradient,
        "stream": _rt_mod_1.stream,
        "subtract": _rt_mod_1.subtract,
        "sum": _rt_mod_1.sum,
        "swapaxes": _rt_mod_1.swapaxes,
        "synchronize": _rt_mod_1.synchronize,
        "take": _rt_mod_1.take,
        "take_along_axis": _rt_mod_1.take_along_axis,
        "tan": _rt_mod_1.tan,
        "tanh": _rt_mod_1.tanh,
        "tensordot": _rt_mod_1.tensordot,
        "tile": _rt_mod_1.tile,
        "topk": _rt_mod_1.topk,
        "trace": _rt_mod_1.trace,
        "transpose": _rt_mod_1.transpose,
        "tri": _rt_mod_1.tri,
        "tril": _rt_mod_1.tril,
        "triu": _rt_mod_1.triu,
        "uint16": _rt_mod_1.uint16,
        "uint32": _rt_mod_1.uint32,
        "uint64": _rt_mod_1.uint64,
        "uint8": _rt_mod_1.uint8,
        "unflatten": _rt_mod_1.unflatten,
        "unsignedinteger": _rt_mod_1.unsignedinteger,
        "value_and_grad": _rt_mod_1.value_and_grad,
        "var": _rt_mod_1.var,
        "view": _rt_mod_1.view,
        "vjp": _rt_mod_1.vjp,
        "vmap": _rt_mod_1.vmap,
        "where": _rt_mod_1.where,
        "zeros": _rt_mod_1.zeros,
        "zeros_like": _rt_mod_1.zeros_like,
    }


def _build_table_2() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `mlx.core.linalg`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "cholesky": _rt_mod_2.cholesky,
        "cross": _rt_mod_2.cross,
        "eig": _rt_mod_2.eig,
        "eigh": _rt_mod_2.eigh,
        "eigvals": _rt_mod_2.eigvals,
        "eigvalsh": _rt_mod_2.eigvalsh,
        "inv": _rt_mod_2.inv,
        "lu": _rt_mod_2.lu,
        "lu_factor": _rt_mod_2.lu_factor,
        "norm": _rt_mod_2.norm,
        "pinv": _rt_mod_2.pinv,
        "qr": _rt_mod_2.qr,
        "solve": _rt_mod_2.solve,
        "solve_triangular": _rt_mod_2.solve_triangular,
        "svd": _rt_mod_2.svd,
    }


def _build_table_3() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `mlx.core.fft`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "fft": _rt_mod_3.fft,
        "fft2": _rt_mod_3.fft2,
        "fftn": _rt_mod_3.fftn,
        "fftshift": _rt_mod_3.fftshift,
        "ifft": _rt_mod_3.ifft,
        "ifft2": _rt_mod_3.ifft2,
        "ifftn": _rt_mod_3.ifftn,
        "ifftshift": _rt_mod_3.ifftshift,
        "irfft": _rt_mod_3.irfft,
        "irfft2": _rt_mod_3.irfft2,
        "irfftn": _rt_mod_3.irfftn,
        "rfft": _rt_mod_3.rfft,
        "rfft2": _rt_mod_3.rfft2,
        "rfftn": _rt_mod_3.rfftn,
    }


def _build_table_4() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `mlx.core.fast`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "layer_norm": _rt_mod_4.layer_norm,
        "rms_norm": _rt_mod_4.rms_norm,
        "rope": _rt_mod_4.rope,
        "scaled_dot_product_attention": _rt_mod_4.scaled_dot_product_attention,
    }


def _build_table_5() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `mlx.core.random`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "bernoulli": _rt_mod_5.bernoulli,
        "categorical": _rt_mod_5.categorical,
        "gumbel": _rt_mod_5.gumbel,
        "key": _rt_mod_5.key,
        "laplace": _rt_mod_5.laplace,
        "multivariate_normal": _rt_mod_5.multivariate_normal,
        "normal": _rt_mod_5.normal,
        "permutation": _rt_mod_5.permutation,
        "randint": _rt_mod_5.randint,
        "seed": _rt_mod_5.seed,
        "split": _rt_mod_5.split,
        "state": _rt_mod_5.state,
        "truncated_normal": _rt_mod_5.truncated_normal,
        "uniform": _rt_mod_5.uniform,
    }


def _build_table_6() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `mlx.core.distributed`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "all_gather": _rt_mod_6.all_gather,
        "all_sum": _rt_mod_6.all_sum,
        "init": _rt_mod_6.init,
        "is_available": _rt_mod_6.is_available,
        "recv": _rt_mod_6.recv,
        "send": _rt_mod_6.send,
    }


def _build_table_7() -> dict[str, BackendOperand | types.ModuleType]:
    """Build live static symbol table for `mlx.nn`.

    Returns:
        dict[str, BackendOperand | types.ModuleType]: Live symbol dictionary.
    """
    return {
        "ALiBi": _rt_mod_7.ALiBi,
        "AllToShardedLinear": _rt_mod_7.AllToShardedLinear,
        "AvgPool1d": _rt_mod_7.AvgPool1d,
        "AvgPool2d": _rt_mod_7.AvgPool2d,
        "AvgPool3d": _rt_mod_7.AvgPool3d,
        "BatchNorm": _rt_mod_7.BatchNorm,
        "CELU": _rt_mod_7.CELU,
        "Conv2d": _rt_mod_7.Conv2d,
        "Conv3d": _rt_mod_7.Conv3d,
        "Dropout": _rt_mod_7.Dropout,
        "Dropout2d": _rt_mod_7.Dropout2d,
        "ELU": _rt_mod_7.ELU,
        "Embedding": _rt_mod_7.Embedding,
        "GELU": _rt_mod_7.GELU,
        "GRU": _rt_mod_7.GRU,
        "GroupNorm": _rt_mod_7.GroupNorm,
        "Hardswish": _rt_mod_7.Hardswish,
        "Identity": _rt_mod_7.Identity,
        "InstanceNorm": _rt_mod_7.InstanceNorm,
        "LSTM": _rt_mod_7.LSTM,
        "LayerNorm": _rt_mod_7.LayerNorm,
        "LeakyReLU": _rt_mod_7.LeakyReLU,
        "Linear": _rt_mod_7.Linear,
        "LogSigmoid": _rt_mod_7.LogSigmoid,
        "LogSoftmax": _rt_mod_7.LogSoftmax,
        "MaxPool1d": _rt_mod_7.MaxPool1d,
        "MaxPool2d": _rt_mod_7.MaxPool2d,
        "MaxPool3d": _rt_mod_7.MaxPool3d,
        "Mish": _rt_mod_7.Mish,
        "Module": _rt_mod_7.Module,
        "MultiHeadAttention": _rt_mod_7.MultiHeadAttention,
        "PReLU": _rt_mod_7.PReLU,
        "QuantizedAllToShardedLinear": _rt_mod_7.QuantizedAllToShardedLinear,
        "QuantizedEmbedding": _rt_mod_7.QuantizedEmbedding,
        "QuantizedLinear": _rt_mod_7.QuantizedLinear,
        "QuantizedShardedToAllLinear": _rt_mod_7.QuantizedShardedToAllLinear,
        "RMSNorm": _rt_mod_7.RMSNorm,
        "RNN": _rt_mod_7.RNN,
        "ReLU": _rt_mod_7.ReLU,
        "RoPE": _rt_mod_7.RoPE,
        "SELU": _rt_mod_7.SELU,
        "Sequential": _rt_mod_7.Sequential,
        "ShardedToAllLinear": _rt_mod_7.ShardedToAllLinear,
        "SiLU": _rt_mod_7.SiLU,
        "Sigmoid": _rt_mod_7.Sigmoid,
        "SinusoidalPositionalEncoding": _rt_mod_7.SinusoidalPositionalEncoding,
        "Softmax": _rt_mod_7.Softmax,
        "Softplus": _rt_mod_7.Softplus,
        "Softsign": _rt_mod_7.Softsign,
        "Step": _rt_mod_7.Step,
        "Tanh": _rt_mod_7.Tanh,
        "Transformer": _rt_mod_7.Transformer,
        "TransformerDecoder": _rt_mod_7.TransformerDecoder,
        "TransformerDecoderLayer": _rt_mod_7.TransformerDecoderLayer,
        "TransformerEncoder": _rt_mod_7.TransformerEncoder,
        "TransformerEncoderLayer": _rt_mod_7.TransformerEncoderLayer,
        "activations": _rt_mod_7.activations,
        "base": _rt_mod_7.base,
        "celu": _rt_mod_7.celu,
        "convolution": _rt_mod_7.convolution,
        "distributed": _rt_mod_7.distributed,
        "dropout": _rt_mod_7.dropout,
        "elu": _rt_mod_7.elu,
        "embedding": _rt_mod_7.embedding,
        "gelu": _rt_mod_7.gelu,
        "gelu_approx": _rt_mod_7.gelu_approx,
        "gelu_fast_approx": _rt_mod_7.gelu_fast_approx,
        "glu": _rt_mod_7.glu,
        "hard_shrink": _rt_mod_7.hard_shrink,
        "hard_tanh": _rt_mod_7.hard_tanh,
        "hardswish": _rt_mod_7.hardswish,
        "init": _rt_mod_7.init,
        "layers": _rt_mod_7.layers,
        "leaky_relu": _rt_mod_7.leaky_relu,
        "linear": _rt_mod_7.linear,
        "log_sigmoid": _rt_mod_7.log_sigmoid,
        "log_softmax": _rt_mod_7.log_softmax,
        "losses": _rt_mod_7.losses,
        "mish": _rt_mod_7.mish,
        "normalization": _rt_mod_7.normalization,
        "pooling": _rt_mod_7.pooling,
        "prelu": _rt_mod_7.prelu,
        "quantize": _rt_mod_7.quantize,
        "quantized": _rt_mod_7.quantized,
        "recurrent": _rt_mod_7.recurrent,
        "relu": _rt_mod_7.relu,
        "relu2": _rt_mod_7.relu2,
        "relu6": _rt_mod_7.relu6,
        "selu": _rt_mod_7.selu,
        "sigmoid": _rt_mod_7.sigmoid,
        "silu": _rt_mod_7.silu,
        "softmax": _rt_mod_7.softmax,
        "softmin": _rt_mod_7.softmin,
        "softplus": _rt_mod_7.softplus,
        "softshrink": _rt_mod_7.softshrink,
        "softsign": _rt_mod_7.softsign,
        "step": _rt_mod_7.step,
        "tanh": _rt_mod_7.tanh,
        "transformer": _rt_mod_7.transformer,
        "upsample": _rt_mod_7.upsample,
        "utils": _rt_mod_7.utils,
        "value_and_grad": _rt_mod_7.value_and_grad,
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
}


def extract_mlx_module_bindings(
    mod: types.ModuleType,
) -> Mapping[str, BackendOperand | types.ModuleType]:
    """Return static symbol bindings for a loaded `mlx` module.

    Args:
        mod (types.ModuleType): Imported runtime module.

    Returns:
        Mapping[str, BackendOperand | types.ModuleType]: Statically bound symbol table.
    """
    builder = _TABLE_BUILDERS.get(id(mod))
    return builder() if builder is not None else {}


register_module_binding_extractor("mlx", extract_mlx_module_bindings)
register_module_binding_extractor("mlx.core", extract_mlx_module_bindings)
register_module_binding_extractor("mlx.core.linalg", extract_mlx_module_bindings)
register_module_binding_extractor("mlx.core.fft", extract_mlx_module_bindings)
register_module_binding_extractor("mlx.core.fast", extract_mlx_module_bindings)
register_module_binding_extractor("mlx.core.random", extract_mlx_module_bindings)
register_module_binding_extractor("mlx.core.distributed", extract_mlx_module_bindings)
register_module_binding_extractor("mlx.nn", extract_mlx_module_bindings)

__all__ = ["MlxDTypeNamespaceProtocol", "MlxRuntimeProtocol", "extract_mlx_dtypes", "extract_mlx_module_bindings"]
