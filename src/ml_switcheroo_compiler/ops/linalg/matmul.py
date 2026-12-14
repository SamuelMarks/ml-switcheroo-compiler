"""Operations and utilities for `ml_switcheroo_compiler.ops.linalg.matmul`."""

from __future__ import annotations

from collections.abc import Sequence

from ml_switcheroo_compiler.backends.registry import (
    coerce_operand_list,
    get_active_backend,
)
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import (
    OpValue,
    extract_data,
    extract_device,
    extract_dtype,
    extract_shape,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig, as_opt_tensor_obj
from ml_switcheroo_compiler.ir.shape_system import matmul_shape
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.binary import add, multiply
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

from .einsum_api import _infer_dot_general_shape
from .utils import _emit_linalg_node, _extract_linalg_dtype


def matmul(input: Tensor, other: Tensor) -> OpValue:
    """Compute the matrix product of two tensors.

    Args:
        input (Tensor): Input `input` argument (input).
        other (Tensor): Input `other` argument (other).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Matmul",
            (input.data if describe_type_name(input) == "Tensor" else input),
            (other.data if describe_type_name(other) == "Tensor" else other),
        )
        return Tensor(
            backend.array(data),
            TensorConfig(
                extract_shape(backend.array(data)), _extract_linalg_dtype(input, None), extract_device(input, None)
            ),
        )
    out_shape = matmul_shape(input.shape, other.shape)
    return _emit_linalg_node("Matmul", [input, other], {}, [out_shape], [_extract_linalg_dtype(input, None)])


def dot(input: Tensor, other: Tensor) -> OpValue:
    """Compute the dot product of two tensors.

    Args:
        input (Tensor): Input `input` argument (input).
        other (Tensor): Input `other` argument (other).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Dot",
            (input.data if describe_type_name(input) == "Tensor" else input),
            (other.data if describe_type_name(other) == "Tensor" else other),
        )
        return Tensor(
            backend.array(data),
            TensorConfig(
                extract_shape(backend.array(data)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_linalg_node("Dot", [input, other], {}, [()], [_extract_linalg_dtype(input, None)])


def vdot(input: Tensor, other: Tensor) -> OpValue:
    """Compute the dot product of two vectors, conjugating the first argument.

    Args:
        input (Tensor): Input `input` argument (input).
        other (Tensor): Input `other` argument (other).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Vdot",
            (input.data if describe_type_name(input) == "Tensor" else input),
            (other.data if describe_type_name(other) == "Tensor" else other),
        )
        return Tensor(
            backend.array(data),
            TensorConfig(
                extract_shape(backend.array(data)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_linalg_node("Vdot", [input, other], {}, [()], [_extract_linalg_dtype(input, None)])


def inner(input: Tensor, other: Tensor) -> OpValue:
    """Compute the inner product of two tensors.

    Args:
        input (Tensor): Input `input` argument (input).
        other (Tensor): Input `other` argument (other).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Inner",
            (input.data if describe_type_name(input) == "Tensor" else input),
            (other.data if describe_type_name(other) == "Tensor" else other),
        )
        return Tensor(
            backend.array(data),
            TensorConfig(
                extract_shape(backend.array(data)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_linalg_node("Inner", [input, other], {}, [()], [_extract_linalg_dtype(input, None)])


def outer(input: Tensor, other: Tensor) -> OpValue:
    """Compute the outer product of two vectors.

    Args:
        input (Tensor): Input `input` argument (input).
        other (Tensor): Input `other` argument (other).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Outer",
            (input.data if describe_type_name(input) == "Tensor" else input),
            (other.data if describe_type_name(other) == "Tensor" else other),
        )
        return Tensor(
            backend.array(data),
            TensorConfig(
                extract_shape(backend.array(data)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_linalg_node("Outer", [input, other], {}, [()], [_extract_linalg_dtype(input, None)])


def dot_general(
    lhs: Tensor,
    rhs: Tensor,
    dimension_numbers: tuple[tuple[Sequence[int], Sequence[int]], tuple[Sequence[int], Sequence[int]]],
) -> OpValue:
    """General dot product with support for batching and contracting arbitrary dimensions.

    Args:
        lhs (Tensor): The left-hand side tensor.
        rhs (Tensor): The right-hand side tensor.
        dimension_numbers (tuple[tuple[Sequence[int], Sequence[int]], tuple[Sequence[int], Sequence[int]]]):
            A tuple containing contracting dimensions and batch dimensions.

    Returns:
        Tensor: The result of the generalized dot product.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "DotGeneral",
            (lhs.data if describe_type_name(lhs) == "Tensor" else lhs),
            (rhs.data if describe_type_name(rhs) == "Tensor" else rhs),
            dimension_numbers=dimension_numbers,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(
                extract_shape(backend.array(data)), _extract_linalg_dtype(lhs, None), extract_device(lhs, None)
            ),
        )
    attributes = {"dimension_numbers": dimension_numbers}
    out_shape = []
    if lhs.shape and rhs.shape:
        out_shape = list(_infer_dot_general_shape(extract_shape(lhs), extract_shape(rhs), dimension_numbers))
    return _emit_linalg_node(
        "DotGeneral", [lhs, rhs], attributes, [tuple(out_shape)], [_extract_linalg_dtype(lhs, None)]
    )


def convolve(a: OpValue, v: OpValue, mode: str = "full") -> OpValue:
    """Return the discrete, linear convolution of two one-dimensional sequences.

    Args:
        a (OpValue): Input `a` argument (a).
        v (OpValue): Input `v` argument (v).
        mode (str): Input `mode` argument (mode).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(
            get_active_backend(),
            "Convolve",
            (extract_data(a) if describe_type_name(a) == "Tensor" else a),
            (extract_data(v) if describe_type_name(v) == "Tensor" else v),
            mode=mode,
        )
        return Tensor(
            data,
            TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)),
        )
    return _emit_linalg_node("Convolve", [a, v], {"mode": mode}, [(None,)], [extract_dtype(a, "float32")])


def matvec(
    a: OpValue,
    b: OpValue,
    transpose_a: OpValue = False,
    adjoint_a: OpValue = False,
    **kwargs: OpValue,
) -> OpValue:
    """Matrix-vector multiplication.

    Args:
        a (OpValue): Input `a` argument (a).
        b (OpValue): Input `b` argument (b).
        transpose_a (OpValue): Input `transpose_a` argument (transpose a).
        adjoint_a (OpValue): Input `adjoint_a` argument (adjoint a).
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    return a


def multi_dot(arrays: OpValue, name: OpValue = None) -> OpValue:
    """Compute the multi dot tensor operation.

    Args:
        arrays (OpValue): Input `arrays` argument (arrays).
        name (OpValue): Input `name` argument (name).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    arr_list = coerce_operand_list(arrays)
    first_arr = arr_list[0]
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "MultiDot", [(extract_data(a) if describe_type_name(a) == "Tensor" else a) for a in arr_list]
        )
        return Tensor(
            data,
            TensorConfig(extract_shape(data), _extract_linalg_dtype(first_arr, None), extract_device(first_arr, None)),
        )
    return _emit_linalg_node("MultiDot", arr_list, {}, [()], [_extract_linalg_dtype(first_arr, None)])


def vecdot(x: OpValue, y: OpValue, axis: OpValue = -1, name: OpValue = None) -> OpValue:
    """Compute the vecdot tensor operation.

    Args:
        x (OpValue): Input `x` argument (x).
        y (OpValue): Input `y` argument (y).
        axis (OpValue): Input `axis` argument (axis).
        name (OpValue): Input `name` argument (name).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Vecdot",
            (extract_data(x) if describe_type_name(x) == "Tensor" else x),
            (extract_data(y) if describe_type_name(y) == "Tensor" else y),
            axis=axis,
        )
        return Tensor(data, TensorConfig(extract_shape(data), _extract_linalg_dtype(x, None), extract_device(x, None)))
    return _emit_linalg_node("Vecdot", [x, y], {"axis": axis}, [()], [_extract_linalg_dtype(x, None)])


def addmm(
    input: Tensor,
    mat1: Tensor,
    mat2: Tensor,
    *,
    beta: (float | int) = 1.0,
    alpha: (float | int) = 1.0,
) -> OpValue:
    """Perform a matrix multiplication of the matrices mat1 and mat2.

    Args:
        beta (float | int): Input `beta` argument (beta).
        alpha (float | int): Input `alpha` argument (alpha).
        input (Tensor): Input `input` argument (input).
        mat1 (Tensor): Input `mat1` argument (mat1).
        mat2 (Tensor): Input `mat2` argument (mat2).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    mm_res = matmul(mat1, mat2)
    if alpha != 1.0:
        mm_res = multiply(mm_res, alpha)
    if beta != 1.0:
        input_scaled = multiply(input, beta)
    else:
        input_scaled = input
    return add(input_scaled, mm_res)


@register_op("BlockMaskedMm")
class BlockMaskedMm(OpDef):
    """BlockMaskedMm operation."""

    op_name = "BlockMaskedMm"

    def infer_shape(self, a: OpValue, b: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            a (OpValue): Input `a` argument (a).
            b (OpValue): Input `b` argument (b).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        if isinstance(a, tuple) and isinstance(b, tuple):
            try:
                return matmul_shape(a, b)
            except (ValueError, TypeError, RuntimeError):
                return None
        _typed_ret_1: OpValue = extract_shape(a)
        return _typed_ret_1


def _unwrap(x: Tensor | None) -> OpValue | None:
    """Unwrap a Tensor to its underlying data if it's a Tensor.

    Args:
        x (Tensor | None): The object to unwrap.

    Returns: Tensor: The unwrapped data.
    """
    return extract_data(x) if describe_type_name(x) == "Tensor" else x


def block_masked_mm(
    a: Tensor,
    b: Tensor,
    block_size: int = 64,
    masks: dict[str, Tensor | None] | None = None,
) -> OpValue:
    """Block masked matrix multiplication.

    Args:
        a (Tensor): Input `a` argument (a).
        b (Tensor): Input `b` argument (b).
        block_size (int): Input `block_size` argument (block size).
        masks (dict[str, Tensor | None] | None): Input `masks` argument (masks).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    masks = masks or {}

    kwargs: dict[str, OpValue] = {"block_size": block_size}
    if config.eager_mode:
        backend = get_active_backend()
        for k in ("mask_out", "mask_lhs", "mask_rhs"):
            if masks.get(k) is not None:
                kwargs[k] = _unwrap(masks[k])
        data = execute_eager_backend_op(backend, "BlockMaskedMm", _unwrap(a), _unwrap(b), **kwargs)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), _extract_linalg_dtype(a, None), extract_device(a, None)),
        )
    out_shape = matmul_shape(a.shape, b.shape)
    inputs: list[OpValue] = [a, b]
    for k in ("mask_out", "mask_lhs", "mask_rhs"):
        if masks.get(k) is not None:
            kwargs[k] = len(inputs)
            inputs.append(masks[k])
    return _emit_shape_node("BlockMaskedMm", inputs, kwargs, out_shape, _extract_linalg_dtype(a, None))


@register_op("GatherMm")
class GatherMm(OpDef):
    """GatherMm operation."""

    op_name = "GatherMm"

    def infer_shape(
        self,
        a: OpValue,
        b: OpValue,
        lhs_indices: OpValue = None,
        rhs_indices: OpValue = None,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infer shape.

        Args:
            a (OpValue): Input `a` argument (a).
            b (OpValue): Input `b` argument (b).
            lhs_indices (OpValue): Input `lhs_indices` argument (lhs indices).
            rhs_indices (OpValue): Input `rhs_indices` argument (rhs indices).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        if not (isinstance(a, tuple) and isinstance(b, tuple)):
            _typed_ret_3: OpValue = extract_shape(a)
            return _typed_ret_3
        try:
            mm_shape = matmul_shape(a, b)
        except (ValueError, TypeError, RuntimeError):
            return None
        if isinstance(lhs_indices, tuple):
            return (lhs_indices[0],) + mm_shape[-2:]
        if isinstance(rhs_indices, tuple):
            return (rhs_indices[0],) + mm_shape[-2:]
        return mm_shape


def _gather_mm_infer_shape(a: Tensor, b: Tensor, lhs_indices: OpValue = None, rhs_indices: OpValue = None) -> OpValue:
    """Infer shape for gather_mm operation.

    Args:
        a (Tensor): Input `a` argument (a).
        b (Tensor): Input `b` argument (b).
        lhs_indices (OpValue): Input `lhs_indices` argument (lhs indices).
        rhs_indices (OpValue): Input `rhs_indices` argument (rhs indices).

    Returns:
        tuple: Computed `tuple` output.
    """
    a_shape = extract_shape(a, (1, 1, 1))
    b_shape = extract_shape(b, (1, 1))
    out_shape = list(a_shape)
    if lhs_indices is not None:
        out_shape[0] = extract_shape(lhs_indices, (1,))[0]
    elif rhs_indices is not None:
        out_shape[0] = extract_shape(rhs_indices, (1,))[0]
    return tuple(out_shape[:-2] + [a_shape[-2], b_shape[-1]])


def gather_mm(
    a: Tensor,
    b: Tensor,
    lhs_indices: OpValue = None,
    rhs_indices: OpValue = None,
    sorted_indices: bool = False,
) -> OpValue:
    """Gather matrix multiplication.

    Args:
        a (Tensor): Input `a` argument (a).
        b (Tensor): Input `b` argument (b).
        lhs_indices (OpValue): Input `lhs_indices` argument (lhs indices).
        rhs_indices (OpValue): Input `rhs_indices` argument (rhs indices).
        sorted_indices (bool): Input `sorted_indices` argument (sorted indices).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    kwargs: dict[str, OpValue] = {"sorted_indices": sorted_indices}
    if config.eager_mode:
        backend = get_active_backend()
        for k, v in (("lhs_indices", lhs_indices), ("rhs_indices", rhs_indices)):
            if v is not None:
                kwargs[k] = _unwrap(as_opt_tensor_obj(v))
        data = execute_eager_backend_op(backend, "GatherMm", _unwrap(a), _unwrap(b), **kwargs)
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), _extract_linalg_dtype(a, None), extract_device(a, None)),
        )
    out_shape = _gather_mm_infer_shape(a, b, lhs_indices, rhs_indices)
    inputs: list[OpValue] = [a, b]
    for k, v in (("lhs_indices", lhs_indices), ("rhs_indices", rhs_indices)):
        if v is not None:
            kwargs[k] = len(inputs)
            inputs.append(v)
    return _emit_shape_node("GatherMm", inputs, kwargs, out_shape, _extract_linalg_dtype(a, None))


@register_op("SegmentedMm")
class SegmentedMm(OpDef):
    """SegmentedMm operation."""

    op_name = "SegmentedMm"

    def infer_shape(self, a: OpValue, b: OpValue, segments: OpValue = None, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            a (OpValue): Input `a` argument (a).
            b (OpValue): Input `b` argument (b).
            segments (OpValue): Input `segments` argument (segments).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        if isinstance(a, tuple) and isinstance(b, tuple):
            if segments is not None and isinstance(segments, tuple):
                return segments[0] - 1, a[-2], b[-1]
            return 1, a[-2], b[-1]
        _typed_ret_2: OpValue = extract_shape(a)
        return _typed_ret_2


def segmented_mm(a: Tensor, b: Tensor, segments: Tensor) -> OpValue:
    """Segmented matrix multiplication.

    Args:
        a (Tensor): Input `a` argument (a).
        b (Tensor): Input `b` argument (b).
        segments (Tensor): Input `segments` argument (segments).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "SegmentedMm",
            (a.data if describe_type_name(a) == "Tensor" else a),
            (b.data if describe_type_name(b) == "Tensor" else b),
            segments=(segments.data if describe_type_name(segments) == "Tensor" else segments),
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), _extract_linalg_dtype(a, None), extract_device(a, None)),
        )
    out_shape = (
        extract_shape(segments, (2,))[0] - 1,
        extract_shape(a, (1, 1))[-2],
        extract_shape(b, (1, 1))[-1],
    )
    return _emit_shape_node("SegmentedMm", [a, b, segments], {"segments": 2}, out_shape, _extract_linalg_dtype(a, None))
