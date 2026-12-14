# pylint: disable=duplicate-code

"""Define shape, memory, and movement operations for Tensor objects.

This module provides functions to manipulate tensor shapes, dimensions, and memory
layouts, supporting both eager execution (using NumPy) and lazy execution (by tracing
and emitting logical nodes to a graph)
"""

from __future__ import annotations

from collections.abc import Sequence

from ml_switcheroo_compiler.backends.registry import (
    coerce_int,
    coerce_operand_list,
    coerce_shape,
    get_active_backend,
)
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.shape import (
    OpValue,
    ShapeDim,
    ShapeProtocol,
    extract_data,
    extract_device,
    extract_dtype,
    extract_shape,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig, ensure_tensor
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node


def expand_dims(a: OpValue, axis: int) -> OpValue:
    """Expand dimensions.

    Args:
        a (OpValue): Input `a` argument (a).
        axis (int): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "ExpandDims", extract_data(a), axis=axis)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("ExpandDims")().dispatch_infer_shape(a, axis=axis)
    return _emit_shape_node("ExpandDims", [a], {"axis": axis}, out_shape, extract_dtype(a, "float32"))


def argwhere(a: OpValue) -> OpValue:
    """Find the indices of array elements that are non-zero, grouped by element.

    Args:
        a (OpValue): Input data.

    Returns:
        Tensor: Indices of elements that are non-zero.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Argwhere", extract_data(a))
        return Tensor(data, TensorConfig(extract_shape(data), "int64", extract_device(a, None)))
    return _emit_shape_node("Argwhere", [a], {}, (None, None), "int64")


def argpartition(a: OpValue, kth: OpValue, axis: int = -1, kind: str = "introselect", order: OpValue = None) -> OpValue:
    """Perform an indirect partition along the given axis.

    Args:
        a (OpValue): Input `a` argument (a).
        kth (OpValue): Input `kth` argument (kth).
        axis (int): Input `axis` argument (axis).
        kind (str): Input `kind` argument (kind).
        order (OpValue): Input `order` argument (order).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(
            get_active_backend(), "Argpartition", extract_data(a), kth, axis=axis, kind=kind, order=order
        )
        return Tensor(data, TensorConfig(extract_shape(data), "int64", extract_device(a, None)))
    return _emit_shape_node(
        "Argpartition",
        [a, kth],
        {"axis": axis, "kind": kind, "order": order},
        extract_shape(a),
        "int64",
    )


def partition(a: OpValue, kth: OpValue, axis: int = -1, kind: str = "introselect", order: OpValue = None) -> OpValue:
    """Return a partitioned copy of an array.

    Args:
        a (OpValue): Input `a` argument (a).
        kth (OpValue): Input `kth` argument (kth).
        axis (int): Input `axis` argument (axis).
        kind (str): Input `kind` argument (kind).
        order (OpValue): Input `order` argument (order).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(
            get_active_backend(), "Partition", extract_data(a), kth, axis=axis, kind=kind, order=order
        )
        return Tensor(
            data,
            TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)),
        )

    return _emit_shape_node(
        "Partition",
        [a, kth],
        {"axis": axis, "kind": kind, "order": order},
        extract_shape(a),
        extract_dtype(a, "float32"),
    )


def compress(condition: OpValue, a: OpValue, axis: OpValue = None, out: OpValue = None) -> OpValue:
    """Return selected slices of an array along given axis.

    Args:
        condition (OpValue): Input `condition` argument (condition).
        a (OpValue): Input `a` argument (a).
        axis (OpValue): Input `axis` argument (axis).
        out (OpValue): Input `out` argument (out).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(
            get_active_backend(), "Compress", condition, extract_data(a), axis=axis, out=out
        )
        return Tensor(
            data,
            TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)),
        )

    return _emit_shape_node(
        "Compress",
        [condition, a],
        {"axis": axis, "out": out},
        (None,),
        extract_dtype(a, "float32"),
    )


def insert(arr: OpValue, obj: OpValue, values: OpValue, axis: OpValue = None) -> OpValue:
    """Insert values along the given axis before the given indices.

    Args:
        arr (OpValue): Input `arr` argument (arr).
        obj (OpValue): Input `obj` argument (obj).
        values (OpValue): Input `values` argument (values).
        axis (OpValue): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(
            get_active_backend(), "Insert", extract_data(arr), obj, extract_data(values), axis=axis
        )
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(arr, "float32"), extract_device(arr, None)))
    from ml_switcheroo_compiler.ops.base import get_op

    out_shape = get_op("Insert")().dispatch_infer_shape(arr, obj=obj, values=values, axis=axis)
    return _emit_shape_node(
        "Insert",
        [arr, values] if isinstance(values, ShapeProtocol) else [arr],
        {"obj": obj, "axis": axis},
        out_shape,
        extract_dtype(arr, "float32"),
    )


def fill_diagonal(a: OpValue, val: OpValue, wrap: bool = False) -> OpValue:
    """Fill the main diagonal of the given array of any dimensionality.

    Args:
        a (OpValue): Input `a` argument (a).
        val (OpValue): Input `val` argument (val).
        wrap (bool): Input `wrap` argument (wrap).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(
            get_active_backend(), "FillDiagonal", extract_data(a), extract_data(val), wrap=wrap
        )
        return Tensor(data, TensorConfig(extract_shape(a), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op

    out_shape = get_op("FillDiagonal")().dispatch_infer_shape(a, val=val, wrap=wrap)
    return _emit_shape_node(
        "FillDiagonal",
        [a, val] if isinstance(val, ShapeProtocol) else [a],
        {"val": val, "wrap": wrap},
        out_shape,
        extract_dtype(a, "float32"),
    )


def moveaxis(a: OpValue, source: OpValue, destination: OpValue) -> OpValue:
    """Move axes of a tensor.

    Args:
        a (OpValue): Input `a` argument (a).
        source (OpValue): Input `source` argument (source).
        destination (OpValue): Input `destination` argument (destination).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(
            get_active_backend(), "Moveaxis", extract_data(a), source=source, destination=destination
        )
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("Moveaxis")().dispatch_infer_shape(a, source=source, destination=destination)
    return _emit_shape_node(
        "Moveaxis", [a], {"source": source, "destination": destination}, out_shape, extract_dtype(a, "float32")
    )


def permute(a: Tensor, dims: tuple[int, ...] | list[int] | None = None) -> Tensor:
    """Permute dimensions of a tensor.

    Args:
        a (Tensor): Input `a` argument (a).
        dims (tuple[int, ...] | list[int] | None): Input `dims` argument (dims).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Permute", extract_data(a), dims=dims)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("Permute")().dispatch_infer_shape(a, dims=dims)
    return _emit_shape_node("Permute", [a], {"dims": dims}, out_shape, extract_dtype(a, "float32"))


def swapaxes(a: OpValue, axis1: int, axis2: int) -> OpValue:
    """Interchange two axes of an array.

    Args:
        a (OpValue): Input `a` argument (a).
        axis1 (int): Input `axis1` argument (axis1).
        axis2 (int): Input `axis2` argument (axis2).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Swapaxes", extract_data(a), axis1=axis1, axis2=axis2)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("Swapaxes")().dispatch_infer_shape(a, axis1=axis1, axis2=axis2)
    return _emit_shape_node("Swapaxes", [a], {"axis1": axis1, "axis2": axis2}, out_shape, extract_dtype(a, "float32"))


def roll(a: OpValue, shift: OpValue, axis: OpValue = None) -> OpValue:
    """Roll array elements along a given axis.

    Args:
        a (OpValue): Input `a` argument (a).
        shift (OpValue): Input `shift` argument (shift).
        axis (OpValue): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Roll", extract_data(a), shift=shift, axis=axis)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("Roll")().dispatch_infer_shape(a, shift=shift, axis=axis)
    return _emit_shape_node("Roll", [a], {"shift": shift, "axis": axis}, out_shape, extract_dtype(a, "float32"))


def atleast_1d(a: OpValue) -> OpValue:
    """Atleast 1d.

    Args:
        a (OpValue): Input `a` argument (a).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Atleast1d", extract_data(a))
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("Atleast1d")().dispatch_infer_shape(a)
    return _emit_shape_node("Atleast1d", [a], {}, out_shape, extract_dtype(a, "float32"))


def atleast_2d(a: OpValue) -> OpValue:
    """Atleast 2d.

    Args:
        a (OpValue): Input `a` argument (a).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Atleast2d", extract_data(a))
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("Atleast2d")().dispatch_infer_shape(a)
    return _emit_shape_node("Atleast2d", [a], {}, out_shape, extract_dtype(a, "float32"))


def atleast_3d(a: OpValue) -> OpValue:
    """Atleast 3d.

    Args:
        a (OpValue): Input `a` argument (a).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Atleast3d", extract_data(a))
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("Atleast3d")().dispatch_infer_shape(a)
    return _emit_shape_node("Atleast3d", [a], {}, out_shape, extract_dtype(a, "float32"))


def _get_squeeze_shape(a: OpValue, axis: OpValue) -> tuple[int, ...]:
    """Compute the get squeeze shape tensor operation.

    Args:
        a (OpValue): Input `a` argument (a).
        axis (OpValue): Input `axis` argument (axis).

    Returns:
        tuple: Computed `tuple` output.
    """
    shape = list(extract_shape(a))
    if axis is None:
        return tuple(s for s in shape if s != 1)
    axes = [axis] if isinstance(axis, int) else coerce_shape(axis)
    n = {coerce_int(ax) + len(shape) if coerce_int(ax) < 0 else coerce_int(ax) for ax in axes}
    return tuple(shape[i] for i in range(len(shape)) if i not in n)


def squeeze(a: OpValue, axis: OpValue = None) -> OpValue:
    """Squeeze dimensions of a tensor.

    Args:
        a (OpValue): Input `a` argument (a).
        axis (OpValue): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Squeeze", extract_data(a), axis=axis)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    shape_val = _get_squeeze_shape(ensure_tensor(a), axis)
    return _emit_shape_node("Squeeze", [a], {"axis": axis}, shape_val, extract_dtype(a, "float32"))


def diagflat(v: OpValue, k: int = 0) -> OpValue:
    """Create a two-dimensional array with the flattened input as a diagonal.

    Args:
        v (OpValue): Input `v` argument (v).
        k (int): Input `k` argument (k).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Diagflat", extract_data(v), k=k)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(v, "float32"), extract_device(v, None)))
    from ml_switcheroo_compiler.ops.base import get_op

    out_shape = get_op("Diagflat")().dispatch_infer_shape(v, k=k)
    return _emit_shape_node("Diagflat", [v], {"k": k}, out_shape, extract_dtype(v, "float32"))


def block(arrays: OpValue) -> OpValue:
    """Assemble an nd-array from nested lists of blocks.

    Args:
        arrays (OpValue): Input `arrays` argument (arrays).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Block", arrays)
        return Tensor(data, TensorConfig(extract_shape(data), "float32", extract_device(data, None)))
    from ml_switcheroo_compiler.ops.base import get_op

    out_shape = get_op("Block")().dispatch_infer_shape(arrays)
    return _emit_shape_node(
        "Block", [arrays] if isinstance(arrays, ShapeProtocol) else arrays, {}, out_shape, "float32"
    )


def delete(arr: OpValue, obj: OpValue, axis: OpValue = None) -> OpValue:
    """Return a new array with sub-arrays along an axis deleted.

    Args:
        arr (OpValue): Input `arr` argument (arr).
        obj (OpValue): Input `obj` argument (obj).
        axis (OpValue): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Delete", extract_data(arr), obj, axis=axis)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(arr, "float32"), extract_device(arr, None)))
    from ml_switcheroo_compiler.ops.base import get_op

    out_shape = get_op("Delete")().dispatch_infer_shape(arr, obj=obj, axis=axis)
    return _emit_shape_node("Delete", [arr], {"obj": obj, "axis": axis}, out_shape, extract_dtype(arr, "float32"))


def diag_indices(n: int, ndim: int = 2) -> OpValue:
    """Return the indices to access the main diagonal of an array.

    Args:
        n (int): Input `n` argument (n).
        ndim (int): Input `ndim` argument (ndim).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.core.tensor import TensorConfig

    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "DiagIndices", n, ndim=ndim)
        return tuple(Tensor(d, TensorConfig(extract_shape(d, (n,)), "int64", None)) for d in coerce_operand_list(data))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("DiagIndices")().dispatch_infer_shape(n, ndim=ndim)
    t_n = Tensor(n, TensorConfig((), "int64", None))
    node = _emit_shape_node("DiagIndices", [t_n], {"ndim": ndim}, out_shape, "int64")
    out_tensors = []
    from ml_switcheroo_compiler.tracing import builder

    for i in range(ndim):
        item_node = builder.TracingNodeBuilder.emit_tracing_node("GetItem", node, output_index=i, key=str(i))
        item_node._shape = (n,)
        item_node.config = TensorConfig((n,), "int64", None)
        out_tensors.append(item_node)
    return tuple(out_tensors)


def diag_indices_from(arr: OpValue) -> OpValue:
    """Return the indices to access the main diagonal of an n-dimensional array.

    Args:
        arr (OpValue): Input `arr` argument (arr).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.core.tensor import TensorConfig

    arr_shape = extract_shape(arr)
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "DiagIndicesFrom", extract_data(arr))
        n = arr_shape[0] if len(arr_shape) > 0 else 1
        return tuple(
            Tensor(d, TensorConfig(extract_shape(d, (n,)), "int64", extract_device(arr, None)))
            for d in coerce_operand_list(data)
        )
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("DiagIndicesFrom")().dispatch_infer_shape(arr)
    node = _emit_shape_node("DiagIndicesFrom", [arr], {}, out_shape, "int64")
    out_tensors = []
    from ml_switcheroo_compiler.tracing import builder

    n = arr_shape[0] if len(arr_shape) > 0 else 1
    ndim = len(arr_shape) if isinstance(arr, ShapeProtocol) else 1
    for i in range(ndim):
        item_node = builder.TracingNodeBuilder.emit_tracing_node("GetItem", node, output_index=i, key=str(i))
        item_node._shape = (n,)
        item_node.config = TensorConfig((n,), "int64", extract_device(arr, None))
        out_tensors.append(item_node)
    return tuple(out_tensors)


def size(input: OpValue, **kwargs: OpValue) -> OpValue:
    """Return the number of elements in a tensor.

    Args:
        input (OpValue): Input `input` argument (input).
        **kwargs (OpValue): Keyword args.

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Size", extract_data(input), **kwargs)
        return Tensor(data, TensorConfig((), "int32", None))
    from ml_switcheroo_compiler.ops.base import get_op

    out_shape = get_op("Size")().dispatch_infer_shape(input, **kwargs)
    return _emit_shape_node("Size", [input], kwargs, out_shape, "int32")


def reshape(a: Tensor, newshape: int | Sequence[ShapeDim]) -> Tensor:
    """Reshape a tensor.

    Args:
        a (Tensor): Input `a` argument (a).
        newshape (int | Sequence[ShapeDim]): Input `newshape` argument (newshape).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Reshape", extract_data(a), newshape=newshape)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(a, "float32"), extract_device(a, None)))
    from ml_switcheroo_compiler.ops.base import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    out_shape = get_op("Reshape")().dispatch_infer_shape(a, newshape=newshape)
    return _emit_shape_node("Reshape", [a], {"newshape": newshape}, out_shape, extract_dtype(a, "float32"))


def flip(m: Tensor, axis: int | tuple[int, ...] | list[int] | None = None) -> Tensor:
    """Reverse the order of elements in an array along the given axis.

    Args:
        m (Tensor): Input `m` argument (m).
        axis (int | tuple[int, ...] | list[int] | None): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Flip", extract_data(m), axis=axis)
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(m, "float32"), extract_device(m, None)))
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    return _emit_shape_node("Flip", [m], {"axis": axis}, extract_shape(m), extract_dtype(m, "float32"))


def fliplr(m: OpValue) -> OpValue:
    """Flip array in the left/right direction.

    Args:
        m (OpValue): Input `m` argument (m).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Fliplr", extract_data(m))
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(m, "float32"), extract_device(m, None)))
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    return _emit_shape_node("Fliplr", [m], {}, extract_shape(m), extract_dtype(m, "float32"))


def flipud(m: OpValue) -> OpValue:
    """Flip array in the up/down direction.

    Args:
        m (OpValue): Input `m` argument (m).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        data = execute_eager_backend_op(get_active_backend(), "Flipud", extract_data(m))
        return Tensor(data, TensorConfig(extract_shape(data), extract_dtype(m, "float32"), extract_device(m, None)))
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    return _emit_shape_node("Flipud", [m], {}, extract_shape(m), extract_dtype(m, "float32"))
