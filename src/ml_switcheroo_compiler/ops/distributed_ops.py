"""Distributed operations."""

from __future__ import annotations

from collections.abc import Sequence

from ml_switcheroo_compiler.backends.registry import EagerTensorProtocol, coerce_int, get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import (
    OpValue,
    ShapeProtocol,
    extract_dtype,
    extract_shape,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node


def shard_tensor(tensor: Tensor, device_mesh: OpValue, layout: OpValue) -> OpValue:
    """Shard a tensor across devices.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        device_mesh (OpValue): Input `device_mesh` argument (device mesh).
        layout (OpValue): Input `layout` argument (layout).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "ShardTensor",
            (tensor.data if describe_type_name(tensor) == "Tensor" else tensor),
            device_mesh=device_mesh,
            layout=layout,
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(tensor)), tensor.dtype, tensor.device))
    return _emit_shape_node(
        "ShardTensor", [tensor], {"device_mesh": device_mesh, "layout": layout}, tensor.shape, tensor.dtype
    )


@register_op("ShardTensor")
class ShardTensor(OpDef):
    """Shard tensor op."""

    op_name = "ShardTensor"

    def infer_shape(self, tensor: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            tensor (OpValue): Input `tensor` argument (tensor).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return extract_shape(tensor)


def nccl_all_reduce(tensor: Tensor, op_type: str = "sum") -> OpValue:
    """NCCL all-reduce.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        op_type (str): Input `op_type` argument (op type).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        kw_nccl: dict[str, OpValue] = {"op_type": op_type}
        data = execute_eager_backend_op(
            backend, "NcclAllReduce", (tensor.data if describe_type_name(tensor) == "Tensor" else tensor), **kw_nccl
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(tensor)), tensor.dtype, tensor.device))
    return _emit_shape_node("NcclAllReduce", [tensor], {"op_type": op_type}, tensor.shape, tensor.dtype)


@register_op("NcclAllReduce")
class NcclAllReduce(OpDef):
    """NCCL all-reduce op."""

    op_name = "NcclAllReduce"

    def infer_shape(self, tensor: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            tensor (OpValue): Input `tensor` argument (tensor).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return extract_shape(tensor)


def hierarchical_copy_all_reduce(tensor: Tensor, op_type: str = "sum") -> OpValue:
    """Hierarchical copy all-reduce.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        op_type (str): Input `op_type` argument (op type).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        kw_hier: dict[str, OpValue] = {"op_type": op_type}
        data = execute_eager_backend_op(
            backend,
            "HierarchicalCopyAllReduce",
            (tensor.data if describe_type_name(tensor) == "Tensor" else tensor),
            **kw_hier,
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(tensor)), tensor.dtype, tensor.device))
    return _emit_shape_node("HierarchicalCopyAllReduce", [tensor], {"op_type": op_type}, tensor.shape, tensor.dtype)


@register_op("HierarchicalCopyAllReduce")
class HierarchicalCopyAllReduce(OpDef):
    """Hierarchical copy all-reduce op."""

    op_name = "HierarchicalCopyAllReduce"

    def infer_shape(self, tensor: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            tensor (OpValue): Input `tensor` argument (tensor).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return extract_shape(tensor)


def broadcast(tensor: Tensor, root_rank: int = 0) -> OpValue:
    """Broadcast.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        root_rank (int): Input `root_rank` argument (root rank).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Broadcast",
            (tensor.data if describe_type_name(tensor) == "Tensor" else tensor),
            root_rank=root_rank,
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(tensor)), tensor.dtype, tensor.device))
    return _emit_shape_node("Broadcast", [tensor], {"root_rank": root_rank}, tensor.shape, tensor.dtype)


@register_op("Broadcast")
class Broadcast(OpDef):
    """Broadcast op."""

    op_name = "Broadcast"

    def infer_shape(self, tensor: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            tensor (OpValue): Input `tensor` argument (tensor).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return extract_shape(tensor)


def all_gather(tensor: Tensor, axis: int = 0) -> OpValue:
    """All-gather.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        axis (int): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "AllGather", (tensor.data if describe_type_name(tensor) == "Tensor" else tensor), axis=axis
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(tensor)), tensor.dtype, tensor.device))
    return _emit_shape_node("AllGather", [tensor], {"axis": axis}, tensor.shape, tensor.dtype)  # simplified shape


@register_op("AllGather")
class AllGather(OpDef):
    """All-gather op."""

    op_name = "AllGather"

    def infer_shape(self, tensor: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            tensor (OpValue): Input `tensor` argument (tensor).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        shape = list(extract_shape(tensor))
        world_size = int(coerce_int(kwargs.get("world_size", kwargs.get("num_shards", 1))))
        axis = int(coerce_int(kwargs.get("axis", 0)))
        if shape and world_size > 1 and 0 <= axis < len(shape):
            shape[axis] = shape[axis] * world_size
        return tuple(shape)


def reduce(tensor: Tensor, root_rank: int = 0, op_type: str = "sum") -> OpValue:
    """Reduce.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        root_rank (int): Input `root_rank` argument (root rank).
        op_type (str): Input `op_type` argument (op type).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        kw_red: dict[str, OpValue] = {"root_rank": root_rank, "op_type": op_type}
        data = execute_eager_backend_op(
            backend,
            "Reduce",
            (tensor.data if describe_type_name(tensor) == "Tensor" else tensor),
            **kw_red,
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(tensor)), tensor.dtype, tensor.device))
    return _emit_shape_node(
        "Reduce", [tensor], {"root_rank": root_rank, "op_type": op_type}, tensor.shape, tensor.dtype
    )


@register_op("Reduce")
class Reduce(OpDef):
    """Reduce op."""

    op_name = "Reduce"

    def infer_shape(self, tensor: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            tensor (OpValue): Input `tensor` argument (tensor).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return extract_shape(tensor)


def all_reduce(tensor: Tensor, op_type: str = "sum") -> OpValue:
    """Provide generic SPMD AllReduce.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        op_type (str): Input `op_type` argument (op type).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        kw_ar: dict[str, OpValue] = {"op_type": op_type}
        data = execute_eager_backend_op(
            backend, "AllReduce", (tensor.data if describe_type_name(tensor) == "Tensor" else tensor), **kw_ar
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(tensor)), tensor.dtype, tensor.device))
    return _emit_shape_node("AllReduce", [tensor], {"op_type": op_type}, tensor.shape, tensor.dtype)


@register_op("AllReduce")
class AllReduce(OpDef):
    """AllReduce op."""

    op_name = "AllReduce"

    def infer_shape(self, tensor: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            tensor (OpValue): Input `tensor` argument (tensor).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return extract_shape(tensor)


def reduce_scatter(tensor: Tensor, op_type: str = "sum", axis: int = 0) -> OpValue:
    """Provide generic SPMD ReduceScatter.

    Args:
        tensor (Tensor): Input `tensor` argument (tensor).
        op_type (str): Input `op_type` argument (op type).
        axis (int): Input `axis` argument (axis).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        backend = get_active_backend()
        kw_rs: dict[str, OpValue] = {"op_type": op_type, "axis": axis}
        data = execute_eager_backend_op(
            backend, "ReduceScatter", (tensor.data if describe_type_name(tensor) == "Tensor" else tensor), **kw_rs
        )
        return Tensor(data, TensorConfig(extract_shape(data, extract_shape(tensor)), tensor.dtype, tensor.device))
    return _emit_shape_node("ReduceScatter", [tensor], {"op_type": op_type, "axis": axis}, tensor.shape, tensor.dtype)


@register_op("ReduceScatter")
class ReduceScatter(OpDef):
    """ReduceScatter op."""

    op_name = "ReduceScatter"

    def infer_shape(self, tensor: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            tensor (OpValue): Input `tensor` argument (tensor).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        shape = list(extract_shape(tensor))
        world_size = int(coerce_int(kwargs.get("world_size", kwargs.get("num_shards", 1))))
        axis = int(coerce_int(kwargs.get("axis", 0)))
        if shape and world_size > 1 and 0 <= axis < len(shape):
            shape[axis] = shape[axis] // world_size
        return tuple(shape)


def _broadcast_arg_shapes(args: Sequence[EagerTensorProtocol | OpValue]) -> OpValue:
    """Broadcast shapes of all `ShapeProtocol` operands in `args`.

    Args:
        args (Sequence[EagerTensorProtocol | OpValue]): Candidate operands.

    Returns:
        OpValue: Broadcasted shape tuple.
    """
    from ml_switcheroo_compiler.core.shape import broadcast_shapes

    shapes = [extract_shape(a) for a in args if isinstance(a, ShapeProtocol)]
    if not shapes:
        return ()
    res = shapes[0]
    for s in shapes[1:]:
        res = broadcast_shapes(res, s)
    return res


@register_op("AllToAll")
class AllToAll(OpDef):
    """AllToAll operation."""

    op_name = "AllToAll"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return _broadcast_arg_shapes(args)


@register_op("BroadcastArrays")
class BroadcastArrays(OpDef):
    """BroadcastArrays operation."""

    op_name = "BroadcastArrays"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return _broadcast_arg_shapes(args)


@register_op("BroadcastTo")
class BroadcastTo(OpDef):
    """BroadcastTo operation."""

    op_name = "BroadcastTo"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        if "shape" in kwargs:
            return kwargs["shape"]
        return _broadcast_arg_shapes(args)


@register_op("BroadcastToRank")
class BroadcastToRank(OpDef):
    """BroadcastToRank operation."""

    op_name = "BroadcastToRank"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        rank = kwargs.get("rank", 1)
        raw_args: Sequence[EagerTensorProtocol | OpValue] = args
        if raw_args and isinstance(raw_args[0], ShapeProtocol):
            shape = extract_shape(raw_args[0])
            return (
                (1,) * (int(coerce_int(rank)) - len(shape)) + tuple(shape)
                if len(shape) < int(coerce_int(rank))
                else shape
            )
        return ()


@register_op("BroadcastedIota")
class BroadcastedIota(OpDef):
    """BroadcastedIota operation."""

    op_name = "BroadcastedIota"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return _broadcast_arg_shapes(args)


@register_op("Pbroadcast")
class Pbroadcast(OpDef):
    """Pbroadcast operation."""

    op_name = "Pbroadcast"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return _broadcast_arg_shapes(args)


def all_to_all(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """AllToAll frontend.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    if config.eager_mode:
        return execute_eager_backend_op(get_active_backend(), "AllToAll", *args, **kwargs)
    return _emit_shape_node(
        "AllToAll",
        list(args),
        kwargs,
        extract_shape(args[0]) if args else (),
        extract_dtype(args[0]) if args else "float32",
    )


def broadcast_arrays(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """BroadcastArrays frontend.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    if config.eager_mode:
        return execute_eager_backend_op(get_active_backend(), "BroadcastArrays", *args, **kwargs)
    return _emit_shape_node(
        "BroadcastArrays",
        list(args),
        kwargs,
        extract_shape(args[0]) if args else (),
        extract_dtype(args[0]) if args else "float32",
    )


def broadcast_to(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """BroadcastTo frontend.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    if config.eager_mode:
        return execute_eager_backend_op(get_active_backend(), "BroadcastTo", *args, **kwargs)
    return _emit_shape_node(
        "BroadcastTo",
        list(args),
        kwargs,
        extract_shape(args[0]) if args else (),
        extract_dtype(args[0]) if args else "float32",
    )


def broadcast_to_rank(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """BroadcastToRank frontend.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    if config.eager_mode:
        return execute_eager_backend_op(get_active_backend(), "BroadcastToRank", *args, **kwargs)
    return _emit_shape_node(
        "BroadcastToRank",
        list(args),
        kwargs,
        extract_shape(args[0]) if args else (),
        extract_dtype(args[0]) if args else "float32",
    )


def broadcasted_iota(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """BroadcastedIota frontend.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    if config.eager_mode:
        return execute_eager_backend_op(get_active_backend(), "BroadcastedIota", *args, **kwargs)
    return _emit_shape_node("BroadcastedIota", list(args), kwargs, (), "int32")


def pbroadcast(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Pbroadcast frontend.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    if config.eager_mode:
        return execute_eager_backend_op(get_active_backend(), "Pbroadcast", *args, **kwargs)
    return _emit_shape_node(
        "Pbroadcast",
        list(args),
        kwargs,
        extract_shape(args[0]) if args else (),
        extract_dtype(args[0]) if args else "float32",
    )


@register_op("Pmax")
class Pmax(OpDef):
    """Parallel maximum operator."""

    op_name = "Pmax"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        x = args[0] if len(args) > 0 else None
        return extract_shape(x)


@register_op("Pmin")
class Pmin(OpDef):
    """Parallel minimum operator."""

    op_name = "Pmin"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        x = args[0] if len(args) > 0 else None
        return extract_shape(x)


@register_op("Outfeed")
class Outfeed(OpDef):
    """Write to the outfeed queue."""

    op_name = "Outfeed"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return ()


@register_op("Pshuffle")
class Pshuffle(OpDef):
    """Parallel shuffle operator."""

    op_name = "Pshuffle"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        x = args[0] if len(args) > 0 else None
        return extract_shape(x)


@register_op("Pswapaxes")
class Pswapaxes(OpDef):
    """Parallel swapaxes operator."""

    op_name = "Pswapaxes"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        x = args[0] if len(args) > 0 else None
        shape = list(extract_shape(x))
        if not shape:
            return ()
        axis1 = int(coerce_int(kwargs.get("axis1", args[1] if len(args) > 1 else 0)))
        axis2 = int(coerce_int(kwargs.get("axis2", args[2] if len(args) > 2 else 1)))
        if axis1 < 0:
            axis1 += len(shape)
        if axis2 < 0:
            axis2 += len(shape)
        if 0 <= axis1 < len(shape) and 0 <= axis2 < len(shape):
            shape[axis1], shape[axis2] = shape[axis2], shape[axis1]
        return tuple(shape)


@register_op("Ppermute")
class Ppermute(OpDef):
    """Parallel permute operator."""

    op_name = "Ppermute"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        x = args[0] if len(args) > 0 else None
        return extract_shape(x)


@register_op("PsumScatter")
class PsumScatter(OpDef):
    """Parallel sum scatter operator."""

    op_name = "PsumScatter"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        x = args[0] if len(args) > 0 else None
        scatter_dimension = int(coerce_int(kwargs.get("scatter_dimension", 0)))
        world_size = kwargs.get("world_size")
        shape: list[int | None] = list(extract_shape(x))
        if shape and 0 <= scatter_dimension < len(shape):
            cur_dim = shape[scatter_dimension]
            if world_size is not None and cur_dim is not None:
                shape[scatter_dimension] = cur_dim // int(coerce_int(world_size))
            else:
                shape[scatter_dimension] = None
        return tuple(shape)


def outfeed(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Write to the outfeed queue.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

    return dispatch_op("Outfeed", *args, **kwargs)


def pmax(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the pmax tensor operation.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

    return dispatch_op("Pmax", *args, **kwargs)


def pmin(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the pmin tensor operation.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

    return dispatch_op("Pmin", *args, **kwargs)


def ppermute(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Permute data across the mapped axis.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

    return dispatch_op("Ppermute", *args, **kwargs)


def pshuffle(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Shuffle data across the mapped axis.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

    return dispatch_op("Pshuffle", *args, **kwargs)


def psum_scatter(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Scatter sum across a mapped axis.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

    return dispatch_op("PsumScatter", *args, **kwargs)


def pswapaxes(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Swap axes of the data.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

    return dispatch_op("Pswapaxes", *args, **kwargs)


@register_op("Send")
class Send(OpDef):
    """Point-to-Point Send operation for Pipeline Parallelism."""

    op_name = "Send"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns: Tensor: Empty tuple as Send does not return tensor data.
        """
        return ()


@register_op("Recv")
class Recv(OpDef):
    """Point-to-Point Recv operation for Pipeline Parallelism."""

    op_name = "Recv"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer shape based on expected kwargs.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns: Tensor: Expected received tensor shape.
        """
        return kwargs.get("shape", ())


def send(tensor: OpValue, dst_rank: int, tag: int = 0) -> OpValue:
    """Send tensor to destination rank.

    Args:
        tensor: Input `tensor` argument (tensor).
        dst_rank: Input `dst_rank` argument (dst rank).
        tag: Input `tag` argument (tag).

    Returns:
        OpValue: Computed result.
    """
    from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder

    return TracingNodeBuilder.emit_tracing_node("Send", tensor, dst_rank=dst_rank, tag=tag)


def recv(shape: OpValue, dtype: str, src_rank: int, tag: int = 0) -> OpValue:
    """Receive tensor from source rank.

    Args:
        shape: Input `shape` argument (shape).
        dtype: Input `dtype` argument (dtype).
        src_rank: Input `src_rank` argument (src rank).
        tag: Input `tag` argument (tag).

    Returns:
        OpValue: Computed result.
    """
    from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder

    return TracingNodeBuilder.emit_tracing_node("Recv", shape=shape, dtype=dtype, src_rank=src_rank, tag=tag)
