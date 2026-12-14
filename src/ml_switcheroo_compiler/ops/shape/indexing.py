"""Shape operations for Tensor objects."""

from __future__ import annotations

import pydantic

# pylint: disable=duplicate-code
from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import (
    DeviceHolderProtocol,
    OpValue,
    ShapeProtocol,
    extract_data,
    extract_device,
    extract_dtype,
    extract_shape,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node


class IndexSpec(pydantic.BaseModel):
    """Specifies the parameters for an indexing operation.

    Attributes:
        start_index: The starting index for the slice.
        limit_index: The ending index for the slice (exclusive).
        stride: The step size between elements.
        axis: The axis along which to apply the slice.
    """

    model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    start_index: int
    limit_index: int
    stride: int = 1
    axis: int = 0


def gather(input: Tensor, axis: int, index: Tensor) -> OpValue:
    """Gather values along an axis specified by axis using index tensor.

    Args:
        input (Tensor): The source tensor
        axis (int): The axis along which to index
        index (Tensor): The indices of elements to gather

    Returns:
        Tensor: The gathered tensor.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "TakeAlongAxis",
            (input.data if describe_type_name(input) == "Tensor" else input),
            (index.data if describe_type_name(index) == "Tensor" else index),
            axis=axis,
        )
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device))
    inputs = [input, index]
    out_shape = index.shape if extract_shape(index) else inputs[0].shape
    return _emit_shape_node(
        "Gather",
        inputs,
        {},
        out_shape,
        inputs[0].dtype if len(inputs) > 0 else DType.Float32,
    )


def gather_nd(input: Tensor, indices: Tensor) -> OpValue:
    """Gather slices from input tensor using multi-dimensional indices.

    Args:
        input (Tensor): The source tensor
        indices (Tensor): Index tensor of shape where the last dimension contains
            indices into input.

    Returns:
        Tensor: The gathered tensor.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "GatherNd",
            (input.data if describe_type_name(input) == "Tensor" else input),
            (indices.data if describe_type_name(indices) == "Tensor" else indices),
        )
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device))
    inputs = [input, indices]
    in_shape = extract_shape(input)
    idx_shape = extract_shape(indices)
    if in_shape and idx_shape:
        last_dim = int(idx_shape[-1])
        out_shape = idx_shape[:-1] + in_shape[last_dim:]
    else:
        out_shape = in_shape
    return _emit_shape_node(
        "GatherNd",
        inputs,
        {},
        out_shape,
        inputs[0].dtype if len(inputs) > 0 else DType.Float32,
    )


def take(input: Tensor, indices: Tensor, axis: int | None = None) -> OpValue:
    """Take elements from the input tensor at the specified flat indices.

    Args:
        input (Tensor): The input tensor
        indices (Tensor): The flat indices of elements to take
        axis (Optional[int]): The axis to take along. Defaults to None.

    Returns:
        Tensor: A 1D tensor containing the selected elements.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Take",
            (input.data if describe_type_name(input) == "Tensor" else input),
            (indices.data if describe_type_name(indices) == "Tensor" else indices),
            axis=axis,
        )
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device))
    inputs = [input, indices]
    in_shape: tuple[int | str, ...] = tuple(
        d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in input.shape
    )
    idx_shape: tuple[int | str, ...] = tuple(
        d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in indices.shape
    )
    if axis is None:
        out_shape: tuple[int | str, ...] = idx_shape
    else:
        rank = len(in_shape)
        norm_axis = axis if axis >= 0 else axis + rank
        if 0 <= norm_axis < rank:
            out_shape = in_shape[:norm_axis] + idx_shape + in_shape[norm_axis + 1 :]
        else:
            out_shape = in_shape
    take_attrs: dict[str, OpValue] = {"axis": axis} if axis is not None else {}
    return _emit_shape_node(
        "Take",
        inputs,
        take_attrs,
        out_shape,
        inputs[0].dtype if len(inputs) > 0 else DType.Float32,
    )


def take_along_axis(arr: OpValue, indices: OpValue, axis: int) -> OpValue:
    """Take values from the input array along a specified axis using 1D indices.

    Args:
        arr (OpValue): The source array or tensor
        indices (OpValue): The indices to take along the axis
        axis (int): The axis along which to take values

    Returns: Tensor: The selected values.
    """
    backend = get_active_backend()
    return execute_eager_backend_op(
        backend,
        "TakeAlongAxis",
        (
            (extract_data(arr) if describe_type_name(arr) == "Tensor" else arr)
            if isinstance(arr, DeviceHolderProtocol)
            else arr
        ),
        (
            (extract_data(indices) if describe_type_name(indices) == "Tensor" else indices)
            if isinstance(indices, DeviceHolderProtocol)
            else indices
        ),
        axis=axis,
    )


def searchsorted(a: Tensor, v: Tensor, side: str = "left") -> OpValue:
    """Find indices where elements should be inserted to maintain order.

    Args:
        a (Tensor): 1-D input array. If side is 'left' or 'right',
            it must be sorted in ascending order.
        v (Tensor): Values to insert into a.
        side (str): If 'left', the index of the first suitable location found is given.
            If 'right', return the last such index.

    Returns:
        Tensor: Array of insertion points with the same shape as v.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Searchsorted",
            (a.data if describe_type_name(a) == "Tensor" else a),
            (v.data if describe_type_name(v) == "Tensor" else v),
            side=side,
        )

        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), DType.Int32, a.device))

    inputs = [a, v]
    attributes = {"side": side}

    return _emit_shape_node("SearchSorted", inputs, attributes, v.shape, DType.Int32)


def where(condition: Tensor, input: Tensor, other: Tensor) -> OpValue:
    """Select elements from input or other based on condition.

    Args:
        condition (Tensor): A boolean tensor where True selects from input and False
            from other.
        input (Tensor): The tensor to select from where condition is True.
        other (Tensor): The tensor to select from where condition is False.

    Returns:
        Tensor: The selected tensor.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "Where",
            (condition.data if describe_type_name(condition) == "Tensor" else condition),
            (input.data if describe_type_name(input) == "Tensor" else input),
            (other.data if describe_type_name(other) == "Tensor" else other),
        )
        return Tensor(backend.array(data), TensorConfig(extract_shape(backend.array(data)), input.dtype, input.device))
    inputs = [condition, input, other]
    from ml_switcheroo_compiler.ops.shape_inference import broadcast_shapes

    c_shape = extract_shape(condition)
    i_shape = extract_shape(input)
    o_shape = extract_shape(other)
    try:
        out_shape: tuple[int | str, ...] = tuple(
            d if isinstance(d, int) else str(d) for d in broadcast_shapes(c_shape, i_shape, o_shape)
        )
    except (
        AttributeError,
        ImportError,
        LookupError,
        OSError,
        ArithmeticError,
        RuntimeError,
        SyntaxError,
        TypeError,
        ValueError,
    ):
        out_shape = i_shape or c_shape
    return _emit_shape_node(
        "Where",
        inputs,
        {},
        out_shape,
        inputs[0].dtype if len(inputs) > 0 else DType.Float32,
    )


def select(pred: Tensor, on_true: Tensor, on_false: Tensor) -> OpValue:
    """Select elements from on_true or on_false based on pred.

    Args:
        pred (Tensor): Boolean mask
        on_true (Tensor): Selected when pred is True
        on_false (Tensor): Selected when pred is False

    Returns:
        Tensor: Resulting tensor.
    """
    return where(pred, on_true, on_false)


def boolean_mask(tensor: Tensor, mask: Tensor, axis: int | None = None) -> OpValue:
    """Apply boolean mask to tensor.

    Args:
        tensor (Tensor): N-D tensor.
        mask (Tensor): K-D boolean tensor, K <= N.
        axis (int | None): A 0-D int Tensor representing the axis in tensor to mask from.

    Returns:
        Tensor: (N-K+1)-dimensional tensor populated by entries in tensor
        corresponding to True values in mask.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "BooleanMask",
            (tensor.data if describe_type_name(tensor) == "Tensor" else tensor),
            (mask.data if describe_type_name(mask) == "Tensor" else mask),
            axis=axis,
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), tensor.dtype, tensor.device),
        )
    inputs = [tensor, mask]
    attributes = {"axis": axis}
    out_shape = (None,) * (len(tensor.shape) - len(mask.shape) + 1)
    return _emit_shape_node(
        "BooleanMask",
        inputs,
        attributes,
        out_shape,
        tensor.dtype,
    )


def invert_permutation(x: Tensor) -> OpValue:
    """Compute the inverse permutation of a tensor.

    Args:
        x (Tensor): 1-D int32 or int64 tensor.

    Returns:
        Tensor: 1-D tensor of the same type as x.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "InvertPermutation", (x.data if describe_type_name(x) == "Tensor" else x)
        )
        return Tensor(
            backend.array(data),
            TensorConfig(extract_shape(backend.array(data)), x.dtype, x.device),
        )
    inputs = [x]
    out_shape = x.shape
    return _emit_shape_node(
        "InvertPermutation",
        inputs,
        {},
        out_shape,
        x.dtype,
    )


@register_op("Extract")
class Extract(OpDef):
    """Extract operator."""

    op_name = "Extract"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer the output shape for the infer_shape operation.

        Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        # Typically returns a 1D tensor of elements satisfying a condition.
        return (None,)


@register_op("DynamicPartition")
class DynamicPartition(OpDef):
    """Dynamic partition operation."""

    op_name = "DynamicPartition"

    def infer_shape(self, data: OpValue, partitions: OpValue, num_partitions: int, **kwargs: OpValue) -> OpValue:
        """Infers the output shape for the dynamic partition operation.

        Args:
            data (OpValue): The tensor to be partitioned.
            partitions (OpValue): A tensor containing partition indices.
            num_partitions (int): The total number of output partitions.
            **kwargs (OpValue): Additional keyword arguments.

        Returns:
            tuple[tuple[int | None, ...], ...]: A tuple of shapes, one per partition.
        """
        if data is None or partitions is None or not isinstance(data, ShapeProtocol):
            return ()
        data_shape = extract_shape(data)
        part_shape = extract_shape(partitions)
        extra_shape = data_shape[len(part_shape) :] if len(data_shape) >= len(part_shape) else ()
        return tuple((None, *extra_shape) for _ in range(num_partitions))


@register_op("DynamicStitch")
class DynamicStitch(OpDef):
    """Dynamic stitch operation."""

    op_name = "DynamicStitch"

    def infer_shape(self, indices: OpValue, data: OpValue, **kwargs: OpValue) -> OpValue:
        """Infers the output shape for the dynamic stitch operation.

        Args:
            indices (OpValue): The indices tensor.
            data (OpValue): The data tensor.
            **kwargs (OpValue): Additional keyword arguments.

        Returns:
            tuple[int | None, ...]: Inferred output shape.
        """
        if indices is None or data is None:
            return ()
        data_list = data if isinstance(data, (list, tuple)) else [data]
        indices_list = indices if isinstance(indices, (list, tuple)) else [indices]
        if (
            data_list
            and isinstance(data_list[0], ShapeProtocol)
            and indices_list
            and isinstance(indices_list[0], ShapeProtocol)
        ):
            d_shape = extract_shape(data_list[0])
            idx_shape = extract_shape(indices_list[0])
            extra_shape = d_shape[len(idx_shape) :] if len(d_shape) >= len(idx_shape) else ()
            return (None, *extra_shape)
        return ()


@register_op("TensorScatterSub")
class TensorScatterSub(OpDef):
    """Tensor scatter subtraction operation."""

    op_name = "TensorScatterSub"

    def infer_shape(self, tensor: OpValue, indices: OpValue, updates: OpValue, **kwargs: OpValue) -> OpValue:
        """Infers the output shape for the tensor scatter sub operation.

        Args:
            tensor (OpValue): The input tensor.
            indices (OpValue): The indices tensor.
            updates (OpValue): The updates tensor.
            **kwargs (OpValue): Additional keyword arguments.

        Returns: Tensor: The shape of the input tensor.
        """
        _typed_ret_1: OpValue = extract_shape(tensor)
        return _typed_ret_1


@register_op("ExtractVolumePatches")
class ExtractVolumePatches(OpDef):
    """Extract volume patches operation."""

    op_name = "ExtractVolumePatches"

    def infer_shape(
        self, input: OpValue, ksizes: list[int], strides: list[int], padding: str, **kwargs: OpValue
    ) -> OpValue:
        """Infers the output shape for the extract volume patches operation.

        Args:
            input (OpValue): The input tensor of shape (batch, d, h, w, c).
            ksizes (list[int]): The size of the sliding window.
            strides (list[int]): How far the centers of two consecutive patches are in the input.
            padding (str): The type of padding algorithm to use.
            **kwargs (OpValue): Additional keyword arguments.

        Returns:
            tuple[int, ...]: The inferred volume patches output shape.
        """
        if input is None or not isinstance(input, ShapeProtocol):
            return ()
        in_shape: tuple[int, ...] = extract_shape(input)
        if len(in_shape) == 5:
            b, d, h, w, c = in_shape
            kd = ksizes[1] if len(ksizes) > 1 else 1
            kh = ksizes[2] if len(ksizes) > 2 else 1
            kw = ksizes[3] if len(ksizes) > 3 else 1
            sd = strides[1] if len(strides) > 1 else 1
            sh = strides[2] if len(strides) > 2 else 1
            sw = strides[3] if len(strides) > 3 else 1
            if padding.upper() == "SAME":
                out_d = (d + sd - 1) // sd
                out_h = (h + sh - 1) // sh
                out_w = (w + sw - 1) // sw
            else:
                out_d = max(0, (d - kd) // sd + 1)
                out_h = max(0, (h - kh) // sh + 1)
                out_w = max(0, (w - kw) // sw + 1)
            return (b, out_d, out_h, out_w, c * kd * kh * kw)
        return ()


@register_op("UnravelIndex")
class UnravelIndex(OpDef):
    """Unravel index operation."""

    op_name = "UnravelIndex"

    def infer_shape(self, indices: OpValue, dims: OpValue, **kwargs: OpValue) -> OpValue:
        """Infers the output shape for the unravel index operation.

        Args:
            indices (OpValue): The indices tensor.
            dims (OpValue): The dimensions tensor.
            **kwargs (OpValue): Additional keyword arguments.

        Returns:
            tuple[tuple[int, ...], ...]: Tuple of shapes matching indices.shape for each dimension.
        """
        if indices is None or dims is None or not isinstance(indices, ShapeProtocol):
            return ()
        idx_shape = extract_shape(indices)
        dims_val = extract_data(dims)
        dims_shape = extract_shape(dims)
        num_dims = len(dims_val) if isinstance(dims_val, (list, tuple)) else (dims_shape[0] if dims_shape else 1)
        return tuple(idx_shape for _ in range(num_dims))


@register_op("DynamicSliceInDim")
class DynamicSliceInDim(OpDef):
    """Dynamic slice in dimension operator."""

    op_name = "DynamicSliceInDim"

    def infer_shape(
        self,
        operand: OpValue,
        start_index: OpValue,
        slice_size: int,
        axis: int = 0,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infers the output shape for the dynamic slice in axis operation.

        Args:
            operand (OpValue): Input `operand` argument (operand).
            start_index (OpValue): Input `start_index` argument (start index).
            slice_size (int): Input `slice_size` argument (slice size).
            axis (int): Input `axis` argument (axis).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        shape = list(extract_shape(operand))
        if shape:
            shape[axis] = slice_size
        return tuple(shape)


@register_op("DynamicUpdateSliceInDim")
class DynamicUpdateSliceInDim(OpDef):
    """Dynamic update slice in dimension operator."""

    op_name = "DynamicUpdateSliceInDim"

    def infer_shape(
        self,
        operand: OpValue,
        update: OpValue,
        start_index: OpValue,
        axis: int = 0,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infers the output shape for the dynamic update slice in axis operation.

        Args:
            operand (OpValue): Input `operand` argument (operand).
            update (OpValue): Input `update` argument (update).
            start_index (OpValue): Input `start_index` argument (start index).
            axis (int): Input `axis` argument (axis).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_2: OpValue = extract_shape(operand)
        return _typed_ret_2


@register_op("DynamicIndexInDim")
class DynamicIndexInDim(OpDef):
    """Dynamic index in dimension operator."""

    op_name = "DynamicIndexInDim"

    def infer_shape(
        self,
        operand: OpValue,
        index: OpValue,
        axis: int = 0,
        keepdims: bool = True,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infers the output shape for the dynamic index in axis operation.

        Args:
            operand (OpValue): Input `operand` argument (operand).
            index (OpValue): Input `index` argument (index).
            axis (int): Input `axis` argument (axis).
            keepdims (bool): Input `keepdims` argument (keepdims).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        shape = list(extract_shape(operand))
        if shape:
            if keepdims:
                shape[axis] = 1
            else:
                shape.pop(axis)
        return tuple(shape)


@register_op("DynamicUpdateIndexInDim")
class DynamicUpdateIndexInDim(OpDef):
    """Dynamic update index in dimension operator."""

    op_name = "DynamicUpdateIndexInDim"

    def infer_shape(
        self,
        operand: OpValue,
        update: OpValue,
        index: OpValue,
        axis: int = 0,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infers the output shape for the dynamic update index in axis operation.

        Args:
            operand (OpValue): Input `operand` argument (operand).
            update (OpValue): Input `update` argument (update).
            index (OpValue): Input `index` argument (index).
            axis (int): Input `axis` argument (axis).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _typed_ret_3: OpValue = extract_shape(operand)
        return _typed_ret_3


@register_op("SliceInDim")
class SliceInDim(OpDef):
    """Slice in dimension operator."""

    op_name = "SliceInDim"

    def infer_shape(
        self,
        operand: OpValue,
        spec: IndexSpec,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infers the output shape for the slice in axis operation.

        Args:
            operand (OpValue): The input tensor.
            spec (IndexSpec): The index specification.
            **kwargs (OpValue): Additional keyword arguments.

        Returns: Tensor: The updated shape tuple.
        """
        shape = list(extract_shape(operand))
        if shape:
            shape[spec.axis] = (spec.limit_index - spec.start_index + spec.stride - 1) // spec.stride
        return tuple(shape)


@register_op("ScatterApply")
class ScatterApply(OpDef):
    """Scatter apply operator."""

    op_name = "ScatterApply"

    def infer_shape(
        self,
        tensor: OpValue,
        indices: OpValue,
        updates: OpValue,
        func: OpValue,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infers the output shape for the scatter apply operation.

        Args:
            tensor (OpValue): The input tensor.
            indices (OpValue): The indices tensor.
            updates (OpValue): The updates tensor.
            func (OpValue): The function to apply.
            **kwargs (OpValue): Additional keyword arguments.

        Returns: Tensor: The shape of the input tensor.
        """
        _typed_ret_4: OpValue = extract_shape(tensor)
        return _typed_ret_4


@register_op("ScatterMax")
class ScatterMax(OpDef):
    """Scatter max operator."""

    op_name = "ScatterMax"

    def infer_shape(self, tensor: OpValue, indices: OpValue, updates: OpValue, **kwargs: OpValue) -> OpValue:
        """Infers the output shape for the scatter max operation.

        Args:
            tensor (OpValue): The input tensor.
            indices (OpValue): The indices tensor.
            updates (OpValue): The updates tensor.
            **kwargs (OpValue): Additional keyword arguments.

        Returns: Tensor: The shape of the input tensor.
        """
        _typed_ret_5: OpValue = extract_shape(tensor)
        return _typed_ret_5


@register_op("ScatterMin")
class ScatterMin(OpDef):
    """Scatter min operator."""

    op_name = "ScatterMin"

    def infer_shape(self, tensor: OpValue, indices: OpValue, updates: OpValue, **kwargs: OpValue) -> OpValue:
        """Infers the output shape for the scatter min operation.

        Args:
            tensor (OpValue): The input tensor.
            indices (OpValue): The indices tensor.
            updates (OpValue): The updates tensor.
            **kwargs (OpValue): Additional keyword arguments.

        Returns: Tensor: The shape of the input tensor.
        """
        _typed_ret_6: OpValue = extract_shape(tensor)
        return _typed_ret_6


@register_op("ScatterMul")
class ScatterMul(OpDef):
    """Scatter multiply operator."""

    op_name = "ScatterMul"

    def infer_shape(self, tensor: OpValue, indices: OpValue, updates: OpValue, **kwargs: OpValue) -> OpValue:
        """Infers the output shape for the scatter mul operation.

        Args:
            tensor (OpValue): The input tensor.
            indices (OpValue): The indices tensor.
            updates (OpValue): The updates tensor.
            **kwargs (OpValue): Additional keyword arguments.

        Returns: Tensor: The shape of the input tensor.
        """
        _typed_ret_7: OpValue = extract_shape(tensor)
        return _typed_ret_7


@register_op("PutAlongAxis")
class PutAlongAxis(OpDef):
    """Put along axis operation."""

    op_name = "PutAlongAxis"

    def infer_shape(self, arr: OpValue, indices: OpValue, values: OpValue, **kwargs: OpValue) -> OpValue:
        """Infers the output shape for the put along axis operation.

        Args:
            arr (OpValue): The input array or tensor.
            indices (OpValue): The indices tensor.
            values (OpValue): The values tensor.
            **kwargs (OpValue): Additional keyword arguments.

        Returns: Tensor: The shape of the input array or tensor.
        """
        _typed_ret_8: OpValue = extract_shape(arr)
        return _typed_ret_8


def put_along_axis(arr: Tensor, indices: Tensor, values: Tensor, axis: int) -> OpValue:
    """Put values into array along axis at given indices.

    Args:
        arr (Tensor): The input array or tensor.
        indices (Tensor): The indices tensor.
        values (Tensor): The values to put.
        axis (int): The axis along which to put values.

    Returns:
        Tensor: The modified tensor.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend,
            "PutAlongAxis",
            (arr.data if describe_type_name(arr) == "Tensor" else arr),
            (indices.data if describe_type_name(indices) == "Tensor" else indices),
            (values.data if describe_type_name(values) == "Tensor" else values),
            axis=axis,
        )
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(arr)),
                extract_dtype(arr, DType.Float32),
                extract_device(arr, config.default_device),
            ),
        )
    return _emit_shape_node(
        "PutAlongAxis",
        [arr, indices, values],
        {"axis": axis},
        extract_shape(arr),
        extract_dtype(arr, DType.Float32),
    )
