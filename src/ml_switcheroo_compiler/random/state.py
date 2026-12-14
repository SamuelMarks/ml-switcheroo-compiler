"""Random state and dispatch primitives."""

from __future__ import annotations

import typing
import uuid
from collections.abc import Sequence

from ml_switcheroo_ir import LogicalNode

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core import dtype as dtypes
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.shape import OpValue, Scalar, is_traced_data
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops import get_op
from ml_switcheroo_compiler.tracing import global_tracing_state
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

RandomArg = typing.Union[Tensor, Scalar, str, Sequence[int], dtypes.DType, "None"]


@typing.runtime_checkable
class _DataWrapperProtocol(typing.Protocol):
    """Protocol for tensor wrappers exposing a ``.data`` attribute."""

    @property
    def data(self) -> OpValue:
        """Return underlying tensor payload.

        Returns:
            OpValue: Underlying backend array or proxy.
        """
        ...


def _is_data_wrapper(val: Tensor | str | float | int) -> typing.TypeGuard[_DataWrapperProtocol]:
    """Check whether `val` exposes `.data`.

    Args:
        val (Tensor | str | float | int): Input operand.

    Returns:
        typing.TypeGuard[_DataWrapperProtocol]: `True` when `val` exposes `.data`.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _DataWrapperProtocol)
    return found or is_mock_with_attrs(val, "data")


def _ensure_tensor_obj(val: OpValue | Tensor) -> Tensor:
    """Return ``val`` directly if already a ``Tensor``, otherwise wrap it in a ``Tensor``.

    Args:
        val (OpValue | Tensor): Tensor, backend array, or scalar operand.

    Returns:
        Tensor: Canonical ``Tensor`` wrapper instance.
    """
    if isinstance(val, Tensor):
        return val
    from ml_switcheroo_compiler.backends.eager_registry import ShapeProtocol

    shape_tuple: tuple[int, ...] = (
        tuple(int(d) for d in val.shape if isinstance(d, int)) if isinstance(val, ShapeProtocol) else ()
    )
    return Tensor(val, TensorConfig(shape_tuple, "float32", "cpu"))


def _emit_random_node(
    op_type: str,
    inputs: Sequence[Tensor | str | float | int],
    shape: Sequence[int] | tuple[int, ...] | int,
    dtype: dtypes.DType | str | None,
    attributes: dict[str, str | int | float | bool | tuple[int, ...] | None] | None = None,
) -> Tensor:
    """Emit a symbolic or eager random operation node.

    Args:
        op_type (str): Canonical operation type name.
        inputs (Sequence[Tensor | str | float | int]): Input operands.
        shape (Sequence[int] | tuple[int, ...] | int): Output shape specification.
        dtype (dtypes.DType | str | None): Output data type.
        attributes (dict[str, str | int | float | bool | tuple[int, ...] | None] | None): Optional node attributes.

    Returns:
        Tensor: Resulting tensor.
    """
    shape_tuple: tuple[int, ...] = (shape,) if isinstance(shape, int) else tuple(shape)
    dtype_str = dtype.value if isinstance(dtype, dtypes.DType) else (str(dtype) if dtype is not None else "float32")
    if config.eager_mode:
        eager_kwargs: dict[str, RandomArg] = dict(attributes) if attributes else {}
        if "shape" not in eager_kwargs:
            eager_kwargs["shape"] = shape_tuple
        if "dtype" not in eager_kwargs:
            eager_kwargs["dtype"] = dtype_str
        res = _dispatch_random_eager(op_type.lower(), op_type, *inputs, **eager_kwargs)
        return Tensor(res, TensorConfig(shape_tuple, dtype, "cpu"))

    out_id = str(uuid.uuid4())
    in_ids = [str(inp.data.id) if _is_data_wrapper(inp) and is_traced_data(inp.data) else str(inp) for inp in inputs]
    attrs = dict(attributes) if attributes is not None else {}

    node = LogicalNode(
        id=out_id,
        op_type=op_type,
        inputs=in_ids,
        attributes=attrs,
        shape_metadata=shape_tuple,
    )
    global_tracing_state.add_node(node)
    return Tensor(ProxyTensor(id=out_id, shape=shape_tuple, dtype=dtype_str), TensorConfig(shape_tuple, dtype, "cpu"))


def _dispatch_random_eager(func_name: str, op_name: str, *args: RandomArg, **kwargs: RandomArg) -> OpValue:
    """Dispatch random operation in eager mode.

    Args:
        func_name (str): Random function name.
        op_name (str): Operation PascalCase identifier.
        *args (RandomArg): Positional arguments.
        **kwargs (RandomArg): Keyword arguments.

    Returns:
        OpValue: Evaluated backend array or scalar.
    """
    del func_name
    from ml_switcheroo_compiler.interpreter.eager_ir import evaluate_eager_op_ir

    return evaluate_eager_op_ir(op_name, args, kwargs, backend=get_active_backend())


def _dispatch_random(func_name: str, *args: RandomArg, **kwargs: RandomArg) -> Tensor:
    """Dispatch random operation in eager or tracing mode.

    Args:
        func_name (str): Random function name.
        *args (RandomArg): Positional arguments.
        **kwargs (RandomArg): Keyword arguments.

    Returns:
        Tensor: Resulting tensor.
    """
    from ml_switcheroo_compiler.ops.base import OpDef

    op_name = "".join(word.capitalize() for word in func_name.split("_"))
    if config.eager_mode:
        return _ensure_tensor_obj(_dispatch_random_eager(func_name, op_name, *args, **kwargs))
    raw_op_cls: type[OpDef] | None = get_op(op_name)
    if raw_op_cls is not None:
        return _ensure_tensor_obj(raw_op_cls()(*args, **kwargs))
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    return _emit_shape_node(op_name, list(args), dict(kwargs), (), "float32")


def rng_uniform(
    a: float | int,
    b: float | int,
    shape: Sequence[int] | int,
    dtype: dtypes.DType | str | None = None,
) -> Tensor:
    """Sample uniform values in [a, b).

    Args:
        a (float | int): Lower bound.
        b (float | int): Upper bound.
        shape (Sequence[int] | int): Target shape.
        dtype (dtypes.DType | str | None): Optional data type.

    Returns:
        Tensor: Uniformly sampled tensor.
    """
    return _dispatch_random("rng_uniform", a, b, shape=shape, dtype=dtype)


def _get_numpy_rng(*args: int | None, **kwargs: int | None) -> OpValue:
    """Obtain a random number generator instance via the active backend.

    Args:
        *args (int | None): Positional seed arguments.
        **kwargs (int | None): Keyword seed arguments.

    Returns:
        OpValue: Active backend RNG instance.
    """
    return get_active_backend().get_numpy_rng(*args, **kwargs)
