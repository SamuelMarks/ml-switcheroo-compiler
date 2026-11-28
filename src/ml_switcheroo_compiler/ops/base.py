"""Define base definitions for the operation registry."""

from __future__ import annotations

import functools
import typing
import uuid
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_ir import AttributeValue, Err, LogicalGraph, LogicalNode

from ml_switcheroo_compiler.core.config import config as config
from ml_switcheroo_compiler.core.errors import InvariantViolationFault, raise_compiler_boundary
from ml_switcheroo_compiler.core.shape import (
    DataHolderProtocol as DataHolderProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    DeviceHolderProtocol as DeviceHolderProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    DTypeHolderProtocol as DTypeHolderProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    LinearOperatorOperandProtocol as LinearOperatorOperandProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    OpValue,
    TracedDataProtocol,
    extract_data,
    extract_device,
    extract_dtype,
    extract_shape,
    is_variadic_callable,
)
from ml_switcheroo_compiler.core.shape import (
    RaggedOperandProtocol as RaggedOperandProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    ShapeMetadataProtocol as ShapeMetadataProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    ShapeProtocol as ShapeProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    SparseOperandProtocol as SparseOperandProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    TensorArrayOperandProtocol as TensorArrayOperandProtocol,
)
from ml_switcheroo_compiler.core.shape import (
    TensorOperandProtocol as TensorOperandProtocol,
)
from ml_switcheroo_compiler.ir.core import ensure_attr_val
from ml_switcheroo_compiler.ops._op_def import (
    MultiOutputOpDef as MultiOutputOpDef,
)
from ml_switcheroo_compiler.ops._op_def import (
    OpArgValue,
    OpDef,
    OpInferResult,
)
from ml_switcheroo_compiler.ops._op_def import (
    OpSchemaBase as OpSchemaBase,
)
from ml_switcheroo_compiler.ops._op_def import (
    _default_op_infer_shape as _default_op_infer_shape,
)
from ml_switcheroo_compiler.ops.dispatcher import dispatch_op as dispatch_op
from ml_switcheroo_compiler.ops.registry import get_op, register_op

# Global operation registry

T = typing.TypeVar("T", bound=OpDef)
_F = typing.TypeVar("_F", bound=OpValue)


@typing.runtime_checkable
class _DimsShapeProtocol(typing.Protocol):
    """Protocol for shape wrappers exposing a `dims` sequence."""

    dims: Sequence[int | str | float | None]


class EagerDispatchedCallable(typing.Generic[_F]):
    """Typed callable wrapper routing to the active backend in eager mode or original fn when tracing."""

    def __init__(self, op_name: str, func: _F) -> None:
        """Initialize eager-dispatched callable wrapper.

        Args:
            op_name (str): Canonical PascalCase operation name.
            func (_F): Underlying symbolic/tracing implementation function.
        """
        self._op_name: str = op_name
        self._func: _F = func
        cand: OpValue = func
        if is_variadic_callable(cand):
            functools.update_wrapper(self, cand)

    @property
    def wrapped_fn(self) -> _F:
        """Return the underlying symbolic/tracing implementation function.

        Returns:
            _F: Wrapped symbolic operation callable.
        """
        return self._func

    def __call__(self, *args: OpArgValue, **kwargs: OpArgValue) -> OpArgValue:
        """Execute operation via active backend in eager mode or invoke underlying symbolic function.

        Args:
            *args (OpArgValue): Positional operands.
            **kwargs (OpArgValue): Keyword operation attributes.

        Returns:
            OpArgValue: Evaluated tensor(s) or symbolic graph result.

        Raises:
            CompilerError: If wrapped symbolic implementation is not callable.
        """
        from ml_switcheroo_compiler.ops.dispatcher import dispatch_backend_eager_op

        if config.eager_mode:
            return dispatch_backend_eager_op(self._op_name, args, kwargs)
        callable_fn: OpValue = self._func
        if not is_variadic_callable(callable_fn):
            raise_compiler_boundary(
                Err(
                    InvariantViolationFault(
                        subsystem="ops",
                        invariant="EagerDispatchedCallable._func must be callable",
                        context=self._op_name,
                    )
                )
            )
        return callable_fn(*args, **kwargs)


def emit_ir_node(
    graph: LogicalGraph | None,
    op_type: str,
    inputs: list[str],
    shape_metadata: tuple[int | str, ...] | list[int | str] | _DimsShapeProtocol | OpValue = None,
    attributes: Mapping[str, AttributeValue] | Mapping[str, OpValue] | None = None,
) -> str:
    """Emit a new node into the IR graph directly.

    Args:
        graph (LogicalGraph | None): Input `graph` argument (graph).
        op_type (str): Input `op_type` argument (op type).
        inputs (list[str]): Input `inputs` argument (inputs).
        shape_metadata (tuple[int | str, ...] | list[int | str] | _DimsShapeProtocol | OpValue): Input
            `shape_metadata` argument (shape metadata).
        attributes (Mapping[str, AttributeValue] | Mapping[str, OpValue] | None): Input `attributes` argument
            (attributes).

    Returns:
        str: Emitted node ID.
    """
    nid = f"{op_type.lower()}_{uuid.uuid4().hex[:6]}"
    from ml_switcheroo_compiler.ir import SymInt, SymNode

    norm_shape: tuple[int | str | SymNode | SymInt, ...] | None = None
    raw_sm: _DimsShapeProtocol | OpValue = shape_metadata
    raw_shape: Sequence[int | str | float | None] | _DimsShapeProtocol | OpValue = (
        raw_sm.dims if isinstance(raw_sm, _DimsShapeProtocol) else shape_metadata
    )
    if isinstance(raw_shape, (tuple, list)):
        first_elem: OpValue = raw_shape[0] if len(raw_shape) > 0 else None
        flat_shape = first_elem if isinstance(first_elem, (tuple, list)) else raw_shape
        norm_shape = tuple(
            int(d)
            if isinstance(d, float)
            else (
                d
                if isinstance(d, (int, str, SymNode, SymInt)) and not isinstance(d, bool)
                else ("?" if d is None else str(d))
            )
            for d in flat_shape
        )
    raw_inputs: Sequence[OpValue] = inputs
    norm_inputs: list[str] = [
        i if isinstance(i, str) else str(i.id if isinstance(i, TracedDataProtocol) else id(i)) for i in raw_inputs
    ]
    norm_attrs: dict[str, AttributeValue] = {str(k): ensure_attr_val(v) for k, v in (attributes or {}).items()}
    node = LogicalNode(
        id=nid,
        op_type=op_type,
        inputs=norm_inputs,
        shape_metadata=norm_shape,
        attributes=norm_attrs,
    )
    if graph is not None:
        graph.nodes[nid] = node
    else:
        from ml_switcheroo_compiler.tracing.state import global_tracing_state

        global_tracing_state.add_node(node)
    return nid


def dispatch_eager(op_name: str) -> Callable[[_F], EagerDispatchedCallable[_F]]:
    """Decorate an operation function to route through the active backend in eager mode.

    Args:
        op_name (str): Canonical PascalCase operation name.

    Returns:
        Callable[[_F], EagerDispatchedCallable[_F]]: Decorator returning an ``EagerDispatchedCallable``.
    """

    def decorator(func: _F) -> EagerDispatchedCallable[_F]:
        """Wrap ``func`` in an ``EagerDispatchedCallable``.

        Args:
            func (_F): Underlying operation function.

        Returns:
            EagerDispatchedCallable[_F]: Wrapped operation callable.
        """
        return EagerDispatchedCallable(op_name, func)

    return decorator


__all__ = [
    "DataHolderProtocol",
    "DTypeHolderProtocol",
    "DeviceHolderProtocol",
    "EagerDispatchedCallable",
    "LinearOperatorOperandProtocol",
    "MultiOutputOpDef",
    "OpArgValue",
    "OpDef",
    "OpInferResult",
    "OpSchemaBase",
    "RaggedOperandProtocol",
    "ShapeMetadataProtocol",
    "ShapeProtocol",
    "SparseOperandProtocol",
    "TensorArrayOperandProtocol",
    "TensorOperandProtocol",
    "dispatch_eager",
    "dispatch_op",
    "emit_ir_node",
    "extract_data",
    "extract_device",
    "extract_dtype",
    "extract_shape",
    "get_op",
    "register_op",
]
