"""Base schema and single/multi-output operation definitions."""

from __future__ import annotations

import typing

from ml_switcheroo_ir import Err

from ml_switcheroo_compiler.core.errors import InvariantViolationFault, raise_compiler_boundary
from ml_switcheroo_compiler.core.shape import CallableLike, OpValue, is_variadic_callable
from ml_switcheroo_compiler.core.tensor import Tensor

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.ops.shape_inference import ShapeType

OpArgValue = OpValue
OpInferResult: typing.TypeAlias = "OpValue | ShapeType"


def _default_op_infer_shape(*args: OpValue, **kwargs: OpValue) -> tuple[int, ...]:
    """Return an empty tuple as the default shape inference fallback for `OpSchemaBase`.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
        tuple[int, ...]: Empty shape tuple.
    """
    del args, kwargs
    return ()


class OpSchemaBase:
    """Base schema class holding operation metadata, shape inference, and eager evaluation."""

    op_type: str = "Unknown"
    infer_shape: CallableLike[OpInferResult] = staticmethod(_default_op_infer_shape)

    def dispatch_infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Invoke this operation's `infer_shape` method.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            OpValue: Inferred output shape or tuple of output shapes.

        Raises:
            CompilerError: If `infer_shape` is not a callable object.
        """
        callable_fn: OpValue = self.infer_shape
        if not is_variadic_callable(callable_fn):
            raise_compiler_boundary(
                Err(
                    InvariantViolationFault(
                        subsystem="ops",
                        invariant="OpSchemaBase.infer_shape must be callable",
                        context=self.op_type,
                    )
                )
            )
        return callable_fn(*args, **kwargs)

    def eager_eval(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Compute the eager evaluation of the operation on the active backend.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            OpArgValue: Computed `OpArgValue` output.
        """
        from ml_switcheroo_compiler.backends.registry import get_active_backend
        from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op

        backend = get_active_backend()
        return execute_eager_backend_op(backend, self.op_type, *args, **kwargs)


class OpDef(OpSchemaBase):
    """Abstract base class for single-output tensor operations in the compiler.

    Acts strictly as a definition schema holding operation metadata.
    """

    def __call__(self, *args: OpValue, **kwargs: OpValue) -> Tensor:
        """Universal dispatcher for the operation.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            Tensor: Computed `Tensor` output.
        """
        from ml_switcheroo_compiler.ops import base as _ops_base

        return _ops_base.dispatch_op(self.op_type, *args, **kwargs)


class MultiOutputOpDef(OpSchemaBase):
    """Base class for operations returning tuples or composite structures of tensors."""


__all__ = [
    "MultiOutputOpDef",
    "OpArgValue",
    "OpDef",
    "OpInferResult",
    "OpSchemaBase",
    "_default_op_infer_shape",
]
