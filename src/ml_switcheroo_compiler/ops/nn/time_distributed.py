"""Time distributed wrapper operations."""

from __future__ import annotations

import logging

from ml_switcheroo_compiler.backends.registry import coerce_shape
from ml_switcheroo_compiler.core.shape import extract_dtype, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.base import OpDef, dispatch_eager, get_op, register_op


@register_op("TimeDistributed")
class TimeDistributed(OpDef):
    """TimeDistributed operation."""

    def infer_shape(
        self,
        x: Tensor | tuple[int, ...] | list[int] | None = None,
        **kwargs: str | int | float | bool | tuple[int, ...] | None,
    ) -> tuple[int, ...]:
        """Infer the output shape for the TimeDistributed operation.

        Args:
            x (Tensor | tuple[int, ...] | list[int] | None, optional): Input tensor with shape (batch, time,
                *features). Defaults to None.
            **kwargs (str | int | float | bool | tuple[int, ...] | None): Additional keyword arguments, optionally
                containing 'wrapped_op_name'.

        Returns:
            tuple[int, ...]: Inferred output shape preserving batch and time dimensions.
        """
        x_shape: tuple[int, ...] = extract_shape(x) if x is not None else ()
        if len(x_shape) < 2:
            return x_shape
        batch, time_dim = x_shape[0], x_shape[1]
        feature_shape = x_shape[2:]
        wrapped_op_name = kwargs.get("wrapped_op_name", None)
        if isinstance(wrapped_op_name, str):
            try:
                inner_op = get_op(wrapped_op_name)()

                class _InnerDummy:
                    """Dummy placeholder tensor representation for inner shape deduction."""

                    shape: tuple[int, ...] = (batch * time_dim, *feature_shape)
                    dtype: str | None = str(extract_dtype(x))

                from ml_switcheroo_compiler.core.shape import require_variadic_callable

                inner_kwargs = {k: v for k, v in kwargs.items() if k != "wrapped_op_name"}
                _callable_fn_1 = require_variadic_callable(
                    inner_op.infer_shape, "ops.nn.time_distributed", "infer_shape"
                )
                inner_out_shape = coerce_shape(_callable_fn_1(_InnerDummy(), **inner_kwargs))
                if inner_out_shape and len(inner_out_shape) >= 1:
                    return (batch, time_dim, *inner_out_shape[1:])
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        return x_shape


@dispatch_eager("TimeDistributed")
def time_distributed(
    x: Tensor,
    **kwargs: str | int | float | bool | tuple[int, ...] | None,
) -> Tensor:
    """TimeDistributed operation.

    Args:
        x (Tensor): Input tensor.
        **kwargs (str | int | float | bool | tuple[int, ...] | None): Additional keyword arguments for the wrapped
            operation, must include 'wrapped_op_name'.

    Returns:
        Tensor: Transformed tensor with wrapped operation applied across time dimension.
    """
    # For eager, we flatten the time dimension, apply the op, and unflatten.
    # We map this to TimeDistributed IR node with attributes.
    return get_op("TimeDistributed")()(x, **kwargs)
