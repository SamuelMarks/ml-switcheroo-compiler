"""Unified operation dispatcher routing eager execution and symbolic tracing."""

from __future__ import annotations

import typing
from collections.abc import Callable

import ml_switcheroo_compiler.backends.registry as _backend_registry
from ml_switcheroo_compiler.backends.registry import EagerBackendAdapter
from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import (
    IRAttrValue,
    OpValue,
    extract_dtype,
    extract_shape,
)
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_compiler.tracing.state import global_tracing_state

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.core.tensor import Tensor

DispatchArg = OpValue


@typing.runtime_checkable
class _HasDTypeAttrProtocol(typing.Protocol):
    """Protocol for operands exposing a `.dtype` attribute."""

    @property
    def dtype(self) -> DType | str | type | None:
        """Return operand data type.

        Returns:
            DType | str | type | None: Operand data type.
        """
        ...


def is_eager_execution_active() -> bool:
    """Return whether eager execution mode is active in the current context.

    Returns:
        bool: True when operations should execute eagerly rather than emit IR nodes.
    """
    return bool(config.eager_mode)


def dispatch_op(
    op_type: str,
    *args: Tensor | DispatchArg,
    **kwargs: Tensor | DispatchArg,
) -> Tensor:
    """Route a single-output canonical operation to `EagerEvaluator` or `TracingNodeBuilder`.

    Args:
        op_type (str): Canonical PascalCase operator name.
        *args (Tensor | DispatchArg): Positional operands.
        **kwargs (Tensor | DispatchArg): Keyword operator attributes.

    Returns:
        Tensor: Resulting single tensor.

    Raises:
        RuntimeError: If called outside of an active tracing context when eager mode is disabled.
    """
    if is_eager_execution_active():
        res_eager = EagerEvaluator.evaluate(op_type, *args, **kwargs)
        return res_eager[0] if isinstance(res_eager, tuple) else res_eager

    if not global_tracing_state.is_tracing:
        msg = f"Cannot emit {op_type} node outside of a tracing context."
        raise RuntimeError(msg)

    return TracingNodeBuilder.emit_tracing_node(op_type, *args, **kwargs)


def dispatch_multi_op(
    op_type: str,
    *args: Tensor | DispatchArg,
    **kwargs: Tensor | DispatchArg,
) -> Tensor | tuple[Tensor, ...]:
    """Route an operation that may return multiple output tensors (e.g. `Svd`, `Qr`).

    Args:
        op_type (str): Canonical PascalCase operator name.
        *args (Tensor | DispatchArg): Positional operands.
        **kwargs (Tensor | DispatchArg): Keyword operator attributes.

    Returns:
        Tensor | tuple[Tensor, ...]: Single result tensor or multi-output tensor tuple.

    Raises:
        RuntimeError: If called outside of an active tracing context when eager mode is disabled.
    """
    if is_eager_execution_active():
        res_eager = EagerEvaluator.evaluate(op_type, *args, **kwargs)
        if isinstance(res_eager, tuple):
            return res_eager[0] if len(res_eager) == 1 else res_eager
        return res_eager
    return dispatch_op(op_type, *args, **kwargs)


def execute_eager_backend_op(
    backend: DispatchArg | type | None,
    op_type: str,
    /,
    *args: DispatchArg,
    **kwargs: DispatchArg,
) -> DispatchArg:
    """Route a direct eager backend call through ``ml-switcheroo-ir`` ``evaluate_eager_op_ir``.

    Args:
        backend (DispatchArg | type | None): Target eager backend class, instance, or ``None`` for active backend.
        op_type (str): Canonical or alias operation identifier.
        *args (DispatchArg): Positional operands.
        **kwargs (DispatchArg): Keyword operation attributes.

    Returns:
        DispatchArg: Evaluated raw backend output.
    """
    from ml_switcheroo_compiler.interpreter.eager_ir import evaluate_eager_op_ir

    return evaluate_eager_op_ir(op_type, args, kwargs, backend=backend)


def dispatch_backend_eager_op(
    op_name: str,
    args: tuple[DispatchArg, ...],
    kwargs: dict[str, DispatchArg],
) -> DispatchArg:
    """Execute `op_name` eagerly via the active backend and wrap result(s) as `Tensor`.

    Args:
        op_name (str): Canonical PascalCase operation name.
        args (tuple[DispatchArg, ...]): Positional operands.
        kwargs (dict[str, DispatchArg]): Keyword operation attributes.

    Returns:
        DispatchArg: Wrapped `Tensor` or `tuple[Tensor, ...]` output.
    """
    from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
    from ml_switcheroo_compiler.interpreter.eager_ir import evaluate_eager_op_ir

    backend = _backend_registry.get_active_backend()
    raw_args = [a.data if isinstance(a, Tensor) else a for a in args]
    data = evaluate_eager_op_ir(op_name, raw_args, kwargs, backend=backend)
    first_tensor = next((a for a in args if isinstance(a, Tensor)), None)
    device = first_tensor.device if first_tensor is not None else None
    dtype = first_tensor.dtype if first_tensor is not None else "float32"
    if isinstance(data, tuple):
        return tuple(
            Tensor(
                backend.array(d),
                TensorConfig(extract_shape(backend.array(d)), extract_dtype(d, dtype), device),
            )
            for d in data
        )
    return Tensor(
        backend.array(data),
        TensorConfig(extract_shape(backend.array(data)), dtype if first_tensor is not None else None, device),
    )


@typing.runtime_checkable
class _HasEagerAdapterProto(typing.Protocol):
    """Protocol for backend generator classes exposing `get_eager_adapter()`."""

    def get_eager_adapter(self) -> EagerBackendAdapter:
        """Return bound eager adapter.

        Returns:
            EagerBackendAdapter: Bound eager adapter.
        """
        ...


@typing.runtime_checkable
class _HasModuleAttrProto(typing.Protocol):
    """Protocol for backend generator classes exposing a `.module` attribute."""

    @property
    def module(self) -> OpValue:
        """Return underlying backend runtime module.

        Returns:
            OpValue: Runtime module.
        """
        ...


def _try_dispatch_eager_submodule(
    backend: OpValue,
    module_name: str,
    func_name: str,
    args: tuple[OpValue, ...],
    kwargs: dict[str, IRAttrValue],
) -> tuple[bool, OpValue]:
    """Attempt eager dispatch of `module_name.func_name` via `EagerBackendAdapter`.

    Args:
        backend (OpValue): Active backend class, module, or test double.
        module_name (str): Target submodule name (e.g. `'linalg'`).
        func_name (str): Target operation name inside `module_name`.
        args (tuple[OpValue, ...]): Positional operands.
        kwargs (dict[str, IRAttrValue]): Keyword attributes.

    Returns:
        tuple[bool, OpValue]: `(True, result)` when dispatched, else `(False, None)`.
    """
    from ml_switcheroo_compiler.core.shape import require_variadic_callable
    from ml_switcheroo_compiler.interpreter.eager_ir import evaluate_eager_submodule_ir

    cand_adp: OpValue | _HasEagerAdapterProto = backend
    if isinstance(cand_adp, _HasEagerAdapterProto) and not is_mock_with_attrs(backend, module_name):
        adapter = cand_adp.get_eager_adapter()
        found, fn_sym = adapter.resolve_symbol(f"{module_name}.{func_name}")
        if found and fn_sym is not None and callable(fn_sym):
            bound_fn = require_variadic_callable(fn_sym, "ops.dispatcher", f"{module_name}.{func_name}")
            return True, evaluate_eager_submodule_ir(module_name, func_name, args, kwargs, bound_fn)
    cand_mod: OpValue | _HasModuleAttrProto = backend
    target_mod: OpValue = (
        cand_mod.module if isinstance(cand_mod, _HasModuleAttrProto) and cand_mod.module is not None else backend
    )
    mod_adapter = _backend_registry.adapt_backend_module(target_mod, backend_name="submodule_dispatch")
    found_sub, sub_fn = mod_adapter.resolve_symbol(f"{module_name}.{func_name}")
    if found_sub and sub_fn is not None and callable(sub_fn):
        bound_sub = require_variadic_callable(sub_fn, "ops.dispatcher", f"{module_name}.{func_name}")
        return True, evaluate_eager_submodule_ir(module_name, func_name, args, kwargs, bound_sub)
    return False, None


def dispatch_submodule_op(
    module_name: str,
    func_name: str,
    args: tuple[OpValue, ...],
    kwargs: dict[str, IRAttrValue],
    backend_getter: Callable[[], OpValue] | None = None,
) -> OpValue:
    """Route a submodule-scoped backend operation to eager execution or shape-inferred tracing.

    Args:
        module_name (str): Target backend submodule name (e.g. `'linalg'` or `'lax'`).
        func_name (str): Function identifier within `module_name`.
        args (tuple[OpValue, ...]): Positional operands.
        kwargs (dict[str, IRAttrValue]): Keyword attributes.
        backend_getter (Callable[[], OpValue] | None): Optional active-backend provider override.

    Returns:
        OpValue: Eager result or emitted symbolic shape node output.

    Raises:
        ValueError: If `module_name.func_name` is unsupported in eager mode.
    """
    if is_eager_execution_active():
        provider = backend_getter if backend_getter is not None else _backend_registry.get_active_backend
        dispatched, eager_res = _try_dispatch_eager_submodule(provider(), module_name, func_name, args, kwargs)
        if dispatched:
            return eager_res
        raise ValueError(f"{func_name} is not supported in the active backend.")

    from ml_switcheroo_compiler.ops.registry import get_op
    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    try:
        from ml_switcheroo_compiler.core.shape import require_variadic_callable

        op_cls = get_op(func_name)
        infer_fn = require_variadic_callable(op_cls().infer_shape, "ops.dispatcher", "infer_shape")
        out_shape = infer_fn(*args, **kwargs)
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
        out_shape = ()
    first_arg: OpValue = args[0] if args else None
    raw_dtype = first_arg.dtype if isinstance(first_arg, _HasDTypeAttrProtocol) else "float32"
    out_dtype: DType | str = raw_dtype if isinstance(raw_dtype, DType) else str(raw_dtype or "float32")
    return _emit_shape_node(func_name, list(args), kwargs, out_shape, out_dtype)


__all__ = [
    "DispatchArg",
    "dispatch_backend_eager_op",
    "dispatch_multi_op",
    "dispatch_op",
    "dispatch_submodule_op",
    "execute_eager_backend_op",
    "is_eager_execution_active",
]
