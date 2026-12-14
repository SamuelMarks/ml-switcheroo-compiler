"""Control flow operators dispatcher."""

from __future__ import annotations

import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_compiler.backends.registry import (
    coerce_operand_list,
    require_callable,
)
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import (
    DTypeHolderProtocol,
    OpValue,
    extract_dtype,
    extract_shape,
    require_variadic_callable,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig, ensure_tensor
from ml_switcheroo_compiler.ops.base import OpDef, get_op, register_op

# Build pred_fn_pairs from branch_fns
from ml_switcheroo_compiler.ops.binary import (
    add,
    equal,
    less,
)
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.vmap import vmap as vmap
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

from .cond import cond as cond
from .eager import (
    assert_value_eager,
    map_fn_eager,
    pmap_eager,
    stop_gradient_eager,
)
from .eager import (
    cond_eager as cond_eager,
)
from .eager import (
    scan_eager as scan_eager,
)
from .eager import (
    while_loop_eager as while_loop_eager,
)
from .scan import scan as scan
from .tracing import (
    assert_value_tracing,
    map_fn_tracing,
    pmap_tracing,
    stop_gradient_tracing,
)
from .tracing import (
    cond_tracing as cond_tracing,
)
from .tracing import (
    scan_tracing as scan_tracing,
)
from .tracing import (
    while_loop_tracing as while_loop_tracing,
)
from .while_loop import while_loop as while_loop


def map_fn(fn: OpValue, elems: Tensor, dtype: DType | None = None) -> OpValue:
    """Compute the map fn tensor operation.

    Args:
        fn (OpValue): Input `fn` argument (fn).
        elems (Tensor): Input `elems` argument (elems).
        dtype (DType | None): Input `dtype` argument (dtype).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        return map_fn_eager(fn, elems, dtype)
    return map_fn_tracing(fn, elems, dtype)


def pmap(func: OpValue, axis_name: str | None = None) -> OpValue:
    """Compute the pmap tensor operation.

    Args:
        func (OpValue): Input `func` argument (func).
        axis_name (str | None): Input `axis_name` argument (axis name).

    Returns:
        Callable: Computed `Callable` output.
    """
    if config.eager_mode:
        return pmap_eager(func, axis_name)
    return pmap_tracing(func, axis_name)


_StopGradT = typing.TypeVar("_StopGradT")


@typing.overload
def stop_gradient(x: Tensor) -> Tensor: ...


@typing.overload
def stop_gradient(x: ProxyTensor) -> ProxyTensor: ...


@typing.overload
def stop_gradient(x: _StopGradT) -> _StopGradT | Tensor | ProxyTensor: ...


def stop_gradient(x: _StopGradT) -> _StopGradT | Tensor | ProxyTensor:
    """Compute the stop gradient tensor operation.

    Args:
        x (_StopGradT): Input `x` argument (x).

    Returns:
        _StopGradT | Tensor | ProxyTensor: Stop-gradient wrapped tensor/proxy or `x`.
    """
    if config.eager_mode:
        return stop_gradient_eager(x)
    return stop_gradient_tracing(x)


def assert_value(condition: OpValue, message: str = "") -> None:
    """Compute the assert value tensor operation.

    Args:
        condition (OpValue): Input `condition` argument (condition).
        message (str): Input `message` argument (message).
    """
    if config.eager_mode:
        assert_value_eager(condition, message)
    else:
        assert_value_tracing(condition, message)


@register_op("Assert")
class AssertOp(OpDef):
    """Configuration class for assert op."""

    def infer_shape(self, condition: OpValue, **kwargs: OpValue) -> OpValue:
        """Compute the infer shape tensor operation.

        Args:
            condition (OpValue): Input `condition` argument (condition).
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return ()


@typing.runtime_checkable
class _InputsNodeProtocol(typing.Protocol):
    """Protocol for IR nodes exposing an `inputs` sequence."""

    inputs: Sequence[str]


def fori_loop(lower: OpValue, upper: OpValue, body_fun: OpValue, init_val: OpValue) -> OpValue:
    """Compute the fori loop tensor operation.

    Args:
        lower (OpValue): Input `lower` argument (lower).
        upper (OpValue): Input `upper` argument (upper).
        body_fun (OpValue): Input `body_fun` argument (body fun).
        init_val (OpValue): Input `init_val` argument (init val).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    body_callable = body_fun

    def cond_fn(val: tuple[OpValue, OpValue]) -> bool | Tensor:
        """Compute the cond fn tensor operation.

        Args:
            val (tuple[OpValue, OpValue]): Input `val` argument (val).

        Returns:
            bool | Tensor: Loop continuation predicate.
        """
        i, _ = coerce_operand_list(val)
        return less(i, upper)

    def body_wrapper(val: tuple[OpValue, OpValue]) -> tuple[OpValue, OpValue]:
        """Compute the body wrapper tensor operation.

        Args:
            val (tuple[OpValue, OpValue]): Input `val` argument (val).

        Returns:
            tuple[OpValue, OpValue]: Updated `(index, state)` tuple.
        """
        i, x = coerce_operand_list(val)
        _callable_fn_1 = require_variadic_callable(body_callable, "ops.control_flow", "fori_loop_body")
        return add(i, 1), _callable_fn_1(i, x)

    loop_out = while_loop(cond_fn, body_wrapper, (lower, init_val))
    _, res = coerce_operand_list(loop_out)
    return res


def map(fn: OpValue, elems: Tensor) -> OpValue:
    """Apply a function iteratively over elements of a tensor.

    Args:
        fn (OpValue): The function to apply to each element.
        elems (Tensor): The input tensor containing elements.

    Returns:
        Tensor: The stacked output elements.
    """
    return map_fn(fn, elems)


def vectorized_map(fn: OpValue, elems: Tensor) -> OpValue:
    """Apply a function in a vectorized manner over elements of a tensor.

    Args:
        fn (OpValue): The function to apply to each element in parallel.
        elems (Tensor): The input tensor to process.

    Returns:
        Tensor: The vectorized result tensor.
    """
    return require_callable(vmap)(fn)(elems)


def switch(index: Tensor | int, branches: OpValue, *operands: OpValue) -> OpValue:
    """Select a specific branch function based on an index tensor.

    Args:
        index (Tensor | int): Input `index` argument (index).
        branches (OpValue): Input `branches` argument (branches).
        *operands (OpValue): Positional args.

    Returns:
        OpValue: Output from selected branch.

    Raises:
        ValueError: If invalid inputs or unsupported runtime conditions trigger `ValueError`.
    """
    if not branches:
        raise ValueError("branches cannot be empty")
    index_t = index if isinstance(index, Tensor) else ensure_tensor(index)
    branches_list = branches if isinstance(branches, (list, tuple)) else coerce_operand_list(branches)

    def build_tree(start: int, end: int) -> OpValue:
        """Compute the build tree tensor operation.

        Args:
        start (int): Input `start` argument (start).
        end (int): Input `end` argument (end).

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        if end - start == 1:
            return require_callable(branches_list[start])(*operands)

        mid = (start + end) // 2

        def true_fn() -> OpValue:
            """Compute the true fn tensor operation.

            Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
            """
            return build_tree(start, mid)

        def false_fn() -> OpValue:
            """Compute the false fn tensor operation.

            Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
            """
            return build_tree(mid, end)

        return cond(less(index_t, mid), true_fn, false_fn)

    return build_tree(0, len(branches_list))


def custom_gradient(func: OpValue) -> OpValue:
    """Create a wrapper that enables custom gradient definitions.

    Args:
        func (OpValue): The function providing both value and gradient definitions.

    Returns:
        Callable: A wrapped version of the function that can integrate with autograd.
    """
    fn_callable = func

    def wrapper(*args: OpValue, **kwargs: OpValue) -> OpValue:
        """Compute the wrapper tensor operation.

        Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        _callable_fn_2 = require_variadic_callable(fn_callable, "ops.control_flow", "custom_vjp_fn")
        res_seq = list(coerce_operand_list(_callable_fn_2(*args, **kwargs)))
        val: OpValue = res_seq[0]
        _ = res_seq[1]
        if config.eager_mode:
            return val

        import uuid

        from ml_switcheroo_compiler.ops.base import OpDef, register_op
        from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node
        from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import register_vjp

        op_name = f"CustomGradient_{uuid.uuid4().hex}"

        @register_op(op_name)
        class DynamicCustomGradOp(OpDef):
            """Dynamic custom gradient operation definition."""

            op_name_class = op_name

            def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
                """Compute the infer shape tensor operation.

                Args:
                    *args (OpValue): Positional args.
                    **kwargs (OpValue): Keyword args.

                Returns:
                tuple[int, ...]: Computed `tuple[int, ...]` output.
                """
                return extract_shape(val)

        @register_vjp(op_name)
        def dyn_vjp(graph: OpValue, node: OpValue, cotangent: str) -> tuple[str, ...]:
            """VJP function for dynamic custom gradient.

            Args:
                graph (OpValue): The IR graph.
                node (OpValue): The node.
                cotangent (str): Cotangent.

            Returns:
                tuple: Input gradients.
            """
            raw_node: OpValue | _InputsNodeProtocol = node
            num_inputs = len(raw_node.inputs) if isinstance(raw_node, _InputsNodeProtocol) else 0
            return tuple([cotangent] * num_inputs)

        val_dtype = extract_dtype(val) if isinstance(val, DTypeHolderProtocol) else None
        return _emit_shape_node(op_name, list(args), kwargs, extract_shape(val), val_dtype)

    return wrapper


def case(
    pred_fn_pairs: list[tuple[Tensor, Callable[[], OpValue]]],
    default: Callable[[], OpValue] | None = None,
) -> OpValue:
    """Evaluate the first branch function whose predicate holds, or ``default``.

    Args:
        pred_fn_pairs (list[tuple[Tensor, Callable[[], OpValue]]]): Ordered ``(predicate, branch_fn)`` pairs.
        default (Callable[[], OpValue] | None): Optional fallback callable if all predicates are False.

    Returns:
        OpValue: Output from the selected branch or ``default``.

    Raises:
        ValueError: If ``pred_fn_pairs`` is empty and ``default`` is ``None``.
    """
    if not pred_fn_pairs:
        if default is not None:
            return default()
        raise ValueError("case requires at least one (pred, fn) pair or a default")

    def _build_case(idx: int) -> Callable[[], OpValue]:
        """Recursively construct nested conditional branches starting at ``idx``.

        Args:
            idx (int): Current predicate-branch index.

        Returns:
            Callable[[], OpValue]: Nullary branch selector callable.
        """
        if idx == len(pred_fn_pairs):
            return default if default is not None else lambda: None
        pred, fn = pred_fn_pairs[idx]
        return lambda: cond(pred, fn, _build_case(idx + 1))

    return _build_case(0)()


def switch_case(
    branch_index: Tensor,
    branch_fns: Mapping[int, Callable[[], OpValue]] | OpValue,
    default: OpValue = None,
) -> OpValue:
    """Select a specific function based on a dynamic index mapping.

    Args:
        branch_index (Tensor): Input `branch_index` argument (branch index).
        branch_fns (Mapping[int, Callable[[], OpValue]] | OpValue): Input `branch_fns` argument (branch fns).
        default (OpValue): Input `default` argument (default).

    Returns:
        OpValue: Output from selected branch.

    Raises:
        ValueError: If invalid inputs or unsupported runtime conditions trigger `ValueError`.
    """
    if not branch_fns or not isinstance(branch_fns, Mapping):
        if default is not None:
            return require_callable(default)()
        raise ValueError("switch_case requires at least one branch or a default")

    pred_fn_pairs: list[tuple[Tensor, Callable[[], OpValue]]] = []
    # Sort keys to ensure deterministic ordering (not strictly necessary but good practice)
    for key, raw_branch in sorted(branch_fns.items(), key=lambda kv: (describe_type_name(kv[0]), str(kv[0]))):
        key_tensor = Tensor(key, TensorConfig((), branch_index.dtype, branch_index.device))
        pred = ensure_tensor(equal(branch_index, key_tensor))

        def _make_branch(fn_ref: OpValue) -> Callable[[], OpValue]:
            """Bind `fn_ref` into a zero-argument branch callable.

            Args:
                fn_ref (OpValue): Branch callable object.

            Returns:
                Callable[[], OpValue]: Zero-argument branch callable.
            """
            return lambda: require_callable(fn_ref)()

        pred_fn_pairs.append((pred, _make_branch(raw_branch)))

    default_fn: Callable[[], OpValue] | None = (lambda: require_callable(default)()) if default is not None else None
    return case(pred_fn_pairs, default_fn)


@register_op("DebugInfs")
class DebugInfs(OpDef):
    """Operation definition for debugging infinite values in tensors."""

    op_name = "DebugInfs"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Compute the infer shape tensor operation.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return args[0] if args else ()


@register_op("DebugNans")
class DebugNans(OpDef):
    """Operation definition for debugging NaN values in tensors."""

    op_name = "DebugNans"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Compute the infer shape tensor operation.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return args[0] if args else ()


debug_infs = get_op("DebugInfs")()
debug_nans = get_op("DebugNans")()


@register_op("Switch")
class SwitchOp(OpDef):
    """Operation definition for a dynamic branching switch statement."""

    op_name = "Switch"

    def infer_shape(
        self,
        index: OpValue,
        branches: OpValue,
        *operands: OpValue,
        **kwargs: OpValue,
    ) -> OpValue:
        """Compute the infer shape tensor operation.

        Args:
            index (OpValue): Index.
            branches (OpValue): Branches.
            *operands (OpValue): Operands.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return ()


@register_op("Scan")
class ScanOp(OpDef):
    """Operation definition for performing iterative scan computations."""

    op_name = "Scan"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Compute the infer shape tensor operation.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return ()


@register_op("AssociativeScan")
class AssociativeScan(OpDef):
    """Operation definition for performing associative scan computations."""

    op_name = "AssociativeScan"

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Compute the infer shape tensor operation.

        Args:
            *args (OpValue): Positional args.
            **kwargs (OpValue): Keyword args.

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        return args[0] if args else ()


def associative_scan(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the associative scan tensor operation.

    Args:
        *args (OpValue): Positional args.
        **kwargs (OpValue): Keyword args.

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    from ml_switcheroo_compiler.core.config import config

    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        return execute_eager_backend_op(backend, "AssociativeScan", *args, **kwargs)

    from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

    shape = extract_shape(args[0]) if args else ()
    dtype = extract_dtype(args[0]) if args else "float32"
    return _emit_shape_node("AssociativeScan", list(args), kwargs, shape, dtype)


def scan_bind(f: OpValue, xs: OpValue, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Bind arguments to a scanning function prior to execution.

    Args:
        f (OpValue): The function to bind.
        xs (OpValue): The elements to scan over.
        *args (OpValue): Additional positional arguments.
        **kwargs (OpValue): Additional keyword arguments.

    Returns: Tensor: The bound function along with its inputs.
    """
    # Partial bind implementation for scan_bind
    return f, xs


__all__ = [
    "cond",
    "cond_eager",
    "cond_tracing",
    "while_loop",
    "while_loop_eager",
    "while_loop_tracing",
    "scan",
    "scan_eager",
    "scan_tracing",
    "map_fn",
    "pmap",
    "stop_gradient",
    "assert_value",
    "AssertOp",
    "fori_loop",
    "map",
    "vectorized_map",
    "switch",
    "custom_gradient",
    "case",
    "switch_case",
    "DebugInfs",
    "DebugNans",
    "debug_infs",
    "debug_nans",
    "SwitchOp",
    "ScanOp",
    "AssociativeScan",
    "associative_scan",
    "scan_bind",
]
