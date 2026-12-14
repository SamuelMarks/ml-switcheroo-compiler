"""Route eager operations through Tier-1 ``ml-switcheroo-ir`` ``ProvenGraph[AcyclicAndSchemaPhase]`` witnesses."""

from __future__ import annotations

import contextlib
import dataclasses
import typing
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar

from ml_switcheroo_ir import (
    AcyclicAndSchemaPhase,
    AttributeValue,
    Err,
    LogicalGraph,
    LogicalNode,
    Ok,
    ProvenGraph,
    Valid,
    prove_acyclic_sorted,
    resolve_canonical_op_domain,
    upgrade_to_schema_valid,
)

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs
from ml_switcheroo_compiler.core.errors import InvariantViolationFault, describe_type_name, raise_compiler_boundary
from ml_switcheroo_compiler.core.shape import OpValue, VariadicCallableProtocol, is_backend_buffer
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue, _is_eval_shape_value, as_eval_value
from ml_switcheroo_compiler.interpreter.evaluator import _can_dispatch_via_typeclass, evaluate_graph
from ml_switcheroo_compiler.interpreter.op_handlers import InterpreterBackend
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import resolve_backend_core_eager_dict
from ml_switcheroo_compiler.ir.core import ensure_attr_val


@typing.runtime_checkable
class _EagerExecuteOpBackendProtocol(typing.Protocol):
    """Protocol for eager backends exposing ``execute_op`` over ``OpValue`` operands."""

    def execute_op(self, op_type: str, /, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Execute ``op_type`` eagerly on the target backend.

        Args:
            op_type (str): Operation name.
            *args (OpValue): Positional operands.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Evaluated backend payload.
        """
        ...


def _is_eager_exec_backend(
    backend: InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type,
) -> typing.TypeGuard[_EagerExecuteOpBackendProtocol]:
    """Return ``True`` when ``backend`` exposes ``execute_op``, including mock backends.

    Args:
        backend (InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type): Candidate backend class or
            instance.

    Returns:
        typing.TypeGuard[_EagerExecuteOpBackendProtocol]: ``True`` when ``execute_op`` is present.
    """
    found: bool = isinstance(backend, _EagerExecuteOpBackendProtocol)
    return found or is_mock_with_attrs(backend, "execute_op")


def _call_backend_execute_op(
    backend: InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type,
    op_name: str,
    args: tuple[OpValue, ...],
    kwargs: Mapping[str, OpValue],
) -> OpValue:
    """Invoke ``backend.execute_op`` with typed ``OpValue`` arguments and fail cleanly if unavailable.

    Args:
        backend (InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type): Target eager backend class or
            instance.
        op_name (str): Operation name.
        args (tuple[OpValue, ...]): Positional operands.
        kwargs (Mapping[str, OpValue]): Keyword arguments.

    Returns:
        OpValue: Evaluated backend output.
    """
    if not _is_eager_exec_backend(backend):
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem="interpreter.eager_ir",
                    invariant="execute_op_backend_required",
                    context=describe_type_name(backend),
                )
            )
        )
    return backend.execute_op(op_name, *args, **kwargs)


_DEFAULT_HISTORY_LIMIT: int = 64

_IN_EAGER_IR_EVAL: ContextVar[bool] = ContextVar("ml_switcheroo_in_eager_ir_eval", default=False)
_EAGER_IR_STEP_COUNT: ContextVar[int] = ContextVar("ml_switcheroo_eager_ir_step_count", default=0)
_EAGER_IR_HISTORY: ContextVar[tuple[ProvenGraph[AcyclicAndSchemaPhase], ...]] = ContextVar(
    "ml_switcheroo_eager_ir_history",
    default=(),
)
_EAGER_IR_MAX_HISTORY: ContextVar[int] = ContextVar(
    "ml_switcheroo_eager_ir_max_history",
    default=_DEFAULT_HISTORY_LIMIT,
)

_SPECIAL_GRAPH_OPS: frozenset[str] = frozenset(
    {
        "Input",
        "Output",
        "Identity",
        "Constant",
        "Slice",
        "GetItem",
        "IndexPut",
        "SetItem",
        "Checkpoint",
        "Meshgrid",
        "Vmap",
        "If",
        "Cond",
        "WhileLoop",
        "Loop",
        "Recompute",
    }
)

_TYPECLASS_DIRECT_UNARY_OPS: frozenset[str] = frozenset({"Abs", "Exp", "Log", "Sqrt", "Sin", "Cos", "Tanh"})
_TYPECLASS_DIRECT_BINARY_OPS: frozenset[str] = frozenset(
    {"Add", "Sub", "Subtract", "Mul", "Multiply", "Div", "Divide", "MatMul"}
)


def get_eager_ir_step_count() -> int:
    """Return the number of eager operations lowered through ``ml-switcheroo-ir`` in the active context.

    Returns:
        int: Count of recorded eager ``ProvenGraph[AcyclicAndSchemaPhase]`` evaluations.
    """
    return _EAGER_IR_STEP_COUNT.get()


def get_eager_ir_proven_graphs() -> tuple[ProvenGraph[AcyclicAndSchemaPhase], ...]:
    """Return the bounded ring buffer of recently minted eager ``ProvenGraph[AcyclicAndSchemaPhase]`` instances.

    Returns:
        tuple[ProvenGraph[AcyclicAndSchemaPhase], ...]: Ordered recent proven eager graphs (oldest to newest).
    """
    return _EAGER_IR_HISTORY.get()


def reset_eager_ir_telemetry() -> None:
    """Reset the active context's eager IR step counter and proven-graph ring buffer."""
    _EAGER_IR_STEP_COUNT.set(0)
    _EAGER_IR_HISTORY.set(())


def record_eager_proven_graph(proven: ProvenGraph[AcyclicAndSchemaPhase]) -> None:
    """Record a proven single-op eager graph in the active context's telemetry counter and ring buffer.

    Args:
        proven (ProvenGraph[AcyclicAndSchemaPhase]): Acyclic, schema-valid proven graph minted for an eager op.
    """
    _EAGER_IR_STEP_COUNT.set(_EAGER_IR_STEP_COUNT.get() + 1)
    max_hist = _EAGER_IR_MAX_HISTORY.get()
    if max_hist <= 0:
        return
    history = _EAGER_IR_HISTORY.get()
    updated = (*history, proven)
    if len(updated) > max_hist:
        updated = updated[-max_hist:]
    _EAGER_IR_HISTORY.set(updated)


@contextlib.contextmanager
def eager_ir_audit_scope(max_history: int = _DEFAULT_HISTORY_LIMIT) -> Iterator[None]:
    """Create an isolated ``ContextVar`` telemetry scope for auditing eager IR lowering.

    Args:
        max_history (int): Maximum number of recent ``ProvenGraph[AcyclicAndSchemaPhase]`` instances to retain.

    Yields:
        Iterator[None]: Isolated telemetry context restored on exit.
    """
    count_tok = _EAGER_IR_STEP_COUNT.set(0)
    hist_tok = _EAGER_IR_HISTORY.set(())
    limit_tok = _EAGER_IR_MAX_HISTORY.set(max_history)
    try:
        yield
    finally:
        _EAGER_IR_STEP_COUNT.reset(count_tok)
        _EAGER_IR_HISTORY.reset(hist_tok)
        _EAGER_IR_MAX_HISTORY.reset(limit_tok)


def _is_eval_compatible_value(val: OpValue) -> bool:
    """Return ``True`` when ``val`` can be narrowed cleanly by ``as_eval_value``.

    Args:
        val (OpValue): Candidate operand or result payload.

    Returns:
        bool: ``True`` if ``val`` is a scalar, string, ``None``, shape-bearing tensor/buffer, or nested sequence
            thereof.
    """
    if val is None or isinstance(val, (int, float, bool, complex, str)) or _is_eval_shape_value(val):
        return True
    if isinstance(val, (list, tuple)):
        return all(_is_eval_compatible_value(item) for item in val)
    return False


def _is_tensor_or_buffer(val: OpValue) -> bool:
    """Return ``True`` when ``val`` represents a tensor or backend array buffer rather than a scalar attribute.

    Args:
        val (OpValue): Candidate keyword argument value.

    Returns:
        bool: ``True`` if ``val`` is a ``Tensor``, backend buffer, or shape-bearing array object.
    """
    from ml_switcheroo_compiler.core.tensor import Tensor

    return isinstance(val, Tensor) or is_backend_buffer(val) or _is_eval_shape_value(val)


def _is_exact_primitive_attr(val: OpValue) -> bool:
    """Return ``True`` when ``val`` is an exact JSON-safe primitive or flat sequence of primitives.

    Args:
        val (OpValue): Candidate attribute value.

    Returns:
        bool: ``True`` when ``ensure_attr_val(val)`` preserves ``val`` without structural coercion.
    """
    if val is None or isinstance(val, (int, float, bool, str)):
        return True
    if isinstance(val, (list, tuple)):
        return all(_is_exact_primitive_attr(item) for item in val)
    return False


@dataclasses.dataclass(frozen=True)
class _PartitionedEagerCall:
    """Partitioned eager call inputs, IR attributes, and fast-path eligibility flags."""

    graph_inputs: list[str]
    node_inputs: list[str]
    inputs_map: dict[str, InterpreterValue]
    attributes: dict[str, AttributeValue]
    all_pos_as_inputs: bool
    all_kwargs_exact_attrs: bool


def _partition_eager_args(
    args: Sequence[OpValue],
    kwargs: Mapping[str, OpValue],
    *,
    tensors_only_for_pos: bool = False,
) -> _PartitionedEagerCall:
    """Partition positional and keyword arguments into ``in_0, in_1, ...`` inputs and ``AttributeValue`` attributes.

    Args:
        args (Sequence[OpValue]): Positional call operands.
        kwargs (Mapping[str, OpValue]): Keyword call attributes and optional tensor kwargs.
        tensors_only_for_pos (bool): When ``True``, only tensor/buffer positional arguments become ``Input`` nodes
            while scalar/string positional arguments become ``arg_<idx>`` IR attributes.

    Returns:
        _PartitionedEagerCall: Partitioned graph input bindings and IR attribute map.
    """
    graph_inputs: list[str] = []
    node_inputs: list[str] = []
    inputs_map: dict[str, InterpreterValue] = {}
    attributes: dict[str, AttributeValue] = {}
    all_pos_as_inputs = True
    all_kwargs_exact_attrs = True
    next_idx = 0

    for idx, arg in enumerate(args):
        as_input = _is_tensor_or_buffer(arg) if tensors_only_for_pos else _is_eval_compatible_value(arg)
        if as_input:
            in_id = f"in_{next_idx}"
            next_idx += 1
            graph_inputs.append(in_id)
            node_inputs.append(in_id)
            inputs_map[in_id] = as_eval_value(arg)
        else:
            all_pos_as_inputs = False
            attributes[f"arg_{idx}"] = ensure_attr_val(arg)

    for key, val in kwargs.items():
        if _is_tensor_or_buffer(val):
            all_kwargs_exact_attrs = False
            in_id = f"in_{next_idx}"
            next_idx += 1
            graph_inputs.append(in_id)
            inputs_map[in_id] = as_eval_value(val)
            attributes[str(key)] = in_id
        else:
            attributes[str(key)] = ensure_attr_val(val)
            if not _is_exact_primitive_attr(val):
                all_kwargs_exact_attrs = False

    return _PartitionedEagerCall(
        graph_inputs=graph_inputs,
        node_inputs=node_inputs,
        inputs_map=inputs_map,
        attributes=attributes,
        all_pos_as_inputs=all_pos_as_inputs,
        all_kwargs_exact_attrs=all_kwargs_exact_attrs,
    )


def _resolve_eager_domain_and_op(op_type: str) -> tuple[str, str]:
    """Resolve canonical ``(domain, op_type)`` via ``ml_switcheroo_ir.resolve_canonical_op_domain``.

    Args:
        op_type (str): Requested operation name or alias.

    Returns:
        tuple[str, str]: Resolved ``(domain, canonical_op_name)`` falling back to ``('ai.custom', op_type)``.
    """
    resolved = resolve_canonical_op_domain(op_type)
    if isinstance(resolved, Ok):
        return str(resolved.value[0]), str(resolved.value[1])
    return "ai.custom", op_type


def _try_mint_single_op_proven(
    op_name: str,
    domain: str,
    part: _PartitionedEagerCall,
) -> ProvenGraph[AcyclicAndSchemaPhase] | None:
    """Build a 1-node ``LogicalGraph(name='EagerStep')`` and mint ``ProvenGraph[AcyclicAndSchemaPhase]``.

    Args:
        op_name (str): Canonical operator mnemonic for ``op_0``.
        domain (str): Target dialect domain string.
        part (_PartitionedEagerCall): Partitioned inputs and JSON-safe IR attributes.

    Returns:
        ProvenGraph[AcyclicAndSchemaPhase] | None: Minted proof witness if schema validation passes, else ``None``.
    """
    node = LogicalNode(
        id="op_0",
        op_type=op_name,
        domain=domain,
        inputs=list(part.node_inputs),
        outputs=["op_0"],
        attributes=dict(part.attributes),
    )
    graph = LogicalGraph(
        name="EagerStep",
        nodes={"op_0": node},
        inputs=list(part.graph_inputs),
        outputs=["op_0"],
    )
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        return None
    schema_res = upgrade_to_schema_valid(acyclic_res.value)
    if isinstance(schema_res, Valid):
        return schema_res.value
    return None


def build_eager_proven_graph(
    op_type: str,
    args: Sequence[OpValue] = (),
    kwargs: Mapping[str, OpValue] | None = None,
) -> tuple[ProvenGraph[AcyclicAndSchemaPhase], dict[str, InterpreterValue], _PartitionedEagerCall]:
    """Construct and prove a single-op ``ProvenGraph[AcyclicAndSchemaPhase]`` for an eager invocation.

    Args:
        op_type (str): Requested operator name.
        args (Sequence[OpValue]): Positional operands.
        kwargs (Mapping[str, OpValue] | None): Optional keyword attributes or tensor kwargs.

    Returns:
        tuple[ProvenGraph[AcyclicAndSchemaPhase], dict[str, InterpreterValue], _PartitionedEagerCall]:
            Minted proven graph, runtime input bindings, and partitioning metadata.
    """
    kw_map: Mapping[str, OpValue] = kwargs if kwargs is not None else {}
    part = _partition_eager_args(args, kw_map, tensors_only_for_pos=False)
    domain, canonical_op = _resolve_eager_domain_and_op(op_type)
    proven = _try_mint_single_op_proven(canonical_op, domain, part)
    if proven is None:
        tensor_part = _partition_eager_args(args, kw_map, tensors_only_for_pos=True)
        proven = _try_mint_single_op_proven(canonical_op, domain, tensor_part)
        if proven is not None:
            part = tensor_part
    if proven is None:
        custom_op = canonical_op if canonical_op.startswith("eager.") else f"eager.{canonical_op}"
        proven = _try_mint_single_op_proven(custom_op, "ai.custom", part)
    if proven is None:
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem="interpreter.eager_ir",
                    invariant="single_op_proven_graph_required",
                    context=f"op={op_type!r}, canonical={canonical_op!r}",
                )
            )
        )
    return proven, part.inputs_map, part


def _is_direct_typeclass_eligible(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
    args: Sequence[OpValue],
    part: _PartitionedEagerCall,
    backend: InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type,
) -> bool:
    """Return ``True`` when ``proven`` can execute directly via ``CoreEagerTypeclass`` inside ``evaluate_graph``.

    Args:
        proven (ProvenGraph[AcyclicAndSchemaPhase]): Minted single-op proven graph.
        args (Sequence[OpValue]): Original positional arguments.
        part (_PartitionedEagerCall): Partitioning metadata.
        backend (InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type): Active execution backend.

    Returns:
        bool: ``True`` when ``evaluate_graph`` can dispatch ``proven`` directly on ``CoreEagerTypeclass``.
    """
    from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
    from ml_switcheroo_compiler.core.tensor import Tensor

    has_incompatible_arg = any(isinstance(a, Tensor) or is_mock_with_attrs(a, "shape") for a in args)
    if not part.all_pos_as_inputs or not part.all_kwargs_exact_attrs or has_incompatible_arg:
        return False
    if not (isinstance(backend, type) and issubclass(backend, BaseGenerator)):
        return False
    if resolve_backend_core_eager_dict(backend) is None:
        return False
    node = proven.ordered_nodes[0]
    if not _can_dispatch_via_typeclass(node) or bool(node.attributes):
        return False
    expected_arity = (
        1 if node.op_type in _TYPECLASS_DIRECT_UNARY_OPS else (2 if node.op_type in _TYPECLASS_DIRECT_BINARY_OPS else 0)
    )
    return expected_arity > 0 and len(node.inputs) == expected_arity


class _EagerRelayBackend:
    """Thin backend relay preserving exact eager arguments and return payloads inside ``evaluate_graph``."""

    def __init__(
        self,
        target_backend: InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type,
        orig_op_type: str,
        orig_args: tuple[OpValue, ...],
        orig_kwargs: dict[str, OpValue],
    ) -> None:
        """Initialize the relay backend for a single proven eager step.

        Args:
            target_backend (InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type): Underlying target
                backend to execute on.
            orig_op_type (str): Original caller operation name.
            orig_args (tuple[OpValue, ...]): Original positional operands.
            orig_kwargs (dict[str, OpValue]): Original keyword attributes.
        """
        self._target_backend = target_backend
        self._orig_op_type = orig_op_type
        self._orig_args = orig_args
        self._orig_kwargs = orig_kwargs
        self.raw_result: OpValue = None

    def execute_op(
        self,
        op_name: str,
        *args: InterpreterValue,
        **kwargs: AttributeValue,
    ) -> OpValue:
        """Relay proven-graph execution to the target backend while retaining arbitrary return payloads.

        Args:
            op_name (str): Canonical node op name provided by ``evaluate_graph``.
            *args (InterpreterValue): Positional values from the interpreter environment.
            **kwargs (AttributeValue): IR node attributes prepared by the interpreter.

        Returns:
            OpValue: Eval-compatible representation for the interpreter environment.
        """
        _ = (op_name, args, kwargs)
        res = _call_backend_execute_op(
            self._target_backend,
            self._orig_op_type,
            self._orig_args,
            self._orig_kwargs,
        )
        self.raw_result = res
        return res if _is_eval_compatible_value(res) else 0


class _SubmoduleRelayBackend:
    """Thin backend relay invoking a resolved submodule callable inside ``evaluate_graph``."""

    def __init__(
        self,
        invoker: VariadicCallableProtocol,
        orig_args: tuple[OpValue, ...],
        orig_kwargs: dict[str, OpValue],
    ) -> None:
        """Initialize the submodule relay backend.

        Args:
            invoker (VariadicCallableProtocol): Resolved backend submodule callable.
            orig_args (tuple[OpValue, ...]): Original positional operands.
            orig_kwargs (dict[str, OpValue]): Original keyword attributes.
        """
        self._invoker = invoker
        self._orig_args = orig_args
        self._orig_kwargs = orig_kwargs
        self.raw_result: OpValue = None

    def execute_op(
        self,
        op_name: str,
        *args: InterpreterValue,
        **kwargs: AttributeValue,
    ) -> OpValue:
        """Invoke the resolved submodule function when dispatched by ``evaluate_graph``.

        Args:
            op_name (str): Canonical node op name provided by ``evaluate_graph``.
            *args (InterpreterValue): Positional values from the interpreter environment.
            **kwargs (AttributeValue): IR node attributes prepared by the interpreter.

        Returns:
            OpValue: Eval-compatible representation for the interpreter environment.
        """
        _ = (op_name, args, kwargs)
        res = self._invoker(*self._orig_args, **self._orig_kwargs)
        self.raw_result = res
        return res if _is_eval_compatible_value(res) else 0


def evaluate_eager_op_ir(
    op_type: str,
    args: Sequence[OpValue] = (),
    kwargs: Mapping[str, OpValue] | None = None,
    backend: InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type | None = None,
) -> OpValue:
    """Lower an eager op through a ``ProvenGraph[AcyclicAndSchemaPhase]`` and evaluate via ``evaluate_graph``.

    Args:
        op_type (str): Canonical or alias operation identifier.
        args (Sequence[OpValue]): Positional operands.
        kwargs (Mapping[str, OpValue] | None): Optional keyword arguments and attributes.
        backend (InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type | None): Optional explicit
            backend; defaults to ``get_active_backend()``.

    Returns:
        OpValue: Evaluated backend array, tensor, scalar, or tuple payload.
    """
    active_backend: InterpreterBackend | _EagerExecuteOpBackendProtocol | OpValue | type = (
        backend if backend is not None else get_active_backend()
    )
    kw_dict: dict[str, OpValue] = dict(kwargs) if kwargs is not None else {}
    args_tuple = tuple(args)

    if _IN_EAGER_IR_EVAL.get():
        return _call_backend_execute_op(active_backend, op_type, args_tuple, kw_dict)

    proven, inputs_map, part = build_eager_proven_graph(op_type, args_tuple, kw_dict)
    record_eager_proven_graph(proven)

    guard_tok = _IN_EAGER_IR_EVAL.set(True)
    try:
        node_op = proven.ordered_nodes[0].op_type
        if isinstance(active_backend, type) and _is_direct_typeclass_eligible(proven, args_tuple, part, active_backend):
            return evaluate_graph(proven, inputs_map, backend=active_backend)["op_0"]
        if node_op in _SPECIAL_GRAPH_OPS:
            return _call_backend_execute_op(active_backend, op_type, args_tuple, kw_dict)
        relay = _EagerRelayBackend(active_backend, op_type, args_tuple, kw_dict)
        evaluate_graph(proven, inputs_map, backend=relay)
        return relay.raw_result
    finally:
        _IN_EAGER_IR_EVAL.reset(guard_tok)


def evaluate_eager_submodule_ir(
    module_name: str,
    func_name: str,
    args: Sequence[OpValue],
    kwargs: Mapping[str, OpValue],
    invoker: VariadicCallableProtocol,
) -> OpValue:
    """Lower a submodule eager op via ``ProvenGraph[AcyclicAndSchemaPhase]`` and run ``evaluate_graph``.

    Args:
        module_name (str): Target backend submodule name (e.g. ``'linalg'``).
        func_name (str): Target operation name inside ``module_name``.
        args (Sequence[OpValue]): Positional operands.
        kwargs (Mapping[str, OpValue]): Keyword attributes.
        invoker (VariadicCallableProtocol): Resolved callable from the active backend submodule.

    Returns:
        OpValue: Evaluated output returned by ``invoker``.
    """
    kw_dict: dict[str, OpValue] = dict(kwargs)
    args_tuple = tuple(args)

    if _IN_EAGER_IR_EVAL.get():
        return invoker(*args_tuple, **kw_dict)

    op_label = f"{module_name}.{func_name}"
    proven, inputs_map, _ = build_eager_proven_graph(op_label, args_tuple, kw_dict)
    record_eager_proven_graph(proven)

    guard_tok = _IN_EAGER_IR_EVAL.set(True)
    try:
        relay = _SubmoduleRelayBackend(invoker, args_tuple, kw_dict)
        evaluate_graph(proven, inputs_map, backend=relay)
        return relay.raw_result
    finally:
        _IN_EAGER_IR_EVAL.reset(guard_tok)


__all__ = [
    "build_eager_proven_graph",
    "eager_ir_audit_scope",
    "evaluate_eager_op_ir",
    "evaluate_eager_submodule_ir",
    "get_eager_ir_proven_graphs",
    "get_eager_ir_step_count",
    "record_eager_proven_graph",
    "reset_eager_ir_telemetry",
]
