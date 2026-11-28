"""Pure Reader/dictionary-passing IR graph evaluator parameterized over CoreEagerTypeclass[TensorT]."""

from __future__ import annotations

import dataclasses
import functools
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    AttributeValue,
    Err,
    GraphCycleDiagnosticError,
    LogicalGraph,
    LogicalNode,
    NodeId,
    Ok,
    OpName,
    ProvenGraph,
    Result,
    Valid,
    is_non_bool_int,
    prove_acyclic_sorted,
)

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.typeclasses import (
    CoreEagerDictionary,
    CoreEagerTypeclass,
    CreationDictionary,
    ElementwiseBinaryDictionary,
    ElementwiseUnaryDictionary,
    LinearAlgebraDictionary,
    ReductionDictionary,
    TensorT,
    verify_core_eager_candidate,
)
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InterpreterEvalFault,
    IrUpstreamFault,
)

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.core.shape import OpValue
    from ml_switcheroo_compiler.core.tensor import Tensor
    from ml_switcheroo_compiler.interpreter.op_handlers import InterpreterBackend

TYPECLASS_CORE_OPS: frozenset[str] = frozenset(
    {
        "Zeros",
        "Ones",
        "Identity",
        "Abs",
        "Exp",
        "Log",
        "Sqrt",
        "Sin",
        "Cos",
        "Tanh",
        "Reshape",
        "Transpose",
        "Sum",
        "ReduceSum",
        "Mean",
        "ReduceMean",
        "Add",
        "Sub",
        "Subtract",
        "Mul",
        "Multiply",
        "Div",
        "Divide",
        "MatMul",
    }
)


@dataclasses.dataclass(frozen=True)
class EvalEnv(typing.Generic[TensorT]):
    """Explicit immutable Reader environment for typeclass-dispatched graph evaluation."""

    eager_dict: CoreEagerTypeclass[TensorT]
    inputs: Mapping[str, TensorT]


def _eval_fault(node: LogicalNode | None, reason: str) -> InterpreterEvalFault:
    """Construct a node-annotated ``InterpreterEvalFault``.

    Args:
        node (LogicalNode | None): Optional source IR node.
        reason (str): Diagnostic explanation.

    Returns:
        InterpreterEvalFault: Closed algebraic interpreter fault value.
    """
    if node is None:
        return InterpreterEvalFault(node_id=None, op_type=None, reason=reason)
    return InterpreterEvalFault(
        node_id=NodeId(node.id) if node.id else None,
        op_type=OpName(node.op_type) if node.op_type else None,
        reason=reason,
    )


def _parse_int_tuple_attr(val: AttributeValue) -> tuple[int, ...] | None:
    """Extract a concrete integer tuple from an ``AttributeValue`` when valid.

    Args:
        val (AttributeValue): Candidate IR attribute value.

    Returns:
        tuple[int, ...] | None: Concrete integer tuple, or ``None`` if not an integer sequence.
    """
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        if all(is_non_bool_int(item) for item in val):
            return tuple(int(item) for item in val if is_non_bool_int(item))
    return None


def _eval_creation_node(
    node: LogicalNode,
    reader_env: EvalEnv[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Evaluate a nullary creation or input node (``Input``, ``Constant``, ``Zeros``, ``Ones``).

    Args:
        node (LogicalNode): Target creation IR node.
        reader_env (EvalEnv[TensorT]): Immutable Reader environment holding inputs and ``eager_dict``.

    Returns:
        Result[CompilerDomainError, TensorT]: ``Ok(TensorT)`` or ``Err(CompilerDomainError)``.
    """
    eager_dict = reader_env.eager_dict
    inputs = reader_env.inputs
    if node.op_type == "Input":
        if node.id in inputs:
            return Ok(inputs[node.id])
        return Err(_eval_fault(node, f"Missing required input tensor for node {node.id!r}."))
    shape_tup = _parse_int_tuple_attr(node.attributes.get("shape")) or (1,)
    raw_dt = node.attributes.get("dtype")
    dt_str = raw_dt if isinstance(raw_dt, str) else None
    if node.op_type in ("Zeros", "Ones"):
        out_val = eager_dict.zeros(shape_tup, dt_str) if node.op_type == "Zeros" else eager_dict.ones(shape_tup, dt_str)
        return Ok(out_val)
    raw_val = node.attributes.get("value", 0.0)
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return Ok(eager_dict.array(float(raw_val), None))
    if isinstance(raw_val, Sequence) and not isinstance(raw_val, (str, bytes)):
        flat_vals = [float(v) for v in raw_val if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return Ok(eager_dict.array(flat_vals, None))
    return Err(_eval_fault(node, f"Unsupported Constant value attribute on node {node.id!r}: {raw_val!r}"))


def _eval_unary_node(
    node: LogicalNode,
    arg: TensorT,
    eager_dict: CoreEagerTypeclass[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Evaluate a unary, shape, or reduction ``LogicalNode`` against ``eager_dict``.

    Args:
        node (LogicalNode): Unary or reduction IR node.
        arg (TensorT): Evaluated input tensor operand.
        eager_dict (CoreEagerTypeclass[TensorT]): Parameterized eager typeclass witness.

    Returns:
        Result[CompilerDomainError, TensorT]: ``Ok(TensorT)`` or ``Err(CompilerDomainError)``.
    """
    unary_table: dict[str, Callable[[TensorT], TensorT]] = {
        "Identity": lambda x: x,
        "Abs": eager_dict.abs,
        "Exp": eager_dict.exp,
        "Log": eager_dict.log,
        "Sqrt": eager_dict.sqrt,
        "Sin": eager_dict.sin,
        "Cos": eager_dict.cos,
        "Tanh": eager_dict.tanh,
        "Neg": lambda x: eager_dict.multiply(x, eager_dict.array(-1.0, None)),
    }
    direct_fn = unary_table.get(node.op_type)
    if direct_fn is not None:
        return Ok(direct_fn(arg))
    if node.op_type == "Reshape":
        target_shape = _parse_int_tuple_attr(node.attributes.get("shape"))
        if target_shape is None:
            return Err(_eval_fault(node, f"Reshape node {node.id!r} requires concrete integer 'shape' attribute."))
        return Ok(eager_dict.reshape(arg, target_shape))
    if node.op_type == "Transpose":
        raw_perm = node.attributes.get("perm")
        perm = _parse_int_tuple_attr(raw_perm if raw_perm is not None else node.attributes.get("axes"))
        return Ok(eager_dict.transpose(arg, perm))
    if node.op_type in ("Sum", "ReduceSum", "Mean", "ReduceMean"):
        keepdims = bool(node.attributes.get("keepdims", False))
        raw_axis = node.attributes.get("axis")
        axis_arg: Sequence[int] | int | None = (
            int(raw_axis) if is_non_bool_int(raw_axis) else _parse_int_tuple_attr(raw_axis)
        )
        red_fn = eager_dict.sum if node.op_type in ("Sum", "ReduceSum") else eager_dict.mean
        return Ok(red_fn(arg, axis_arg, keepdims))
    return Err(_eval_fault(node, f"Unsupported unary operation {node.op_type!r} on node {node.id!r}."))


def _eval_binary_node(
    node: LogicalNode,
    lhs: TensorT,
    rhs: TensorT,
    eager_dict: CoreEagerTypeclass[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Evaluate a binary arithmetic or linear-algebra ``LogicalNode`` against ``eager_dict``.

    Args:
        node (LogicalNode): Binary IR node.
        lhs (TensorT): Evaluated left operand.
        rhs (TensorT): Evaluated right operand.
        eager_dict (CoreEagerTypeclass[TensorT]): Parameterized eager typeclass witness.

    Returns:
        Result[CompilerDomainError, TensorT]: ``Ok(TensorT)`` or ``Err(CompilerDomainError)``.
    """
    binary_table: dict[str, Callable[[TensorT, TensorT], TensorT]] = {
        "Add": eager_dict.add,
        "Sub": eager_dict.subtract,
        "Subtract": eager_dict.subtract,
        "Mul": eager_dict.multiply,
        "Multiply": eager_dict.multiply,
        "Div": eager_dict.divide,
        "Divide": eager_dict.divide,
        "MatMul": eager_dict.matmul,
    }
    fn = binary_table.get(node.op_type)
    if fn is None:
        return Err(_eval_fault(node, f"Unsupported binary operation {node.op_type!r} on node {node.id!r}."))
    return Ok(fn(lhs, rhs))


def eval_core_node_with_env(
    node: LogicalNode,
    resolved_args: Sequence[TensorT],
    reader_env: EvalEnv[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Evaluate a pre-resolved core ``LogicalNode`` against ``reader_env``'s ``CoreEagerTypeclass``.

    Args:
        node (LogicalNode): Target IR operation node.
        resolved_args (Sequence[TensorT]): Evaluated input operand values in positional order.
        reader_env (EvalEnv[TensorT]): Explicit Reader environment holding ``eager_dict`` and ``inputs``.

    Returns:
        Result[CompilerDomainError, TensorT]: ``Ok(TensorT)`` result or ``Err(CompilerDomainError)``.
    """
    if node.op_type in ("Input", "Constant", "Zeros", "Ones"):
        return _eval_creation_node(node, reader_env)
    if len(resolved_args) == 1:
        return _eval_unary_node(node, resolved_args[0], reader_env.eager_dict)
    if len(resolved_args) == 2:
        return _eval_binary_node(node, resolved_args[0], resolved_args[1], reader_env.eager_dict)
    return Err(
        _eval_fault(
            node,
            f"Unsupported operand arity {len(resolved_args)} for op {node.op_type!r} on node {node.id!r}.",
        )
    )


def _eval_single_node(
    node: LogicalNode,
    env: dict[str, TensorT],
    reader_env: EvalEnv[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Dispatch a single topologically ordered ``LogicalNode`` against ``env`` and ``reader_env``.

    Args:
        node (LogicalNode): Current node in topological execution order.
        env (dict[str, TensorT]): Materialized value environment for upstream node IDs.
        reader_env (EvalEnv[TensorT]): Immutable Reader environment holding inputs and ``eager_dict``.

    Returns:
        Result[CompilerDomainError, TensorT]: ``Ok(TensorT)`` result or ``Err(CompilerDomainError)``.
    """
    if node.op_type in ("Input", "Constant", "Zeros", "Ones"):
        return _eval_creation_node(node, reader_env)
    resolved_args: list[TensorT] = []
    for inp_name in node.inputs:
        if inp_name in env:
            resolved_args.append(env[inp_name])
        elif inp_name in reader_env.inputs:
            resolved_args.append(reader_env.inputs[inp_name])
        else:
            return Err(_eval_fault(node, f"Node {node.id!r} references unbound input {inp_name!r}."))
    return eval_core_node_with_env(node, resolved_args, reader_env)


def evaluate_graph_with_env(
    graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
    reader_env: EvalEnv[TensorT],
) -> Result[CompilerDomainError, dict[str, TensorT]]:
    """Evaluate ``graph`` in Reader style using an explicit ``EvalEnv[TensorT]``.

    Args:
        graph (LogicalGraph | ProvenGraph[AcyclicSortedPhase]): Graph or proven acyclic graph to evaluate.
        reader_env (EvalEnv[TensorT]): Explicit Reader environment holding ``eager_dict`` and ``inputs``.

    Returns:
        Result[CompilerDomainError, dict[str, TensorT]]: ``Ok`` output dictionary or ``Err(CompilerDomainError)``.
    """
    if isinstance(graph, ProvenGraph):
        proven_graph: ProvenGraph[AcyclicSortedPhase] = graph
    else:
        proven_res = prove_acyclic_sorted(graph)
        if isinstance(proven_res, Err):
            return Err(
                IrUpstreamFault(
                    GraphCycleDiagnosticError(
                        cycle_nodes=tuple(NodeId(nid) for nid in graph.nodes),
                        message=str(proven_res.error),
                    )
                )
            )
        proven_graph = proven_res.value
    env: dict[str, TensorT] = {}
    ordered = proven_graph.ordered_nodes
    for node in ordered:
        step_res = _eval_single_node(node, env, reader_env)
        if isinstance(step_res, Err):
            return step_res
        env[node.id] = step_res.value
    merged_scope: dict[str, TensorT] = {**reader_env.inputs, **env}
    raw_outputs = proven_graph.frozen_graph.outputs
    target_outputs = list(raw_outputs) if raw_outputs else [n.id for n in ordered[-1:]]
    out_map: dict[str, TensorT] = {}
    for out_name in target_outputs:
        if out_name not in merged_scope:
            return Err(_eval_fault(None, f"Declared graph output {out_name!r} was not produced during evaluation."))
        out_map[out_name] = merged_scope[out_name]
    return Ok(out_map)


def evaluate_graph_with_typeclass(
    graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
    inputs: Mapping[str, TensorT],
    eager_dict: CoreEagerTypeclass[TensorT],
) -> Result[CompilerDomainError, dict[str, TensorT]]:
    """Evaluate ``graph`` in Reader/dictionary-passing style using ``eager_dict`` without global state.

    Args:
        graph (LogicalGraph | ProvenGraph[AcyclicSortedPhase]): Computation graph to prove acyclic and evaluate.
        inputs (Mapping[str, TensorT]): Mapping from input names to concrete ``TensorT`` values.
        eager_dict (CoreEagerTypeclass[TensorT]): Explicit ``CoreEagerTypeclass`` witness dictionary.

    Returns:
        Result[CompilerDomainError, dict[str, TensorT]]:
            ``Ok`` output tensor dictionary or ``Err(CompilerDomainError)``.
    """
    return evaluate_graph_with_env(graph, EvalEnv(eager_dict=eager_dict, inputs=inputs))


@functools.lru_cache(maxsize=1)
def build_tensor_core_eager_dictionary() -> CoreEagerDictionary[Tensor]:
    """Lift the active backend's ``CoreEagerTypeclass`` functorially into ``CoreEagerDictionary[Tensor]``.

    Returns:
        CoreEagerDictionary[Tensor]: Frozen dictionary dispatching core ops over ``Tensor`` instances.
    """
    from ml_switcheroo_compiler.backends.registry import get_active_backend
    from ml_switcheroo_compiler.core._shape_protocols import DTypeHolderProtocol, ShapeProtocol
    from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
    from ml_switcheroo_compiler.interpreter.environment import as_eval_value

    def _active_tc() -> CoreEagerTypeclass[BackendOperand]:
        """Resolve the active backend's verified ``CoreEagerTypeclass`` witness.

        Returns:
            CoreEagerTypeclass[BackendOperand]: Active backend eager dictionary.

        Raises:
            RuntimeError: If the active backend does not expose a ``CoreEagerTypeclass`` dictionary.
        """
        resolved = resolve_backend_core_eager_dict(get_active_backend())
        if resolved is None:
            raise RuntimeError("Active backend does not expose a verified CoreEagerTypeclass dictionary.")
        return resolved

    def _wrap(buf: BackendOperand, fallback_dtype: str = "float32") -> Tensor:
        """Wrap a raw backend buffer or scalar into a ``Tensor``.

        Args:
            buf (BackendOperand): Raw backend array or scalar result.
            fallback_dtype (str): Fallback dtype string if buffer lacks ``.dtype``.

        Returns:
            Tensor: Wrapped compiler ``Tensor``.
        """
        shape_raw = buf.shape if isinstance(buf, ShapeProtocol) else ()
        shape_tup = tuple(d for d in shape_raw if is_non_bool_int(d)) if isinstance(shape_raw, (list, tuple)) else ()
        dt_val = str(buf.dtype) if isinstance(buf, DTypeHolderProtocol) else fallback_dtype
        return Tensor(as_eval_value(buf), TensorConfig(shape=shape_tup, dtype=dt_val, device="cpu"))

    def _unwrap(x: Tensor) -> BackendOperand:
        """Extract the raw backend array operand from ``x``.

        Args:
            x (Tensor): Input compiler ``Tensor``.

        Returns:
            BackendOperand: Underlying backend buffer.
        """
        return x.numpy()

    def _tensor_array(data: BackendOperand, dtype: str | None = None) -> Tensor:
        """Ingest ``data`` into a ``Tensor`` with optional ``dtype`` conversion.

        Args:
            data (BackendOperand): Input scalar, sequence, backend buffer, or ``Tensor``.
            dtype (str | None): Optional target dtype string.

        Returns:
            Tensor: Wrapped compiler ``Tensor``.
        """
        if isinstance(data, Tensor) and dtype is None:
            return data
        raw_arg: BackendOperand = _unwrap(data) if isinstance(data, Tensor) else data
        return _wrap(_active_tc().array(raw_arg, dtype), fallback_dtype=dtype or "float32")

    return CoreEagerDictionary[Tensor](
        creation=CreationDictionary[Tensor](
            zeros_fn=lambda shape, dt: _wrap(_active_tc().zeros(shape, dt), dt or "float32"),
            ones_fn=lambda shape, dt: _wrap(_active_tc().ones(shape, dt), dt or "float32"),
            array_fn=_tensor_array,
            asarray_fn=_tensor_array,
        ),
        unary=ElementwiseUnaryDictionary[Tensor](
            abs_fn=lambda x: _wrap(_active_tc().abs(_unwrap(x))),
            exp_fn=lambda x: _wrap(_active_tc().exp(_unwrap(x))),
            log_fn=lambda x: _wrap(_active_tc().log(_unwrap(x))),
            sqrt_fn=lambda x: _wrap(_active_tc().sqrt(_unwrap(x))),
            sin_fn=lambda x: _wrap(_active_tc().sin(_unwrap(x))),
            cos_fn=lambda x: _wrap(_active_tc().cos(_unwrap(x))),
            tanh_fn=lambda x: _wrap(_active_tc().tanh(_unwrap(x))),
        ),
        binary=ElementwiseBinaryDictionary[Tensor](
            add_fn=lambda a, b: _wrap(_active_tc().add(_unwrap(a), _unwrap(b))),
            subtract_fn=lambda a, b: _wrap(_active_tc().subtract(_unwrap(a), _unwrap(b))),
            multiply_fn=lambda a, b: _wrap(_active_tc().multiply(_unwrap(a), _unwrap(b))),
            divide_fn=lambda a, b: _wrap(_active_tc().divide(_unwrap(a), _unwrap(b))),
        ),
        linalg=LinearAlgebraDictionary[Tensor](
            matmul_fn=lambda a, b: _wrap(_active_tc().matmul(_unwrap(a), _unwrap(b))),
            reshape_fn=lambda x, shp: _wrap(_active_tc().reshape(_unwrap(x), shp)),
            transpose_fn=lambda x, axes: _wrap(_active_tc().transpose(_unwrap(x), axes)),
        ),
        reduction=ReductionDictionary[Tensor](
            sum_fn=lambda x, axis, kd: _wrap(_active_tc().sum(_unwrap(x), axis, kd)),
            mean_fn=lambda x, axis, kd: _wrap(_active_tc().mean(_unwrap(x), axis, kd)),
        ),
    )


def evaluate_tensor_graph(
    graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
    inputs: Mapping[str, Tensor],
) -> Result[CompilerDomainError, dict[str, Tensor]]:
    """Evaluate ``graph`` directly through ``CoreEagerDictionary[Tensor]`` and ``EvalEnv[Tensor]``.

    Args:
        graph (LogicalGraph | ProvenGraph[AcyclicSortedPhase]): Computation graph or proven graph.
        inputs (Mapping[str, Tensor]): Input ``Tensor`` bindings keyed by node ID.

    Returns:
        Result[CompilerDomainError, dict[str, Tensor]]: ``Ok`` output ``Tensor`` map or ``Err`` fault.
    """
    return evaluate_graph_with_env(
        graph,
        EvalEnv(eager_dict=build_tensor_core_eager_dictionary(), inputs=inputs),
    )


def resolve_backend_core_eager_dict(
    backend: InterpreterBackend | OpValue,
) -> CoreEagerTypeclass[BackendOperand] | None:
    """Extract a verified ``CoreEagerTypeclass`` dictionary from a ``BaseGenerator`` backend if available.

    Args:
        backend (InterpreterBackend | OpValue): Candidate backend class, generator instance, or custom test backend.

    Returns:
        CoreEagerTypeclass[InterpreterValue] | None: Verified eager typeclass dictionary or ``None``.
    """
    from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
    from ml_switcheroo_compiler.backends.protocols import StaticEagerBackendAdapter

    gen_cls: type[BaseGenerator] | None = None
    if isinstance(backend, type) and issubclass(backend, BaseGenerator):
        gen_cls = backend
    elif isinstance(backend, BaseGenerator):
        gen_cls = type(backend)
    if gen_cls is None:
        return None
    try:
        adapter = gen_cls.get_eager_adapter()
    except (ImportError, ModuleNotFoundError, NotImplementedError, RuntimeError, ValueError):
        return None
    if isinstance(adapter, StaticEagerBackendAdapter) and adapter.typeclass_dict is not None:
        checked = verify_core_eager_candidate(adapter.typeclass_dict, backend_name=adapter.backend_name)
        if isinstance(checked, Valid):
            return checked.value
    return None


__all__ = [
    "EvalEnv",
    "TYPECLASS_CORE_OPS",
    "build_tensor_core_eager_dictionary",
    "eval_core_node_with_env",
    "evaluate_graph_with_env",
    "evaluate_graph_with_typeclass",
    "evaluate_tensor_graph",
    "resolve_backend_core_eager_dict",
]
