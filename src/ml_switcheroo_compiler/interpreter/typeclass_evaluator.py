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


@typing.runtime_checkable
class _FlatListOperandProtocol(typing.Protocol):
    """Structural protocol for tensor operands exposing ``.to_flat_list()``."""

    def to_flat_list(self) -> list[int | float]:
        """Return flattened numeric values.

        Returns:
            list[int | float]: Flattened numeric values.
        """
        ...


@typing.runtime_checkable
class _ToListOperandProtocol(typing.Protocol):
    """Structural protocol for tensor operands exposing ``.tolist()``."""

    def tolist(self) -> AttributeValue:
        """Return Python scalar or nested list values.

        Returns:
            AttributeValue: Python scalar or nested list representation.
        """
        ...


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


def _flatten_nested_constant_sequence(
    raw_val: Sequence[AttributeValue],
) -> tuple[list[float], tuple[int, ...]] | None:
    """Recursively flatten a 1-D or multi-D numeric ``Constant`` sequence and infer its shape.

    Args:
        raw_val (Sequence[AttributeValue]): Candidate nested numeric sequence attribute.

    Returns:
        tuple[list[float], tuple[int, ...]] | None: ``(flat_floats, inferred_shape)`` or ``None`` on invalid leaves.
    """
    if len(raw_val) == 0:
        return ([], (0,))
    first = raw_val[0]
    if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
        return _flatten_multidim_constant_sequence(raw_val)
    if all(isinstance(elem, (int, float)) and not isinstance(elem, bool) for elem in raw_val):
        flat_1d = [float(elem) for elem in raw_val if isinstance(elem, (int, float)) and not isinstance(elem, bool)]
        return (flat_1d, (len(flat_1d),))
    return None


def _flatten_multidim_constant_sequence(
    raw_val: Sequence[AttributeValue],
) -> tuple[list[float], tuple[int, ...]] | None:
    """Flatten a 2-D or higher rectangular numeric sequence attribute.

    Args:
        raw_val (Sequence[AttributeValue]): Outer sequence whose elements are sub-sequences.

    Returns:
        tuple[list[float], tuple[int, ...]] | None: ``(flat_floats, inferred_shape)`` or ``None`` if jagged/invalid.
    """
    flat_acc: list[float] = []
    child_shape: tuple[int, ...] | None = None
    for item in raw_val:
        if not (isinstance(item, Sequence) and not isinstance(item, (str, bytes))):
            return None
        sub = _flatten_nested_constant_sequence(item)
        if sub is None:
            return None
        sub_vals, sub_shape = sub
        if child_shape is not None and child_shape != sub_shape:
            return None
        child_shape = sub_shape
        flat_acc.extend(sub_vals)
    return (flat_acc, (len(raw_val), *(child_shape or ())))


_OperandProbeT = typing.TypeVar("_OperandProbeT")


def _extract_int_tuple_from_operand(operand: _OperandProbeT) -> tuple[int, ...] | None:
    """Extract a 1-D integer tuple from an evaluated shape or axes tensor operand.

    Args:
        operand (_OperandProbeT): Evaluated tensor or sequence operand.

    Returns:
        tuple[int, ...] | None: Concrete integer tuple, or ``None`` when non-numeric.
    """
    if isinstance(operand, _FlatListOperandProtocol):
        return tuple(int(v) for v in operand.to_flat_list())
    if isinstance(operand, _ToListOperandProtocol):
        return _extract_int_tuple_from_operand(operand.tolist())
    if is_non_bool_int(operand):
        return (int(operand),)
    if isinstance(operand, float):
        return (int(operand),)
    if isinstance(operand, Sequence) and not isinstance(operand, (str, bytes)):
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in operand):
            return tuple(int(v) for v in operand if isinstance(v, (int, float)) and not isinstance(v, bool))
    return None


def _eval_constant_attr(
    node: LogicalNode,
    eager_dict: CoreEagerTypeclass[TensorT],
) -> Result[CompilerDomainError, TensorT]:
    """Evaluate a ``Constant`` node's ``value`` attribute into ``TensorT``.

    Args:
        node (LogicalNode): Constant IR node.
        eager_dict (CoreEagerTypeclass[TensorT]): Parameterized eager typeclass witness.

    Returns:
        Result[CompilerDomainError, TensorT]: ``Ok(TensorT)`` or ``Err(CompilerDomainError)``.
    """
    raw_val = node.attributes.get("value", 0.0)
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return Ok(eager_dict.array(float(raw_val), None))
    if isinstance(raw_val, Sequence) and not isinstance(raw_val, (str, bytes)):
        parsed_seq = _flatten_nested_constant_sequence(raw_val)
        if parsed_seq is None:
            return Err(_eval_fault(node, f"Unsupported Constant sequence value on node {node.id!r}: {raw_val!r}"))
        flat_vals, inferred_shape = parsed_seq
        meta_shape = _parse_int_tuple_attr(list(node.shape_metadata)) if node.shape_metadata else None
        target_shape = meta_shape if meta_shape is not None and len(meta_shape) > 0 else inferred_shape
        arr = eager_dict.array(flat_vals, None)
        return Ok(eager_dict.reshape(arr, target_shape) if len(target_shape) > 1 else arr)
    return Err(_eval_fault(node, f"Unsupported Constant value attribute on node {node.id!r}: {raw_val!r}"))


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
    if node.op_type in ("Zeros", "Ones"):
        shape_tup = _parse_int_tuple_attr(node.attributes.get("shape")) or (1,)
        raw_dt = node.attributes.get("dtype")
        dt_str = raw_dt if isinstance(raw_dt, str) else None
        out_val = eager_dict.zeros(shape_tup, dt_str) if node.op_type == "Zeros" else eager_dict.ones(shape_tup, dt_str)
        return Ok(out_val)
    return _eval_constant_attr(node, eager_dict)


def _eval_reduction_with_typeclass(
    node: LogicalNode,
    arg: TensorT,
    axis_tup: tuple[int, ...] | None,
    eager_dict: CoreEagerTypeclass[TensorT],
) -> TensorT:
    """Evaluate ``Sum``/``ReduceSum``/``Mean``/``ReduceMean`` against ``eager_dict``.

    Args:
        node (LogicalNode): Reduction IR node.
        arg (TensorT): Input operand tensor.
        axis_tup (tuple[int, ...] | None): Extracted integer axes tuple or ``None``.
        eager_dict (CoreEagerTypeclass[TensorT]): Parameterized eager typeclass witness.

    Returns:
        TensorT: Reduced tensor (or ``arg`` when ``noop_with_empty_axes`` applies).
    """
    if (axis_tup is None or len(axis_tup) == 0) and bool(node.attributes.get("noop_with_empty_axes", 0)):
        return arg
    axis_arg: Sequence[int] | int | None = (
        None if axis_tup is None or len(axis_tup) == 0 else (axis_tup[0] if len(axis_tup) == 1 else axis_tup)
    )
    keepdims = bool(node.attributes.get("keepdims", False))
    red_fn = eager_dict.sum if node.op_type in ("Sum", "ReduceSum") else eager_dict.mean
    return red_fn(arg, axis_arg, keepdims)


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
    if node.op_type in ("Transpose", "Permute"):
        raw_perm = node.attributes.get("perm")
        if raw_perm is None:
            raw_perm = node.attributes.get("axes", node.attributes.get("dims"))
        parsed_perm = _parse_int_tuple_attr(raw_perm)
        return Ok(eager_dict.transpose(arg, parsed_perm if parsed_perm else None))
    if node.op_type in ("Sum", "ReduceSum", "Mean", "ReduceMean"):
        raw_axis = node.attributes.get("axes", node.attributes.get("axis"))
        axis_tup = (int(raw_axis),) if is_non_bool_int(raw_axis) else _parse_int_tuple_attr(raw_axis)
        return Ok(_eval_reduction_with_typeclass(node, arg, axis_tup, eager_dict))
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
    if node.op_type == "Reshape":
        target_shape = _extract_int_tuple_from_operand(rhs) or _parse_int_tuple_attr(node.attributes.get("shape"))
        if target_shape is None:
            return Err(_eval_fault(node, f"Reshape node {node.id!r} requires concrete integer shape operand."))
        return Ok(eager_dict.reshape(lhs, target_shape))
    if node.op_type in ("Sum", "ReduceSum", "Mean", "ReduceMean"):
        axes_tup = _extract_int_tuple_from_operand(rhs)
        return Ok(_eval_reduction_with_typeclass(node, lhs, axes_tup, eager_dict))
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
        base_name = inp_name.split(":", 1)[0] if ":" in inp_name else inp_name
        if inp_name in env:
            resolved_args.append(env[inp_name])
        elif inp_name in reader_env.inputs:
            resolved_args.append(reader_env.inputs[inp_name])
        elif base_name in env:
            resolved_args.append(env[base_name])
        elif base_name in reader_env.inputs:
            resolved_args.append(reader_env.inputs[base_name])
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
        if len(node.outputs) == 1 and node.outputs[0] and node.outputs[0] != node.id:
            env[node.outputs[0]] = step_res.value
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
