"""IR graph evaluator dispatching operations against the active backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    AttributeValue,
    LogicalGraph,
    LogicalNode,
    Ok,
    ProvenGraph,
    is_non_bool_int,
)

from ml_switcheroo_compiler.backends.eager_registry import EagerTensorProtocol
from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.errors import raise_compiler_boundary
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.utils.graph_utils import topological_sort
from ml_switcheroo_compiler.interpreter._onnx_op_handlers import (
    bind_node_result,
    resolve_op_target_name,
    try_dispatch_specialized_onnx_op,
)
from ml_switcheroo_compiler.interpreter.environment import Environment, InterpreterValue, as_eval_value
from ml_switcheroo_compiler.interpreter.op_handlers import (
    InterpreterBackend,
    SubgraphCandidate,
    _eval_truthy,
    _extract_subgraph_nodes,
    _get_op_alias,
    _handle_checkpoint,
    _handle_getitem,
    _handle_index_put,
    _handle_meshgrid,
    _handle_slice,
    _has_eval_shape,
    _has_execute_op,
    _has_named_subgraph_id,
    _has_subgraph_inputs,
    _has_subgraph_outputs,
    _prepare_node_kwargs,
)
from ml_switcheroo_compiler.interpreter.slice_parser import (
    _eval_to_int,
    _parse_constant,
    _parse_list,
    _parse_name,
    _parse_slice_call,
    _parse_slice_node,
    _parse_slice_string,
    _parse_tuple,
    _parse_unary,
)
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
    TYPECLASS_CORE_OPS,
    EvalEnv,
    eval_core_node_with_env,
    resolve_backend_core_eager_dict,
)

TensorLike = EagerTensorProtocol
IndexableArray = TensorLike

_ALLOWED_CORE_NODE_ATTRS: dict[str, frozenset[str]] = {
    "Zeros": frozenset({"shape", "dtype"}),
    "Ones": frozenset({"shape", "dtype"}),
    "Identity": frozenset(),
    "Abs": frozenset(),
    "Exp": frozenset(),
    "Log": frozenset(),
    "Sqrt": frozenset(),
    "Sin": frozenset(),
    "Cos": frozenset(),
    "Tanh": frozenset(),
    "Cast": frozenset({"to", "dtype"}),
    "Reshape": frozenset({"shape"}),
    "Transpose": frozenset({"perm", "axes", "dims"}),
    "Permute": frozenset({"perm", "axes", "dims"}),
    "Squeeze": frozenset({"axis", "axes", "noop_with_empty_axes"}),
    "Unsqueeze": frozenset({"axis", "axes", "noop_with_empty_axes"}),
    "Sum": frozenset({"axis", "axes", "keepdims", "noop_with_empty_axes"}),
    "ReduceSum": frozenset({"axis", "axes", "keepdims", "noop_with_empty_axes"}),
    "Mean": frozenset({"axis", "axes", "keepdims", "noop_with_empty_axes"}),
    "ReduceMean": frozenset({"axis", "axes", "keepdims", "noop_with_empty_axes"}),
    "ReduceMax": frozenset({"axis", "axes", "keepdims", "noop_with_empty_axes"}),
    "ReduceMin": frozenset({"axis", "axes", "keepdims", "noop_with_empty_axes"}),
    "ReduceProd": frozenset({"axis", "axes", "keepdims", "noop_with_empty_axes"}),
    "Add": frozenset(),
    "Sub": frozenset(),
    "Subtract": frozenset(),
    "Mul": frozenset(),
    "Multiply": frozenset(),
    "Div": frozenset(),
    "Divide": frozenset(),
    "MatMul": frozenset(),
}


def _resolve_env_input(env: Environment, inp: str) -> InterpreterValue:
    """Resolve ``inp`` from ``env``, stripping any ``:port`` suffix when needed.

    Args:
        env (Environment): Active interpreter environment.
        inp (str): SSA input reference (optionally ``node_id:port``).

    Returns:
        InterpreterValue: Resolved value from ``env``.
    """
    if inp in env:
        return env.get(inp)
    if ":" in inp:
        base = inp.split(":", 1)[0]
        if base in env:
            return env.get(base)
    return env.get(inp)


def _can_dispatch_via_typeclass(node: LogicalNode) -> bool:
    """Return True when ``node`` has an exact ``CoreEagerTypeclass`` signature without extra kwargs.

    Args:
        node (LogicalNode): Candidate IR node.

    Returns:
        bool: True if ``node`` maps 1-to-1 onto ``CoreEagerTypeclass`` without specialized attributes.
    """
    if node.op_type not in TYPECLASS_CORE_OPS:
        return False
    allowed = _ALLOWED_CORE_NODE_ATTRS.get(node.op_type, frozenset())
    meaningful_keys = {k for k in node.attributes if not k.startswith("_") and k != "var_name"}
    return meaningful_keys <= allowed


def evaluate_graph(
    graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
    inputs: Mapping[str, InterpreterValue | OpValue],
    backend: InterpreterBackend | None = None,
    reader_env: EvalEnv[BackendOperand] | None = None,
) -> dict[str, InterpreterValue]:
    """Execute a logical computation graph using Reader/typeclass-backed eager evaluation.

    Args:
        graph (LogicalGraph | ProvenGraph[AcyclicSortedPhase]): The directed acyclic graph or proven graph.
        inputs (Mapping[str, InterpreterValue | OpValue]): Mapping of input node IDs to concrete tensor or scalar
            values.
        backend (InterpreterBackend | None): The compute backend generator or protocol to dispatch ops to. Defaults to
            the active backend.
        reader_env (EvalEnv[BackendOperand] | None): Optional explicit Reader environment holding a
            ``CoreEagerTypeclass`` dictionary and input bindings.

    Returns:
        dict[str, InterpreterValue]: Dictionary mapping output node IDs to their computed tensor or scalar results.

    Raises:
        RuntimeError: If an output node was never evaluated during the graph execution.
    """
    raw_graph = graph.graph if isinstance(graph, ProvenGraph) else graph
    initial_env: dict[str, InterpreterValue] = {
        str(k): as_eval_value(v) for k, v in (raw_graph.initializers or {}).items()
    }
    for key, raw_val in inputs.items():
        initial_env[key] = as_eval_value(raw_val)
    env = Environment(initial_env)
    sorted_nodes = list(graph.ordered_nodes) if isinstance(graph, ProvenGraph) else topological_sort(raw_graph)
    active_backend: InterpreterBackend = backend if backend is not None else get_active_backend()
    explicit_env = reader_env is not None
    active_reader_env: EvalEnv[BackendOperand] | None = reader_env
    if active_reader_env is None:
        resolved_tc = resolve_backend_core_eager_dict(active_backend)
        if resolved_tc is not None:
            operand_inputs: dict[str, BackendOperand] = dict(initial_env)
            active_reader_env = EvalEnv(eager_dict=resolved_tc, inputs=operand_inputs)

    for node in sorted_nodes:
        _evaluate_node(
            node,
            env,
            active_backend,
            reader_env=active_reader_env,
            strict_reader_env=explicit_env,
        )

    outputs: dict[str, InterpreterValue] = {}
    for out_id in raw_graph.outputs:
        base_out = out_id.split(":", 1)[0] if ":" in out_id else out_id
        if out_id in env:
            outputs[out_id] = env.get(out_id)
        elif base_out in env:
            outputs[out_id] = env.get(base_out)
        else:
            msg = f"Output node '{out_id}' was never evaluated."
            raise RuntimeError(msg)
    return outputs


def _dispatch_builtin_indexing_or_ctrl(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    target_op: str,
    in_vals: Sequence[InterpreterValue],
    kwargs: dict[str, AttributeValue],
) -> bool:
    """Dispatch indexing, checkpoint, or meshgrid operations if ``target_op`` matches.

    Args:
        node (LogicalNode): The IR node.
        env (Environment): The current local variable environment.
        backend (InterpreterBackend): The active compute backend.
        target_op (str): Standardized target operation name.
        in_vals (Sequence[InterpreterValue]): Evaluated positional inputs.
        kwargs (dict[str, AttributeValue]): Prepared keyword arguments.

    Returns:
        bool: ``True`` if handled, else ``False``.
    """
    handled = True
    if target_op == "Slice":
        _handle_slice(node, env, backend, in_vals, kwargs)
    elif target_op == "GetItem":
        _handle_getitem(node, env, backend, in_vals, kwargs)
    elif target_op in ("IndexPut", "SetItem"):
        _handle_index_put(node, env, backend, in_vals, kwargs)
    elif target_op == "Checkpoint":
        _handle_checkpoint(node, env, in_vals)
    elif target_op == "Meshgrid":
        _handle_meshgrid(node, env, backend, in_vals, kwargs)
    else:
        handled = False
    if handled and node.id in env:
        bind_node_result(node, env, env.get(node.id))
    return handled


def _dispatch_op(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    target_op: str,
    in_vals: Sequence[InterpreterValue],
    kwargs: dict[str, AttributeValue],
) -> None:
    """Dispatch the execution of an operation to the appropriate handler.

    Args:
        node (LogicalNode): The IR node.
        env (Environment): The current local variable environment.
        backend (InterpreterBackend): The active compute backend.
        target_op (str): The name of the target operation.
        in_vals (Sequence[InterpreterValue]): Sequence of evaluated input values.
        kwargs (dict[str, AttributeValue]): Keyword arguments for the operation.
    """
    if _dispatch_builtin_indexing_or_ctrl(node, env, backend, target_op, in_vals, kwargs):
        return
    if try_dispatch_specialized_onnx_op(node, env, backend, target_op, in_vals, kwargs):
        return
    from ml_switcheroo_compiler.interpreter.op_handlers import _invoke_backend_execute_op

    call_in_vals: list[InterpreterValue] = list(in_vals)
    call_kwargs: dict[str, AttributeValue] = dict(kwargs)
    if target_op == "Split" and len(call_in_vals) == 1:
        split_spec = call_kwargs.pop("num_outputs", call_kwargs.pop("split_size_or_sections", None))
        call_kwargs.pop("split_size_or_sections", None)
        if split_spec is not None:
            call_in_vals.append(as_eval_value(split_spec))
    result = _invoke_backend_execute_op(backend, target_op, *call_in_vals, **call_kwargs)
    bind_node_result(node, env, as_eval_value(result))
    if len(node.outputs) > 1 and isinstance(result, (list, tuple)) and len(result) == len(node.outputs):
        for out_id, out_val in zip(node.outputs, result):
            env.set(out_id, as_eval_value(out_val))


def _evaluate_if_node(node: LogicalNode, env: Environment, backend: InterpreterBackend) -> None:
    """Evaluate a conditional (`If` / `Cond`) node by dispatching the selected branch subgraph.

    Args:
        node (LogicalNode): Conditional IR node.
        env (Environment): Active variable environment.
        backend (InterpreterBackend): Active compute backend.
    """
    cond_val = env.get(node.inputs[0])
    is_true = _eval_truthy(cond_val)
    branch: SubgraphCandidate = (
        node.subgraphs.get("then_branch" if is_true else "else_branch")
        or node.attributes.get("then_branch" if is_true else "else_branch")
        or node.subgraphs.get("true_branch" if is_true else "false_branch")
        or node.attributes.get("true_branch" if is_true else "false_branch")
    )
    if branch is not None:
        nodes = _extract_subgraph_nodes(branch)
        for sub_node in nodes:
            _evaluate_node(sub_node, env, backend)
        if _has_subgraph_outputs(branch) and branch.outputs:
            if isinstance(branch.outputs, list):
                env.set(node.id, env.get(branch.outputs[0]))
            else:
                env.set(node.id, env.get(branch.outputs))
        else:
            last_node = nodes[-1]
            env.set(node.id, env.get(last_node.id))


def _evaluate_loop_node(node: LogicalNode, env: Environment, backend: InterpreterBackend) -> None:
    """Evaluate a `WhileLoop` / `Loop` node until its condition subgraph evaluates to False.

    Args:
        node (LogicalNode): Loop IR node.
        env (Environment): Active variable environment.
        backend (InterpreterBackend): Active compute backend.
    """
    cond_graph: SubgraphCandidate = node.subgraphs.get("cond") or node.attributes.get("cond")
    body_graph: SubgraphCandidate = node.subgraphs.get("body") or node.attributes.get("body")
    curr_val = env.get(node.inputs[0])
    while True:
        cond_nodes = _extract_subgraph_nodes(cond_graph)
        cond_input_id = cond_nodes[0].id
        env.set(cond_input_id, curr_val)
        for sub_node in cond_nodes:
            if sub_node.id != cond_input_id:
                _evaluate_node(sub_node, env, backend)
        cond_outs = cond_graph.outputs if _has_subgraph_outputs(cond_graph) else []
        cond_out_id = cond_outs[0] if isinstance(cond_outs, list) else str(cond_outs)
        cond_res = env.get(cond_out_id)
        if not _eval_truthy(cond_res):
            break
        body_nodes = _extract_subgraph_nodes(body_graph)
        body_input_id = body_nodes[0].id
        env.set(body_input_id, curr_val)
        for sub_node in body_nodes:
            if sub_node.id != body_input_id:
                _evaluate_node(sub_node, env, backend)
        body_outs = body_graph.outputs if _has_subgraph_outputs(body_graph) else []
        body_out_id = body_outs[0] if isinstance(body_outs, list) else str(body_outs)
        curr_val = env.get(body_out_id)
    env.set(node.id, curr_val)


def _evaluate_identity_node(node: LogicalNode, env: Environment, backend: InterpreterBackend) -> None:
    """Evaluate an `Identity` logical node and update the environment.

    Args:
        node (LogicalNode): The Identity node to evaluate.
        env (Environment): The local variable environment.
        backend (InterpreterBackend): The active compute backend.
    """
    in_vals = [_resolve_env_input(env, inp) for inp in node.inputs if inp]
    val: InterpreterValue = in_vals[0] if in_vals else None
    raw_backend: OpValue | InterpreterBackend = backend
    if _has_execute_op(raw_backend):
        try:
            val = as_eval_value(raw_backend.execute_op("Identity", *in_vals))
        except (AttributeError, KeyError, NotImplementedError, RuntimeError, TypeError, ValueError):
            val = in_vals[0] if in_vals else None
    bind_node_result(node, env, val)


def _evaluate_vmap_node(node: LogicalNode, env: Environment, backend: InterpreterBackend) -> None:
    """Evaluate a `Vmap` logical node by vectorizing and executing its body graph.

    Args:
        node (LogicalNode): The Vmap node to evaluate.
        env (Environment): The local variable environment.
        backend (InterpreterBackend): The active compute backend.
    """
    raw_bg: SubgraphCandidate = node.attributes.get("body")
    in_axes = node.attributes.get("in_axes", 0)
    out_axes = node.attributes.get("out_axes", 0)

    in_vals = [env.get(inp) for inp in node.inputs if inp]
    first_val = in_vals[0] if in_vals else None
    axis = (
        in_axes
        if isinstance(in_axes, int)
        else (int(in_axes[0]) if isinstance(in_axes, (list, tuple)) and in_axes and isinstance(in_axes[0], int) else 0)
    )
    batch_size = (
        _eval_to_int(first_val.shape[axis], 1) if _has_eval_shape(first_val) and axis < len(first_val.shape) else 1
    )

    from ml_switcheroo_ir import IRGraph

    body_graph: IRGraph
    if isinstance(raw_bg, IRGraph):
        body_graph = raw_bg
    else:
        bg_name = raw_bg.id if _has_named_subgraph_id(raw_bg) else "body"
        b_graph = IRGraph(name=bg_name)
        b_graph.inputs = list(raw_bg.inputs) if _has_subgraph_inputs(raw_bg) else []
        raw_outs: list[str] | str = raw_bg.outputs if _has_subgraph_outputs(raw_bg) else []
        b_graph.outputs = list(raw_outs) if isinstance(raw_outs, list) else [str(raw_outs)]
        b_nodes = _extract_subgraph_nodes(raw_bg)
        for n in b_nodes:
            b_graph.nodes[n.id] = n
        body_graph = b_graph

    from ml_switcheroo_compiler.transforms.passes.vectorization import vectorization_pass, vectorize_graph

    norm_in_axes: int | tuple[int | None, ...] = (
        in_axes
        if isinstance(in_axes, int)
        else tuple(int(x) if isinstance(x, int) else None for x in in_axes)
        if isinstance(in_axes, (list, tuple))
        else 0
    )
    norm_out_axes: int | tuple[int, ...] = (
        out_axes
        if isinstance(out_axes, int)
        else tuple(int(x) for x in out_axes if isinstance(x, int))
        if isinstance(out_axes, (list, tuple))
        else 0
    )
    v_body = vectorize_graph(body_graph, in_axes=norm_in_axes, batch_size=batch_size, out_axes=norm_out_axes)
    v_body = vectorization_pass(v_body)

    body_input_map: dict[str, InterpreterValue] = dict(zip(v_body.inputs, in_vals))
    body_env_map = evaluate_graph(v_body, body_input_map, backend=backend)
    env.set(node.id, body_env_map[v_body.outputs[0]])


def _evaluate_recompute_node(node: LogicalNode, env: Environment, backend: InterpreterBackend) -> None:
    """Evaluate a `Recompute` logical node by dispatching its original operation.

    Args:
        node (LogicalNode): The Recompute node to evaluate.
        env (Environment): The local variable environment.
        backend (InterpreterBackend): The active compute backend.
    """
    in_vals = [env.get(inp) for inp in node.inputs]
    orig_op = str(node.attributes.get("original_op", node.op_type))
    target_op = _get_op_alias(orig_op)
    raw_orig_attrs = node.attributes.get("original_attrs", {})
    orig_attrs: dict[str, AttributeValue] = dict(raw_orig_attrs) if isinstance(raw_orig_attrs, dict) else {}
    resolved_node = LogicalNode(id=node.id, op_type=target_op, inputs=node.inputs, attributes=orig_attrs)
    kwargs = _prepare_node_kwargs(resolved_node, target_op)
    _dispatch_op(resolved_node, env, backend, target_op, in_vals, kwargs)


def _evaluate_constant_node(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    reader_env: EvalEnv[BackendOperand] | None,
    strict_reader_env: bool,
) -> None:
    """Evaluate a ``Constant`` node via ``reader_env`` (when strict) or active backend ``array``.

    Args:
        node (LogicalNode): Target Constant node.
        env (Environment): Active evaluation environment.
        backend (InterpreterBackend): Active compute backend.
        reader_env (EvalEnv[BackendOperand] | None): Optional Reader environment.
        strict_reader_env (bool): Whether explicit ``reader_env`` mode is active.
    """
    if reader_env is not None and strict_reader_env:
        const_res = eval_core_node_with_env(node, (), reader_env)
        bind_node_result(node, env, as_eval_value(raise_compiler_boundary(const_res)))
        return
    from ml_switcheroo_compiler.interpreter.op_handlers import _invoke_backend_array, _invoke_backend_execute_op

    const_val = node.attributes["value"]
    arr_val = as_eval_value(_invoke_backend_array(backend, const_val))
    if isinstance(const_val, (list, tuple)) and node.shape_metadata and _has_eval_shape(arr_val):
        meta_dims = tuple(int(d) for d in node.shape_metadata if is_non_bool_int(d))
        if len(meta_dims) == len(node.shape_metadata) and tuple(arr_val.shape) != meta_dims:
            try:
                arr_val = as_eval_value(_invoke_backend_execute_op(backend, "Reshape", arr_val, newshape=meta_dims))
            except (AttributeError, KeyError, NotImplementedError, RuntimeError, TypeError, ValueError):
                pass
    bind_node_result(node, env, arr_val)


def _evaluate_standard_op_node(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    reader_env: EvalEnv[BackendOperand] | None,
    strict_reader_env: bool,
) -> None:
    """Evaluate a standard operation node via ``CoreEagerTypeclass`` first, falling back to ``_dispatch_op``.

    Args:
        node (LogicalNode): Target operation node.
        env (Environment): Active evaluation environment.
        backend (InterpreterBackend): Active compute backend.
        reader_env (EvalEnv[BackendOperand] | None): Optional Reader environment.
        strict_reader_env (bool): Whether explicit ``reader_env`` mode is active.
    """
    in_vals = [_resolve_env_input(env, inp) for inp in node.inputs]
    if reader_env is not None and _can_dispatch_via_typeclass(node):
        operand_args: list[BackendOperand] = list(in_vals)
        tc_res = eval_core_node_with_env(node, operand_args, reader_env)
        if isinstance(tc_res, Ok):
            bind_node_result(node, env, as_eval_value(tc_res.value))
            return
        if strict_reader_env:
            raise_compiler_boundary(tc_res)
    target_op = resolve_op_target_name(node.op_type, len(in_vals))
    kwargs = _prepare_node_kwargs(node, target_op)
    _dispatch_op(node, env, backend, target_op, in_vals, kwargs)


def _evaluate_node(
    node: LogicalNode,
    env: Environment,
    backend: InterpreterBackend,
    reader_env: EvalEnv[BackendOperand] | None = None,
    strict_reader_env: bool = False,
) -> None:
    """Execute a single logical node and update the local environment with its result.

    Args:
        node (LogicalNode): The graph node to evaluate.
        env (Environment): The local variable environment acting as memory for the execution.
        backend (InterpreterBackend): The underlying backend engine to dispatch computation to.
        reader_env (EvalEnv[BackendOperand] | None): Optional Reader environment with ``CoreEagerTypeclass``.
        strict_reader_env (bool): When True, surface ``CompilerDomainError`` via ``raise_compiler_boundary``.
    """
    op_type = node.op_type
    if op_type == "Input":
        env.get(node.id)
    elif op_type == "Output":
        in_vals = [env.get(inp) for inp in node.inputs if inp]
        env.set(node.id, in_vals[0] if len(in_vals) == 1 else tuple(in_vals))
    elif op_type == "Identity":
        _evaluate_identity_node(node, env, backend)
    elif op_type == "Vmap":
        _evaluate_vmap_node(node, env, backend)
    elif op_type in ("If", "Cond"):
        _evaluate_if_node(node, env, backend)
    elif op_type in ("WhileLoop", "Loop"):
        _evaluate_loop_node(node, env, backend)
    elif op_type == "Constant":
        _evaluate_constant_node(node, env, backend, reader_env, strict_reader_env)
    elif op_type == "Recompute":
        _evaluate_recompute_node(node, env, backend)
    else:
        _evaluate_standard_op_node(node, env, backend, reader_env, strict_reader_env)


__all__ = [
    "Environment",
    "InterpreterValue",
    "IndexableArray",
    "TensorLike",
    "_dispatch_op",
    "_evaluate_if_node",
    "_evaluate_identity_node",
    "_evaluate_loop_node",
    "_evaluate_node",
    "_evaluate_recompute_node",
    "_evaluate_vmap_node",
    "_get_op_alias",
    "_handle_checkpoint",
    "_handle_getitem",
    "_handle_index_put",
    "_handle_meshgrid",
    "_handle_slice",
    "_parse_constant",
    "_parse_list",
    "_parse_name",
    "_parse_slice_call",
    "_parse_slice_node",
    "_parse_slice_string",
    "_parse_tuple",
    "_parse_unary",
    "_prepare_node_kwargs",
    "evaluate_graph",
]
