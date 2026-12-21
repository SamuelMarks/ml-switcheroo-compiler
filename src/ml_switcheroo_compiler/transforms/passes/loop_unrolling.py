"""Loop Unrolling pass."""

from __future__ import annotations

import os
import typing
from collections.abc import Mapping

from ml_switcheroo_ir import AttributeValue, IRGraph, IRNode, LogicalNode

from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file, to_bounded_json_dict
from ml_switcheroo_compiler.ir.core import clone_logical_node


@typing.runtime_checkable
class _NodesGraphProtocol(typing.Protocol):
    """Protocol for graphs exposing a `nodes` mapping."""

    nodes: Mapping[str, IRNode]


@typing.runtime_checkable
class _IOGraphProtocol(typing.Protocol):
    """Protocol for graphs exposing `inputs` and `outputs` lists."""

    inputs: list[str]
    outputs: list[str]


def _load_config() -> dict[str, AttributeValue]:
    """Load the loop unrolling configuration.

    Returns:
        dict[str, AttributeValue]: The configuration dictionary.
    """
    yaml_path = os.path.join(os.path.dirname(__file__), "loop_unrolling.yaml")
    if os.path.exists(yaml_path):
        parsed = read_structured_file(yaml_path)
        return dict(to_bounded_json_dict(parsed)) if isinstance(parsed, Mapping) else {}
    return dict(to_bounded_json_dict(get_manifest_entry_dict("passes_and_fusion", "transforms/passes/loop_unrolling")))


def clone_subgraph(graph: IRGraph | _NodesGraphProtocol, prefix: str, id_map: dict[str, str]) -> list[IRNode]:
    """Clone a subgraph for unrolling.

    Args:
        graph (IRGraph | _NodesGraphProtocol): The subgraph to clone.
        prefix (str): Prefix for new node IDs.
        id_map (dict[str, str]): Mapping from old IDs to new IDs.

    Returns:
        list[IRNode]: The cloned nodes.
    """
    cloned_nodes: list[IRNode] = []

    nodes_to_clone = graph.nodes.values() if isinstance(graph, _NodesGraphProtocol) else []

    for n in nodes_to_clone:
        new_id = f"{prefix}_{n.id}"
        id_map[n.id] = new_id

        new_inputs = []
        for inp in n.inputs:
            new_inputs.append(id_map.get(inp, inp))

        cloned_node = clone_logical_node(n, id=new_id, inputs=new_inputs)
        cloned_nodes.append(cloned_node)

    return cloned_nodes


def detect_static_bound(node: IRNode, heuristics: typing.Sequence[typing.Mapping[str, AttributeValue]]) -> int | None:
    """Detect if a loop has a static bound based on heuristics.

    Args:
        node (IRNode): The node to check.
        heuristics (typing.Sequence[typing.Mapping[str, AttributeValue]]): The heuristics to apply.

    Returns:
        Optional[int]: The static bound if found, otherwise None.
    """
    op_type = str(node.op_type)
    if op_type not in ("WhileLoop", "ForiLoop", "Loop"):
        return None

    attrs = node.attributes
    max_iter = attrs.get("max_iterations")
    if isinstance(max_iter, int):
        return max_iter

    # Check fori_loop bounds (upper - lower)
    lower = attrs.get("lower")
    upper = attrs.get("upper")
    if isinstance(lower, int) and isinstance(upper, int):
        return max(0, upper - lower)

    steps = attrs.get("steps", attrs.get("bound", attrs.get("count")))
    if isinstance(steps, int):
        return steps

    for h in heuristics:
        if h.get("op_type") == op_type and "max_iterations" in h:
            val = h["max_iterations"]
            if isinstance(val, int):
                return val

    return None


def _unroll_single_node(
    node_id: str,
    node: IRNode,
    bound: int,
    body_graph: IRGraph | _NodesGraphProtocol,
    new_nodes: dict[str, LogicalNode],
) -> None:
    """Unroll iterations of a single bounded loop node into new_nodes.

    Args:
        node_id (str): The node ID.
        node (IRNode): The loop IR node.
        bound (int): The number of unrolled iterations.
        body_graph (IRGraph | _NodesGraphProtocol): The loop body graph or block.
        new_nodes (dict[str, LogicalNode]): Target node map.
    """
    current_state_ids = list(node.inputs)
    raw_lower = node.attributes.get("lower", 0)
    lower_val: int = raw_lower if isinstance(raw_lower, int) else 0

    for i in range(bound):
        id_map: dict[str, str] = {}
        body_inputs: list[str] = list(body_graph.inputs) if isinstance(body_graph, _IOGraphProtocol) else []

        if node.op_type == "ForiLoop" and len(body_inputs) >= 2:
            idx_const_id = f"{node_id}_iter{i}_const_idx"
            idx_const_node = IRNode(
                id=idx_const_id,
                op_type="Constant",
                inputs=[],
                attributes={"value": lower_val + i},
                shape_metadata=(),
            )
            new_nodes[idx_const_id] = idx_const_node
            id_map[body_inputs[0]] = idx_const_id
            for b_in, c_in in zip(body_inputs[1:], current_state_ids):
                id_map[b_in] = c_in
        else:
            for b_in, c_in in zip(body_inputs, current_state_ids):
                id_map[b_in] = c_in

        cloned = clone_subgraph(body_graph, prefix=f"{node_id}_iter{i}", id_map=id_map)
        for cn in cloned:
            new_nodes[cn.id] = cn

        body_outputs: list[str] = list(body_graph.outputs) if isinstance(body_graph, _IOGraphProtocol) else []
        current_state_ids = [id_map.get(out, out) for out in body_outputs]

    cloned_identity = clone_logical_node(
        node,
        id=node_id,
        op_type="Identity",
        inputs=current_state_ids[:1] if current_state_ids else [],
    )
    new_nodes[node_id] = cloned_identity


def unroll_loops(graph: IRGraph) -> IRGraph:
    """Unroll WhileLoop, ForiLoop, and Loop IR nodes bounded by statically analyzable iteration counts.

    Args:
        graph (IRGraph): The input graph.

    Returns:
        IRGraph: Graph with unrolled loops.
    """
    config = _load_config()
    raw_limit = config.get("default_unroll_limit", 10)
    default_limit: int = raw_limit if isinstance(raw_limit, int) else 10
    raw_heuristics = config.get("heuristics", [])
    heuristics: list[dict[str, AttributeValue]] = (
        [h for h in raw_heuristics if isinstance(h, dict)] if isinstance(raw_heuristics, list) else []
    )

    unrolled = False
    new_nodes: dict[str, LogicalNode] = {}

    for node_id, node in graph.nodes.items():
        bound = detect_static_bound(node, heuristics)
        from ml_switcheroo_compiler.core.shape import OpValue

        body_graph: OpValue | AttributeValue | _NodesGraphProtocol = node.attributes.get("body")
        if bound is not None and bound <= default_limit and isinstance(body_graph, _NodesGraphProtocol):
            unrolled = True
            _unroll_single_node(node_id, node, bound, body_graph, new_nodes)
            continue

        new_nodes[node_id] = node

    if unrolled:
        graph.nodes.clear()
        graph.nodes.update(new_nodes)

    return graph


def loop_unrolling_pass(graph: IRGraph) -> IRGraph:
    """Pass to unroll static loops in the IR graph.

    Args:
        graph (IRGraph): The input IR graph.

    Returns:
        IRGraph: The optimized IR graph with loops unrolled.
    """
    return unroll_loops(graph)
