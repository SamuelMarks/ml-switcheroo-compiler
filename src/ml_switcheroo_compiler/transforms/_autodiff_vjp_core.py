"""Core reverse-mode graph cloning, rematerialization, and monoidal cotangent accumulation."""

from __future__ import annotations

import builtins
import os
import uuid
from collections.abc import Mapping

from ml_switcheroo_ir import AttributeValue, LogicalGraph, LogicalNode, Ok

import ml_switcheroo_compiler.transforms.autodiff as _ad_mod
from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file, to_bounded_json_dict
from ml_switcheroo_compiler.core.errors import AutodiffFault, MissingJVPRuleError, _opt_node_id, _opt_op_name
from ml_switcheroo_compiler.grad.typeclasses import (
    GraphCotangentElem,
    GraphVjpRuleProtocol,
    TangentKind,
    build_graph_cotangent_monoid,
    is_symbolic_zero_node,
)
from ml_switcheroo_compiler.ir.core import clone_logical_node
from ml_switcheroo_compiler.transforms.autodiff_rules import vjp_registry as _vjp_reg
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import VJPRuleCallable, get_vjp_dictionary


def _is_zero_node(graph: LogicalGraph, node_id: str) -> bool:
    """Check if node represents a zero or identity element for addition.

    Args:
        graph (LogicalGraph): The computation graph.
        node_id (str): Identifier of the node to check.

    Returns:
        bool: True if node represents zero.
    """
    return is_symbolic_zero_node(graph, node_id)


def _add_nodes(graph: LogicalGraph, n1_id: str, n2_id: str) -> str:
    """Accumulate two cotangent nodes via ``build_graph_cotangent_monoid``, eliding zero identities.

    Args:
        graph (LogicalGraph): Target reverse-mode graph.
        n1_id (str): Existing accumulated cotangent node ID.
        n2_id (str): Incoming cotangent contribution node ID.

    Returns:
        str: Combined cotangent node ID.
    """
    monoid = build_graph_cotangent_monoid(graph)
    lhs = GraphCotangentElem.zero() if _is_zero_node(graph, n1_id) else GraphCotangentElem.from_node(graph, n1_id)
    rhs = GraphCotangentElem.zero() if _is_zero_node(graph, n2_id) else GraphCotangentElem.from_node(graph, n2_id)
    combined = monoid.semigroup.combine(lhs, rhs)
    return combined.node_id if combined.node_id is not None else n2_id


def _copy_graph(graph: LogicalGraph) -> LogicalGraph:
    """Copy the forward graph into a new graph.

    Args:
        graph (LogicalGraph): The original graph.

    Returns:
        LogicalGraph: Cloned graph.
    """
    new_graph = LogicalGraph(name=f"{graph.name}_grad")
    new_graph.inputs = list(graph.inputs)
    new_graph.input_specs = dict(graph.input_specs)
    for nid, node in graph.nodes.items():
        new_graph.nodes[nid] = clone_logical_node(node)
    return new_graph


def _get_reachable_from_output(sorted_nodes: list[LogicalNode], output_id: str) -> set[str]:
    """Find all nodes reachable from ``output_id``.

    Args:
        sorted_nodes (list[LogicalNode]): Topologically sorted nodes.
        output_id (str): Target output node ID.

    Returns:
        set[str]: Set of ancestor node IDs contributing to ``output_id``.
    """
    reachable_from_output: set[str] = {output_id}
    for node in reversed(sorted_nodes):
        if node.id in reachable_from_output or any(out_id in reachable_from_output for out_id in node.outputs):
            reachable_from_output.add(node.id)
            for inp in node.inputs:
                reachable_from_output.add(inp)
    return reachable_from_output


_ORIG_OPEN = builtins.open


def _load_rematerialization_rules() -> dict[str, AttributeValue]:
    """Load rematerialization rules from `ml_ecosystem_snapshots.compiler_manifests` or disk override.

    Returns:
        dict[str, AttributeValue]: Loaded rematerialization rules configuration.
    """
    yaml_path = os.path.join(os.path.dirname(__file__), "passes", "rematerialization_rules.yaml")
    try:
        if builtins.open is not _ORIG_OPEN or os.path.exists(yaml_path):
            parsed = read_structured_file(yaml_path)
            return dict(to_bounded_json_dict(parsed)) if isinstance(parsed, Mapping) else {}
        data = get_manifest_entry_dict("passes_and_fusion", "transforms/passes/rematerialization_rules")
        return dict(to_bounded_json_dict(data))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return {}


def _should_rematerialize(node: LogicalNode, rules: Mapping[str, AttributeValue] | None = None) -> bool:
    """Determine if a node should be rematerialized across backward boundary.

    Args:
        node (LogicalNode): The node to evaluate.
        rules (Mapping[str, AttributeValue] | None): Rematerialization rules config.

    Returns:
        bool: True if node should be rematerialized.
    """
    if node.attributes.get("rematerialize", False):
        return True
    if rules is None:
        rules = _load_rematerialization_rules()
    if not rules:
        return False
    high_cost = rules.get("high_cost_ops", [])
    if isinstance(high_cost, (list, tuple)) and node.op_type in high_cost:
        return False
    target_ops = rules.get("target_ops", [])
    return (
        isinstance(target_ops, (list, tuple))
        and node.op_type in target_ops
        and bool(node.attributes.get("checkpoint", False))
    )


def _recompute_subgraph(new_graph: LogicalGraph, node: LogicalNode) -> LogicalNode:
    """Recursively recompute a node and its rematerialized inputs.

    Args:
        new_graph (LogicalGraph): The new graph.
        node (LogicalNode): The node to recompute.

    Returns:
        LogicalNode: The cloned recomputed node.
    """
    recompute_node = clone_logical_node(node)
    recompute_node.id = f"{node.id}_recompute_{uuid.uuid4().hex[:6]}"

    new_inputs: list[str] = []
    for inp_id in node.inputs:
        if inp_id in new_graph.nodes:
            inp_node = new_graph.nodes[inp_id]
            if _should_rematerialize(inp_node):
                recomputed_inp = _recompute_subgraph(new_graph, inp_node)
                new_inputs.append(recomputed_inp.id)
            else:
                new_inputs.append(inp_id)
        else:
            new_inputs.append(inp_id)

    recompute_node.inputs = new_inputs
    new_graph.nodes[recompute_node.id] = recompute_node
    return recompute_node


def _resolve_vjp_rule_witness(node: LogicalNode) -> VJPRuleCallable | GraphVjpRuleProtocol:
    """Resolve the VJP rule witness for ``node`` via ``DifferentiableOpDictionary`` or patched ``get_vjp``.

    Args:
        node (LogicalNode): Primal node being differentiated.

    Returns:
        VJPRuleCallable | GraphVjpRuleProtocol: VJP rule witness callable.

    Raises:
        MissingJVPRuleError: If no VJP rule is registered for ``node.op_type``.
    """
    if _ad_mod.get_vjp is not _vjp_reg.get_vjp:
        try:
            return _ad_mod.get_vjp(node.op_type)
        except ValueError:
            fault = AutodiffFault(
                mode="vjp",
                op_type=_opt_op_name(node.op_type),
                node_id=_opt_node_id(node.id),
                reason=f"Missing VJP rule for operation: {node.op_type}",
            )
            raise MissingJVPRuleError(fault.reason, domain_error=fault) from None

    dict_res = get_vjp_dictionary(node.op_type)
    if isinstance(dict_res, Ok) and dict_res.value.vjp_rule is not None:
        return dict_res.value.vjp_rule
    fault = AutodiffFault(
        mode="vjp",
        op_type=_opt_op_name(node.op_type),
        node_id=_opt_node_id(node.id),
        reason=f"Missing VJP rule for operation: {node.op_type}",
    )
    raise MissingJVPRuleError(fault.reason, domain_error=fault)


def _accumulate_gradients(
    new_graph: LogicalGraph,
    node: LogicalNode,
    adj_id: str,
    adjoints: dict[str, str],
) -> None:
    """Accumulate gradients for ``node`` using ``DifferentiableOpDictionary`` and ``build_graph_cotangent_monoid``.

    Args:
        new_graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Primal node to differentiate.
        adj_id (str): Incoming output cotangent node ID.
        adjoints (dict[str, str]): Mutable node-ID to cotangent-ID map.

    Raises:
        MissingJVPRuleError: If VJP rule is missing.
        ValueError: If VJP rule returns an adjoint sequence with mismatched arity.
    """
    eval_node = _recompute_subgraph(new_graph, node) if _should_rematerialize(node) else node
    vjp_func = _resolve_vjp_rule_witness(node)
    input_adjs = vjp_func(new_graph, eval_node, adj_id)

    if len(input_adjs) != len(node.inputs):
        msg = f"VJP for {node.op_type} returned {len(input_adjs)} adjoints, expected {len(node.inputs)}."
        raise ValueError(msg)

    monoid = build_graph_cotangent_monoid(new_graph)
    for inp_id, inp_adj_id in zip(node.inputs, input_adjs):
        if (
            inp_adj_id is None
            or inp_adj_id == _ad_mod.UnconnectedGradients.NONE
            or inp_adj_id == _ad_mod.UnconnectedGradients.ZERO
        ):
            contrib = monoid.empty()
        else:
            contrib = GraphCotangentElem.from_node(new_graph, str(inp_adj_id))

        if contrib.kind == TangentKind.ZERO and not isinstance(inp_adj_id, str):
            continue

        if inp_id in adjoints:
            adjoints[inp_id] = _ad_mod._add_nodes(new_graph, adjoints[inp_id], str(inp_adj_id))
        else:
            adjoints[inp_id] = str(inp_adj_id)


def _accumulate_multi_output_split(
    new_graph: LogicalGraph,
    node: LogicalNode,
    adjoints: dict[str, str],
) -> None:
    """Concatenate upstream cotangents across multi-output ``Split`` outputs and accumulate onto ``node.inputs[0]``.

    Args:
        new_graph (LogicalGraph): Target reverse-mode graph.
        node (LogicalNode): Multi-output ``Split`` node.
        adjoints (dict[str, str]): Mutable node-ID to cotangent-ID map.
    """
    chunk_adjs: list[str] = []
    for out_id in node.outputs:
        if out_id in adjoints:
            chunk_adjs.append(adjoints[out_id])
        else:
            z_id = f"split_zero_{uuid.uuid4().hex[:6]}"
            new_graph.nodes[z_id] = LogicalNode(
                id=z_id,
                op_type="Constant",
                domain="ai.onnx",
                attributes={"value": 0.0},
                shape_metadata=node.shape_metadata,
            )
            chunk_adjs.append(z_id)

    inp_id = node.inputs[0]
    inp_node = new_graph.nodes.get(inp_id)
    inp_shape = inp_node.shape_metadata if inp_node is not None else node.shape_metadata
    axis_val = node.attributes.get("axis", 0)
    concat_id = f"split_vjp_concat_{uuid.uuid4().hex[:6]}"
    new_graph.nodes[concat_id] = LogicalNode(
        id=concat_id,
        op_type="Concat",
        domain="ai.onnx",
        inputs=chunk_adjs,
        attributes={"axis": axis_val},
        shape_metadata=inp_shape,
    )
    if inp_id in adjoints:
        adjoints[inp_id] = _ad_mod._add_nodes(new_graph, adjoints[inp_id], concat_id)
    else:
        adjoints[inp_id] = concat_id


def _backward_pass(
    new_graph: LogicalGraph,
    sorted_nodes: list[LogicalNode],
    reachable_from_output: set[str],
    adjoints: dict[str, str],
) -> None:
    """Perform the reverse-mode backward pass across topologically sorted nodes.

    Args:
        new_graph (LogicalGraph): Target reverse-mode graph.
        sorted_nodes (list[LogicalNode]): Topologically sorted primal nodes.
        reachable_from_output (set[str]): Ancestor node IDs contributing to outputs.
        adjoints (dict[str, str]): Node-ID to cotangent-ID mapping.
    """
    for node in reversed(sorted_nodes):
        nid = node.id
        if nid not in reachable_from_output:
            continue

        if node.op_type == "Split" and len(node.outputs) > 1 and any(o in adjoints for o in node.outputs):
            _accumulate_multi_output_split(new_graph, node, adjoints)
            continue

        if nid not in adjoints:
            continue

        if node.op_type == "Output":
            for inp in node.inputs:
                adjoints[inp] = adjoints[node.id]
            continue

        if node.op_type in ("StopGradient", "Input", "Constant"):
            continue

        _ad_mod._accumulate_gradients(new_graph, node, adjoints[nid], adjoints)
