"""Common Subexpression Elimination pass delegating structural deduplication to ``ml_switcheroo_ir.transforms``."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

from ml_switcheroo_ir import AcyclicSortedPhase, AttributeValue, Endo, IRGraph, IRNode
from ml_switcheroo_ir.transforms import (
    ATTR_HASH_WITNESS,
    COMMUTATIVE_OPS,
    AcyclicGraphPass,
    GraphTransformPass,
    eliminate_common_subexpressions,
    lift_acyclic_pass,
)

from ml_switcheroo_compiler.ir.core import (
    clone_logical_graph,
    clone_logical_node,
    stash_attribute_subgraphs,
    sync_logical_graph_inplace,
    unstash_attribute_subgraphs,
)
from ml_switcheroo_compiler.transforms.pass_manager import DAGTopologicalSorter
from ml_switcheroo_compiler.transforms.typeclasses import TypedCompilerPass, lift_endo_to_acyclic_pass

_TEMP_IMPURE_ATTR = "__compiler_cse_impure__"


def _alpha_canonical_graph_digest(graph: IRGraph) -> str:
    """Compute an alpha-equivalence structural digest for a nested ``IRGraph``.

    Args:
        graph (IRGraph): Nested subgraph to canonicalize.

    Returns:
        str: Alpha-invariant structural signature string.
    """
    sub_sigs: list[str] = []
    sub_id_map: dict[str, str] = {}
    input_counter = 0
    for sn in DAGTopologicalSorter.sort(graph):
        if sn.op_type == "Input":
            sub_id_map[sn.id] = f"Input_{input_counter}"
            input_counter += 1
            continue
        c_in = [sub_id_map.get(inp, inp) for inp in sn.inputs]
        h = compute_node_structural_hash(sn, c_in)
        sub_id_map[sn.id] = h
        sub_sigs.append(f"{sn.op_type}:{h}")
    sub_out = [sub_id_map.get(o, o) for o in graph.outputs]
    return f"IRGraph({';'.join(sub_sigs)}->{sub_out})"


def _hash_attribute_value(val: AttributeValue | IRGraph) -> str:
    """Compute a deterministic representation of an attribute value using Tier-1 ``ATTR_HASH_WITNESS``.

    Args:
        val (AttributeValue | IRGraph): Attribute scalar, sequence, mapping, or ``IRGraph``.

    Returns:
        str: Canonical structural representation string.
    """
    if isinstance(val, IRGraph):
        return _alpha_canonical_graph_digest(val)
    if isinstance(val, dict):
        items = sorted((str(k), _hash_attribute_value(v)) for k, v in val.items())
        return f"dict({items})"
    if isinstance(val, (list, tuple)):
        return f"seq({[_hash_attribute_value(v) for v in val]})"
    return str(ATTR_HASH_WITNESS.hash_value(val))


def compute_node_structural_hash(node: IRNode, canonical_inputs: list[str]) -> str:
    """Compute structural SHA-256 fingerprint of ``node`` using Tier-1 ``COMMUTATIVE_OPS`` and ``ATTR_HASH_WITNESS``.

    Args:
        node (IRNode): The IR node to fingerprint.
        canonical_inputs (list[str]): Canonicalized SSA input identifiers.

    Returns:
        str: Structural hash string (``Input_<id>`` for ``Input`` nodes, else 64-char SHA-256 hex).
    """
    if node.op_type == "Input":
        return f"Input_{node.id}"
    ordered_inputs = sorted(canonical_inputs) if node.op_type in COMMUTATIVE_OPS else list(canonical_inputs)
    attr_items = sorted((str(k), _hash_attribute_value(v)) for k, v in node.attributes.items())
    sub_items = sorted(
        (str(sk), _alpha_canonical_graph_digest(sv) if isinstance(sv, IRGraph) else _hash_attribute_value(sv))
        for sk, sv in node.subgraphs.items()
    )
    payload = f"{node.op_type}|{ordered_inputs}|{attr_items}|{sub_items}|{node.shape_metadata}|{node.dtype}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _alpha_normalize_subgraphs_for_cse(graph: IRGraph) -> IRGraph:
    """Alpha-normalize ``Input`` node IDs inside stashed attribute subgraphs so Tier-1 CSE merges alpha-equivalents.

    Args:
        graph (IRGraph): Stashed graph prepared for ``eliminate_common_subexpressions``.

    Returns:
        IRGraph: Cloned stashed graph with alpha-normalized attribute subgraphs.
    """
    cloned = clone_logical_graph(graph)
    for node in cloned.nodes.values():
        new_subs: dict[str, IRGraph | AttributeValue] = {}
        for sk, sv in node.subgraphs.items():
            if isinstance(sv, IRGraph) and sk.startswith("__attr_subgraph__"):
                rename_map: dict[str, str] = {}
                idx = 0
                rebuilt_nodes: list[IRNode] = []
                for sn in DAGTopologicalSorter.sort(sv):
                    if sn.op_type == "Input":
                        new_id = f"__alpha_in_{idx}"
                        idx += 1
                        rename_map[sn.id] = new_id
                        rebuilt_nodes.append(clone_logical_node(sn, id=new_id, outputs=[new_id]))
                    else:
                        mapped_in = [rename_map.get(i, i) for i in sn.inputs]
                        rebuilt_nodes.append(clone_logical_node(sn, inputs=mapped_in))
                new_subs[sk] = IRGraph(
                    name=sv.name,
                    inputs=[rename_map.get(i, i) for i in sv.inputs],
                    outputs=[rename_map.get(o, o) for o in sv.outputs],
                    nodes=rebuilt_nodes,
                )
            elif isinstance(sv, IRGraph):
                new_subs[sk] = _alpha_normalize_subgraphs_for_cse(sv)
            else:
                new_subs[sk] = sv
        node.subgraphs = new_subs
    return cloned


def cse_transform(
    graph: IRGraph,
    side_effect_predicate: Callable[[IRNode], bool] | None = None,
) -> IRGraph:
    """Pure Common Subexpression Elimination delegating directly to ``ml_switcheroo_ir.transforms``.

    Args:
        graph (IRGraph): Input computation graph.
        side_effect_predicate (Callable[[IRNode], bool] | None): Optional compiler impure-node witness.

    Returns:
        IRGraph: Deduplicated computation graph.
    """
    orig_attr_subgraphs: dict[tuple[str, str], IRGraph] = {
        (nid, ak): clone_logical_graph(av)
        for nid, n in graph.nodes.items()
        for ak, av in n.attributes.items()
        if isinstance(av, IRGraph)
    }
    stashed = _alpha_normalize_subgraphs_for_cse(stash_attribute_subgraphs(graph))
    if side_effect_predicate is not None:
        for node in stashed.nodes.values():
            if side_effect_predicate(node) and not node.attributes.get("has_side_effect"):
                node.attributes["has_side_effect"] = True
                node.attributes[_TEMP_IMPURE_ATTR] = True

    deduped = eliminate_common_subexpressions(stashed)
    restored = unstash_attribute_subgraphs(deduped)
    for nid, node in restored.nodes.items():
        if node.attributes.pop(_TEMP_IMPURE_ATTR, None) is not None:
            node.attributes.pop("has_side_effect", None)
        for ak in list(node.attributes.keys()):
            orig_sub = orig_attr_subgraphs.get((nid, ak))
            if orig_sub is not None:
                node.attributes[ak] = orig_sub
    return restored


COMPILER_CSE_ACYCLIC_PASS: AcyclicGraphPass = lift_acyclic_pass(
    GraphTransformPass(name="common_subexpression_elimination", apply=cse_transform)
)
CSE_TYPED_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase] = lift_endo_to_acyclic_pass(
    "common_subexpression_elimination",
    Endo(app=cse_transform),
)


def cse_pass(graph: IRGraph) -> bool:
    """Run Common Subexpression Elimination via Tier-1 ``eliminate_common_subexpressions`` and sync ``graph``.

    Args:
        graph (IRGraph): Input computation graph.

    Returns:
        bool: ``True`` if any common subexpressions were eliminated.
    """
    transformed = cse_transform(graph)
    return sync_logical_graph_inplace(graph, transformed)


__all__ = [
    "COMMUTATIVE_OPS",
    "COMPILER_CSE_ACYCLIC_PASS",
    "CSE_TYPED_PASS",
    "compute_node_structural_hash",
    "cse_pass",
    "cse_transform",
]
