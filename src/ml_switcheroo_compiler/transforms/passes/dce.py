"""Dead Code Elimination pass delegating foundational graph pruning to ``ml_switcheroo_ir.transforms``."""

from __future__ import annotations

import os
import typing
from collections.abc import Callable

from ml_switcheroo_ir import AcyclicSortedPhase, AttributeValue, Endo, IRGraph, IRNode
from ml_switcheroo_ir.schema.custom_ops import COLLECTIVE_OPS_REGISTRY, STATE_OPS_REGISTRY
from ml_switcheroo_ir.transforms import AcyclicGraphPass, GraphTransformPass, eliminate_dead_nodes, lift_acyclic_pass

from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file
from ml_switcheroo_compiler.ir.core import (
    stash_attribute_subgraphs,
    sync_logical_graph_inplace,
    unstash_attribute_subgraphs,
)
from ml_switcheroo_compiler.transforms.passes.config_models import BehaviorDescriptorsConfig
from ml_switcheroo_compiler.transforms.typeclasses import TypedCompilerPass, lift_endo_to_acyclic_pass


@typing.runtime_checkable
class _GraphOutputsProtocol(typing.Protocol):
    """Protocol for graphs exposing an ``outputs`` list."""

    outputs: list[str]


_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "pass_config", "behavior_descriptors.yaml")
_raw_descriptors = (
    read_structured_file(_CONFIG_PATH)
    if os.path.exists(_CONFIG_PATH)
    else get_manifest_entry_dict("passes_and_fusion", "transforms/passes/pass_config/behavior_descriptors")
)
_config = BehaviorDescriptorsConfig.model_validate(_raw_descriptors)
SIDE_EFFECT_OPS: set[str] = set(_config.side_effect_ops)
_PREWARMED_EFFECT_OPS_COUNT: int = len(STATE_OPS_REGISTRY) + len(COLLECTIVE_OPS_REGISTRY)

SUBGRAPH_ATTR_KEYS: tuple[str, ...] = (
    "body",
    "subgraph",
    "true_branch",
    "false_branch",
    "cond_branch",
    "loop_body",
)


def _node_has_side_effects(node: IRNode) -> bool:
    """Check whether ``node`` or any of its nested subgraphs exhibits side effects.

    Args:
        node (IRNode): The IR node to evaluate.

    Returns:
        bool: ``True`` if the node or its subgraphs exhibit side effects.
    """
    if node.op_type in SIDE_EFFECT_OPS:
        return True
    for sub in node.subgraphs.values():
        if isinstance(sub, IRGraph) and any(_node_has_side_effects(sn) for sn in sub.nodes.values()):
            return True
    for attr_name in SUBGRAPH_ATTR_KEYS:
        sub_attr: IRGraph | AttributeValue = node.attributes.get(attr_name)
        if isinstance(sub_attr, IRGraph) and any(_node_has_side_effects(sn) for sn in sub_attr.nodes.values()):
            return True
    return False


def _find_side_effect_nodes(
    graph: IRGraph,
    side_effect_predicate: Callable[[IRNode], bool] = _node_has_side_effects,
) -> set[str]:
    """Find all nodes in ``graph`` satisfying ``side_effect_predicate``.

    Args:
        graph (IRGraph): Target computation graph.
        side_effect_predicate (Callable[[IRNode], bool]): Side-effect witness predicate.

    Returns:
        set[str]: Set of node IDs with side effects.
    """
    return {node.id for node in graph.nodes.values() if side_effect_predicate(node)}


@typing.runtime_checkable
class _DuckGraphProtocol(typing.Protocol):
    """Protocol for duck-typed graph stubs exposing ``nodes``."""

    nodes: dict[str, IRNode]


def _run_dce_stashed(
    stashed: IRGraph,
    side_effect_predicate: Callable[[IRNode], bool],
) -> IRGraph:
    """Recursively run Tier-1 ``eliminate_dead_nodes`` while pinning compiler ``side_effect_predicate`` roots.

    Args:
        stashed (IRGraph): Attribute-subgraph-stashed computation graph.
        side_effect_predicate (Callable[[IRNode], bool]): Compiler stateful/side-effect witness.

    Returns:
        IRGraph: Pruned computation graph.
    """
    orig_outputs = list(stashed.outputs)
    orig_set = set(orig_outputs)
    for node in stashed.nodes.values():
        updated_subs: dict[str, IRGraph | AttributeValue] = {}
        for sk, sv in node.subgraphs.items():
            updated_subs[sk] = _run_dce_stashed(sv, side_effect_predicate) if isinstance(sv, IRGraph) else sv
        node.subgraphs = updated_subs

    pinned = sorted(nid for nid in _find_side_effect_nodes(stashed, side_effect_predicate) if nid not in orig_set)
    stashed.outputs = orig_outputs + pinned
    cleaned = eliminate_dead_nodes(stashed)
    cleaned.outputs = [out for out in orig_outputs if out in cleaned.nodes]
    return cleaned


def dce_transform(
    graph: IRGraph,
    side_effect_predicate: Callable[[IRNode], bool] = _node_has_side_effects,
) -> IRGraph:
    """Pure Dead Code Elimination delegating graph reachability pruning to ``ml_switcheroo_ir.transforms``.

    Args:
        graph (IRGraph): Input computation graph.
        side_effect_predicate (Callable[[IRNode], bool]): Witness identifying side-effecting compiler ops.

    Returns:
        IRGraph: Newly constructed graph with unreachable nodes pruned.
    """
    stashed = stash_attribute_subgraphs(graph)
    cleaned = _run_dce_stashed(stashed, side_effect_predicate)
    return unstash_attribute_subgraphs(cleaned)


COMPILER_DCE_ACYCLIC_PASS: AcyclicGraphPass = lift_acyclic_pass(
    GraphTransformPass(name="dead_code_elimination", apply=dce_transform)
)
DCE_TYPED_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase] = lift_endo_to_acyclic_pass(
    "dead_code_elimination",
    Endo(app=dce_transform),
)


def dce_pass(graph: IRGraph | _DuckGraphProtocol) -> bool:
    """Run Dead Code Elimination via Tier-1 ``eliminate_dead_nodes`` and synchronize ``graph``.

    Args:
        graph (IRGraph | _DuckGraphProtocol): Input computation graph (or duck-typed graph stub).

    Returns:
        bool: ``True`` if ``graph`` or any nested subgraph was modified.
    """
    if not isinstance(graph, IRGraph):
        return False
    transformed = dce_transform(graph)
    return sync_logical_graph_inplace(graph, transformed)


__all__ = [
    "COMPILER_DCE_ACYCLIC_PASS",
    "DCE_TYPED_PASS",
    "SIDE_EFFECT_OPS",
    "SUBGRAPH_ATTR_KEYS",
    "_find_side_effect_nodes",
    "_node_has_side_effects",
    "dce_pass",
    "dce_transform",
]
