"""Compiler-local narrowing, attribute normalization, and node cloning helpers for Unified IR."""

from __future__ import annotations

import copy
import typing
from collections.abc import Mapping, Sequence

import pydantic
from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    ArrayBufferProtocol,
    AttributeValue,
    CustomRuleHandleProtocol,
    DeviceLikeProtocol,
    DimensionType,
    DTypeLikeProtocol,
    Err,
    GroundedPhase,
    IRGraph,
    LogicalGraph,
    LogicalNode,
    LoopOptionsProtocol,
    Ok,
    PartitionSpec,
    ProvenGraph,
    Result,
    SchemaValidPhase,
    ShardingValidPhase,
    SymbolicIntWrapperProtocol,
    SymbolicNodeProtocol,
    TensorShape,
    TensorSpec,
    embed_attribute_value,
    project_attribute_value,
)
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir.graph import CloneOverrideValue
from ml_switcheroo_ir.types import AttrMap, AttrModel, AttrSeq, AttrTerm

from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.ir.shape_system import SymInt, SymNode

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.core._shape_protocols import ShapeDim
    from ml_switcheroo_compiler.core.shape import OpValue

SymbolicDim = typing.Union["str", SymNode, SymInt]
_IntOrStr = typing.Union["int", str]
ShapeLike = typing.Union["tuple[_IntOrStr, ...]", Sequence[_IntOrStr], None]
AxesLike = typing.Union["int", Sequence[int], None]
ScalarLike = typing.Union["int", float, bool, complex]
_AttrD1 = typing.Union["ScalarLike", str, bytes, DType, IRDType, Device, IRGraph, None]
_AttrD2 = typing.Union["_AttrD1", Sequence[_AttrD1], Mapping[str, _AttrD1]]
IRAttrValue = typing.Union["_AttrD2", Sequence[_AttrD2], Mapping[str, _AttrD2]]
_ProvenGraphAnyPhase = typing.Union[
    "ProvenGraph[AcyclicSortedPhase]",
    ProvenGraph[GroundedPhase],
    ProvenGraph[SchemaValidPhase],
    ProvenGraph[ShardingValidPhase],
]


def ensure_graph_result(val: OpValue | _ProvenGraphAnyPhase) -> Result[TypeError, LogicalGraph]:
    """Validate and narrow ``val`` into ``Result[TypeError, LogicalGraph]`` without raising.

    Args:
        val (OpValue | _ProvenGraphAnyPhase): Subgraph, proof-carrying graph, or ``None``.

    Returns:
        Result[TypeError, LogicalGraph]: ``Ok(LogicalGraph)`` when valid or ``None``, else ``Err(TypeError)``.
    """
    if val is None:
        return Ok(LogicalGraph())
    if isinstance(val, ProvenGraph):
        return Ok(val.graph)
    if isinstance(val, LogicalGraph):
        return Ok(val)
    return Err(TypeError(f"Expected LogicalGraph, got {describe_type_name(val)}."))


def ensure_graph(val: OpValue | _ProvenGraphAnyPhase) -> LogicalGraph:
    """Validate and return a ``LogicalGraph`` instance or construct an empty default when ``None``.

    Args:
        val (OpValue | _ProvenGraphAnyPhase): Subgraph, graph container, or ``None``.

    Returns:
        LogicalGraph: Validated ``LogicalGraph`` instance.

    Raises:
        TypeError: If ``val`` is neither ``None``, ``ProvenGraph``, nor a ``LogicalGraph`` object.
    """
    outcome = ensure_graph_result(val)
    if isinstance(outcome, Ok):
        return outcome.value
    raise outcome.error


def as_opt_graph(val: OpValue | _ProvenGraphAnyPhase) -> LogicalGraph | None:
    """Narrow an optional graph attribute to ``LogicalGraph | None``.

    Args:
        val (OpValue | _ProvenGraphAnyPhase): Optional subgraph, proof-carrying graph, or attribute value.

    Returns:
        LogicalGraph | None: ``LogicalGraph`` when present, otherwise ``None``.
    """
    if isinstance(val, ProvenGraph):
        return val.graph
    if isinstance(val, LogicalGraph):
        return val
    return None


def ensure_attrs(val: Mapping[str, AttributeValue] | Mapping[str, OpValue] | OpValue) -> dict[str, AttributeValue]:
    """Normalize a node attribute mapping into a mutable ``dict[str, AttributeValue]``.

    Args:
        val (Mapping[str, AttributeValue] | Mapping[str, OpValue] | OpValue): Mapping or dictionary of attributes.

    Returns:
        dict[str, AttributeValue]: Mutable attribute dictionary.
    """
    if isinstance(val, dict):
        return {str(k): ensure_attr_val(v) for k, v in val.items()}
    if isinstance(val, Mapping):
        return {str(k): ensure_attr_val(v) for k, v in val.items()}
    return {}


def ensure_attr_val(val: OpValue) -> AttributeValue:
    """Validate and normalize ``val`` into a serializable IR ``AttributeValue``.

    Args:
        val (OpValue): Input attribute value.

    Returns:
        AttributeValue: Validated attribute value accepted by ``ml_switcheroo_ir.LogicalNode``.
    """
    if val is None or isinstance(
        val,
        (
            int,
            float,
            bool,
            str,
            bytes,
            IRDType,
            DTypeLikeProtocol,
            DeviceLikeProtocol,
            TensorShape,
            TensorSpec,
            PartitionSpec,
            SymbolicNodeProtocol,
            SymbolicIntWrapperProtocol,
            CustomRuleHandleProtocol,
            LoopOptionsProtocol,
            ArrayBufferProtocol,
            pydantic.BaseModel,
        ),
    ):
        return val
    if isinstance(val, tuple):
        return tuple(ensure_attr_val(x) for x in val)
    if isinstance(val, Sequence):
        return [ensure_attr_val(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): ensure_attr_val(v) for k, v in val.items()}
    from ml_switcheroo_compiler.core.errors import require_not_none
    from ml_switcheroo_compiler.core.shape import is_variadic_callable
    from ml_switcheroo_compiler.ir.callback_registry import register_custom_rule_handle

    if not isinstance(val, type) and is_variadic_callable(val):
        handle = register_custom_rule_handle(val)
        return require_not_none(handle, "ir.core", "custom_rule_handle", "register_custom_rule_handle returned None")
    return str(val)


def ensure_attr_val_result(val: OpValue) -> Result[TypeError, AttributeValue]:
    """Normalize ``val`` into ``Ok(AttributeValue)`` without stringifying arbitrary unrepresentable types.

    Args:
        val (OpValue): Candidate attribute value.

    Returns:
        Result[TypeError, AttributeValue]: ``Ok(AttributeValue)`` if structurally valid, else ``Err(TypeError)``.
    """
    if isinstance(val, type):
        return Err(TypeError(f"Class object {val!r} is not a valid AttributeValue."))
    return Ok(ensure_attr_val(val))


def as_node_list(val: OpValue) -> list[LogicalNode]:
    """Normalize a mapping or sequence of IR nodes into ``list[LogicalNode]``.

    Args:
        val (OpValue): Mapping or sequence of ``LogicalNode`` objects.

    Returns:
        list[LogicalNode]: Extracted list of ``LogicalNode`` instances.
    """
    if isinstance(val, Mapping):
        return [v for v in val.values() if isinstance(v, LogicalNode)]
    if isinstance(val, list):
        return [v for v in val if isinstance(v, LogicalNode)]
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return [v for v in val if isinstance(v, LogicalNode)]
    return []


def as_opt_pspec(val: OpValue) -> PartitionSpec | None:
    """Narrow an optional sharding attribute to ``PartitionSpec | None``.

    Args:
        val (OpValue): Input ``PartitionSpec`` or ``None``.

    Returns:
        PartitionSpec | None: ``PartitionSpec`` when present, otherwise ``None``.
    """
    if isinstance(val, PartitionSpec):
        return val
    return None


def normalize_shape_metadata(
    shape: Sequence[ShapeDim | DimensionType] | None,
) -> tuple[DimensionType, ...] | None:
    """Normalize compiler ``ShapeDim`` sequence (where ``None`` denotes dynamic dim) into ``DimensionType`` tuple.

    Args:
        shape (Sequence[ShapeDim | DimensionType] | None): Compiler shape sequence or ``None``.

    Returns:
        tuple[DimensionType, ...] | None: Normalized IR shape metadata tuple or ``None``.
    """
    if shape is None:
        return None
    return tuple(-1 if d is None else d for d in shape)


def _clone_graph(graph: LogicalGraph) -> LogicalGraph:
    """Recursively clone a ``LogicalGraph`` and all nested ``LogicalNode`` / subgraph attributes.

    Args:
        graph (LogicalGraph): Source ``LogicalGraph`` instance.

    Returns:
        LogicalGraph: Isolated deep clone of ``graph``.
    """
    cloned_nodes = {nid: clone_logical_node(n) for nid, n in graph.nodes.items()}
    cloned_sorted = (
        [cloned_nodes[n.id] if n.id in cloned_nodes else clone_logical_node(n) for n in graph.sorted_nodes]
        if graph.sorted_nodes is not None
        else None
    )
    return LogicalGraph(
        name=graph.name,
        nodes=cloned_nodes,
        inputs=list(graph.inputs),
        input_specs={k: copy.deepcopy(v) for k, v in graph.input_specs.items()},
        outputs=list(graph.outputs),
        mesh=copy.deepcopy(graph.mesh) if graph.mesh is not None else None,
        initializers=copy.deepcopy(graph.initializers),
        pipeline_topology=copy.deepcopy(graph.pipeline_topology) if graph.pipeline_topology is not None else None,
        attributes={k: _clone_attr_value(v) for k, v in graph.attributes.items()},
        annotations={k: copy.deepcopy(v) for k, v in graph.annotations.items()},
        metadata={k: _clone_attr_value(v) for k, v in graph.metadata.items()},
        sorted_nodes=cloned_sorted,
        loop_options=copy.deepcopy(graph.loop_options) if graph.loop_options is not None else None,
    )


def _clone_attr_term(term: AttrTerm) -> AttributeValue:
    """Recursively embed and deep-clone a projected closed ``AttrTerm`` value.

    Args:
        term (AttrTerm): Projected closed normal-form attribute term.

    Returns:
        AttributeValue: Deeply cloned attribute value safe from ``NodeDict`` reconstruction cycles.
    """
    if isinstance(term, AttrMap):
        return {k: _clone_attr_term(v) for k, v in term.entries}
    if isinstance(term, AttrSeq):
        cloned_items = [_clone_attr_term(x) for x in term.items]
        return tuple(cloned_items) if term.is_tuple else cloned_items
    if isinstance(term, AttrModel):
        if isinstance(term.value, LogicalGraph):
            return _clone_graph(term.value)
        if isinstance(term.value, LogicalNode):
            return clone_logical_node(term.value)
        return copy.deepcopy(term.value)
    return copy.deepcopy(embed_attribute_value(term))


def _clone_attr_value(val: AttributeValue) -> AttributeValue:
    """Recursively clone an ``AttributeValue`` while using ``_clone_graph`` on ``LogicalGraph`` / ``LogicalNode``.

    Args:
        val (AttributeValue): Source attribute value.

    Returns:
        AttributeValue: Deeply cloned attribute value safe from ``NodeDict`` reconstruction cycles.
    """
    return _clone_attr_term(project_attribute_value(val))


def clone_logical_node(
    node: LogicalNode,
    id: str | None = None,
    op_type: str | None = None,
    **overrides: CloneOverrideValue,
) -> LogicalNode:
    """Clone a ``LogicalNode`` with isolated containers and optional field overrides.

    Args:
        node (LogicalNode): Source ``LogicalNode`` to clone.
        id (str | None): Optional replacement node identifier.
        op_type (str | None): Optional replacement operation type.
        **overrides (CloneOverrideValue): Keyword overrides forwarded to ``LogicalNode.clone``.

    Returns:
        LogicalNode: Cloned ``LogicalNode`` instance.
    """
    raw_attrs = overrides.pop("attributes", None)
    raw_subs = overrides.pop("subgraphs", None)
    src_attrs = raw_attrs if isinstance(raw_attrs, Mapping) else node.attributes
    cloned_attrs: dict[str, AttributeValue] = {str(k): _clone_attr_value(v) for k, v in src_attrs.items()}

    src_subs = raw_subs if isinstance(raw_subs, Mapping) else node.subgraphs
    cloned_subs: dict[str, LogicalGraph | AttributeValue] = {
        str(k): (_clone_graph(v) if isinstance(v, LogicalGraph) else _clone_attr_value(v)) for k, v in src_subs.items()
    }

    cloned = node.clone(id=id, op_type=op_type, attributes={}, subgraphs={}, **overrides)
    if cloned_attrs or cloned.attributes:
        merged_attrs = dict(cloned_attrs)
        merged_attrs.update(cloned.attributes)
        cloned.attributes = merged_attrs
    if cloned_subs:
        cloned.subgraphs = cloned_subs
    return cloned


_ATTR_SUBGRAPH_PREFIX = "__attr_subgraph__"


def clone_logical_graph(graph: LogicalGraph) -> LogicalGraph:
    """Return an isolated deep clone of ``graph`` safe for ``LogicalGraph`` values in ``node.attributes``.

    Args:
        graph (LogicalGraph): Source ``LogicalGraph`` instance.

    Returns:
        LogicalGraph: Deeply cloned ``LogicalGraph``.
    """
    return _clone_graph(graph)


def stash_attribute_subgraphs(graph: LogicalGraph) -> LogicalGraph:
    """Lift ``LogicalGraph`` values stored in ``node.attributes`` into ``node.subgraphs`` on a fresh clone.

    Args:
        graph (LogicalGraph): Input ``LogicalGraph`` potentially carrying legacy attribute subgraphs.

    Returns:
        LogicalGraph: Cloned ``LogicalGraph`` safe for Tier-1 ``node.clone()`` and ``ProvenGraph`` freezing.
    """
    cloned = _clone_graph(graph)
    for node in cloned.nodes.values():
        clean_attrs: dict[str, AttributeValue] = {}
        new_subs: dict[str, LogicalGraph | AttributeValue] = {
            sk: (stash_attribute_subgraphs(sv) if isinstance(sv, LogicalGraph) else sv)
            for sk, sv in node.subgraphs.items()
        }
        for ak, av in node.attributes.items():
            if isinstance(av, LogicalGraph):
                new_subs[f"{_ATTR_SUBGRAPH_PREFIX}{ak}"] = stash_attribute_subgraphs(av)
            else:
                clean_attrs[ak] = av
        node.attributes = clean_attrs
        node.subgraphs = new_subs
    return cloned


def unstash_attribute_subgraphs(graph: LogicalGraph) -> LogicalGraph:
    """Restore ``LogicalGraph`` values stashed under ``__attr_subgraph__*`` back into ``node.attributes``.

    Args:
        graph (LogicalGraph): Cloned or thawed ``LogicalGraph`` produced by Tier-1 passes.

    Returns:
        LogicalGraph: Cloned ``LogicalGraph`` with attribute subgraphs restored.
    """
    cloned = _clone_graph(graph)
    for node in cloned.nodes.values():
        restored_attrs: dict[str, AttributeValue] = dict(node.attributes)
        restored_subs: dict[str, LogicalGraph | AttributeValue] = {}
        for sk, sv in node.subgraphs.items():
            unpacked = unstash_attribute_subgraphs(sv) if isinstance(sv, LogicalGraph) else sv
            if sk.startswith(_ATTR_SUBGRAPH_PREFIX):
                attr_key = sk[len(_ATTR_SUBGRAPH_PREFIX) :]
                restored_attrs[attr_key] = unpacked
            else:
                restored_subs[sk] = unpacked
        node.attributes = restored_attrs
        node.subgraphs = restored_subs
    return cloned


def sync_logical_graph_inplace(target: LogicalGraph, source: LogicalGraph) -> bool:
    """Synchronize ``target`` fields from pure ``source`` output at imperative compatibility boundaries.

    Args:
        target (LogicalGraph): Caller-supplied mutable ``LogicalGraph`` handle.
        source (LogicalGraph): Purely transformed ``LogicalGraph`` result.

    Returns:
        bool: ``True`` if ``target`` differed structurally from ``source``.
    """
    from ml_switcheroo_ir import LOGICAL_GRAPH_EQ

    changed = not LOGICAL_GRAPH_EQ.eq(stash_attribute_subgraphs(target), stash_attribute_subgraphs(source))
    target.name = source.name
    target.inputs = list(source.inputs)
    target.input_specs = dict(source.input_specs)
    target.outputs = list(source.outputs)
    target.initializers = dict(source.initializers)
    target.mesh = source.mesh
    target.pipeline_topology = source.pipeline_topology
    target.attributes = dict(source.attributes)
    target.annotations = dict(source.annotations)
    target.metadata = dict(source.metadata)
    target.loop_options = source.loop_options
    prev_nodes = dict(target.nodes)
    target.nodes.clear()
    for nid, nval in source.nodes.items():
        cloned_n = clone_logical_node(nval)
        prev_n = prev_nodes.get(nid)
        if prev_n is not None:
            for sk, sv in list(cloned_n.subgraphs.items()):
                prev_sub = prev_n.subgraphs.get(sk)
                if isinstance(prev_sub, LogicalGraph) and isinstance(sv, LogicalGraph):
                    sync_logical_graph_inplace(prev_sub, sv)
                    cloned_n.subgraphs[sk] = prev_sub
            for ak, av in list(cloned_n.attributes.items()):
                prev_attr = prev_n.attributes.get(ak)
                if isinstance(prev_attr, LogicalGraph) and isinstance(av, LogicalGraph):
                    sync_logical_graph_inplace(prev_attr, av)
                    cloned_n.attributes[ak] = prev_attr
        target.nodes[nid] = cloned_n
    target.sorted_nodes = (
        [target.nodes[n.id] if n.id in target.nodes else clone_logical_node(n) for n in source.sorted_nodes]
        if source.sorted_nodes is not None
        else None
    )
    return changed


__all__ = [
    "AxesLike",
    "IRAttrValue",
    "ScalarLike",
    "ShapeLike",
    "SymbolicDim",
    "as_node_list",
    "as_opt_graph",
    "as_opt_pspec",
    "clone_logical_graph",
    "clone_logical_node",
    "ensure_attr_val",
    "ensure_attr_val_result",
    "ensure_attrs",
    "ensure_graph",
    "ensure_graph_result",
    "normalize_shape_metadata",
    "stash_attribute_subgraphs",
    "sync_logical_graph_inplace",
    "unstash_attribute_subgraphs",
]
