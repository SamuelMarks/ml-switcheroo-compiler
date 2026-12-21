"""SPMD compiler pass."""

from __future__ import annotations

import os
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path

import pydantic
from ml_switcheroo_ir import AttributeValue, IRGraph, IRNode, PartitionSpec

from ml_switcheroo_compiler._manifests import get_manifest_dict, read_structured_file, to_bounded_json_dict
from ml_switcheroo_compiler.core._shape_types import IRAttrValue
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.distributed.sharding_lattice import (
    COMPILER_SHARDING_MONOID,
    ShardingLatticeElem,
)
from ml_switcheroo_compiler.ir.core import as_opt_pspec


class SPMDShardingAnnotation(PartitionSpec):
    """Lightweight multi-axis sharding specification container."""

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    mesh: AttributeValue = None
    mesh_mapping: tuple[str | None, ...] = ()
    mesh_shape: tuple[int, ...] | None = None
    mesh_axes: tuple[str, ...] | None = None

    def __init__(
        self,
        mesh: AttributeValue,
        mesh_mapping: typing.Sequence[str | None],
        mesh_shape: typing.Sequence[int] | None = None,
        mesh_axes: typing.Sequence[str] | None = None,
    ) -> None:
        """Initialize SPMDShardingAnnotation.

        Args:
            mesh (AttributeValue): DeviceMesh or mesh configuration.
            mesh_mapping (typing.Sequence[str | None]): Axis sharding names.
            mesh_shape (typing.Sequence[int] | None): Optional device mesh dimensions.
            mesh_axes (typing.Sequence[str] | None): Optional device mesh axis names (e.g., ['dp', 'tp', 'pp']).
        """
        super().__init__(axes=tuple(mesh_mapping))
        self.mesh = mesh
        self.mesh_mapping = tuple(mesh_mapping)
        self.mesh_shape = tuple(mesh_shape) if mesh_shape is not None else None
        self.mesh_axes = tuple(mesh_axes) if mesh_axes is not None else None

    @property
    def is_sharded(self) -> bool:
        """Check if any tensor dimension is sharded across mesh axes.

        Returns:
            bool: True if at least one axis is sharded.
        """
        return any(m is not None for m in self.mesh_mapping)

    def __repr__(self) -> str:
        """Return representation.

        Returns:
            str: String representation.
        """
        return f"SPMDShardingAnnotation(mesh={self.mesh}, mesh_mapping={self.mesh_mapping})"


SPMDShardingAnnotation.model_rebuild(_types_namespace={"IRAttrValue": IRAttrValue})

ShardingValue = typing.Union["SPMDShardingAnnotation", PartitionSpec, OpValue]


def _spmd_axis_to_int(val: AttributeValue) -> int:
    """Coerce an axis attribute value to int.

    Args:
        val (AttributeValue): Raw axis value.

    Returns:
        int: Coerced integer axis.
    """
    return int(val) if isinstance(val, (int, float)) else 0


@typing.runtime_checkable
class _MeshMappingProtocol(typing.Protocol):
    """Protocol for sharding specifications exposing `mesh_mapping`."""

    mesh_mapping: Sequence[str | None]


@typing.runtime_checkable
class _MeshHolderProtocol(typing.Protocol):
    """Protocol for sharding specifications exposing `mesh`."""

    mesh: AttributeValue


class _GraphOutputsProtocol(typing.Protocol):
    """Protocol for graphs exposing an `outputs` list."""

    outputs: list[str]


def _has_mesh_mapping(val: ShardingValue) -> typing.TypeGuard[_MeshMappingProtocol]:
    """Check whether `val` exposes `mesh_mapping`.

    Args:
        val (ShardingValue): Candidate sharding specification.

    Returns:
        bool: True if `val` satisfies `_MeshMappingProtocol`.
    """
    return isinstance(val, _MeshMappingProtocol)


def _has_mesh_holder(val: ShardingValue) -> typing.TypeGuard[_MeshHolderProtocol]:
    """Check whether `val` exposes `mesh`.

    Args:
        val (ShardingValue): Candidate sharding specification.

    Returns:
        bool: True if `val` satisfies `_MeshHolderProtocol`.
    """
    return isinstance(val, _MeshHolderProtocol)


def _get_sharding_axes(sharding: ShardingValue) -> list[str]:
    """Extract non-None mesh axis names from `sharding`.

    Args:
        sharding (ShardingValue): Input `sharding` argument (sharding).

    Returns:
        list[str]: Active sharding axis names.
    """
    if not _has_mesh_mapping(sharding):
        return []
    return [str(m) for m in sharding.mesh_mapping if m is not None]


def _is_boundary_transition(inp_sharding: ShardingValue, node_sharding: ShardingValue) -> tuple[bool, bool]:
    """Check whether `inp_sharding` and `node_sharding` are sharded.

    Args:
        inp_sharding (ShardingValue): Input `inp_sharding` argument (inp sharding).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        tuple[bool, bool]: `(inp_sharded, node_sharded)` boolean flags.
    """
    inp_sharded = bool(_get_sharding_axes(inp_sharding))
    node_sharded = bool(_get_sharding_axes(node_sharding))
    return inp_sharded, node_sharded


def _create_all_gather_node(inp_id: str, node_sharding: ShardingValue) -> IRNode:
    """Create an `AllGather` collective communication node.

    Args:
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode: Constructed `AllGather` node.
    """
    return IRNode(
        id=f"{inp_id}_all_gather",
        op_type="AllGather",
        inputs=[inp_id],
        sharding=as_opt_pspec(node_sharding),
        attributes={"dispatch_early": True},
    )


def _create_reduce_scatter_node(inp_id: str, node_sharding: ShardingValue) -> IRNode:
    """Create a `ReduceScatter` collective communication node.

    Args:
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode: Constructed `ReduceScatter` node.
    """
    return IRNode(
        id=f"{inp_id}_reduce_scatter",
        op_type="ReduceScatter",
        inputs=[inp_id],
        sharding=as_opt_pspec(node_sharding),
        attributes={"dispatch_early": True},
    )


def _create_all_reduce_node(inp_id: str, node_sharding: ShardingValue) -> IRNode:
    """Create an `AllReduce` collective communication node.

    Args:
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode: Constructed `AllReduce` node.
    """
    return IRNode(
        id=f"{inp_id}_all_reduce",
        op_type="AllReduce",
        inputs=[inp_id],
        sharding=as_opt_pspec(node_sharding),
        attributes={"dispatch_early": True},
    )


def _create_all_to_all_node(inp_id: str, node_sharding: ShardingValue) -> IRNode:
    """Create an `AllToAll` collective communication node.

    Args:
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode: Constructed `AllToAll` node.
    """
    return IRNode(
        id=f"{inp_id}_all_to_all",
        op_type="AllToAll",
        inputs=[inp_id],
        sharding=as_opt_pspec(node_sharding),
        attributes={"dispatch_early": True},
    )


def _inject_all_gather(node: IRNode, idx: int, inp_id: str, node_sharding: ShardingValue) -> IRNode:
    """Inject an `AllGather` node before `node.inputs[idx]`.

    Args:
        node (IRNode): Input `node` argument (node).
        idx (int): Input `idx` argument (idx).
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode: Injected `AllGather` node.
    """
    gather_node = _create_all_gather_node(inp_id, node_sharding)
    node.inputs[idx] = gather_node.id
    return gather_node


def _inject_reduce_scatter(node: IRNode, idx: int, inp_id: str, node_sharding: ShardingValue) -> IRNode:
    """Inject a `ReduceScatter` node before `node.inputs[idx]`.

    Args:
        node (IRNode): Input `node` argument (node).
        idx (int): Input `idx` argument (idx).
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode: Injected `ReduceScatter` node.
    """
    scatter_node = _create_reduce_scatter_node(inp_id, node_sharding)
    node.inputs[idx] = scatter_node.id
    return scatter_node


def _inject_all_reduce(node: IRNode, idx: int, inp_id: str, node_sharding: ShardingValue) -> IRNode:
    """Inject an `AllReduce` node before `node.inputs[idx]`.

    Args:
        node (IRNode): Input `node` argument (node).
        idx (int): Input `idx` argument (idx).
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode: Injected `AllReduce` node.
    """
    reduce_node = _create_all_reduce_node(inp_id, node_sharding)
    node.inputs[idx] = reduce_node.id
    return reduce_node


def _inject_all_to_all(node: IRNode, idx: int, inp_id: str, node_sharding: ShardingValue) -> IRNode:
    """Inject an `AllToAll` node before `node.inputs[idx]`.

    Args:
        node (IRNode): Input `node` argument (node).
        idx (int): Input `idx` argument (idx).
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode: Injected `AllToAll` node.
    """
    atoa_node = _create_all_to_all_node(inp_id, node_sharding)
    node.inputs[idx] = atoa_node.id
    return atoa_node


_SPMD_RULES: dict[str, AttributeValue] | None = None


def _load_spmd_rules_from_manifest() -> dict[str, AttributeValue]:
    """Load merged SPMD communication and propagation rules from `passes_and_fusion.json`.

    Returns:
        dict[str, AttributeValue]: Merged SPMD rules dictionary.
    """
    rules: dict[str, AttributeValue] = {}
    manifest = get_manifest_dict("passes_and_fusion")
    prefix = "transforms/passes/spmd_mappings/"
    for key in sorted(manifest):
        if key.startswith(prefix):
            entry = manifest[key]
            if isinstance(entry, Mapping):
                rules.update(to_bounded_json_dict(entry))
    return rules


def _get_spmd_rules() -> dict[str, AttributeValue]:
    """Load and cache SPMD communication and propagation rules from compiler manifests or disk overrides.

    Returns:
        dict[str, AttributeValue]: Loaded SPMD rules dictionary.
    """
    global _SPMD_RULES
    if _SPMD_RULES is not None:
        return _SPMD_RULES
    rules: dict[str, AttributeValue] = {}
    yaml_dir = Path(__file__).parent / "spmd_mappings"
    if yaml_dir.exists():
        for filename in sorted(os.listdir(yaml_dir)):
            if filename.endswith((".yaml", ".json")):
                op_data = read_structured_file(yaml_dir / filename)
                if isinstance(op_data, Mapping):
                    rules.update(to_bounded_json_dict(op_data))
    if not rules:
        yaml_path = Path(__file__).parent / "spmd_mappings.yaml"
        if yaml_path.exists():
            parsed = read_structured_file(yaml_path)
            if isinstance(parsed, Mapping):
                rules.update(to_bounded_json_dict(parsed))
        else:
            rules = _load_spmd_rules_from_manifest()
    _SPMD_RULES = rules
    return _SPMD_RULES


def _matches_spmd_condition(
    cond: dict[str, bool | str],
    is_reduction: bool,
    is_grad: bool,
    inp_axes: list[str],
    node_axes: list[str],
) -> bool:
    """Evaluate whether a single SPMD communication condition entry matches the current transition.

    Args:
        cond (dict[str, bool | str]): Condition dictionary from communication_matrix.
        is_reduction (bool): True if the consumer node is a reduction operation.
        is_grad (bool): True if the consumer node is a gradient/adjoint operation.
        inp_axes (list[str]): Sharding axes of the input tensor.
        node_axes (list[str]): Sharding axes of the target node.

    Returns:
        bool: True if the condition matches, False otherwise.
    """
    if cond.get("default", False):
        return True
    if cond.get("is_reduction", False) and is_reduction:
        return True
    if cond.get("is_grad", False) and is_grad:
        return True
    if cond.get("axes_match") is False and cond.get("axes_length_match") is True:
        return inp_axes != node_axes and len(inp_axes) == len(node_axes)
    return False


def _determine_spmd_communication(
    node: IRNode,
    idx: int,
    inp_id: str,
    node_sharding: SPMDShardingAnnotation | ShardingValue | None,
    inp_axes: list[str],
    node_axes: list[str],
) -> IRNode | None:
    """Determine the type of SPMD communication needed using data-driven rules.

    Args:
        node (IRNode): Input `node` argument (node).
        idx (int): Input `idx` argument (idx).
        inp_id (str): Input `inp_id` argument (inp id).
        node_sharding (SPMDShardingAnnotation | ShardingValue | None): Input `node_sharding` argument (node sharding).
        inp_axes (list[str]): Input `inp_axes` argument (inp axes).
        node_axes (list[str]): Input `node_axes` argument (node axes).

    Returns:
        IRNode | None: Injected collective communication node or None.
    """
    rules = _get_spmd_rules()
    state = [bool(inp_axes), bool(node_axes)]
    raw_reds = rules.get("reductions", [])
    reductions: list[str] = [str(r) for r in raw_reds] if isinstance(raw_reds, (list, tuple)) else []
    is_reduction = node.op_type in reductions
    node_id_str = node.id if node.id else ""
    is_grad = "grad" in node_id_str or "adjoint" in node_id_str

    injected_op = "none"
    raw_comm = rules.get("communication_matrix", [])
    comm_matrix: list[dict[str, AttributeValue]] = (
        [dict(r) for r in raw_comm if isinstance(r, dict)] if isinstance(raw_comm, list) else []
    )
    for rule in comm_matrix:
        if rule.get("state") == state:
            raw_conds = rule.get("conditions", [])
            conditions: list[dict[str, bool | str]] = (
                [
                    {str(k): v for k, v in c.items() if isinstance(v, (bool, str))}
                    for c in raw_conds
                    if isinstance(c, dict)
                ]
                if isinstance(raw_conds, list)
                else []
            )
            for cond in conditions:
                if _matches_spmd_condition(cond, is_reduction, is_grad, inp_axes, node_axes):
                    injected_op = str(cond.get("inject", "none"))
                    break
            break

    injectors = {
        "AllReduce": _inject_all_reduce,
        "AllGather": _inject_all_gather,
        "ReduceScatter": _inject_reduce_scatter,
        "AllToAll": _inject_all_to_all,
    }
    injector = injectors.get(injected_op)
    return injector(node, idx, inp_id, node_sharding) if injector is not None else None


def _process_spmd_input(
    node: IRNode, idx: int, inp_id: str, graph: IRGraph, node_sharding: ShardingValue
) -> IRNode | None:
    """Inspect a single node input and inject collective communication if sharding transitions require it.

    Args:
        node (IRNode): Input `node` argument (node).
        idx (int): Input `idx` argument (idx).
        inp_id (str): Input `inp_id` argument (inp id).
        graph (IRGraph): Input `graph` argument (graph).
        node_sharding (ShardingValue): Input `node_sharding` argument (node sharding).

    Returns:
        IRNode | None: Injected collective node or None.
    """
    if inp_id not in graph.nodes:
        return None

    inp_node = graph.nodes[inp_id]
    inp_sharding = inp_node.sharding

    if not inp_sharding:
        return None

    inp_axes = _get_sharding_axes(inp_sharding)
    node_axes = _get_sharding_axes(node_sharding)

    return _determine_spmd_communication(
        node,
        idx,
        inp_id,
        node_sharding if isinstance(node_sharding, SPMDShardingAnnotation) else None,
        inp_axes,
        node_axes,
    )


def _process_spmd_node(node: IRNode, graph: IRGraph) -> tuple[bool, list[IRNode]]:
    """Process all inputs of `node` for SPMD collective injection.

    Args:
        node (IRNode): Input `node` argument (node).
        graph (IRGraph): Input `graph` argument (graph).

    Returns:
        tuple[bool, list[IRNode]]: `(modified, injected_nodes)`.
    """
    modified = False
    injected_nodes = []

    node_sharding = node.sharding
    if not node_sharding:
        return False, []

    for idx, inp_id in enumerate(list(node.inputs)):
        inj_node = _process_spmd_input(node, idx, inp_id, graph, node_sharding)
        if inj_node:
            injected_nodes.append(inj_node)
            modified = True

    return modified, injected_nodes


def inject_spmd_communication_pass(graph: IRGraph) -> bool:
    """Injects all_gather, reduce_scatter, all_reduce for SPMD execution.

    Args:
        graph (IRGraph): Input `graph` argument (graph).

    Returns:
        bool: True if graph was modified.
    """
    modified = False
    new_nodes = {}

    for node_id, node in list(graph.nodes.items()):
        new_nodes[node_id] = node

        node_modified, injected = _process_spmd_node(node, graph)
        if node_modified:
            modified = True

        for inj_node in injected:
            new_nodes[inj_node.id] = inj_node

    from ml_switcheroo_ir import NodeDict

    graph.nodes = NodeDict(new_nodes)
    return modified


def _set_collective_attribute(node: IRNode) -> None:
    """Set the collective communication attribute on a sharded reduction/contracting node.

    Args:
        node (IRNode): Node requiring collective reduction or scatter.
    """
    if node.attributes.get("requires_scatter") or node.attributes.get("requires_reduce_scatter"):
        node.attributes["inject_collective"] = "ReduceScatter"
    else:
        node.attributes["inject_collective"] = "AllReduce"


def _propagate_elementwise_sharding(node: IRNode, graph: IRGraph) -> bool:
    """Propagate sharding from the first sharded input to an elementwise or convolution node.

    Args:
        node (IRNode): Target node.
        graph (IRGraph): Computation graph.

    Returns:
        bool: True if sharding was propagated, False otherwise.
    """
    for inp_id in node.inputs:
        inp_node = graph.nodes.get(inp_id)
        if inp_node and inp_node.sharding is not None:
            node.sharding = inp_node.sharding
            return True
    return False


def _propagate_matmul_sharding(node: IRNode, graph: IRGraph) -> bool:
    """Propagate sharding across matrix multiplication operations.

    Args:
        node (IRNode): MatMul/Linear IR node.
        graph (IRGraph): Computation graph.

    Returns:
        bool: True if sharding was propagated, False otherwise.
    """
    lhs = graph.nodes.get(node.inputs[0])
    rhs = graph.nodes.get(node.inputs[1])
    lhs_sharding: ShardingValue = lhs.sharding if lhs else None
    rhs_sharding: ShardingValue = rhs.sharding if rhs else None

    lhs_map: list[str | None] = list(lhs_sharding.mesh_mapping) if _has_mesh_mapping(lhs_sharding) else []
    rhs_map: list[str | None] = list(rhs_sharding.mesh_mapping) if _has_mesh_mapping(rhs_sharding) else []
    if not lhs_map and not rhs_map:
        return False

    lhs_mesh = lhs_sharding.mesh if _has_mesh_holder(lhs_sharding) else None
    rhs_mesh = rhs_sharding.mesh if _has_mesh_holder(rhs_sharding) else None
    mesh = lhs_mesh or rhs_mesh
    while len(lhs_map) < 2:
        lhs_map.insert(0, None)
    while len(rhs_map) < 2:
        rhs_map.append(None)

    lhs_contracting = lhs_map[-1]
    rhs_contracting = rhs_map[-2]
    out_mapping = list(lhs_map[:-1]) + [rhs_map[-1]]

    if lhs_contracting is not None and lhs_contracting == rhs_contracting:
        cleaned_mapping = [m if m != lhs_contracting else None for m in out_mapping]
        node.sharding = SPMDShardingAnnotation(mesh, cleaned_mapping)
        _set_collective_attribute(node)
    elif (lhs_map[-2] is not None and rhs_contracting is None) or (rhs_map[-1] is not None and lhs_contracting is None):
        node.sharding = SPMDShardingAnnotation(mesh, out_mapping)
    else:
        node.sharding = as_opt_pspec(lhs_sharding or rhs_sharding)
    return True


def _propagate_reduction_sharding(node: IRNode, graph: IRGraph) -> bool:
    """Propagate sharding across reduction operations.

    Args:
        node (IRNode): Reduction IR node.
        graph (IRGraph): Computation graph.

    Returns:
        bool: True if sharding was propagated, False otherwise.
    """
    inp = graph.nodes.get(node.inputs[0])
    inp_sharding: ShardingValue = inp.sharding if inp else None
    if inp_sharding is None:
        return False

    inp_map: list[str | None] = list(inp_sharding.mesh_mapping) if _has_mesh_mapping(inp_sharding) else []
    mesh = inp_sharding.mesh if _has_mesh_holder(inp_sharding) else None
    reduce_axis = node.attributes.get("axis", node.attributes.get("axes", 0))
    raw_axes = (
        [_spmd_axis_to_int(a) for a in reduce_axis]
        if isinstance(reduce_axis, (list, tuple))
        else [_spmd_axis_to_int(reduce_axis)]
    )
    norm_reduce_axes = {a if a >= 0 else a + len(inp_map) for a in raw_axes}

    is_reduced_dim_sharded = False
    out_map: list[str | None] = []
    for dim_idx, m in enumerate(inp_map):
        if dim_idx in norm_reduce_axes:
            if m is not None:
                is_reduced_dim_sharded = True
        else:
            out_map.append(m)

    node.sharding = SPMDShardingAnnotation(mesh, out_map or [None])
    if is_reduced_dim_sharded:
        _set_collective_attribute(node)
    return True


def _extract_rule_ops(prop_rules: dict[str, AttributeValue], key: str, default: list[str]) -> set[str]:
    """Extract set of operation names for a propagation rule category.

    Args:
        prop_rules (dict[str, AttributeValue]): Propagation rules dictionary.
        key (str): Category key.
        default (list[str]): Default list of operation names.

    Returns:
        set[str]: Set of operation names.
    """
    entry = prop_rules.get(key)
    ops = entry.get("ops", default) if isinstance(entry, dict) else default
    return {str(o) for o in ops} if isinstance(ops, list) else set(default)


def propagate_sharding(graph: IRGraph) -> bool:
    """Propagate sharding annotations across matmul, reduction, and elementwise nodes.

    Args:
        graph (IRGraph): Target computation graph.

    Returns:
        bool: True if any node sharding was updated.
    """
    rules = _get_spmd_rules()
    raw_prop = rules.get("propagation_rules", {})
    prop_rules = raw_prop if isinstance(raw_prop, dict) else {}
    raw_reds = rules.get("reductions", [])
    top_reductions = {str(r) for r in raw_reds} if isinstance(raw_reds, list) else set()

    elementwise_ops = _extract_rule_ops(prop_rules, "elementwise", []) | {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Neg",
        "Relu",
        "GELU",
        "Sigmoid",
        "Tanh",
    }
    matmul_ops = _extract_rule_ops(prop_rules, "matmul", ["MatMul", "BatchMatMul"]) | {
        "MatMul",
        "BatchMatMul",
        "Dot",
        "Linear",
    }
    reduction_ops = _extract_rule_ops(prop_rules, "reductions", []) | top_reductions | {"Sum"}
    conv_ops = _extract_rule_ops(prop_rules, "spatial_conv", ["Conv1D", "Conv2D", "Conv3D"])

    modified = False
    for node in graph.nodes.values():
        if node.sharding is not None:
            continue

        op_type = node.op_type
        if op_type in elementwise_ops:
            modified = _propagate_elementwise_sharding(node, graph) or modified
        elif op_type in matmul_ops and len(node.inputs) >= 2:
            modified = _propagate_matmul_sharding(node, graph) or modified
        elif (op_type in reduction_ops or op_type.startswith("Reduce")) and len(node.inputs) >= 1:
            modified = _propagate_reduction_sharding(node, graph) or modified
        elif op_type in conv_ops and len(node.inputs) >= 1:
            modified = _propagate_elementwise_sharding(node, graph) or modified

    return modified


def spmd_partitioning_pass(graph: IRGraph) -> bool:
    """Execute complete SPMD partitioning: sharding propagation and communication injection.

    Args:
        graph (IRGraph): The IR graph to partition.

    Returns:
        bool: True if the graph was modified.
    """
    prop_modified = propagate_sharding(graph)
    comm_modified = inject_spmd_communication_pass(graph)

    collective_injected = False
    for node_id, node in list(graph.nodes.items()):
        coll_type = node.attributes.get("inject_collective")
        if coll_type in ("AllReduce", "ReduceScatter", "AllGather", "AllToAll"):
            node.attributes.pop("inject_collective", None)
            coll_id = f"{node_id}_all_reduce" if coll_type == "AllReduce" else f"{node_id}_{str(coll_type).lower()}"
            if coll_id not in graph.nodes:
                if coll_type == "AllReduce":
                    coll_node = _create_all_reduce_node(node_id, node.sharding)
                elif coll_type == "ReduceScatter":
                    coll_node = _create_reduce_scatter_node(node_id, node.sharding)
                elif coll_type == "AllGather":
                    coll_node = _create_all_gather_node(node_id, node.sharding)
                else:
                    coll_node = _create_all_to_all_node(node_id, node.sharding)
                coll_node.id = coll_id
                coll_node.outputs.clear()
                coll_node.outputs.append(coll_id)
                for other_node in graph.nodes.values():
                    if other_node.id != coll_id and node_id in other_node.inputs:
                        other_node.inputs = [coll_id if inp == node_id else inp for inp in other_node.inputs]
                if node_id in graph.outputs:
                    graph.outputs = [coll_id if out == node_id else out for out in graph.outputs]
                graph.nodes[coll_id] = coll_node
                collective_injected = True

    return prop_modified or comm_modified or collective_injected


def sharding_to_lattice_elem(sharding: PartitionSpec | None) -> ShardingLatticeElem:
    """Project a ``PartitionSpec`` or ``SPMDShardingAnnotation`` into a canonical ``ShardingLatticeElem``.

    Args:
        sharding (PartitionSpec | None): Node sharding specification or ``None``.

    Returns:
        ShardingLatticeElem: ``bottom()`` when replicated/unspecified, else canonical axis sharding element.
    """
    if sharding is None:
        return ShardingLatticeElem.bottom()
    normalized: list[str | None] = []
    for axis in sharding.axes:
        if axis is None:
            normalized.append(None)
        elif isinstance(axis, (str, int)):
            normalized.append(str(axis))
        else:
            normalized.append("+".join(str(sub_ax) for sub_ax in axis))
    return ShardingLatticeElem.from_axes(normalized)


def join_input_shardings_lattice(node: IRNode, graph: IRGraph) -> ShardingLatticeElem:
    """Fold all upstream input shardings of ``node`` in ``graph`` over ``COMPILER_SHARDING_MONOID``.

    Args:
        node (IRNode): Consumer IR node whose input shardings are being joined.
        graph (IRGraph): Enclosing computation graph.

    Returns:
        ShardingLatticeElem: Least upper bound sharding (``top()`` when upstream inputs conflict).
    """
    acc = COMPILER_SHARDING_MONOID.empty()
    for inp_id in node.inputs:
        inp_node = graph.nodes.get(inp_id)
        if inp_node is not None:
            inp_elem = sharding_to_lattice_elem(as_opt_pspec(inp_node.sharding))
            acc = COMPILER_SHARDING_MONOID.semigroup.combine(acc, inp_elem)
    return acc
