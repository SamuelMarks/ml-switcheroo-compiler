"""Reverse-mode ``grad`` and ``grad_proven`` graph transformation entry points."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    Err,
    IRGraph,
    LogicalGraph,
    LogicalNode,
    Ok,
    ProvenGraph,
    Result,
    prove_acyclic_sorted,
    topological_sort,
)

import ml_switcheroo_compiler.transforms.autodiff as _ad_mod
from ml_switcheroo_compiler.core.errors import AutodiffFault, AutodiffMode, MissingJVPRuleError, _opt_node_id
from ml_switcheroo_compiler.grad.typeclasses import GraphCotangentElem, TangentKind, build_graph_cotangent_monoid
from ml_switcheroo_compiler.ir.core import stash_attribute_subgraphs, unstash_attribute_subgraphs
from ml_switcheroo_compiler.transforms._autodiff_pre_post_norm import (
    canonicalize_post_autodiff_graph,
    normalize_primal_for_autodiff,
)
from ml_switcheroo_compiler.transforms._autodiff_vjp_core import (
    _copy_graph,
    _get_reachable_from_output,
)


def _extract_gradients(
    new_graph: LogicalGraph,
    wrt: list[str],
    adjoints: dict[str, str],
) -> list[str]:
    """Extract requested gradients, materializing ``GraphCotangentElem.no_tangent()`` / ``zero()`` as ``0.0``.

    Args:
        new_graph (LogicalGraph): Target reverse-mode graph.
        wrt (list[str]): Target primal node IDs.
        adjoints (dict[str, str]): Accumulated cotangent node IDs.

    Returns:
        list[str]: Output gradient node IDs matching ``wrt``.

    Raises:
        ValueError: If any node ID in ``wrt`` does not exist in ``new_graph``.
    """
    monoid = build_graph_cotangent_monoid(new_graph)
    grad_outputs: list[str] = []
    for w in wrt:
        if w not in new_graph.nodes and w not in new_graph.inputs:
            msg = f"Target node '{w}' not found in graph."
            raise ValueError(msg)

        elem = (
            GraphCotangentElem(kind=TangentKind.VALUE, node_id=adjoints[w])
            if w in adjoints
            else GraphCotangentElem.no_tangent()
        )
        if elem.kind == TangentKind.VALUE and elem.node_id is not None:
            grad_outputs.append(elem.node_id)
        else:
            _ = monoid.empty()
            zero_id = f"grad_zeros_{uuid.uuid4().hex[:6]}"
            w_node = new_graph.nodes.get(w)
            w_spec = new_graph.input_specs.get(w)
            zero_shape = (
                w_node.shape_metadata
                if w_node is not None
                else (
                    tuple(d if isinstance(d, (int, str)) else str(d) for d in w_spec.shape)
                    if w_spec is not None
                    else ()
                )
            )
            zeros_node = LogicalNode(
                id=zero_id,
                op_type="Constant",
                attributes={"value": 0.0},
                shape_metadata=zero_shape,
            )
            new_graph.nodes[zero_id] = zeros_node
            grad_outputs.append(zero_id)
    return grad_outputs


def _maybe_vectorize_graph(graph: LogicalGraph) -> LogicalGraph:
    """Lower Vmap nodes in the graph before differentiation if any exist.

    Args:
        graph (LogicalGraph): The input graph.

    Returns:
        LogicalGraph: Graph with Vmap nodes vectorized.
    """
    if not any(n.op_type == "Vmap" for n in graph.nodes.values()):
        return graph

    from ml_switcheroo_ir import IRNode

    from ml_switcheroo_compiler.transforms.passes.vectorization import vectorization_pass

    ir_g = IRGraph(name=graph.name)
    ir_g.inputs = list(graph.inputs)
    ir_g.outputs = list(graph.outputs)
    for nid, n in graph.nodes.items():
        ir_g.nodes[nid] = n if type(n) is IRNode else IRNode(**n.model_dump())
    return vectorization_pass(ir_g)


def _init_adjoints(
    new_graph: LogicalGraph,
    output_ids: list[str],
    cotangent_id: str | Sequence[str] | dict[str, str] | None,
) -> dict[str, str]:
    """Initialize output adjoints for reverse-mode autodiff.

    Args:
        new_graph (LogicalGraph): The gradient computation graph.
        output_ids (list[str]): Target output node IDs.
        cotangent_id (str | Sequence[str] | dict[str, str] | None): Optional seed cotangent(s).

    Returns:
        dict[str, str]: Initial mapping of node IDs to adjoint node IDs.
    """
    adjoints: dict[str, str] = {}
    if cotangent_id is not None:
        if isinstance(cotangent_id, dict):
            adjoints.update(cotangent_id)
        elif isinstance(cotangent_id, str):
            for oid in output_ids:
                adjoints[oid] = cotangent_id
        else:
            for oid, cid in zip(output_ids, cotangent_id):
                adjoints[oid] = cid
        return adjoints

    for oid in output_ids:
        one_id = f"grad_ones_{uuid.uuid4().hex[:6]}"
        target_node = new_graph.nodes[oid]
        target_shape = target_node.shape_metadata
        ones_node = LogicalNode(
            id=one_id,
            op_type="Constant",
            attributes={"value": 1.0},
            shape_metadata=target_shape,
        )
        new_graph.nodes[one_id] = ones_node
        adjoints[oid] = one_id
    return adjoints


def _run_backward_and_extract(
    new_graph: LogicalGraph,
    sorted_nodes: list[LogicalNode],
    reachable_from_output: set[str],
    adjoints: dict[str, str],
    wrt: list[str],
) -> AutodiffFault | None:
    """Execute backward pass and extract requested gradients, returning ``AutodiffFault`` on failure.

    Args:
        new_graph (LogicalGraph): Cloned gradient graph.
        sorted_nodes (list[LogicalNode]): Topologically sorted primal nodes.
        reachable_from_output (set[str]): Ancestor node IDs contributing to outputs.
        adjoints (dict[str, str]): Seeded cotangent mapping.
        wrt (list[str]): Target primal node IDs.

    Returns:
        AutodiffFault | None: ``None`` on success, else structured ``AutodiffFault``.
    """
    try:
        _ad_mod._backward_pass(new_graph, sorted_nodes, reachable_from_output, adjoints)
        new_graph.outputs = _extract_gradients(new_graph, wrt, adjoints)
    except MissingJVPRuleError as exc:
        return (
            exc.domain_error
            if isinstance(exc.domain_error, AutodiffFault)
            else AutodiffFault(mode="vjp", op_type=None, node_id=None, reason=str(exc))
        )
    except ValueError as exc:
        return AutodiffFault(mode="grad", op_type=None, node_id=None, reason=str(exc))
    return None


def _prove_acyclic_ad_graph(
    graph: LogicalGraph,
    mode: AutodiffMode,
) -> Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]:
    """Freeze and prove ``graph`` acyclic after stashing attribute subgraphs.

    Args:
        graph (LogicalGraph): Differentiated graph.
        mode (AutodiffMode): Active differentiation mode.

    Returns:
        Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]: ``Ok(proven)`` or ``Err(AutodiffFault)``.
    """
    proven_res = prove_acyclic_sorted(stash_attribute_subgraphs(graph))
    if isinstance(proven_res, Ok):
        return Ok(proven_res.value)
    return Err(AutodiffFault(mode=mode, op_type=None, node_id=None, reason=str(proven_res.error)))


def grad_proven(
    graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
    wrt: list[str],
    output_id: str | Sequence[str],
    cotangent_id: str | Sequence[str] | dict[str, str] | None = None,
) -> Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]:
    """Construct a proven reverse-mode gradient graph via ``DifferentiableOpDictionary`` & ``TangentMonoid``.

    Args:
        graph (LogicalGraph | ProvenGraph[AcyclicSortedPhase]): Forward computation graph or proven witness.
        wrt (list[str]): Primal node IDs with respect to which gradients are computed.
        output_id (str | Sequence[str]): Target scalar or seeded output node ID(s).
        cotangent_id (str | Sequence[str] | dict[str, str] | None): Optional seed cotangent(s).

    Returns:
        Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]: ``Ok(proven_grad_graph)`` or ``Err(AutodiffFault)``.
    """
    raw_graph = graph.graph if isinstance(graph, ProvenGraph) else graph
    lowered = normalize_primal_for_autodiff(_maybe_vectorize_graph(raw_graph))
    output_ids: list[str] = [output_id] if isinstance(output_id, str) else list(output_id)
    missing_oid = next((oid for oid in output_ids if oid not in lowered.nodes), None)
    if missing_oid is not None:
        return Err(
            AutodiffFault(
                mode="grad",
                op_type=None,
                node_id=_opt_node_id(missing_oid),
                reason=f"Output node '{missing_oid}' not found in graph.",
            )
        )

    new_graph = _copy_graph(lowered)
    sorted_nodes = topological_sort(new_graph)

    reachable_from_output: set[str] = set()
    for oid in output_ids:
        reachable_from_output.update(_get_reachable_from_output(sorted_nodes, oid))

    adjoints = _init_adjoints(new_graph, output_ids, cotangent_id)
    bwd_fault = _run_backward_and_extract(new_graph, sorted_nodes, reachable_from_output, adjoints, wrt)
    if bwd_fault is not None:
        return Err(bwd_fault)

    canonical_grad = canonicalize_post_autodiff_graph(new_graph, wrt_ids=wrt)
    return _prove_acyclic_ad_graph(canonical_grad, "grad")


def grad(
    graph: LogicalGraph,
    wrt: list[str],
    output_id: str | Sequence[str],
    cotangent_id: str | Sequence[str] | dict[str, str] | None = None,
) -> LogicalGraph:
    """Execute reverse-mode ``grad`` delegating to ``grad_proven``.

    Args:
        graph (LogicalGraph): Input computation graph.
        wrt (list[str]): Primal node IDs to differentiate with respect to.
        output_id (str | Sequence[str]): Target output node ID(s).
        cotangent_id (str | Sequence[str] | dict[str, str] | None): Optional seed cotangent(s).

    Returns:
        LogicalGraph: Differentiated reverse-mode computation graph.

    Raises:
        MissingJVPRuleError: If an encountered active operation lacks a VJP rule.
        CyclicGraphError: If ``graph`` contains a cycle.
        ValueError: If ``output_id``, ``wrt``, or VJP arity is invalid.
    """
    res = grad_proven(graph, wrt, output_id, cotangent_id=cotangent_id)
    if isinstance(res, Ok):
        return unstash_attribute_subgraphs(res.value.graph)
    fault = res.error
    if fault.mode == "vjp":
        raise MissingJVPRuleError(fault.reason, domain_error=fault)
    raise ValueError(fault.reason)
