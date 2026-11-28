"""Forward-mode ``jvp`` / ``jvp_proven`` and ``hvp`` / ``hvp_proven`` graph transformation APIs."""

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
    topological_sort,
)

import ml_switcheroo_compiler.transforms.autodiff as _ad_mod
from ml_switcheroo_compiler.core.errors import AutodiffFault, MissingJVPRuleError, _opt_node_id
from ml_switcheroo_compiler.grad.typeclasses import SCALAR_TANGENT_MONOID
from ml_switcheroo_compiler.ir.core import unstash_attribute_subgraphs
from ml_switcheroo_compiler.transforms._autodiff_grad_api import _prove_acyclic_ad_graph
from ml_switcheroo_compiler.transforms._autodiff_jvp_core import _process_jvp_node
from ml_switcheroo_compiler.transforms._autodiff_vjp_core import _copy_graph


def _forward_pass_jvp(
    new_graph: IRGraph,
    sorted_nodes: Sequence[LogicalNode],
    tangents: dict[str, str],
) -> None:
    """Perform the forward pass to compute JVP.

    Args:
        new_graph (IRGraph): The target IR graph.
        sorted_nodes (Sequence[LogicalNode]): Topologically sorted list of IR nodes.
        tangents (dict[str, str]): Mapping of node IDs to tangent node IDs.
    """
    for node in sorted_nodes:
        _process_jvp_node(new_graph, node, tangents)


def _validate_jvp_args(
    graph: LogicalGraph,
    primals: list[str],
    tangents: list[str],
    outputs: list[str],
) -> AutodiffFault | None:
    """Validate JVP argument lengths and output node membership.

    Args:
        graph (LogicalGraph): Primal computation graph.
        primals (list[str]): Primal input node IDs.
        tangents (list[str]): Input tangent node IDs.
        outputs (list[str]): Target output node IDs.

    Returns:
        AutodiffFault | None: ``None`` if valid, else ``AutodiffFault``.
    """
    if len(primals) != len(tangents):
        return AutodiffFault(
            mode="jvp",
            op_type=None,
            node_id=None,
            reason="primals and tangents must have the same length",
        )
    missing_out = next((oid for oid in outputs if oid not in graph.nodes), None)
    if missing_out is not None:
        return AutodiffFault(
            mode="jvp",
            op_type=None,
            node_id=_opt_node_id(missing_out),
            reason=f"Output node '{missing_out}' not found in graph.",
        )
    return None


def _run_jvp_forward_sweep(
    new_graph: LogicalGraph,
    sorted_nodes: list[LogicalNode],
    tangents_map: dict[str, str],
) -> AutodiffFault | None:
    """Run ``_forward_pass_jvp`` and convert any raised exception into an ``AutodiffFault``.

    Args:
        new_graph (LogicalGraph): Cloned JVP graph.
        sorted_nodes (list[LogicalNode]): Topologically sorted primal nodes.
        tangents_map (dict[str, str]): Mutable node-ID to tangent-ID map.

    Returns:
        AutodiffFault | None: ``None`` on success, else ``AutodiffFault``.
    """
    try:
        _ad_mod._forward_pass_jvp(new_graph, sorted_nodes, tangents_map)
    except MissingJVPRuleError as exc:
        return (
            exc.domain_error
            if isinstance(exc.domain_error, AutodiffFault)
            else AutodiffFault(mode="jvp", op_type=None, node_id=None, reason=str(exc))
        )
    except ValueError as exc:
        return AutodiffFault(mode="jvp", op_type=None, node_id=None, reason=str(exc))
    return None


def _materialize_output_tangents(
    new_graph: LogicalGraph,
    outputs: list[str],
    tangents_map: dict[str, str],
) -> list[str]:
    """Extract output tangent IDs, emitting ``0.0`` constants via ``SCALAR_TANGENT_MONOID`` when absent.

    Args:
        new_graph (LogicalGraph): Target JVP graph.
        outputs (list[str]): Requested output primal node IDs.
        tangents_map (dict[str, str]): Computed tangent node IDs.

    Returns:
        list[str]: Output tangent node IDs corresponding to ``outputs``.
    """
    zero_elem = SCALAR_TANGENT_MONOID.empty()
    out_tangents: list[str] = []
    for out in outputs:
        if out in tangents_map:
            out_tangents.append(tangents_map[out])
        else:
            zero_id = f"jvp_zeros_{uuid.uuid4().hex[:6]}"
            new_graph.nodes[zero_id] = LogicalNode(
                id=zero_id,
                op_type="Constant",
                attributes={"value": zero_elem.value},
                shape_metadata=new_graph.nodes[out].shape_metadata,
            )
            out_tangents.append(zero_id)
    return out_tangents


def jvp_proven(
    graph: LogicalGraph,
    primals: list[str],
    tangents: list[str],
    outputs: list[str],
) -> Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]:
    """Construct a proven forward-mode JVP graph via ``DifferentiableOpDictionary`` & ``ScalarTangentElem``.

    Args:
        graph (LogicalGraph): Primal computation graph.
        primals (list[str]): Primal input node IDs.
        tangents (list[str]): Input tangent node IDs matching ``primals``.
        outputs (list[str]): Output primal node IDs whose tangents are requested.

    Returns:
        Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]: ``Ok(proven_jvp_graph)`` or ``Err(AutodiffFault)``.
    """
    arg_fault = _validate_jvp_args(graph, primals, tangents, outputs)
    if arg_fault is not None:
        return Err(arg_fault)

    new_graph = _copy_graph(graph)
    sorted_nodes = topological_sort(new_graph)

    tangents_map: dict[str, str] = dict(zip(primals, tangents))
    sweep_fault = _run_jvp_forward_sweep(new_graph, sorted_nodes, tangents_map)
    if sweep_fault is not None:
        return Err(sweep_fault)

    new_graph.outputs = _materialize_output_tangents(new_graph, outputs, tangents_map)
    return _prove_acyclic_ad_graph(new_graph, "jvp")


def jvp(graph: LogicalGraph, primals: list[str], tangents: list[str], outputs: list[str]) -> LogicalGraph:
    """Execute forward-mode ``jvp`` delegating to ``jvp_proven``.

    Args:
        graph (LogicalGraph): Primal computation graph.
        primals (list[str]): Primal input node IDs.
        tangents (list[str]): Tangent input node IDs.
        outputs (list[str]): Output node IDs.

    Returns:
        LogicalGraph: Differentiated forward-mode JVP computation graph.

    Raises:
        MissingJVPRuleError: If JVP rule invocation or signature matching fails.
        ValueError: If arguments are mismatched, ``graph`` has a cycle, or a JVP rule is unregistered.
    """
    res = jvp_proven(graph, primals, tangents, outputs)
    if isinstance(res, Ok):
        return unstash_attribute_subgraphs(res.value.graph)
    fault = res.error
    if "Failed to execute JVP rule" in fault.reason or "No valid JVP rule signature" in fault.reason:
        raise MissingJVPRuleError(fault.reason, domain_error=fault)
    raise ValueError(fault.reason)


def _compose_hvp_mode(
    graph: LogicalGraph,
    primals: list[str],
    tangents: list[str],
    outputs: list[str],
    mode: str,
    projected_tangents: list[str] | None,
) -> LogicalGraph:
    """Compose ``grad`` and ``jvp`` in ``mode`` order for Hessian-vector product evaluation.

    Args:
        graph (LogicalGraph): Base computation graph.
        primals (list[str]): Primal input node IDs.
        tangents (list[str]): Input tangent node IDs.
        outputs (list[str]): Target output node IDs.
        mode (str): ``'forward-over-reverse'`` or ``'reverse-over-forward'``.
        projected_tangents (list[str] | None): Optional cotangent projection IDs.

    Returns:
        LogicalGraph: Composed HVP graph.

    Raises:
        ValueError: If ``mode`` is unknown or multiple outputs lack ``projected_tangents``.
    """
    if mode == "forward-over-reverse":
        if projected_tangents is not None:
            cot_dict = dict(zip(outputs, projected_tangents))
            grad_graph = _ad_mod.grad(graph, primals, outputs, cotangent_id=cot_dict)
        elif len(outputs) == 1:
            grad_graph = _ad_mod.grad(graph, primals, outputs[0])
        else:
            raise ValueError(
                "hvp requires a single output node when using forward-over-reverse mode without projected_tangents"
            )
        return _ad_mod.jvp(grad_graph, primals, tangents, grad_graph.outputs)

    if mode == "reverse-over-forward":
        jvp_graph = _ad_mod.jvp(graph, primals, tangents, outputs)
        jvp_outputs = jvp_graph.outputs
        if projected_tangents is not None:
            cot_dict = dict(zip(jvp_outputs, projected_tangents))
            return _ad_mod.grad(jvp_graph, primals, jvp_outputs, cotangent_id=cot_dict)
        if len(jvp_outputs) == 1:
            return _ad_mod.grad(jvp_graph, primals, jvp_outputs[0])
        raise ValueError(
            "hvp requires a single output node when using reverse-over-forward mode without projected_tangents"
        )

    raise ValueError(f"Unknown HVP mode: {mode}")


def _hvp_result(
    graph: LogicalGraph,
    primals: list[str],
    tangents: list[str],
    outputs: list[str],
    mode: str = "forward-over-reverse",
    projected_tangents: list[str] | None = None,
) -> Result[AutodiffFault, LogicalGraph]:
    """Compute Hessian-vector product graph returning ``Result[AutodiffFault, LogicalGraph]``.

    Args:
        graph (LogicalGraph): Base computation graph.
        primals (list[str]): Input primal variable node IDs.
        tangents (list[str]): Tangent vector node IDs corresponding to ``primals``.
        outputs (list[str]): Output node IDs to differentiate.
        mode (str): HVP computation mode (``'forward-over-reverse'`` or ``'reverse-over-forward'``).
        projected_tangents (list[str] | None): Optional cotangent projection node IDs.

    Returns:
        Result[AutodiffFault, LogicalGraph]: ``Ok(hvp_graph)`` or ``Err(AutodiffFault)``.
    """
    try:
        return Ok(_compose_hvp_mode(graph, primals, tangents, outputs, mode, projected_tangents))
    except MissingJVPRuleError as exc:
        fault = (
            exc.domain_error
            if isinstance(exc.domain_error, AutodiffFault)
            else AutodiffFault(mode="jacobian", op_type=None, node_id=None, reason=str(exc))
        )
        return Err(fault)
    except ValueError as exc:
        return Err(AutodiffFault(mode="jacobian", op_type=None, node_id=None, reason=str(exc)))


def hvp_proven(
    graph: LogicalGraph,
    primals: list[str],
    tangents: list[str],
    outputs: list[str],
    mode: str = "forward-over-reverse",
    projected_tangents: list[str] | None = None,
) -> Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]:
    """Construct a proven Hessian-vector product (HVP) graph via ``grad_proven`` and ``jvp_proven``.

    Args:
        graph (LogicalGraph): Base computation graph.
        primals (list[str]): Input primal variable node IDs.
        tangents (list[str]): Tangent vector node IDs corresponding to ``primals``.
        outputs (list[str]): Output node IDs to differentiate.
        mode (str): HVP computation mode (``'forward-over-reverse'`` or ``'reverse-over-forward'``).
        projected_tangents (list[str] | None): Optional cotangent projection node IDs.

    Returns:
        Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]: ``Ok(proven_hvp_graph)`` or ``Err(AutodiffFault)``.
    """
    raw_res = _hvp_result(graph, primals, tangents, outputs, mode=mode, projected_tangents=projected_tangents)
    if isinstance(raw_res, Err):
        return raw_res
    return _prove_acyclic_ad_graph(raw_res.value, "jacobian")


def hvp(
    graph: LogicalGraph,
    primals: list[str],
    tangents: list[str],
    outputs: list[str],
    mode: str = "forward-over-reverse",
    projected_tangents: list[str] | None = None,
) -> LogicalGraph:
    """Evaluate Hessian-vector product (HVP) delegating to ``_hvp_result``.

    Args:
        graph (LogicalGraph): Base computation graph.
        primals (list[str]): Input primal variable node IDs.
        tangents (list[str]): Tangent vector node IDs corresponding to ``primals``.
        outputs (list[str]): Output node IDs to differentiate.
        mode (str): HVP computation mode (``'forward-over-reverse'`` or ``'reverse-over-forward'``).
        projected_tangents (list[str] | None): Optional cotangent projection node IDs.

    Returns:
        LogicalGraph: Graph computing the Hessian-vector product.

    Raises:
        MissingJVPRuleError: If an active operation lacks a required JVP/VJP rule.
        ValueError: If mode or output arity arguments are invalid.
    """
    res = _hvp_result(graph, primals, tangents, outputs, mode=mode, projected_tangents=projected_tangents)
    if isinstance(res, Ok):
        return res.value
    fault = res.error
    is_jvp_exec_err = (
        fault.mode == "vjp"
        or "Failed to execute JVP rule" in fault.reason
        or "No valid JVP rule signature" in fault.reason
    )
    if is_jvp_exec_err:
        raise MissingJVPRuleError(fault.reason, domain_error=fault)
    raise ValueError(fault.reason)
