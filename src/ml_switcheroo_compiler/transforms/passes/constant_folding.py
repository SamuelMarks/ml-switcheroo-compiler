"""Constant Folding pass delegating foundational propagation to ``ml_switcheroo_ir.transforms``."""

from __future__ import annotations

import logging
import typing
from collections.abc import Callable

from ml_switcheroo_ir import AcyclicSortedPhase, AttributeValue, Endo, IRGraph, IRNode, LogicalGraph, LogicalNode
from ml_switcheroo_ir.transforms import (
    AcyclicGraphPass,
    GraphTransformPass,
    lift_acyclic_pass,
    propagate_shapes_and_constants,
)

from ml_switcheroo_compiler.backends.registry import BackendRegistry, get_active_backend
from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs
from ml_switcheroo_compiler.core.errors import UnimplementedMathError
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.interpreter import evaluate_graph
from ml_switcheroo_compiler.interpreter.evaluator import InterpreterValue
from ml_switcheroo_compiler.ir.core import (
    clone_logical_graph,
    ensure_attr_val,
    stash_attribute_subgraphs,
    sync_logical_graph_inplace,
    unstash_attribute_subgraphs,
)
from ml_switcheroo_compiler.transforms.pass_manager import DAGTopologicalSorter
from ml_switcheroo_compiler.transforms.typeclasses import TypedCompilerPass, lift_endo_to_acyclic_pass


@typing.runtime_checkable
class _SizeOneProtocol(typing.Protocol):
    """Protocol for tensor/array values exposing a ``size`` attribute."""

    size: int


@typing.runtime_checkable
class _NumelProtocol(typing.Protocol):
    """Protocol for tensor values exposing a ``.numel()`` method."""

    def numel(self) -> int:
        """Return total element count.

        Returns:
            int: Element count.
        """
        ...


@typing.runtime_checkable
class _BackendItemProtocol(typing.Protocol):
    """Protocol for backend classes/modules exposing ``.item(val)``."""

    def item(self, val: InterpreterValue) -> InterpreterValue:
        """Extract scalar item from a 1-element array.

        Args:
            val (InterpreterValue): Array value.

        Returns:
            InterpreterValue: Extracted scalar value.
        """
        ...


@typing.runtime_checkable
class _ScalarItemProtocol(typing.Protocol):
    """Protocol for array values exposing ``.item()``."""

    def item(self) -> InterpreterValue:
        """Extract scalar item.

        Returns:
            InterpreterValue: Extracted scalar value.
        """
        ...


def _has_size_attr(val: InterpreterValue) -> typing.TypeGuard[_SizeOneProtocol]:
    """Check whether ``val`` exposes a ``size`` attribute.

    Args:
        val (InterpreterValue): Evaluated array or scalar.

    Returns:
        bool: ``True`` if ``val`` satisfies ``_SizeOneProtocol``.
    """
    found: bool = isinstance(val, _SizeOneProtocol)
    return found or is_mock_with_attrs(val, "size")


def _has_numel_method(val: InterpreterValue) -> typing.TypeGuard[_NumelProtocol]:
    """Check whether ``val`` exposes a ``numel`` method.

    Args:
        val (InterpreterValue): Evaluated array or scalar.

    Returns:
        bool: ``True`` if ``val`` satisfies ``_NumelProtocol``.
    """
    found: bool = isinstance(val, _NumelProtocol)
    return found or is_mock_with_attrs(val, "numel")


def _has_backend_item(val: type | OpValue) -> typing.TypeGuard[_BackendItemProtocol]:
    """Check whether ``val`` exposes an ``item`` method.

    Args:
        val (type | OpValue): Backend class or instance.

    Returns:
        bool: ``True`` if ``val`` satisfies ``_BackendItemProtocol``.
    """
    found: bool = isinstance(val, _BackendItemProtocol)
    return found or is_mock_with_attrs(val, "item")


def _has_scalar_item(val: InterpreterValue) -> typing.TypeGuard[_ScalarItemProtocol]:
    """Check whether ``val`` exposes an ``item`` method.

    Args:
        val (InterpreterValue): Evaluated array.

    Returns:
        bool: ``True`` if ``val`` satisfies ``_ScalarItemProtocol``.
    """
    found: bool = isinstance(val, _ScalarItemProtocol)
    return found or is_mock_with_attrs(val, "item")


def _are_all_inputs_constant(canonical_inputs: list[str], graph: IRGraph) -> bool:
    """Check if all inputs to a node are compile-time known ``Constant`` nodes.

    Args:
        canonical_inputs (list[str]): List of canonical input IDs.
        graph (IRGraph): Computation graph containing nodes.

    Returns:
        bool: ``True`` if non-empty and every input is a ``Constant`` node.
    """
    return bool(canonical_inputs) and all(
        inp in graph.nodes and graph.nodes[inp].op_type == "Constant" for inp in canonical_inputs
    )


def _evaluate_constant_node(
    node: IRNode,
    canonical_inputs: list[str],
    graph: IRGraph,
    backend: type | OpValue,
) -> InterpreterValue:
    """Evaluate a constant node using the reference eager backend.

    Args:
        node (IRNode): Primal IR node to fold.
        canonical_inputs (list[str]): Input node IDs.
        graph (IRGraph): Parent computation graph.
        backend (type | OpValue): Reference eager backend generator or instance.

    Returns:
        InterpreterValue: Evaluated concrete value.
    """
    subgraph = LogicalGraph(outputs=[node.id])
    for inp in canonical_inputs:
        subgraph.nodes[inp] = graph.nodes[inp]
    subgraph.nodes[node.id] = LogicalNode(
        id=node.id,
        op_type=node.op_type,
        attributes=dict(node.attributes),
        inputs=list(canonical_inputs),
        shape_metadata=node.shape_metadata,
    )
    outputs = evaluate_graph(subgraph, {}, backend=backend)
    val: InterpreterValue = outputs[node.id]
    raw_val: InterpreterValue = val
    is_scalar_one = (_has_size_attr(raw_val) and raw_val.size == 1) or (_has_numel_method(val) and val.numel() == 1)
    if is_scalar_one:
        raw_out: InterpreterValue = outputs[node.id]
        if _has_backend_item(backend):
            val = backend.item(raw_out)
        elif _has_scalar_item(raw_out):
            val = raw_out.item()
    return val


def _resolve_folding_backend() -> type | None:
    """Resolve the active or fallback reference backend for constant evaluation.

    Returns:
        type | None: Backend class or ``None`` if unavailable.
    """
    backend: type | None = get_active_backend()
    if backend is None:
        try:
            backend = BackendRegistry.get("pure_python")
        except (
            AttributeError,
            ImportError,
            LookupError,
            OSError,
            ArithmeticError,
            RuntimeError,
            SyntaxError,
            TypeError,
            ValueError,
        ):
            backend = None
    return backend


_NON_FOLDABLE_CALLBACK_OPS: frozenset[str] = frozenset(
    {
        "Constant",
        "ProcessCustomVJPCall",
        "ProcessCustomJVPCall",
    }
)


def _default_is_foldable(node: IRNode) -> bool:
    """Return ``True`` when ``node`` is eligible for compile-time constant folding.

    Args:
        node (IRNode): Candidate IR node.

    Returns:
        bool: ``True`` if ``node.op_type`` is foldable.
    """
    return node.op_type not in _NON_FOLDABLE_CALLBACK_OPS


def _try_fold_single_node(
    node: IRNode,
    canonical_inputs: list[str],
    graph: IRGraph,
    backend: type | None,
    is_foldable_predicate: Callable[[IRNode], bool] = _default_is_foldable,
) -> bool:
    """Attempt to fold a single node with constant inputs into a ``Constant`` node.

    Args:
        node (IRNode): Node to evaluate and fold.
        canonical_inputs (list[str]): Resolved input node IDs.
        graph (IRGraph): Containing computation graph.
        backend (type | None): Reference eager backend.
        is_foldable_predicate (Callable[[IRNode], bool]): Witness deciding fold eligibility.

    Returns:
        bool: ``True`` if the node was folded into a ``Constant``.
    """
    if not is_foldable_predicate(node) or not _are_all_inputs_constant(canonical_inputs, graph):
        return False
    try:
        if backend is None:
            return False
        val = _evaluate_constant_node(node, canonical_inputs, graph, backend)
        graph.nodes[node.id].op_type = "Constant"
        new_attrs: dict[str, AttributeValue] = {"value": ensure_attr_val(val)}
        graph.nodes[node.id].attributes = new_attrs
        graph.nodes[node.id].inputs = []
        return True
    except UnimplementedMathError as exc:
        logging.getLogger(__name__).debug("Unimplemented math for constant folding %s: %s", node.op_type, exc)
        return False
    except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
        logging.getLogger(__name__).debug("Failed to constant fold %s: %s", node.op_type, exc)
        return False


def _is_pure_scalar_or_seq_value(val: AttributeValue) -> bool:
    """Check if a constant ``value`` attribute is a pure JSON scalar or nested Python sequence.

    Args:
        val (AttributeValue): Constant ``value`` payload.

    Returns:
        bool: ``True`` if safe for ``propagate_shapes_and_constants`` without custom array wrappers.
    """
    if isinstance(val, (int, float, bool, str)):
        return True
    if isinstance(val, (list, tuple)):
        return all(_is_pure_scalar_or_seq_value(item) for item in val)
    return False


def _can_delegate_tier1_propagation(graph: IRGraph) -> bool:
    """Verify whether all ``Constant`` payloads in ``graph`` are pure Python scalars/sequences.

    Args:
        graph (IRGraph): Stashed computation graph.

    Returns:
        bool: ``True`` when ``propagate_shapes_and_constants`` can run safely.
    """
    for node in graph.nodes.values():
        if node.op_type == "Constant" and "value" in node.attributes:
            if not _is_pure_scalar_or_seq_value(node.attributes["value"]):
                return False
        for sv in node.subgraphs.values():
            if isinstance(sv, IRGraph) and not _can_delegate_tier1_propagation(sv):
                return False
    return True


def _fold_compiler_residual_inplace(
    graph: IRGraph,
    is_foldable_predicate: Callable[[IRNode], bool],
) -> None:
    """Fold remaining reference-backend constant nodes and nested subgraphs to fixed point.

    Args:
        graph (IRGraph): Working graph copy.
        is_foldable_predicate (Callable[[IRNode], bool]): Foldable op witness predicate.
    """
    pass_modified = True
    while pass_modified:
        pass_modified = False
        sorted_nodes = DAGTopologicalSorter.sort(graph)
        backend = _resolve_folding_backend()
        for node in sorted_nodes:
            if _try_fold_single_node(node, list(node.inputs), graph, backend, is_foldable_predicate):
                pass_modified = True
    for node in graph.nodes.values():
        for sub in node.subgraphs.values():
            if isinstance(sub, LogicalGraph):
                _fold_compiler_residual_inplace(sub, is_foldable_predicate)


def constant_folding_transform(
    graph: IRGraph,
    is_foldable_predicate: Callable[[IRNode], bool] = _default_is_foldable,
) -> IRGraph:
    """Pure Constant Folding delegating algebraic propagation to ``propagate_shapes_and_constants``.

    Args:
        graph (IRGraph): Input computation graph.
        is_foldable_predicate (Callable[[IRNode], bool]): Witness deciding fold eligibility.

    Returns:
        IRGraph: Newly constructed folded computation graph.
    """
    stashed = stash_attribute_subgraphs(graph)
    working = (
        propagate_shapes_and_constants(stashed)
        if _can_delegate_tier1_propagation(stashed)
        else clone_logical_graph(stashed)
    )
    _fold_compiler_residual_inplace(working, is_foldable_predicate)
    return unstash_attribute_subgraphs(working)


COMPILER_CONSTANT_FOLDING_ACYCLIC_PASS: AcyclicGraphPass = lift_acyclic_pass(
    GraphTransformPass(name="constant_folding", apply=constant_folding_transform)
)
CONSTANT_FOLDING_TYPED_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase] = lift_endo_to_acyclic_pass(
    "constant_folding",
    Endo(app=constant_folding_transform),
)


def _collect_constant_node_ids_recursive(graph: LogicalGraph) -> set[tuple[str, str]]:
    """Collect ``(graph_name_or_path, node_id)`` pairs for all ``Constant`` nodes recursively.

    Args:
        graph (LogicalGraph): Root or nested computation graph.

    Returns:
        set[tuple[str, str]]: Set of ``Constant`` node location keys.
    """
    found: set[tuple[str, str]] = set()

    def _walk(cur: LogicalGraph, prefix: str) -> None:
        """Walk ``cur`` and all subgraph containers to record ``Constant`` nodes.

        Args:
            cur (LogicalGraph): Current graph scope.
            prefix (str): Scope path prefix.
        """
        for nid, node in cur.nodes.items():
            if node.op_type == "Constant":
                found.add((prefix, nid))
            for sk, sv in node.subgraphs.items():
                if isinstance(sv, LogicalGraph):
                    _walk(sv, f"{prefix}/sub:{nid}.{sk}")
            for ak, av in node.attributes.items():
                if isinstance(av, LogicalGraph):
                    _walk(av, f"{prefix}/attr:{nid}.{ak}")

    _walk(graph, "root")
    return found


def constant_folding_pass(graph: IRGraph) -> bool:
    """Run Constant Folding via Tier-1 propagation + reference eager evaluation and sync ``graph``.

    Args:
        graph (IRGraph): Input computation graph.

    Returns:
        bool: ``True`` if any non-Constant nodes were folded into ``Constant`` nodes.
    """
    before_consts = _collect_constant_node_ids_recursive(graph)
    transformed = constant_folding_transform(graph)
    after_consts = _collect_constant_node_ids_recursive(transformed)
    if after_consts != before_consts:
        sync_logical_graph_inplace(graph, transformed)
        return True
    return False


__all__ = [
    "COMPILER_CONSTANT_FOLDING_ACYCLIC_PASS",
    "CONSTANT_FOLDING_TYPED_PASS",
    "_NON_FOLDABLE_CALLBACK_OPS",
    "_are_all_inputs_constant",
    "_evaluate_constant_node",
    "_resolve_folding_backend",
    "_try_fold_single_node",
    "constant_folding_pass",
    "constant_folding_transform",
]
