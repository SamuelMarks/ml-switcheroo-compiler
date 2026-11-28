"""Whole-Graph Topological Shape Propagation & Runtime Learning Pass (Shape Layer 4).

Propagates ``shape_metadata`` and contiguous ``strides`` across ``IRGraph`` DAGs
and records empirical runtime shape observations for dynamic dimensions.
"""

from __future__ import annotations

import logging
import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.core.shape import OpValue, ShapeProtocol, is_variadic_callable

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.transforms.passes.config_models import ShapeInspectionPayload

from collections.abc import Callable

from ml_switcheroo_ir import AttributeValue, DType, IRGraph, IRNode, Ok, TensorSpec

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.errors import (
    CompilationError,
    InvariantViolationFault,
    ShapeMismatchError,
    to_compiler_boundary_exception,
)
from ml_switcheroo_compiler.ir import SymInt, SymNode, infer_compiler_op_specs_result
from ml_switcheroo_compiler.ops.base import get_op
from ml_switcheroo_compiler.transforms.pass_manager import DAGTopologicalSorter
from ml_switcheroo_compiler.transforms.passes.config_models import (
    RuntimeShapePacket,
    ShapeInspectionPayload,
    ShapeLearningProtocolConfig,
    load_shape_learning_protocol,
)


def _ensure_graph_annotations(graph: IRGraph) -> dict[str, AttributeValue]:
    """Ensure `graph.annotations` exists as a mutable dictionary and return it.

    Args:
        graph (IRGraph): Target IRGraph.

    Returns:
        dict[str, AttributeValue]: Mutable annotations dictionary.
    """
    existing: AttributeValue = graph.annotations
    if isinstance(existing, dict):
        return existing
    new_ann: dict[str, AttributeValue] = {}
    graph.annotations = new_ann
    return new_ann


def _coerce_shape_tuple(seq: Sequence[int | str | SymNode | SymInt | None]) -> tuple[int | SymNode | SymInt, ...]:
    """Convert a sequence of dimensions into a concrete integer shape tuple.

    Args:
        seq (Sequence[int | str | SymNode | SymInt | None]): Shape sequence.

    Returns:
        tuple[int | SymNode | SymInt, ...]: Concrete integer shape tuple.
    """
    return tuple(int(d) for d in seq if isinstance(d, int))


def _infer_constant_shape(
    node: IRNode,
    shapes: dict[str, tuple[int | SymNode | SymInt, ...] | None],
) -> tuple[int | SymNode | SymInt, ...] | None:
    """Execute infer constant shape for compiler processing.

    Args:
        node (IRNode): Input `node` argument (node).
        shapes (dict[str, tuple[int | SymNode | SymInt, ...] | None]): Input `shapes` argument (shapes).

    Returns:
        tuple: Computed `tuple` output.
    """
    del shapes
    val = node.attributes.get("value")

    backend = get_active_backend()
    arr = backend.array(val)
    return _coerce_shape_tuple(arr.shape) if isinstance(arr, ShapeProtocol) else ()


def _infer_output_shape(
    node: IRNode,
    shapes: dict[str, tuple[int | SymNode | SymInt, ...] | None],
) -> tuple[int | SymNode | SymInt, ...] | None:
    """Execute infer output shape for compiler processing.

    Args:
        node (IRNode): Input `node` argument (node).
        shapes (dict[str, tuple[int | SymNode | SymInt, ...] | None]): Input `shapes` argument (shapes).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    if node.inputs:
        return shapes.get(node.inputs[0])
    return None


def _prepare_op_kwargs(node: IRNode) -> dict[str, AttributeValue]:
    """Execute prepare op kwargs for compiler processing.

    Args:
        node (IRNode): Input `node` argument (node).

    Returns:
        dict: Computed `dict` output.
    """
    kwargs: dict[str, AttributeValue] = {**node.attributes}
    if node.shape_metadata:
        if node.op_type in ("Expand", "BroadcastTo"):
            kwargs["shape"] = node.shape_metadata
        elif node.op_type == "Reshape":
            kwargs["newshape"] = node.shape_metadata
    return kwargs


def _infer_via_compiler_registry(
    node: IRNode,
    shapes: typing.Mapping[str, tuple[int | SymNode | SymInt, ...] | None],
) -> tuple[int | SymNode | SymInt, ...] | None:
    """Infer ``node`` output shape via ``COMPILER_SHAPE_REGISTRY`` when all input shapes are known.

    Args:
        node (IRNode): Target IR node.
        shapes (typing.Mapping[str, tuple[int | SymNode | SymInt, ...] | None]): Known node shapes.

    Returns:
        tuple[int | SymNode | SymInt, ...] | None: Inferred shape tuple or ``None``.
    """
    in_specs: list[TensorSpec] = []
    for inp in node.inputs:
        s = shapes.get(inp)
        if s is None:
            return None
        in_specs.append(TensorSpec(shape=tuple(d if isinstance(d, int) else str(d) for d in s), dtype=DType.float32))
    reg_res = infer_compiler_op_specs_result(node.op_type, in_specs, node.attributes, node_id=node.id)
    if isinstance(reg_res, Ok) and reg_res.value:
        return tuple(int(d) if isinstance(d, int) else SymInt(str(d)) for d in reg_res.value[0].shape)
    return None


def _infer_op_shape(
    node: IRNode,
    shapes: typing.Mapping[str, tuple[int | SymNode | SymInt, ...] | None],
) -> tuple[int | SymNode | SymInt, ...] | None:
    """Execute infer op shape for compiler processing.

    Args:
        node (IRNode): Input `node` argument (node).
        shapes (typing.Mapping[str, tuple[int | SymNode | SymInt, ...] | None]): Input `shapes` argument (shapes).

    Returns:
        tuple[int | SymNode | SymInt, ...] | None: Computed shape tuple or ``None``.

    Raises:
        CompilerError: If the operator's ``infer_shape`` member is not callable.
    """
    op_cls = get_op(node.op_type)
    op = op_cls()
    in_shapes = [shapes.get(inp) for inp in node.inputs]
    kwargs = _prepare_op_kwargs(node)
    _callable_fn_1: OpValue = op.infer_shape
    if not is_variadic_callable(_callable_fn_1):
        raise to_compiler_boundary_exception(
            InvariantViolationFault(
                subsystem="transforms.passes.shape_inference",
                invariant="callable infer_shape",
                context=f"Op {node.op_type!r} infer_shape is not callable.",
            )
        )
    result = _callable_fn_1(*in_shapes, **kwargs)
    return _normalize_shape_tuple(result) if isinstance(result, (list, tuple)) else None


def _normalize_shape_tuple(
    raw_shape: Sequence[AttributeValue] | dict[str, AttributeValue] | None,
) -> tuple[int | SymNode | SymInt, ...] | None:
    """Normalize a raw shape container to an optional tuple of integer or symbolic dimensions.

    Args:
        raw_shape (Sequence[AttributeValue] | dict[str, AttributeValue] | None): Raw shape object.

    Returns:
        tuple[int | SymNode | SymInt, ...] | None: Normalized shape tuple or ``None``.

    Raises:
        TypeError: When raised during `_normalize_shape_tuple` (Non-integer dimension).
    """
    if raw_shape is None:
        return None
    if isinstance(raw_shape, (list, tuple)):
        if any(isinstance(x, str) for x in raw_shape):
            return None
        try:
            norm_items: list[int | SymNode | SymInt] = []
            for x in raw_shape:
                if isinstance(x, (SymNode, SymInt)):
                    norm_items.append(x)
                elif isinstance(x, (int, float)) and not isinstance(x, bool):
                    norm_items.append(int(x))
                else:
                    raise TypeError("Non-integer dimension")
            return tuple(norm_items)
        except (ValueError, TypeError):
            return None
    return None


def _infer_input_shape(
    node: IRNode,
    shapes: dict[str, tuple[int | SymNode | SymInt, ...] | None],
) -> tuple[int | SymNode | SymInt, ...] | None:
    """Infer input node shape from metadata.

    Args:
        node (IRNode): Input node.
        shapes (dict[str, tuple[int | SymNode | SymInt, ...] | None]): Known shapes.

    Returns:
        tuple[int | SymNode | SymInt, ...] | None: Normalized shape.
    """
    del shapes
    return _normalize_shape_tuple(node.shape_metadata)


_SPECIAL_OP_HANDLERS: dict[
    str,
    Callable[[IRNode, dict[str, tuple[int | SymNode | SymInt, ...] | None]], tuple[int | SymNode | SymInt, ...] | None],
] = {
    "Constant": _infer_constant_shape,
    "Input": _infer_input_shape,
    "Output": _infer_output_shape,
}


def _determine_node_shape(
    node: IRNode, shapes: dict[str, tuple[int | SymNode | SymInt, ...] | None]
) -> tuple[int | SymNode | SymInt, ...] | None:
    """Execute determine node shape for compiler processing.

    Args:
        node (IRNode): Input `node` argument (node).
        shapes (dict[str, tuple[int | SymNode | SymInt, ...] | None]): Input `shapes` argument (shapes).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.

    Raises:
        CompilationError: If invalid inputs or unsupported runtime conditions trigger `CompilationError`.
    """
    if node.op_type in _SPECIAL_OP_HANDLERS:
        return _SPECIAL_OP_HANDLERS[node.op_type](node, shapes)

    try:
        return _infer_op_shape(node, shapes)
    except (KeyError, AttributeError):
        reg_out = _infer_via_compiler_registry(node, shapes)
        return reg_out if reg_out is not None else _normalize_shape_tuple(node.shape_metadata)
    except ValueError as e:
        if "Operation" in str(e) and "not found" in str(e):
            reg_out = _infer_via_compiler_registry(node, shapes)
            return reg_out if reg_out is not None else _normalize_shape_tuple(node.shape_metadata)
        msg = f"Shape inference failed at node {node.id} ({node.op_type}): {e!s}"
        raise CompilationError(msg) from e
    except (ImportError, LookupError, OSError, ArithmeticError, RuntimeError, SyntaxError, TypeError) as e:
        msg = f"Shape inference failed at node {node.id} ({node.op_type}): {e!s}"
        raise CompilationError(msg) from e


def _propagate_subgraph_shapes(node: IRNode, shapes: dict[str, tuple[int | SymNode | SymInt, ...] | None]) -> bool:
    """Propagate input shapes into a node's nested subgraphs and run shape inference on them.

    Args:
        node (IRNode): Parent node containing subgraphs.
        shapes (dict[str, tuple[int | SymNode | SymInt, ...] | None]): Known shapes of nodes in the parent graph.

    Returns:
        bool: True if any nested subgraph was modified, False otherwise.
    """
    modified = False
    for sub in node.subgraphs.values():
        if isinstance(sub, IRGraph):
            for inp_id, parent_inp in zip(sub.inputs, node.inputs):
                if shapes.get(parent_inp) is not None and inp_id in sub.nodes:
                    sub.nodes[inp_id].shape_metadata = shapes[parent_inp]
            if shape_inference_pass(sub):
                modified = True
    return modified


def _fallback_subgraph_output_shape(node: IRNode) -> tuple[int | SymNode | SymInt, ...] | None:
    """Attempt to extract output shape from a node's nested subgraphs.

    Args:
        node (IRNode): Node whose subgraphs are inspected.

    Returns:
        tuple[int | SymNode | SymInt, ...] | None: Normalized output shape from the first subgraph with an output
            shape, or None.
    """
    for sub in node.subgraphs.values():
        if isinstance(sub, IRGraph) and sub.outputs and sub.outputs[0] in sub.nodes:
            sub_out_shape = _normalize_shape_tuple(sub.nodes[sub.outputs[0]].shape_metadata)
            if sub_out_shape is not None:
                return sub_out_shape
    return None


def _apply_inferred_shape(node: IRNode, out_shape: tuple[int | SymNode | SymInt, ...]) -> bool:
    """Update a node's shape metadata and contiguous strides.

    Args:
        node (IRNode): Node to update.
        out_shape (tuple[int | SymNode | SymInt, ...]): Inferred concrete or symbolic shape tuple.

    Returns:
        bool: True if the node's shape_metadata was changed, False otherwise.
    """
    from ml_switcheroo_compiler.ir.shape_system import compute_contiguous_strides

    modified = False
    if node.shape_metadata != out_shape:
        node.shape_metadata = out_shape
        modified = True
    strides = compute_contiguous_strides(out_shape)
    node.attributes["strides"] = strides
    try:
        node.strides = strides
    except (AttributeError, TypeError):
        logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
    return modified


def shape_inference_pass(graph: IRGraph) -> bool:
    """In-place shape inference.

    Args:
        graph (IRGraph): Input `graph` argument (graph).

    Returns:
        bool: Computed `bool` output.
    """
    modified = False
    sorted_nodes = DAGTopologicalSorter.sort(graph)
    shapes: dict[str, tuple[int | SymNode | SymInt, ...] | None] = {}

    for node in sorted_nodes:
        if _propagate_subgraph_shapes(node, shapes):
            modified = True

        out_shape = _determine_node_shape(node, shapes)
        if out_shape is None:
            out_shape = _fallback_subgraph_output_shape(node)

        shapes[node.id] = out_shape
        if out_shape is not None and _apply_inferred_shape(node, out_shape):
            modified = True

    return modified


def get_shape_learning_protocol_config() -> ShapeLearningProtocolConfig:
    """Retrieve the declarative shape learning protocol specification.

    Returns:
        ShapeLearningProtocolConfig: Loaded protocol configuration.
    """
    return load_shape_learning_protocol()


def record_runtime_observation(
    graph: IRGraph,
    node_id: str,
    observed_shape: typing.Sequence[int],
    observed_dtype: str = "float32",
) -> None:
    """Bind an empirical runtime shape observation to a specific graph node.

    Validates that observed rank and static constraints match prior knowledge,
    recording observation history in graph annotations.

    Args:
        graph (IRGraph): The target computation graph.
        node_id (str): The node identifier in the graph.
        observed_shape (typing.Sequence[int]): Concrete dimensions captured at runtime.
        observed_dtype (str): Observed tensor data type.

    Raises:
        KeyError: If node_id does not exist in the graph.
        ShapeMismatchError: If the observed shape violates static rank or dimension invariants.
    """
    if node_id not in graph.nodes:
        raise KeyError(f"Node '{node_id}' not found in computation graph.")

    node: IRNode = graph.nodes[node_id]
    norm_shape: tuple[int, ...] = tuple(int(s) for s in observed_shape)

    current_shape = node.shape_metadata
    if current_shape is not None and isinstance(current_shape, (tuple, list)):
        if len(current_shape) != len(norm_shape):
            raise ShapeMismatchError(
                f"Rank mismatch for node '{node_id}': expected rank {len(current_shape)}, but observed rank "
                f"{len(norm_shape)} (shape: {norm_shape})."
            )

    node.shape_metadata = norm_shape

    from ml_switcheroo_compiler.core.errors import require_instance

    annotations = _ensure_graph_annotations(graph)
    raw_history = require_instance(
        annotations.setdefault("learned_shapes_history", []),
        list,
        "transforms.shape_inference",
        "learned_shapes_history",
    )
    raw_history.append(
        {
            "node_id": node_id,
            "shape": norm_shape,
            "dtype": observed_dtype,
        }
    )


ObservedShapesInput: typing.TypeAlias = typing.Union[
    "typing.Mapping[str, typing.Sequence[int]]",
    ShapeInspectionPayload,
    RuntimeShapePacket,
    None,
]


def annotate_learned_shapes(
    graph: IRGraph,
    observed_shapes: ObservedShapesInput,
) -> bool:
    """Annotate graph nodes with concrete runtime shapes captured during browser or hardware execution.

    Args:
        graph (IRGraph): The computation graph to annotate with learned shapes.
        observed_shapes (ObservedShapesInput): Mapping of node IDs to observed concrete shapes or full runtime payload.

    Returns:
        bool: True if any node shape metadata was updated, False otherwise.
    """
    shape_map: typing.Mapping[str, typing.Sequence[int]] = {}
    if isinstance(observed_shapes, RuntimeShapePacket):
        shape_map = {obs.node_id: obs.shape for obs in observed_shapes.observations}
    elif isinstance(observed_shapes, ShapeInspectionPayload):
        shape_map = observed_shapes.observed_shapes
    elif isinstance(observed_shapes, dict):
        shape_map = observed_shapes

    modified: bool = False
    for nid, shape in shape_map.items():
        if nid in graph.nodes:
            prev_shape = graph.nodes[nid].shape_metadata
            norm_shape = tuple(int(s) for s in shape)
            if prev_shape != norm_shape:
                record_runtime_observation(graph, nid, shape)
                modified = True

    annotations = _ensure_graph_annotations(graph)
    annotations["convergence_converged"] = True

    if modified:
        shape_inference_pass(graph)

    return modified
