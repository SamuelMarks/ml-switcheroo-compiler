"""Shared domain-eager helpers for typed capability faults and AOT input binding."""

from __future__ import annotations

import re
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Err, IRGraph, LogicalGraph, LogicalNode, NodeId, OpName, is_non_bool_int

from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.core.errors import (
    BackendCapabilityFault,
    BackendEmitFault,
    CapabilityKind,
    raise_compiler_boundary,
)
from ml_switcheroo_compiler.ir.core import clone_logical_node

_STRUCTURAL_OPS: frozenset[str] = frozenset({"Input", "Output", "Parameter", "Constant"})

HARDWARE_OP_TEMPLATE_ALIASES: dict[str, str] = {
    "conv": "conv2d",
    "maxpool": "maxpool2d",
    "averagepool": "avgpool2d",
    "globalavgpool2d": "avgpool2d",
    "globalmaxpool2d": "maxpool2d",
    "groupnorm": "layernorm",
    "max": "maximum",
    "min": "minimum",
    "layernormalization": "layernorm",
    "batchnormalization": "batchnorm",
    "take": "gather",
    "concatenate": "concat",
}


def graph_needs_lowering(graph: IRGraph, backend: str) -> bool:
    """Return ``True`` when ``graph`` contains ops requiring canonicalization or composite decomposition.

    Args:
        graph (IRGraph): Source IR graph.
        backend (str): Target backend name.

    Returns:
        bool: ``True`` if canonicalization or composite decomposition will modify ``graph``.
    """
    from ml_switcheroo_compiler.transforms.passes.decompose_composite_nn import (
        _BACKEND_NATIVE_COMPOSITE_OPS,
        _COMPOSITE_LOWERERS,
        _OP_NAME_CANONICAL_MAP,
        _SHADER_HARDWARE_BACKENDS,
    )

    bname = backend.lower()
    native = _BACKEND_NATIVE_COMPOSITE_OPS.get(bname, frozenset())
    for node in graph.nodes.values():
        op = node.op_type
        if op in _OP_NAME_CANONICAL_MAP or node.domain == "chex":
            return True
        if bname in _SHADER_HARDWARE_BACKENDS and op in ("Cast", "Where"):
            return True
        if bname != "edge_stablehlo" and op in ("ConvGeneralDilated", "ReduceWindow"):
            return True
        if op in _COMPOSITE_LOWERERS and op not in native and len(node.inputs) >= 1:
            return True
    return False


def _is_valid_c_identifier(name: str) -> bool:
    """Return ``True`` when ``name`` is a legal C/C++/Metal/WGSL/GLSL variable identifier.

    Args:
        name (str): Candidate SSA or node identifier string.

    Returns:
        bool: ``True`` if ``name`` matches ``^[A-Za-z_][A-Za-z0-9_]*$``, else ``False``.
    """
    return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name))


def _clone_ir_graph_shallow_nodes(graph: IRGraph) -> LogicalGraph:
    """Clone ``graph`` via ``clone_logical_node`` without ``deepcopy`` pitfalls on ``NodeDict``.

    Args:
        graph (IRGraph): Source computation graph.

    Returns:
        LogicalGraph: Cloned ``LogicalGraph``.
    """
    cloned = LogicalGraph(
        name=graph.name,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        input_specs=dict(graph.input_specs),
        initializers=dict(graph.initializers),
        attributes=dict(graph.attributes),
        metadata=dict(graph.metadata),
        mesh=graph.mesh,
        pipeline_topology=graph.pipeline_topology,
        loop_options=graph.loop_options,
    )
    for nid, node in graph.nodes.items():
        cloned.nodes[nid] = clone_logical_node(node)
    return cloned


def _allocate_clean_c_name(raw_id: str, used_names: set[str], rename_map: dict[str, str], counter: int) -> int:
    """Record a unique valid C identifier for ``raw_id`` in ``rename_map`` when ``raw_id`` is invalid.

    Args:
        raw_id (str): Candidate identifier string.
        used_names (set[str]): Mutable set of reserved valid identifiers.
        rename_map (dict[str, str]): Mutable mapping from dirty IDs to clean C identifiers.
        counter (int): Monotonic fallback counter.

    Returns:
        int: Updated fallback counter.
    """
    if _is_valid_c_identifier(raw_id):
        used_names.add(raw_id)
        return counter
    if raw_id in rename_map:
        return counter
    cand = re.sub(r"[^A-Za-z0-9_]", "_", raw_id)
    if not cand or cand[0].isdigit():
        cand = f"v_{cand}"
    if not _is_valid_c_identifier(cand) or cand in used_names:
        while f"v_{counter}" in used_names:
            counter += 1
        cand = f"v_{counter}"
        counter += 1
    used_names.add(cand)
    rename_map[raw_id] = cand
    return counter


def _remap_ssa_ref(ref: str, rename_map: dict[str, str]) -> str:
    """Rewrite an SSA reference against ``rename_map`` while preserving any ``:port`` suffix.

    Args:
        ref (str): Raw SSA operand or output reference.
        rename_map (dict[str, str]): Identifier rename dictionary.

    Returns:
        str: Remapped SSA reference.
    """
    if ":" in ref and ref not in rename_map:
        base, port = ref.split(":", 1)
        return f"{rename_map.get(base, base)}:{port}"
    return rename_map.get(ref, ref)


def sanitize_graph_node_identifiers(graph: IRGraph) -> LogicalGraph:
    """Sanitize SSA identifiers containing ``.``, ``-``, ``/``, ``:``, or leading digits into C identifiers.

    Args:
        graph (IRGraph): Source computation graph.

    Returns:
        LogicalGraph: Cloned ``LogicalGraph`` whose node, input, output, and spec IDs are valid C identifiers.
    """
    cloned = _clone_ir_graph_shallow_nodes(graph)
    rename_map: dict[str, str] = {}
    used_names: set[str] = {
        name for name in (*cloned.inputs, *cloned.initializers.keys()) if _is_valid_c_identifier(name)
    }
    counter = 0
    for raw_id in (*cloned.inputs, *(str(k) for k in cloned.initializers), *list(cloned.nodes.keys())):
        counter = _allocate_clean_c_name(raw_id, used_names, rename_map, counter)
    if not rename_map:
        return cloned

    rebuilt_nodes: dict[str, LogicalNode] = {}
    for old_id, node in cloned.nodes.items():
        new_id = rename_map.get(old_id, old_id)
        node.id = new_id
        node.inputs = [_remap_ssa_ref(inp, rename_map) for inp in node.inputs]
        node.outputs[:] = [_remap_ssa_ref(out, rename_map) for out in node.outputs] or [new_id]
        rebuilt_nodes[new_id] = node

    cloned.nodes.clear()
    cloned.nodes.update(rebuilt_nodes)
    cloned.inputs = [_remap_ssa_ref(inp, rename_map) for inp in cloned.inputs]
    cloned.outputs = [_remap_ssa_ref(out, rename_map) for out in cloned.outputs]
    cloned.input_specs = {rename_map.get(k, k): v for k, v in cloned.input_specs.items()}
    cloned.initializers = {rename_map.get(str(k), str(k)): v for k, v in cloned.initializers.items()}
    return cloned


def normalize_graph_input_nodes(graph: IRGraph) -> LogicalGraph:
    """Materialize explicit structural ``Input`` nodes in ``graph.inputs`` order on a clone.

    Args:
        graph (IRGraph): Source computation graph.

    Returns:
        LogicalGraph: Cloned ``LogicalGraph`` with explicit ``Input`` nodes for every non-initializer input.
    """
    cloned = _clone_ir_graph_shallow_nodes(graph)
    ordered_nodes: dict[str, LogicalNode] = {}
    for inp_id in cloned.inputs:
        if inp_id in cloned.nodes:
            ordered_nodes[inp_id] = cloned.nodes[inp_id]
        elif inp_id not in cloned.initializers:
            spec = cloned.input_specs.get(inp_id)
            shape_meta: tuple[int | str, ...] = (
                tuple(int(d) if is_non_bool_int(d) else str(d) for d in spec.shape) if spec is not None else ()
            )
            dt_val = spec.dtype if spec is not None else IRDType("float32")
            ordered_nodes[inp_id] = LogicalNode(
                id=inp_id,
                op_type="Input",
                domain="ai.onnx",
                inputs=[],
                outputs=[inp_id],
                shape_metadata=shape_meta,
                dtype=dt_val,
            )
    for node_id, node in cloned.nodes.items():
        if node_id not in ordered_nodes:
            ordered_nodes[node_id] = node
    cloned.nodes.clear()
    cloned.nodes.update(ordered_nodes)
    return cloned


def lower_graph_for_backend(graph: IRGraph, backend: str) -> IRGraph:
    """Run ``CanonicalizeOpNamesPass`` and ``DecomposeCompositeNNOpsPass`` for ``backend`` when needed.

    Args:
        graph (IRGraph): Source IR graph.
        backend (str): Target backend name.

    Returns:
        IRGraph: Lowered computation graph tailored to ``backend`` (or original ``graph`` when unchanged).
    """
    if not graph_needs_lowering(graph, backend):
        return graph
    from ml_switcheroo_compiler.transforms.passes.decompose_composite_nn import (
        canonicalize_op_names_pass,
        decompose_composite_nn_ops_pass,
    )
    from ml_switcheroo_compiler.transforms.passes.strip_offline_nodes import strip_offline_diagnostic_nodes_pass

    stripped = strip_offline_diagnostic_nodes_pass(_clone_ir_graph_shallow_nodes(graph))
    return decompose_composite_nn_ops_pass(
        canonicalize_op_names_pass(stripped, target_backend=backend),
        capability_bundle=backend,
    )


def raise_backend_capability_fault(
    backend: str,
    op_type: str | None,
    reason: str,
    capability: CapabilityKind = CapabilityKind.DOMAIN_EAGER,
) -> typing.NoReturn:
    """Raise a boundary ``BackendNotSupportedError`` backed by ``BackendCapabilityFault``.

    Args:
        backend (str): Target backend name.
        op_type (str | None): Unsupported operation identifier, if applicable.
        reason (str): Human-readable explanation of the capability mismatch.
        capability (CapabilityKind): Missing backend capability category.

    Raises:
        BackendNotSupportedError: Always raised via ``raise_compiler_boundary``.
    """
    raise_compiler_boundary(
        Err(
            BackendCapabilityFault(
                backend=backend,
                missing_capability=capability,
                op_type=OpName(op_type) if op_type is not None else None,
                reason=reason,
            )
        )
    )


def raise_backend_emit_fault(
    backend: str,
    node_id: str | None,
    op_type: str | None,
    reason: str,
) -> typing.NoReturn:
    """Raise a boundary ``CompilationError`` backed by ``BackendEmitFault``.

    Args:
        backend (str): Target backend name.
        node_id (str | None): Graph node identifier where code emission failed.
        op_type (str | None): Operation identifier where code emission failed.
        reason (str): Human-readable explanation of the emission failure.

    Raises:
        CompilationError: Always raised via ``raise_compiler_boundary``.
    """
    raise_compiler_boundary(
        Err(
            BackendEmitFault(
                backend=backend,
                node_id=NodeId(node_id) if node_id is not None else None,
                op_type=OpName(op_type) if op_type is not None else None,
                reason=reason,
            )
        )
    )


def bind_aot_positional_inputs(
    graph: IRGraph,
    args: Sequence[BackendArg],
    unwrap_fn: Callable[[BackendArg], BackendArg],
) -> dict[str, BackendArg]:
    """Bind positional AOT runtime arguments to ``Input`` nodes or ``graph.inputs``.

    Args:
        graph (IRGraph): Target computation graph.
        args (Sequence[BackendArg]): Positional runtime inputs.
        unwrap_fn (Callable[[BackendArg], BackendArg]): Unwrapper extracting raw backend arrays.

    Returns:
        dict[str, BackendArg]: Mapping from graph input identifier to unwrapped array value.
    """
    input_ids = [n.id for n in graph.nodes.values() if n.op_type == "Input"] or list(graph.inputs)
    bound: dict[str, BackendArg] = {}
    for idx, inp_id in enumerate(input_ids):
        if idx < len(args):
            bound[inp_id] = unwrap_fn(args[idx])
    return bound


def validate_domain_graph_ops(
    graph: IRGraph,
    backend: str,
    supported_check: Callable[[str], bool],
) -> None:
    """Validate that every non-structural operation in ``graph`` is supported by ``backend``.

    Args:
        graph (IRGraph): Target computation graph.
        backend (str): Backend identifier for error reporting.
        supported_check (Callable[[str], bool]): Predicate returning ``True`` for supported op names.

    Raises:
        BackendNotSupportedError: Carrying ``BackendCapabilityFault`` when any node op is unsupported.
    """
    for node in graph.nodes.values():
        if node.op_type in _STRUCTURAL_OPS:
            continue
        if not supported_check(node.op_type):
            raise_backend_capability_fault(
                backend=backend,
                op_type=node.op_type,
                reason=f"Operation '{node.op_type}' is not supported by {backend} backend.",
                capability=CapabilityKind.AOT_COMPILE,
            )


__all__ = [
    "HARDWARE_OP_TEMPLATE_ALIASES",
    "bind_aot_positional_inputs",
    "graph_needs_lowering",
    "lower_graph_for_backend",
    "normalize_graph_input_nodes",
    "raise_backend_capability_fault",
    "raise_backend_emit_fault",
    "sanitize_graph_node_identifiers",
    "validate_domain_graph_ops",
]
