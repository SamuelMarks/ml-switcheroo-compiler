"""Shared domain-eager helpers for typed capability faults and AOT input binding."""

from __future__ import annotations

import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Err, IRGraph, NodeId, OpName

from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.core.errors import (
    BackendCapabilityFault,
    BackendEmitFault,
    CapabilityKind,
    raise_compiler_boundary,
)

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
    )

    bname = backend.lower()
    native = _BACKEND_NATIVE_COMPOSITE_OPS.get(bname, frozenset())
    for node in graph.nodes.values():
        op = node.op_type
        if op in _OP_NAME_CANONICAL_MAP:
            return True
        if bname != "edge_stablehlo" and op in ("ConvGeneralDilated", "ReduceWindow"):
            return True
        if op in _COMPOSITE_LOWERERS and op not in native and len(node.inputs) >= 1:
            return True
    return False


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

    return decompose_composite_nn_ops_pass(
        canonicalize_op_names_pass(graph, target_backend=backend),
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
    "raise_backend_capability_fault",
    "raise_backend_emit_fault",
    "validate_domain_graph_ops",
]
