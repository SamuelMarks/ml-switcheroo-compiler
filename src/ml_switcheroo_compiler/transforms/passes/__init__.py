"""Passes package exposing middle-end graph transformation passes and pure ``TypedCompilerPass`` witnesses."""

from __future__ import annotations

import types
from collections.abc import Callable

from ml_switcheroo_ir import AcyclicSortedPhase, Endo, IRGraph, ProvenGraph

from ml_switcheroo_compiler.transforms.passes.axis_translation import axis_translation_pass
from ml_switcheroo_compiler.transforms.passes.batch_norm_folding import batch_norm_folding_pass
from ml_switcheroo_compiler.transforms.passes.broadcast_explicitizer import broadcast_explicitizer_pass
from ml_switcheroo_compiler.transforms.passes.buffer_allocation import (
    BufferAllocationPass,
    buffer_allocation_pass,
)
from ml_switcheroo_compiler.transforms.passes.constant_folding import (
    CONSTANT_FOLDING_TYPED_PASS,
    constant_folding_pass,
    constant_folding_transform,
)
from ml_switcheroo_compiler.transforms.passes.control_flow_opt import control_flow_optimization_pass
from ml_switcheroo_compiler.transforms.passes.cse import (
    CSE_TYPED_PASS,
    cse_transform,
)
from ml_switcheroo_compiler.transforms.passes.cse import (
    cse_pass as common_subexpression_elimination_pass,
)
from ml_switcheroo_compiler.transforms.passes.dce import (
    DCE_TYPED_PASS,
    dce_transform,
)
from ml_switcheroo_compiler.transforms.passes.dce import (
    dce_pass as dead_code_elimination_pass,
)
from ml_switcheroo_compiler.transforms.passes.decompose_composite_nn import (
    CANONICALIZE_OP_NAMES_TYPED_PASS,
    DECOMPOSE_COMPOSITE_NN_TYPED_PASS,
    CanonicalizeOpNamesPass,
    DecomposeCompositeNNOpsPass,
    canonicalize_op_names_pass,
    decompose_composite_nn_ops_pass,
)
from ml_switcheroo_compiler.transforms.passes.dtype_inference import dtype_inference_pass
from ml_switcheroo_compiler.transforms.passes.graph_scheduling import (
    GraphSchedulingPass,
    graph_scheduling_pass,
)
from ml_switcheroo_compiler.transforms.passes.loop_tiling import loop_tiling_pass
from ml_switcheroo_compiler.transforms.passes.loop_unrolling import loop_unrolling_pass
from ml_switcheroo_compiler.transforms.passes.mixed_precision import mixed_precision_pass
from ml_switcheroo_compiler.transforms.passes.operator_fusion import (
    HorizontalFusionPass,
    VerticalFusionPass,
    apply_operator_fusion,
    operator_fusion_pass,
)
from ml_switcheroo_compiler.transforms.passes.parallel_scan import parallel_scan_pass
from ml_switcheroo_compiler.transforms.passes.poly_lower import polyfill_lowering_pass
from ml_switcheroo_compiler.transforms.passes.quantization import quantization_pass
from ml_switcheroo_compiler.transforms.passes.rematerialization import rematerialization_pass
from ml_switcheroo_compiler.transforms.passes.shape_inference import shape_inference_pass
from ml_switcheroo_compiler.transforms.passes.spmd import (
    inject_spmd_communication_pass,
    propagate_sharding,
    spmd_partitioning_pass,
)
from ml_switcheroo_compiler.transforms.passes.state_lifting import (
    lift_module_state,
    lift_state,
    lift_state_pass,
)
from ml_switcheroo_compiler.transforms.passes.state_lowering import state_lowering_pass
from ml_switcheroo_compiler.transforms.passes.strip_offline_nodes import (
    OFFLINE_DIAGNOSTIC_OPS,
    export_graph_to_dot_string,
    strip_offline_diagnostic_nodes_pass,
)
from ml_switcheroo_compiler.transforms.passes.type_promotion_explicitizer import (
    type_promotion_explicitizer_pass,
)
from ml_switcheroo_compiler.transforms.passes.vectorization import vectorization_pass
from ml_switcheroo_compiler.transforms.typeclasses import (
    TypedCompilerPass,
    lift_callable_to_typed_pass,
    typed_pass_to_proven_endo,
)


def _build_registered_typed_passes() -> types.MappingProxyType[
    str, TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]
]:
    """Construct the frozen registry of all middle-end ``TypedCompilerPass`` witnesses.

    Returns:
        types.MappingProxyType[str, TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]]:
            Immutable mapping from pass identifier (and ``*_pass`` alias) to pure ``TypedCompilerPass``.
    """
    canonical_specs: tuple[tuple[str, Callable[[IRGraph], bool | IRGraph | None]], ...] = (
        ("axis_translation", axis_translation_pass),
        ("batch_norm_folding", batch_norm_folding_pass),
        ("broadcast_explicitizer", broadcast_explicitizer_pass),
        ("buffer_allocation", buffer_allocation_pass),
        ("control_flow_optimization", control_flow_optimization_pass),
        ("dtype_inference", dtype_inference_pass),
        ("graph_scheduling", graph_scheduling_pass),
        ("inject_spmd_communication", inject_spmd_communication_pass),
        ("lift_state", lift_state_pass),
        ("loop_tiling", loop_tiling_pass),
        ("loop_unrolling", loop_unrolling_pass),
        ("mixed_precision", mixed_precision_pass),
        ("operator_fusion", operator_fusion_pass),
        ("parallel_scan", parallel_scan_pass),
        ("polyfill_lowering", polyfill_lowering_pass),
        ("quantization", quantization_pass),
        ("rematerialization", rematerialization_pass),
        ("shape_inference", shape_inference_pass),
        ("spmd_partitioning", spmd_partitioning_pass),
        ("state_lowering", state_lowering_pass),
        ("strip_offline_diagnostic_nodes", strip_offline_diagnostic_nodes_pass),
        ("type_promotion_explicitizer", type_promotion_explicitizer_pass),
        ("vectorization", vectorization_pass),
    )
    entries: dict[str, TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]] = {
        "canonicalize_op_names": CANONICALIZE_OP_NAMES_TYPED_PASS,
        "canonicalize_op_names_pass": CANONICALIZE_OP_NAMES_TYPED_PASS,
        "common_subexpression_elimination": CSE_TYPED_PASS,
        "cse": CSE_TYPED_PASS,
        "constant_folding": CONSTANT_FOLDING_TYPED_PASS,
        "dead_code_elimination": DCE_TYPED_PASS,
        "dce": DCE_TYPED_PASS,
        "decompose_composite_nn": DECOMPOSE_COMPOSITE_NN_TYPED_PASS,
        "decompose_composite_nn_ops": DECOMPOSE_COMPOSITE_NN_TYPED_PASS,
        "decompose_composite_nn_ops_pass": DECOMPOSE_COMPOSITE_NN_TYPED_PASS,
    }
    for key, fn in canonical_specs:
        lifted = lift_callable_to_typed_pass(key, fn)
        entries[key] = lifted
        entries[f"{key}_pass"] = lifted
    entries["spmd"] = entries["spmd_partitioning"]
    return types.MappingProxyType(entries)


REGISTERED_TYPED_PASSES: types.MappingProxyType[str, TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]] = (
    _build_registered_typed_passes()
)

REGISTERED_PROVEN_ENDOS: types.MappingProxyType[str, Endo[ProvenGraph[AcyclicSortedPhase]]] = types.MappingProxyType(
    {name: typed_pass_to_proven_endo(tp) for name, tp in REGISTERED_TYPED_PASSES.items()}
)


__all__ = [
    "BufferAllocationPass",
    "CANONICALIZE_OP_NAMES_TYPED_PASS",
    "CONSTANT_FOLDING_TYPED_PASS",
    "CSE_TYPED_PASS",
    "CanonicalizeOpNamesPass",
    "DCE_TYPED_PASS",
    "DECOMPOSE_COMPOSITE_NN_TYPED_PASS",
    "DecomposeCompositeNNOpsPass",
    "GraphSchedulingPass",
    "HorizontalFusionPass",
    "OFFLINE_DIAGNOSTIC_OPS",
    "REGISTERED_PROVEN_ENDOS",
    "REGISTERED_TYPED_PASSES",
    "VerticalFusionPass",
    "apply_operator_fusion",
    "axis_translation_pass",
    "batch_norm_folding_pass",
    "broadcast_explicitizer_pass",
    "buffer_allocation_pass",
    "canonicalize_op_names_pass",
    "common_subexpression_elimination_pass",
    "constant_folding_pass",
    "constant_folding_transform",
    "control_flow_optimization_pass",
    "cse_transform",
    "dce_transform",
    "dead_code_elimination_pass",
    "decompose_composite_nn_ops_pass",
    "dtype_inference_pass",
    "export_graph_to_dot_string",
    "graph_scheduling_pass",
    "inject_spmd_communication_pass",
    "lift_module_state",
    "lift_state",
    "lift_state_pass",
    "loop_tiling_pass",
    "loop_unrolling_pass",
    "mixed_precision_pass",
    "operator_fusion_pass",
    "parallel_scan_pass",
    "polyfill_lowering_pass",
    "propagate_sharding",
    "quantization_pass",
    "rematerialization_pass",
    "shape_inference_pass",
    "spmd_partitioning_pass",
    "state_lowering_pass",
    "strip_offline_diagnostic_nodes_pass",
    "type_promotion_explicitizer_pass",
    "vectorization_pass",
]
