"""Public Eager, AoT, Autodiff, Cross-Dialect, and 23-Backend IR verification API."""

from __future__ import annotations

from ml_switcheroo_compiler.backends.edge.artifact_validation import (
    EdgeArtifactValidationReport,
    validate_edge_artifact,
)
from ml_switcheroo_compiler.backends.registry import BackendRuntimeAvailability
from ml_switcheroo_compiler.contracts._verification_equivalence import (
    are_tensor_values_finite,
    build_float_tensor,
    check_tensor_equivalence,
    coerce_interpreter_value_to_tensor,
    extract_tensor_concrete_shape,
    extract_tensor_floats,
)
from ml_switcheroo_compiler.contracts._verification_fixtures import (
    build_seeded_tensor_archive,
    generate_seeded_floats,
    generate_seeded_int_tensor,
    generate_seeded_tensor,
    materialize_archive_tensors,
)
from ml_switcheroo_compiler.contracts._verification_grad_backend import (
    append_mse_loss_to_proven_graph,
    lower_and_verify_backend,
    verify_grad_graph,
)
from ml_switcheroo_compiler.contracts._verification_models import (
    EQUIVALENCE_VERDICT_MONOID,
    BackendVerificationReport,
    EagerIrRunReport,
    EquivalenceVerdict,
    GradVerificationReport,
    IrSemanticContract,
    VerificationBackendMode,
    VerifiedGraphBundle,
)
from ml_switcheroo_compiler.contracts._verification_pipeline import (
    run_eager_with_ir_audit,
    trace_and_verify_module,
    upgrade_logical_graph_to_fully_verified,
    verify_cross_dialect_alignment,
    verify_lossless_json_roundtrip,
)

__all__ = [
    "EQUIVALENCE_VERDICT_MONOID",
    "BackendRuntimeAvailability",
    "BackendVerificationReport",
    "EagerIrRunReport",
    "EdgeArtifactValidationReport",
    "EquivalenceVerdict",
    "GradVerificationReport",
    "IrSemanticContract",
    "VerificationBackendMode",
    "VerifiedGraphBundle",
    "append_mse_loss_to_proven_graph",
    "are_tensor_values_finite",
    "build_float_tensor",
    "build_seeded_tensor_archive",
    "check_tensor_equivalence",
    "coerce_interpreter_value_to_tensor",
    "extract_tensor_concrete_shape",
    "extract_tensor_floats",
    "generate_seeded_floats",
    "generate_seeded_int_tensor",
    "generate_seeded_tensor",
    "lower_and_verify_backend",
    "materialize_archive_tensors",
    "run_eager_with_ir_audit",
    "trace_and_verify_module",
    "upgrade_logical_graph_to_fully_verified",
    "validate_edge_artifact",
    "verify_cross_dialect_alignment",
    "verify_grad_graph",
    "verify_lossless_json_roundtrip",
]
