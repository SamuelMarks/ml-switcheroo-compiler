"""Public Haskell-style dialect conversion and backend algebra contracts for `zero-*` and compiler backends."""

from __future__ import annotations

from ml_switcheroo_compiler.contracts.backend_algebra import (
    BackendAlgebraBundle,
    verify_backend_algebra_bundle,
)
from ml_switcheroo_compiler.contracts.conversion_pipeline import (
    DialectConversionOutput,
    convert_between_dialects,
    convert_tensor_between_dialects,
    trace_functionalized_module_to_proven_graph,
    verify_dialect_conversion_commutativity,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    tensor_tree_leaves,
    tensor_tree_map,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.contracts.iso import (
    CheckedIso,
    codec_to_checked_iso,
    compose_checked_iso,
    identity_checked_iso,
    invert_checked_iso,
    verify_checked_iso_laws,
)

__all__ = [
    "BackendAlgebraBundle",
    "CheckedIso",
    "DialectConversionOutput",
    "DialectEqualityWitnesses",
    "DialectLawSamples",
    "FrontendDialectContract",
    "FunctionalizedModule",
    "PureForwardFn",
    "RNGDisciplineWitness",
    "SpatialLayout",
    "StateParadigm",
    "TensorTree",
    "codec_to_checked_iso",
    "compose_checked_iso",
    "convert_between_dialects",
    "convert_tensor_between_dialects",
    "identity_checked_iso",
    "invert_checked_iso",
    "tensor_tree_leaves",
    "tensor_tree_map",
    "trace_functionalized_module_to_proven_graph",
    "verify_backend_algebra_bundle",
    "verify_checked_iso_laws",
    "verify_dialect_conversion_commutativity",
    "verify_frontend_dialect_laws",
]
