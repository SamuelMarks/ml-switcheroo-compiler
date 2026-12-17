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
    ConvKernelLayout,
    DialectEqualityWitnesses,
    DialectLawSamples,
    DialectRuntimeId,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    dialect_default_conv_kernel_layout,
    dialect_default_spatial_layout,
    permute_4d_activation,
    permute_4d_conv_kernel,
    permute_flattened_spatial_linear_weight,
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
    "ConvKernelLayout",
    "DialectConversionOutput",
    "DialectEqualityWitnesses",
    "DialectLawSamples",
    "DialectRuntimeId",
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
    "dialect_default_conv_kernel_layout",
    "dialect_default_spatial_layout",
    "identity_checked_iso",
    "invert_checked_iso",
    "permute_4d_activation",
    "permute_4d_conv_kernel",
    "permute_flattened_spatial_linear_weight",
    "tensor_tree_leaves",
    "tensor_tree_map",
    "trace_functionalized_module_to_proven_graph",
    "verify_backend_algebra_bundle",
    "verify_checked_iso_laws",
    "verify_dialect_conversion_commutativity",
    "verify_frontend_dialect_laws",
]
