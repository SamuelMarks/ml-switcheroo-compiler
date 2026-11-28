"""Composed `BackendAlgebraBundle` uniting eager algebras, buffer/dtype interop, and codegen witnesses."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Sequence

from ml_switcheroo_ir import Eq, Invalid, NonEmpty, Result, Valid, Validation

from ml_switcheroo_compiler.backends.algebra_linalg_nn import (
    CollectivesDictionary,
    NeuralNetKernelDictionary,
    SpectralLinalgDictionary,
    verify_nn_kernel_laws,
)
from ml_switcheroo_compiler.backends.algebra_math import (
    BufferInteropDictionary,
    ComparisonAndLogicDictionary,
    DTypeBijectionDictionary,
    ExtendedMathDictionary,
    verify_extended_math_laws,
)
from ml_switcheroo_compiler.backends.algebra_shape import (
    ShapeAndIndexingDictionary,
    verify_shape_indexing_laws,
)
from ml_switcheroo_compiler.backends.op_adt import (
    CanonicalOp,
    OpEvalDictionaries,
    evaluate_canonical_op,
)
from ml_switcheroo_compiler.backends.typeclasses import (
    AOTCompilerTypeclass,
    CodeEmitterTypeclass,
    CoreEagerTypeclass,
    verify_core_eager_algebraic_laws,
    verify_core_eager_typeclass,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import SpatialLayout
from ml_switcheroo_compiler.core.errors import CompilerDomainError

TensorT = typing.TypeVar("TensorT")
DTypeT = typing.TypeVar("DTypeT")
DeviceT = typing.TypeVar("DeviceT")


@dataclasses.dataclass(frozen=True)
class BackendAlgebraBundle(typing.Generic[TensorT, DTypeT, DeviceT]):
    """Complete parametric backend capability contract replacing untyped `ModuleType` adapters.

    Every backend (`jax`, `pytorch`, `mlx`, `keras`, `numpy`, `pure_python`, etc.) populates
    its concrete `CoreEagerTypeclass[TensorT]` plus optional domain dictionaries derived via
    Minimal Complete Definitions (MCDs).
    """

    backend_name: str
    spatial_layout: SpatialLayout
    core: CoreEagerTypeclass[TensorT]
    buffer: BufferInteropDictionary[TensorT, DTypeT, DeviceT] | None = None
    dtypes: DTypeBijectionDictionary[DTypeT] | None = None
    comparison: ComparisonAndLogicDictionary[TensorT] | None = None
    math_ext: ExtendedMathDictionary[TensorT] | None = None
    shape_idx: ShapeAndIndexingDictionary[TensorT] | None = None
    nn: NeuralNetKernelDictionary[TensorT] | None = None
    linalg_spectral: SpectralLinalgDictionary[TensorT] | None = None
    collectives: CollectivesDictionary[TensorT] | None = None
    code_emitter: CodeEmitterTypeclass | None = None
    aot_compiler: AOTCompilerTypeclass | None = None

    def to_op_eval_dictionaries(self) -> OpEvalDictionaries[TensorT]:
        """Project eager dictionaries into an `OpEvalDictionaries[TensorT]` record for `CanonicalOp` dispatch.

        Returns:
            OpEvalDictionaries[TensorT]: Grouped dictionary record for `evaluate_canonical_op`.
        """
        return OpEvalDictionaries(
            backend_name=self.backend_name,
            core=self.core,
            comparison=self.comparison,
            math_ext=self.math_ext,
            shape_idx=self.shape_idx,
            nn=self.nn,
        )

    def evaluate_op(
        self,
        op: CanonicalOp,
        inputs: Sequence[TensorT],
    ) -> Result[CompilerDomainError, TensorT]:
        """Evaluate a closed `CanonicalOp` against this bundle's typed dictionaries.

        Args:
            op (CanonicalOp): Closed operator sum-type value.
            inputs (Sequence[TensorT]): Positional tensor inputs.

        Returns:
            Result[CompilerDomainError, TensorT]: Evaluated tensor or `Err(CompilerDomainError)`.
        """
        return evaluate_canonical_op(self.to_op_eval_dictionaries(), op, inputs)


def verify_backend_algebra_bundle(
    bundle: BackendAlgebraBundle[TensorT, DTypeT, DeviceT],
    approx_eq: Eq[TensorT],
) -> Validation[NonEmpty[CompilerDomainError], BackendAlgebraBundle[TensorT, DTypeT, DeviceT]]:
    """Applicatively verify structural conformance and algebraic laws across populated dictionaries in `bundle`.

    Args:
        bundle (BackendAlgebraBundle[TensorT, DTypeT, DeviceT]): Backend capability bundle to verify.
        approx_eq (Eq[TensorT]): Approximate numerical equality witness over `TensorT`.

    Returns:
        Validation[NonEmpty[CompilerDomainError], BackendAlgebraBundle[TensorT, DTypeT, DeviceT]]:
            `Valid(bundle)` when all populated dictionaries satisfy their laws, else `Invalid(NonEmpty)`.
    """
    label = f"BackendAlgebra[{bundle.backend_name}]"
    faults: list[CompilerDomainError] = []

    core_struct = verify_core_eager_typeclass(bundle.core, backend_name=bundle.backend_name)
    if isinstance(core_struct, Invalid):
        faults.extend(core_struct.errors.to_tuple())
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))

    core_laws = verify_core_eager_algebraic_laws(bundle.core, approx_eq, label=f"{label}.core")
    if isinstance(core_laws, Invalid):
        faults.extend(core_laws.errors.to_tuple())

    if bundle.math_ext is not None:
        ext_laws = verify_extended_math_laws(bundle.core, bundle.math_ext, approx_eq, label=f"{label}.math_ext")
        if isinstance(ext_laws, Invalid):
            faults.extend(ext_laws.errors.to_tuple())

    if bundle.shape_idx is not None:
        shp_laws = verify_shape_indexing_laws(bundle.core, bundle.shape_idx, approx_eq, label=f"{label}.shape_idx")
        if isinstance(shp_laws, Invalid):
            faults.extend(shp_laws.errors.to_tuple())

    if bundle.nn is not None:
        nn_laws = verify_nn_kernel_laws(bundle.core, bundle.nn, approx_eq, label=f"{label}.nn")
        if isinstance(nn_laws, Invalid):
            faults.extend(nn_laws.errors.to_tuple())

    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(bundle)


__all__ = [
    "BackendAlgebraBundle",
    "verify_backend_algebra_bundle",
]
