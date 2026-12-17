"""Immutable algebraic report and contract models for Eager, AoT, Grad, and Backend verification."""

from __future__ import annotations

import dataclasses
from typing import Literal

from ml_switcheroo_ir import AcyclicAndSchemaPhase, FullyVerifiedPhase, Monoid, ProvenGraph, Semigroup

from ml_switcheroo_compiler.backends.edge.artifact_validation import EdgeArtifactValidationReport
from ml_switcheroo_compiler.contracts.frontend_dialect import SpatialLayout
from ml_switcheroo_compiler.core.tensor import Tensor

VerificationBackendMode = Literal["native_execution", "codegen_only", "unavailable"]


@dataclasses.dataclass(frozen=True)
class IrSemanticContract:
    """Architectural and topological sanity contract that a traced ``ProvenGraph`` must satisfy.

    Attributes:
        workload: Canonical workload identifier.
        required_op_families: Operator families where each set must have ``>= 1`` case-insensitive match.
        forbidden_op_patterns: Lowercase substrings forbidden in any node ``op_type``.
        min_input_arity: Minimum ``len(inputs) + len(initializers)`` preventing constant-folding collapse.
        min_node_count: Minimum number of ``LogicalNode`` entries expected.
        max_node_count: Maximum number of ``LogicalNode`` entries permitted.
        expected_output_shape: Expected concrete primary output shape tuple (or ``None`` if unconstrained).
    """

    workload: str
    required_op_families: tuple[frozenset[str], ...] = ()
    forbidden_op_patterns: tuple[str, ...] = ()
    min_input_arity: int = 1
    min_node_count: int = 1
    max_node_count: int = 10000
    expected_output_shape: tuple[int, ...] | None = None


@dataclasses.dataclass(frozen=True)
class EquivalenceVerdict:
    """Quantitative numerical equivalence witness between two concrete ``Tensor`` values.

    Attributes:
        matched: Whether all elements agreed within ``atol + rtol * abs(rhs)``.
        max_abs_diff: Maximum elementwise absolute difference observed.
        max_rel_diff: Maximum elementwise relative difference observed.
        rtol: Applied relative tolerance.
        atol: Applied absolute tolerance.
        compared_elements: Total number of scalar elements compared.
    """

    matched: bool
    max_abs_diff: float
    max_rel_diff: float
    rtol: float
    atol: float
    compared_elements: int


def _combine_verdicts(lhs: EquivalenceVerdict, rhs: EquivalenceVerdict) -> EquivalenceVerdict:
    """Combine two ``EquivalenceVerdict`` values associatively.

    Args:
        lhs (EquivalenceVerdict): Left equivalence verdict.
        rhs (EquivalenceVerdict): Right equivalence verdict.

    Returns:
        EquivalenceVerdict: Combined equivalence verdict.
    """
    return EquivalenceVerdict(
        matched=lhs.matched and rhs.matched,
        max_abs_diff=max(lhs.max_abs_diff, rhs.max_abs_diff),
        max_rel_diff=max(lhs.max_rel_diff, rhs.max_rel_diff),
        rtol=max(lhs.rtol, rhs.rtol),
        atol=max(lhs.atol, rhs.atol),
        compared_elements=lhs.compared_elements + rhs.compared_elements,
    )


def _empty_verdict() -> EquivalenceVerdict:
    """Return the identity ``EquivalenceVerdict`` element for ``EQUIVALENCE_VERDICT_MONOID``.

    Returns:
        EquivalenceVerdict: Identity verdict with ``matched=True`` and zero diffs/counts.
    """
    return EquivalenceVerdict(
        matched=True,
        max_abs_diff=0.0,
        max_rel_diff=0.0,
        rtol=0.0,
        atol=0.0,
        compared_elements=0,
    )


EQUIVALENCE_VERDICT_MONOID: Monoid[EquivalenceVerdict] = Monoid(
    empty=_empty_verdict,
    semigroup=Semigroup(combine=_combine_verdicts),
)


@dataclasses.dataclass(frozen=True)
class EagerIrRunReport:
    """Telemetry witness proving Eager execution routed operations through ``ml-switcheroo-ir``.

    Attributes:
        workload: Canonical workload identifier.
        dialect: Frontend dialect identifier.
        output: Concrete ``Tensor`` output produced by eager execution.
        eager_ir_steps: Count of eager operations evaluated through ``ProvenGraph``.
        sampled_proven_graphs: Retained ``ProvenGraph[AcyclicAndSchemaPhase]`` witnesses.
        observed_op_types: Distinct ``op_type`` mnemonics observed across ``sampled_proven_graphs``.
    """

    workload: str
    dialect: str
    output: Tensor
    eager_ir_steps: int
    sampled_proven_graphs: tuple[ProvenGraph[AcyclicAndSchemaPhase], ...]
    observed_op_types: frozenset[str]


@dataclasses.dataclass(frozen=True)
class VerifiedGraphBundle:
    """Certified ``ProvenGraph[FullyVerifiedPhase]`` bundle with verified Eager vs AoT interpreter parity.

    Attributes:
        workload: Canonical workload identifier.
        dialect: Source frontend dialect identifier.
        spatial_layout: Spatial layout convention of the source dialect.
        proven_graph: Grounded ``ProvenGraph[FullyVerifiedPhase]`` with ``hallucination_score == 0.0``.
        bound_inputs: Mapping of parameter, buffer, and activation input IDs to ``Tensor`` values.
        trainable_param_ids: Ordered ``param_*`` identifiers suitable for reverse-mode differentiation.
        eager_reference_output: Golden eager-mode reference ``Tensor``.
        aot_interpreted_output: Output from ``evaluate_graph(proven_graph, bound_inputs)``.
        canonical_op_histogram: Mapping from ``op_type`` to node count in ``proven_graph``.
        parity_verdict: Numerical parity witness between ``aot_interpreted_output`` and ``eager_reference_output``.
    """

    workload: str
    dialect: str
    spatial_layout: SpatialLayout
    proven_graph: ProvenGraph[FullyVerifiedPhase]
    bound_inputs: dict[str, Tensor]
    trainable_param_ids: tuple[str, ...]
    eager_reference_output: Tensor
    aot_interpreted_output: Tensor
    canonical_op_histogram: dict[str, int]
    parity_verdict: EquivalenceVerdict


@dataclasses.dataclass(frozen=True)
class GradVerificationReport:
    """Certified reverse-mode ``grad_proven`` report with central finite-difference parity.

    Attributes:
        workload: Canonical workload identifier.
        dialect: Source frontend dialect identifier.
        grad_proven_graph: Differentiated ``ProvenGraph[FullyVerifiedPhase]`` backward witness.
        wrt_ids: Differentiated parameter input identifiers.
        analytic_gradients: Analytic gradient ``Tensor`` map evaluated from ``grad_proven_graph``.
        numerical_gradients: Central finite-difference gradient ``Tensor`` map.
        verdict: Combined ``EquivalenceVerdict`` across all ``wrt_ids``.
    """

    workload: str
    dialect: str
    grad_proven_graph: ProvenGraph[FullyVerifiedPhase]
    wrt_ids: tuple[str, ...]
    analytic_gradients: dict[str, Tensor]
    numerical_gradients: dict[str, Tensor]
    verdict: EquivalenceVerdict


@dataclasses.dataclass(frozen=True)
class BackendVerificationReport:
    """Report from lowering ``VerifiedGraphBundle`` to a target backend and executing AOT when available.

    Attributes:
        workload: Canonical workload identifier.
        source_dialect: Frontend dialect from which ``ProvenGraph`` was captured.
        backend: Canonical target compiler backend name.
        mode: Detected host runtime availability mode.
        generated_artifact_preview: Compact preview (first 240 chars or hex prefix) of emitted artifact.
        artifact_byte_length: Non-zero byte length of emitted code or binary payload.
        executed_aot: Whether host AOT execution ran and matched ``eager_reference_output``.
        skip_reason: Host unavailability explanation when ``executed_aot`` is ``False``.
        edge_validation: ``EdgeArtifactValidationReport`` for edge backends, else ``None``.
        verdict: Numerical ``EquivalenceVerdict`` when ``executed_aot`` is ``True``, else ``None``.
    """

    workload: str
    source_dialect: str
    backend: str
    mode: VerificationBackendMode
    generated_artifact_preview: str
    artifact_byte_length: int
    executed_aot: bool
    skip_reason: str | None
    edge_validation: EdgeArtifactValidationReport | None
    verdict: EquivalenceVerdict | None


__all__ = [
    "EQUIVALENCE_VERDICT_MONOID",
    "BackendVerificationReport",
    "EagerIrRunReport",
    "EquivalenceVerdict",
    "GradVerificationReport",
    "IrSemanticContract",
    " VerificationBackendMode".strip(),
    "VerifiedGraphBundle",
]
