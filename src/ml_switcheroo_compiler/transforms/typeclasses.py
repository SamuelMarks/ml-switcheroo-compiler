"""Phase-indexed Kleisli compiler passes, fixpoint Endos, and Tier-1 Monoid/EndoRewrite re-exports."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_ir import (
    LOGICAL_GRAPH_EQ,
    LOGICAL_GRAPH_PRETTY,
    LOGICAL_NODE_EQ,
    LOGICAL_NODE_REWRITE,
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    CyclicGraphError,
    Endo,
    EndoRewrite,
    Eq,
    Err,
    FullyVerifiedPhase,
    GraphCycleDiagnosticError,
    GroundingAuditBatchError,
    Invalid,
    IRGraph,
    LogicalGraph,
    LogicalNode,
    Monoid,
    NodeId,
    Ok,
    ProvenGraph,
    Result,
    SchemaValidationBatchError,
    ShardingValidationBatchError,
    fold_logical_graph,
    prove_acyclic_sorted,
    rewrite_logical_graph_bottom_up,
    upgrade_to_fully_verified,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_ir.validation.grounding import SnapshotManifestNode, SnapshotManifestType
from ml_switcheroo_ir.validation.schema_validator import Validator

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    CompilerError,
    InvariantViolationFault,
    IrUpstreamFault,
    PassExecutionFault,
    raise_compiler_boundary,
)
from ml_switcheroo_compiler.ir.core import stash_attribute_subgraphs, unstash_attribute_subgraphs

_M = typing.TypeVar("_M")
_P1 = typing.TypeVar("_P1")
_P2 = typing.TypeVar("_P2")
_P3 = typing.TypeVar("_P3")

_GroundingSet = typing.Union["Sequence[str]", "frozenset[str]"]
GroundingManifestArg = typing.Union["Mapping[str, _GroundingSet]", str, None]


def fixpoint_endo_pass(
    endo_pass: Endo[_M],
    eq_witness: Eq[_M],
    max_iterations: int = 16,
) -> Endo[_M]:
    """Iterate ``endo_pass`` until ``eq_witness.eq(prev, nxt)`` holds or ``max_iterations`` elapses.

    Args:
        endo_pass (Endo[_M]): Pure single-step endomorphism ``_M -> _M``.
        eq_witness (Eq[_M]): Structural equality witness deciding fixed-point convergence.
        max_iterations (int): Strictly positive iteration budget (``>= 1``).

    Returns:
        Endo[_M]: Bounded fixed-point endomorphism.
    """
    if max_iterations < 1:
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem="transforms.typeclasses",
                    invariant="max_iterations >= 1",
                    context=f"max_iterations must be >= 1, got {max_iterations}.",
                )
            )
        )

    def _run_fixpoint(initial: _M) -> _M:
        """Apply ``endo_pass`` repeatedly until convergence or iteration cap.

        Args:
            initial (_M): Starting domain value.

        Returns:
            _M: Converged or budget-capped value.
        """
        current = initial
        for _ in range(max_iterations):
            nxt = endo_pass.app(current)
            if eq_witness.eq(current, nxt):
                return nxt
            current = nxt
        return current

    return Endo(app=_run_fixpoint)


@dataclasses.dataclass(frozen=True)
class TypedCompilerPass(typing.Generic[_P1, _P2]):
    """Phase-indexed Kleisli compiler arrow ``ProvenGraph[_P1] -> Result[CompilerDomainError, ProvenGraph[_P2]]``."""

    name: str
    run_pass: Callable[[ProvenGraph[_P1]], Result[CompilerDomainError, ProvenGraph[_P2]]]


def compose_typed_passes(
    first: TypedCompilerPass[_P1, _P2],
    second: TypedCompilerPass[_P2, _P3],
) -> TypedCompilerPass[_P1, _P3]:
    """Compose two phase-indexed compiler passes via Kleisli ``Result`` bind (``>=>``).

    Args:
        first (TypedCompilerPass[_P1, _P2]): Upstream pass producing ``ProvenGraph[_P2]``.
        second (TypedCompilerPass[_P2, _P3]): Downstream pass consuming ``ProvenGraph[_P2]``.

    Returns:
        TypedCompilerPass[_P1, _P3]: Composed Kleisli compiler pass.
    """

    def _composed(inp: ProvenGraph[_P1]) -> Result[CompilerDomainError, ProvenGraph[_P3]]:
        """Execute ``first`` and short-circuit on ``Err`` before running ``second``.

        Args:
            inp (ProvenGraph[_P1]): Input proven graph in phase ``_P1``.

        Returns:
            Result[CompilerDomainError, ProvenGraph[_P3]]: Output proven graph in phase ``_P3`` or ``Err``.
        """
        mid = first.run_pass(inp)
        if isinstance(mid, Err):
            return mid
        return second.run_pass(mid.value)

    return TypedCompilerPass(name=f"{first.name} >>> {second.name}", run_pass=_composed)


def lift_endo_to_acyclic_pass(
    name: str,
    endo_fn: Endo[LogicalGraph],
) -> TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]:
    """Lift a pure ``Endo[LogicalGraph]`` into a re-verified ``TypedCompilerPass`` over ``AcyclicSortedPhase``.

    Args:
        name (str): Human-readable pass identifier.
        endo_fn (Endo[LogicalGraph]): Pure graph endomorphism.

    Returns:
        TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]: Phase-preserving Kleisli pass.
    """

    def _lifted(
        proven: ProvenGraph[AcyclicSortedPhase],
    ) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
        """Transform a defensive copy of ``proven`` and re-establish ``AcyclicSortedPhase``.

        Args:
            proven (ProvenGraph[AcyclicSortedPhase]): Input acyclic sorted graph.

        Returns:
            Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]: Re-proven acyclic sorted graph or ``Err``.
        """
        transformed = endo_fn.app(proven.thaw())
        re_proven = prove_acyclic_sorted(transformed)
        if isinstance(re_proven, Err):
            return Err(
                IrUpstreamFault(
                    GraphCycleDiagnosticError(
                        cycle_nodes=tuple(NodeId(nid) for nid in transformed.nodes),
                        message=str(re_proven.error),
                    )
                )
            )
        return Ok(re_proven.value)

    return TypedCompilerPass(name=name, run_pass=_lifted)


def lift_callable_to_typed_pass(
    name: str,
    pass_fn: Callable[[IRGraph], bool | IRGraph | None],
) -> TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]:
    """Lift a pass callable into a non-mutating ``TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]``.

    Thaws an isolated defensive ``LogicalGraph`` copy from the input ``ProvenGraph``, runs ``pass_fn``
    against that isolated copy, stashes any legacy attribute subgraphs, and mints a fresh
    ``ProvenGraph[AcyclicSortedPhase]`` without mutating any caller graph in-place.

    Args:
        name (str): Canonical pass identifier.
        pass_fn (Callable[[IRGraph], bool | IRGraph | None]): Pass transformation function.

    Returns:
        TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]: Pure Kleisli compiler pass.
    """

    def _run_lifted(
        proven: ProvenGraph[AcyclicSortedPhase],
    ) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
        """Execute ``pass_fn`` on a thawed defensive copy of ``proven`` and re-verify acyclicity.

        Args:
            proven (ProvenGraph[AcyclicSortedPhase]): Input proven acyclic sorted graph.

        Returns:
            Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
                ``Ok`` newly minted ``ProvenGraph`` or ``Err(CompilerDomainError)``.
        """
        working: IRGraph = unstash_attribute_subgraphs(proven.thaw())
        try:
            outcome = pass_fn(working)
        except CompilerError as exc:
            return Err(exc.domain_error)
        except (CyclicGraphError, ValueError, TypeError, RuntimeError) as exc:
            return Err(PassExecutionFault(pass_name=name, node_id=None, op_type=None, reason=str(exc)))
        candidate: IRGraph = outcome if isinstance(outcome, LogicalGraph) else working
        stashed_out = stash_attribute_subgraphs(candidate)
        re_proven = prove_acyclic_sorted(stashed_out)
        if isinstance(re_proven, Err):
            return Err(
                IrUpstreamFault(
                    GraphCycleDiagnosticError(
                        cycle_nodes=tuple(NodeId(nid) for nid in stashed_out.nodes),
                        message=str(re_proven.error),
                    )
                )
            )
        return Ok(re_proven.value)

    return TypedCompilerPass(name=name, run_pass=_run_lifted)


def typed_pass_to_proven_endo(
    typed_pass: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase],
) -> Endo[ProvenGraph[AcyclicSortedPhase]]:
    """Project a ``TypedCompilerPass`` into an ``Endo[ProvenGraph[AcyclicSortedPhase]]`` unwrapping at boundary.

    Args:
        typed_pass (TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]): Kleisli pass over acyclic graphs.

    Returns:
        Endo[ProvenGraph[AcyclicSortedPhase]]: Pure endomorphism over ``ProvenGraph[AcyclicSortedPhase]``.
    """
    return Endo(app=lambda proven: raise_compiler_boundary(typed_pass.run_pass(proven)))


def _run_schema_proof(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> Result[CompilerDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Upgrade ``ProvenGraph[AcyclicSortedPhase]`` into cumulative ``ProvenGraph[AcyclicAndSchemaPhase]``.

    Args:
        proven (ProvenGraph[AcyclicSortedPhase]): Proven acyclic graph.

    Returns:
        Result[CompilerDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
            ``Ok`` cumulative proven graph or ``Err(IrUpstreamFault)``.
    """
    res = upgrade_to_schema_valid(proven)
    if isinstance(res, Invalid):
        return Err(IrUpstreamFault(SchemaValidationBatchError(diagnostics=res.errors)))
    return Ok(res.value)


def _run_sharding_proof(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
) -> Result[CompilerDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Upgrade ``ProvenGraph[AcyclicAndSchemaPhase]`` into cumulative ``ProvenGraph[AcyclicSchemaShardingPhase]``.

    Args:
        proven (ProvenGraph[AcyclicAndSchemaPhase]): Schema-and-acyclic proven graph.

    Returns:
        Result[CompilerDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
            ``Ok`` cumulative proven graph or ``Err(IrUpstreamFault)``.
    """
    res = upgrade_to_sharding_valid(proven)
    if isinstance(res, Invalid):
        return Err(IrUpstreamFault(ShardingValidationBatchError(diagnostics=res.errors)))
    return Ok(res.value)


SCHEMA_PROOF_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicAndSchemaPhase] = TypedCompilerPass(
    name="prove_schema_valid",
    run_pass=_run_schema_proof,
)

SHARDING_PROOF_PASS: TypedCompilerPass[AcyclicAndSchemaPhase, AcyclicSchemaShardingPhase] = TypedCompilerPass(
    name="prove_sharding_valid",
    run_pass=_run_sharding_proof,
)


def _effective_grounding_manifest(snapshots_path: GroundingManifestArg) -> SnapshotManifestType:
    """Convert ``snapshots_path`` into a ``SnapshotManifestType`` enriched with canonical Tier-1 ``ai.onnx`` ops.

    Args:
        snapshots_path (GroundingManifestArg): Optional caller-supplied snapshot path or dialect-to-symbols mapping.

    Returns:
        SnapshotManifestType: Effective snapshot directory path or structured ``operations`` manifest.
    """
    if isinstance(snapshots_path, str):
        return snapshots_path
    ops_list: list[SnapshotManifestNode] = [
        {"name": op, "api_path": f"ai.onnx.{op}"} for op in sorted(Validator().registry)
    ]
    if snapshots_path is not None:
        for domain_key, symbols in snapshots_path.items():
            for sym in sorted(symbols):
                short_name = sym.rsplit(".", 1)[-1]
                full_api = sym if "." in sym else f"{domain_key}.{sym}"
                ops_list.append({"name": short_name, "api_path": full_api})
    return {"operations": ops_list}


def build_grounding_proof_pass(
    snapshots_path: GroundingManifestArg = None,
) -> TypedCompilerPass[AcyclicSchemaShardingPhase, FullyVerifiedPhase]:
    """Construct a cumulative Kleisli pass upgrading ``AcyclicSchemaShardingPhase -> FullyVerifiedPhase``.

    Args:
        snapshots_path (GroundingManifestArg): Optional snapshot manifest directory or mapping.

    Returns:
        TypedCompilerPass[AcyclicSchemaShardingPhase, FullyVerifiedPhase]: Cumulative grounding proof pass.
    """
    effective_manifest = _effective_grounding_manifest(snapshots_path)

    def _run_grounding(
        proven: ProvenGraph[AcyclicSchemaShardingPhase],
    ) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
        """Validate foreign-dialect ops against ``snapshots_path`` and mint ``ProvenGraph[FullyVerifiedPhase]``.

        Args:
            proven (ProvenGraph[AcyclicSchemaShardingPhase]): Cumulative acyclic/schema/sharding proven graph.

        Returns:
            Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
                ``Ok`` fully verified graph or ``Err(IrUpstreamFault)``.
        """
        res = upgrade_to_fully_verified(proven, snapshots_path=effective_manifest)
        if isinstance(res, Invalid):
            return Err(IrUpstreamFault(GroundingAuditBatchError(diagnostics=res.errors)))
        return Ok(res.value)

    return TypedCompilerPass(name="prove_grounded", run_pass=_run_grounding)


def prove_full_graph_pipeline(
    graph: LogicalGraph,
    snapshots_path: GroundingManifestArg = None,
) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
    """Execute the cumulative Kleisli proof pipeline producing ``ProvenGraph[FullyVerifiedPhase]``.

    Args:
        graph (LogicalGraph): Unproven input ``LogicalGraph``.
        snapshots_path (GroundingManifestArg): Optional snapshot manifest path or mapping.

    Returns:
        Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
            ``Ok(ProvenGraph[FullyVerifiedPhase])`` preserving all four phase proofs, or ``Err(CompilerDomainError)``.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        return Err(
            IrUpstreamFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=tuple(NodeId(nid) for nid in graph.nodes),
                    message=str(acyclic_res.error),
                )
            )
        )
    pipeline = compose_typed_passes(
        compose_typed_passes(SCHEMA_PROOF_PASS, SHARDING_PROOF_PASS),
        build_grounding_proof_pass(snapshots_path=snapshots_path),
    )
    return pipeline.run_pass(acyclic_res.value)


_ = (EndoRewrite, LogicalNode, Monoid)

__all__ = [
    "GroundingManifestArg",
    "LOGICAL_GRAPH_EQ",
    "LOGICAL_GRAPH_PRETTY",
    "LOGICAL_NODE_EQ",
    "LOGICAL_NODE_REWRITE",
    "SCHEMA_PROOF_PASS",
    "SHARDING_PROOF_PASS",
    "TypedCompilerPass",
    "build_grounding_proof_pass",
    "compose_typed_passes",
    "fixpoint_endo_pass",
    "fold_logical_graph",
    "lift_callable_to_typed_pass",
    "lift_endo_to_acyclic_pass",
    "prove_full_graph_pipeline",
    "rewrite_logical_graph_bottom_up",
    "typed_pass_to_proven_endo",
]
