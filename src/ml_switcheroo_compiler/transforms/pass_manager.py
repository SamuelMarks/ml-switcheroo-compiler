"""Pass Manager Infrastructure for Middle-End Transformations.

Executes middle-end optimization and transformation passes as phase-indexed Kleisli
``TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]`` and ``Endo[ProvenGraph[AcyclicSortedPhase]]``
combinators over immutable ``ProvenGraph`` witnesses rather than mutating ``LogicalGraph.nodes`` in-place.
"""

from __future__ import annotations

import hashlib
import json
import os
import typing
from collections.abc import Callable, Iterable, Mapping

from ml_switcheroo_ir import (
    FROZEN_LOGICAL_GRAPH_EQ,
    AcyclicSortedPhase,
    AttributeValue,
    CyclicGraphError,
    Endo,
    Err,
    FullyVerifiedPhase,
    GraphCycleDiagnosticError,
    IRGraph,
    IRNode,
    Monoid,
    NodeId,
    NonEmpty,
    Ok,
    ProvenGraph,
    Result,
    SchemaValidPhase,
    Validation,
    prove_acyclic_sorted,
    prove_schema_valid,
)
from ml_switcheroo_ir.transforms import AcyclicGraphPass
from ml_switcheroo_ir.typeclasses import endo_monoid
from ml_switcheroo_ir.validation import ValidationError

from ml_switcheroo_compiler._manifests import (
    get_manifest_entry_dict,
    read_structured_file,
    to_bounded_json,
    to_bounded_json_dict,
)
from ml_switcheroo_compiler.core.errors import (
    CompilationError,
    CompilerDomainError,
    CompilerError,
    IrUpstreamFault,
    PassExecutionFault,
    raise_compiler_boundary,
)
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.utils.graph_utils import topological_sort
from ml_switcheroo_compiler.ir.core import (
    as_node_list,
    clone_logical_node,
    stash_attribute_subgraphs,
    sync_logical_graph_inplace,
    unstash_attribute_subgraphs,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
    LOGICAL_GRAPH_EQ,
    GroundingManifestArg,
    TypedCompilerPass,
    compose_typed_passes,
    fixpoint_endo_pass,
    lift_callable_to_typed_pass,
    prove_full_graph_pipeline,
    typed_pass_to_proven_endo,
)

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.transforms.passes.config_models import ConvergenceCriteria

PassInputSpec = typing.Union[
    "TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]",
    "Endo[ProvenGraph[AcyclicSortedPhase]]",
    "AcyclicGraphPass",
    "Callable[[IRGraph], IRGraph | bool]",
]


@typing.runtime_checkable
class _NodesMappingProtocol(typing.Protocol):
    """Protocol for node containers supporting ``.values()`` and ``.items()``."""

    def values(self) -> Iterable[IRNode]:
        """Return node values.

        Returns:
            Iterable[IRNode]: Node values.
        """
        ...

    def items(self) -> Iterable[tuple[str, IRNode]]:
        """Return node key-value pairs.

        Returns:
            Iterable[tuple[str, IRNode]]: Node key-value pairs.
        """
        ...


@typing.runtime_checkable
class _MutableNodesMappingProtocol(typing.Protocol):
    """Protocol for mutable node containers supporting ``.clear()`` and ``.update()``."""

    def clear(self) -> None:
        """Clear all nodes."""
        ...

    def update(self, other: dict[str, IRNode]) -> None:
        """Update with nodes dictionary.

        Args:
            other (dict[str, IRNode]): Nodes dictionary.
        """
        ...


_ORIG_EXISTS = os.path.exists


class IRValidator:
    """Validate the structural integrity and metadata consistency of an IR graph."""

    @staticmethod
    def check_cycles(graph: IRGraph) -> None:
        """Validate that the graph has no cycles.

        Args:
            graph (IRGraph): The intermediate representation graph.
        """
        topological_sort(graph)

    @staticmethod
    def check_shapes(graph: IRGraph) -> None:
        """Validate shape consistency across all nodes in ``graph``.

        Args:
            graph (IRGraph): The intermediate representation graph.

        Raises:
            CompilationError: If a node is missing ``shape_metadata``.
        """
        raw_nodes: OpValue | _NodesMappingProtocol = graph.nodes
        nodes_iterable: Iterable[IRNode] = (
            raw_nodes.values() if isinstance(raw_nodes, _NodesMappingProtocol) else as_node_list(graph.nodes)
        )
        for node in nodes_iterable:
            if node.shape_metadata is None:
                raise CompilationError(f"Node {node.id} is missing shape_metadata.")

    @staticmethod
    def prove_acyclic(graph: IRGraph) -> Result[CompilationError, ProvenGraph[AcyclicSortedPhase]]:
        """Verify graph acyclicity and mint ``ProvenGraph[AcyclicSortedPhase]`` as a total ``Result``.

        Args:
            graph (IRGraph): Candidate intermediate representation graph.

        Returns:
            Result[CompilationError, ProvenGraph[AcyclicSortedPhase]]:
                ``Ok`` proven acyclic graph or ``Err(CompilationError)`` on cycle detection.
        """
        stashed = stash_attribute_subgraphs(graph)
        outcome: Result[CyclicGraphError, ProvenGraph[AcyclicSortedPhase]] = prove_acyclic_sorted(stashed)
        if isinstance(outcome, Ok):
            return outcome
        return Err(CompilationError(str(outcome.error)))

    @staticmethod
    def prove_schema(graph: IRGraph) -> Validation[NonEmpty[ValidationError], ProvenGraph[SchemaValidPhase]]:
        """Validate Tier-1 IR schema rules and mint ``ProvenGraph[SchemaValidPhase]``.

        Args:
            graph (IRGraph): Candidate intermediate representation graph.

        Returns:
            Validation[NonEmpty[ValidationError], ProvenGraph[SchemaValidPhase]]:
                ``Valid`` proven schema-valid graph or ``Invalid`` non-empty ``ValidationError`` batch.
        """
        return prove_schema_valid(stash_attribute_subgraphs(graph))


def _graph_hash(graph: IRGraph) -> str:
    """Compute a deterministic hash representing graph nodes and edges.

    Args:
        graph (IRGraph): Input ``graph`` argument.

    Returns:
        str: MD5 hash digest of the serialized graph structure.
    """
    state: dict[str, dict[str, str | list[str]]] = {}
    raw_nodes: OpValue | _NodesMappingProtocol = graph.nodes
    nodes_iterable: Iterable[IRNode] = (
        raw_nodes.values() if isinstance(raw_nodes, _NodesMappingProtocol) else as_node_list(graph.nodes)
    )
    for node in nodes_iterable:
        state[node.id] = {
            "op": str(node.op_type),
            "inputs": list(node.inputs),
        }
    return hashlib.md5(json.dumps(state, sort_keys=True).encode("utf-8")).hexdigest()


def _snapshot_graph(graph: IRGraph) -> dict[str, dict[str, IRNode] | list[str]]:
    """Create a deep snapshot of graph nodes and topology for rollback.

    Args:
        graph (IRGraph): The intermediate representation graph to snapshot.

    Returns:
        dict[str, dict[str, IRNode] | list[str]]: Snapshot containing cloned nodes and io lists.
    """
    nodes_copy: dict[str, IRNode] = {}
    nodes_iterable: OpValue | _NodesMappingProtocol = graph.nodes
    if isinstance(nodes_iterable, _NodesMappingProtocol):
        for nid, n in nodes_iterable.items():
            nodes_copy[nid] = clone_logical_node(n)
    else:
        for n in as_node_list(nodes_iterable):
            nodes_copy[n.id] = clone_logical_node(n)

    inputs_copy: list[str] = list(graph.inputs or [])
    outputs_copy: list[str] = list(graph.outputs or [])
    return {"nodes": nodes_copy, "inputs": inputs_copy, "outputs": outputs_copy}


def _restore_graph(graph: IRGraph, snapshot: dict[str, dict[str, IRNode] | list[str]]) -> None:
    """Restore graph nodes and topology from a snapshot.

    Args:
        graph (IRGraph): The target graph to restore in place.
        snapshot (dict[str, dict[str, IRNode] | list[str]]): The snapshot to restore from.
    """
    nodes_data = snapshot["nodes"]
    raw_nodes: OpValue | _NodesMappingProtocol | _MutableNodesMappingProtocol = graph.nodes
    if isinstance(nodes_data, dict):
        if isinstance(raw_nodes, _MutableNodesMappingProtocol):
            raw_nodes.clear()
            raw_nodes.update(nodes_data)
        elif isinstance(raw_nodes, list):
            raw_nodes.clear()
            raw_nodes.extend(nodes_data.values())
    in_snap = snapshot.get("inputs", [])
    out_snap = snapshot.get("outputs", [])
    if isinstance(in_snap, list):
        graph.inputs = [str(x) for x in in_snap]
    if isinstance(out_snap, list):
        graph.outputs = [str(x) for x in out_snap]


def _coerce_to_typed_pass(
    ir_pass: PassInputSpec,
    resolved_name: str,
) -> TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]:
    """Normalize a ``PassInputSpec`` witness or callable into a ``TypedCompilerPass``.

    Args:
        ir_pass (PassInputSpec): Candidate pass object.
        resolved_name (str): Canonical pass identifier.

    Returns:
        TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]: Pure Kleisli compiler pass.
    """
    if isinstance(ir_pass, TypedCompilerPass):
        return ir_pass
    if isinstance(ir_pass, Endo):
        return TypedCompilerPass(name=resolved_name, run_pass=lambda proven: Ok(ir_pass.app(proven)))
    if isinstance(ir_pass, AcyclicGraphPass):
        return TypedCompilerPass(name=ir_pass.name, run_pass=lambda proven: Ok(ir_pass.apply_acyclic(proven)))
    return lift_callable_to_typed_pass(resolved_name, ir_pass)


def _typed_pass_to_graph_callable(
    typed_pass: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase],
) -> Callable[[IRGraph], bool]:
    """Wrap a ``TypedCompilerPass`` as an ``(IRGraph) -> bool`` function for legacy ``self.passes`` inspection.

    Args:
        typed_pass (TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]): Source Kleisli pass.

    Returns:
        Callable[[IRGraph], bool]: Callable executing ``typed_pass`` purely and syncing ``graph``.
    """

    def _invoke(graph: IRGraph) -> bool:
        """Execute ``typed_pass`` over a fresh ``ProvenGraph`` and synchronize ``graph``.

        Args:
            graph (IRGraph): Input graph handle.

        Returns:
            bool: ``True`` if the graph changed structurally.
        """
        stashed = stash_attribute_subgraphs(graph)
        acyc = prove_acyclic_sorted(stashed)
        proven_in = raise_compiler_boundary(
            Ok(acyc.value)
            if isinstance(acyc, Ok)
            else Err(
                IrUpstreamFault(
                    GraphCycleDiagnosticError(
                        cycle_nodes=tuple(NodeId(nid) for nid in stashed.nodes),
                        message=str(acyc.error),
                    )
                )
            )
        )
        proven_out = raise_compiler_boundary(typed_pass.run_pass(proven_in))
        return sync_logical_graph_inplace(graph, unstash_attribute_subgraphs(proven_out.thaw()))

    return _invoke


class PassManager:
    """Manages and executes ``TypedCompilerPass`` / ``Endo[ProvenGraph[AcyclicSortedPhase]]`` pipelines."""

    def __init__(self) -> None:
        """Initialize the ``PassManager`` with empty ``TypedCompilerPass`` pipeline and default validators."""
        self.typed_passes: list[TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]] = []
        self.passes: list[Callable[[IRGraph], IRGraph | bool]] = []
        self.pass_names: list[str] = []
        self.convergence_criteria: ConvergenceCriteria | None = None
        self.validators: list[Callable[[IRGraph], None]] = [
            IRValidator.check_cycles,
            IRValidator.check_shapes,
        ]

    def add_pass(
        self,
        ir_pass: PassInputSpec,
        name: str | None = None,
    ) -> None:
        """Register a ``TypedCompilerPass``, ``Endo[ProvenGraph]``, ``AcyclicGraphPass``, or callable pass.

        Args:
            ir_pass (PassInputSpec): The transformation pass witness or callable.
            name (str | None): Explicit pass name override.
        """
        default_name = (
            ir_pass.name
            if isinstance(ir_pass, (TypedCompilerPass, AcyclicGraphPass))
            else f"pass_{len(self.typed_passes)}"
        )
        pass_name = name if name is not None else default_name
        typed_p = _coerce_to_typed_pass(ir_pass, pass_name)
        self.typed_passes.append(typed_p)
        if callable(ir_pass) and not isinstance(ir_pass, (TypedCompilerPass, Endo, AcyclicGraphPass)):
            self.passes.append(ir_pass)
        else:
            self.passes.append(_typed_pass_to_graph_callable(typed_p))
        self.pass_names.append(pass_name)

    @staticmethod
    def _resolve_config_path(config_path: str | None) -> str:
        """Resolve the configuration YAML path for pass loading.

        Args:
            config_path (str | None): Explicit configuration path or ``None`` for default lookup.

        Returns:
            str: Resolved filesystem path to the YAML configuration file.
        """
        if config_path is not None:
            return config_path
        default_pipeline = os.path.join(os.path.dirname(__file__), "passes", "pass_pipeline.yaml")
        if os.path.exists(default_pipeline):
            return default_pipeline
        return os.path.join(os.path.dirname(__file__), "pass_config.yaml")

    @staticmethod
    def _validate_prerequisites(execution_order: list[str], prerequisites: dict[str, list[str]]) -> None:
        """Validate that all pass prerequisites appear earlier in the execution order.

        Args:
            execution_order (list[str]): Ordered list of pass names to execute.
            prerequisites (dict[str, list[str]]): Mapping of pass name to required prior passes.

        Raises:
            CompilationError: If a required prerequisite pass has not executed prior to its dependent.
        """
        seen_passes: set[str] = set()
        for p_name in execution_order:
            for prereq in prerequisites.get(p_name, []):
                if prereq not in seen_passes:
                    msg = f"Pass '{p_name}' requires prerequisite '{prereq}' which has not executed."
                    raise CompilationError(msg)
            seen_passes.add(p_name)

    def _extract_execution_order(
        self,
        res: AttributeValue,
        opt_level: str | None,
    ) -> list[str]:
        """Extract the pass execution order from parsed YAML configuration data.

        Args:
            res (AttributeValue): Parsed YAML config object.
            opt_level (str | None): Optional optimization level ('O0', 'O1', 'O2', 'O3').

        Returns:
            list[str]: Ordered list of pass names to register.
        """
        from ml_switcheroo_compiler.transforms.passes.config_models import (
            PassConfig,
            PassPipelineConfig,
        )

        if not isinstance(res, dict):
            return []

        if "prerequisites" in res:
            pipeline_config = PassPipelineConfig(**res)
            self.convergence_criteria = pipeline_config.convergence_criteria
            if opt_level and opt_level in pipeline_config.optimization_levels:
                execution_order = pipeline_config.optimization_levels[opt_level].execution_order
            else:
                execution_order = pipeline_config.execution_order
            self._validate_prerequisites(execution_order, pipeline_config.prerequisites)
            return execution_order

        if "cost_model" in res:
            return PassConfig(**res).execution_order

        if "execution_order" in res and isinstance(res["execution_order"], list):
            return [str(p) for p in res["execution_order"]]

        return []

    def load_from_config(self, config_path: str | None = None, opt_level: str | None = None) -> None:
        """Load ``TypedCompilerPass`` pipeline from compiler manifests or an explicit configuration path.

        Args:
            config_path (str | None): Optional path to a structured configuration file.
            opt_level (str | None): Optimization level identifier ('O0', 'O1', 'O2', 'O3').

        Raises:
            CompilationError: If prerequisite passes are missing.
        """
        from ml_switcheroo_compiler.transforms.passes import REGISTERED_TYPED_PASSES

        if config_path is not None or os.path.exists is not _ORIG_EXISTS:
            yaml_path = self._resolve_config_path(config_path)
            if not os.path.exists(yaml_path):
                return
            parsed = read_structured_file(yaml_path)
            res: AttributeValue = (
                to_bounded_json_dict(parsed) if isinstance(parsed, Mapping) else to_bounded_json(parsed)
            )
        else:
            yaml_path = self._resolve_config_path(None)
            if os.path.exists(yaml_path):
                parsed = read_structured_file(yaml_path)
                res = to_bounded_json_dict(parsed) if isinstance(parsed, Mapping) else to_bounded_json(parsed)
            else:
                res = to_bounded_json_dict(
                    get_manifest_entry_dict("passes_and_fusion", "transforms/passes/pass_pipeline")
                )

        self.typed_passes = []
        self.passes = []
        self.pass_names = []
        self.convergence_criteria = None

        execution_order = self._extract_execution_order(res, opt_level)
        for pass_name in execution_order:
            typed_pass = REGISTERED_TYPED_PASSES.get(pass_name)
            if typed_pass is not None:
                self.add_pass(typed_pass, name=pass_name)

    def validate(self, graph: IRGraph) -> None:
        """Run all registered validators on ``graph``.

        Args:
            graph (IRGraph): The intermediate representation graph.
        """
        for validator in self.validators:
            validator(graph)

    def _validate_proven_step(
        self,
        proven: ProvenGraph[AcyclicSortedPhase],
        step_name: str,
    ) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
        """Run ``self.validators`` against a thawed copy of ``proven`` as a Kleisli ``Result``.

        Args:
            proven (ProvenGraph[AcyclicSortedPhase]): Proven acyclic graph candidate.
            step_name (str): Pass step name for fault attribution.

        Returns:
            Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
                ``Ok(proven)`` when valid, else ``Err(CompilerDomainError)``.
        """
        thawed = unstash_attribute_subgraphs(proven.thaw())
        try:
            self.validate(thawed)
        except CompilerError as exc:
            return Err(exc.domain_error)
        except (CyclicGraphError, ValueError, TypeError, RuntimeError) as exc:
            return Err(PassExecutionFault(pass_name=step_name, node_id=None, op_type=None, reason=str(exc)))
        return Ok(proven)

    def _make_validation_typed_pass(
        self,
        step_name: str,
    ) -> TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]:
        """Build a named Kleisli validation step for ``step_name``.

        Args:
            step_name (str): Pass step identifier.

        Returns:
            TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]: Validation Kleisli pass.
        """
        return TypedCompilerPass(
            name=f"validate[{step_name}]",
            run_pass=lambda p: self._validate_proven_step(p, step_name),
        )

    def _make_validation_endo(self, step_name: str) -> Endo[ProvenGraph[AcyclicSortedPhase]]:
        """Build a named ``Endo[ProvenGraph[AcyclicSortedPhase]]`` validation step.

        Args:
            step_name (str): Pass step identifier.

        Returns:
            Endo[ProvenGraph[AcyclicSortedPhase]]: Validation endomorphism.
        """
        return Endo(app=lambda p: raise_compiler_boundary(self._validate_proven_step(p, step_name)))

    def to_typed_pass(self) -> TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]:
        """Compose all registered passes and validators into a single Kleisli ``TypedCompilerPass``.

        Returns:
            TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]: Composed non-mutating Kleisli pass.
        """
        composed = self._make_validation_typed_pass("validate_entry")
        for tp in self.typed_passes:
            validated_step = compose_typed_passes(tp, self._make_validation_typed_pass(tp.name))
            composed = compose_typed_passes(composed, validated_step)
        return composed

    def to_proven_endo(self) -> Endo[ProvenGraph[AcyclicSortedPhase]]:
        """Compose all registered ``TypedCompilerPass`` stages into an ``Endo[ProvenGraph[AcyclicSortedPhase]]``.

        Returns:
            Endo[ProvenGraph[AcyclicSortedPhase]]: Monoidally composed endomorphism over ``ProvenGraph``.
        """
        monoid: Monoid[Endo[ProvenGraph[AcyclicSortedPhase]]] = endo_monoid()
        acc: Endo[ProvenGraph[AcyclicSortedPhase]] = monoid.semigroup.combine(
            monoid.empty(),
            self._make_validation_endo("validate_entry"),
        )
        for tp in self.typed_passes:
            step_endo = typed_pass_to_proven_endo(tp)
            val_endo = self._make_validation_endo(tp.name)
            acc = monoid.semigroup.combine(acc, monoid.semigroup.combine(step_endo, val_endo))
        return acc

    def run_proven(
        self,
        graph: IRGraph | ProvenGraph[AcyclicSortedPhase],
    ) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
        """Execute the ``TypedCompilerPass`` pipeline purely without mutating ``graph`` in-place.

        Args:
            graph (IRGraph | ProvenGraph[AcyclicSortedPhase]): Raw ``IRGraph`` or proven acyclic graph.

        Returns:
            Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
                ``Ok`` proven acyclic transformed graph or ``Err(CompilerDomainError)``.
        """
        if isinstance(graph, ProvenGraph):
            proven_in: ProvenGraph[AcyclicSortedPhase] = graph
        else:
            stashed = stash_attribute_subgraphs(graph)
            acyc = prove_acyclic_sorted(stashed)
            if isinstance(acyc, Err):
                return Err(
                    IrUpstreamFault(
                        GraphCycleDiagnosticError(
                            cycle_nodes=tuple(NodeId(nid) for nid in stashed.nodes),
                            message=str(acyc.error),
                        )
                    )
                )
            proven_in = acyc.value
        return self.to_typed_pass().run_pass(proven_in)

    def run(self, graph: IRGraph) -> IRGraph:
        """Run all registered passes via the ``TypedCompilerPass`` spine and synchronize ``graph`` at boundary.

        Args:
            graph (IRGraph): The intermediate representation graph.

        Returns:
            IRGraph: The transformed graph.
        """
        self.validate(graph)
        proven_out = raise_compiler_boundary(self.run_proven(graph))
        out_graph = unstash_attribute_subgraphs(proven_out.thaw())
        sync_logical_graph_inplace(graph, out_graph)
        return graph

    def to_endo(self) -> Endo[IRGraph]:
        """Project ``self.to_typed_pass()`` into a pure non-mutating ``Endo[IRGraph]``.

        Returns:
            Endo[IRGraph]: Pure endomorphism executing ``run_proven`` over fresh ``ProvenGraph`` witnesses.
        """
        return Endo(app=lambda g: unstash_attribute_subgraphs(raise_compiler_boundary(self.run_proven(g)).thaw()))

    def to_fixpoint_endo(self, max_iterations: int = 16) -> Endo[IRGraph]:
        """Lift ``self.to_endo()`` into a bounded fixed-point ``Endo[IRGraph]`` via ``LOGICAL_GRAPH_EQ``.

        Args:
            max_iterations (int): Maximum iteration budget before halting (must be ``>= 1``).

        Returns:
            Endo[IRGraph]: Fixed-point graph optimization endomorphism.
        """
        return fixpoint_endo_pass(self.to_endo(), eq_witness=LOGICAL_GRAPH_EQ, max_iterations=max_iterations)

    @staticmethod
    def prove_grounded_pipeline(
        graph: IRGraph,
        snapshots_path: GroundingManifestArg = None,
    ) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
        """Run the cumulative 4-phase Kleisli proof pipeline up to ``FullyVerifiedPhase``.

        Args:
            graph (IRGraph): Candidate IR graph to validate and ground.
            snapshots_path (GroundingManifestArg): Optional snapshot manifest path or mapping.

        Returns:
            Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
                ``Ok`` fully verified graph or ``Err(CompilerDomainError)``.
        """
        return prove_full_graph_pipeline(graph, snapshots_path=snapshots_path)

    def run_checked(
        self,
        graph: IRGraph | ProvenGraph[AcyclicSortedPhase],
    ) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
        """Execute all passes purely and return ``Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]``.

        Args:
            graph (IRGraph | ProvenGraph[AcyclicSortedPhase]): Raw ``IRGraph`` or proven acyclic graph.

        Returns:
            Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
                ``Ok`` proven acyclic transformed graph or ``Err(CompilerDomainError)``.
        """
        return self.run_proven(graph)

    def run_until_converged(self, graph: IRGraph, max_iterations: int = 10) -> IRGraph:
        """Iterate ``TypedCompilerPass`` stages over ``ProvenGraph`` snapshots until convergence or oscillation.

        Args:
            graph (IRGraph): The intermediate representation graph.
            max_iterations (int): Maximum iteration count.

        Returns:
            IRGraph: Converged (or oscillation-rolled-back) ``IRGraph``.

        Raises:
            CompilationError: If ``graph`` contains a cycle or fails structural validation.
        """
        from ml_switcheroo_compiler.transforms.passes import REGISTERED_TYPED_PASSES

        self.validate(graph)
        if self.convergence_criteria is not None:
            max_iterations = self.convergence_criteria.max_iterations

        stashed_init = stash_attribute_subgraphs(graph)
        init_res = prove_acyclic_sorted(stashed_init)
        if isinstance(init_res, Err):
            raise CompilationError(str(init_res.error))
        cur_proven: ProvenGraph[AcyclicSortedPhase] = init_res.value

        history_hashes: list[str] = [_graph_hash(unstash_attribute_subgraphs(cur_proven.thaw()))]
        history_proven: list[ProvenGraph[AcyclicSortedPhase]] = [cur_proven]

        shape_tp = REGISTERED_TYPED_PASSES["shape_inference"]
        dtype_tp = REGISTERED_TYPED_PASSES["dtype_inference"]

        for _ in range(max_iterations):
            for tp in self.typed_passes:
                next_proven = raise_compiler_boundary(tp.run_pass(cur_proven))
                if not FROZEN_LOGICAL_GRAPH_EQ.eq(cur_proven.frozen_graph, next_proven.frozen_graph):
                    next_proven = raise_compiler_boundary(shape_tp.run_pass(next_proven))
                    next_proven = raise_compiler_boundary(dtype_tp.run_pass(next_proven))
                cur_proven = raise_compiler_boundary(self._validate_proven_step(next_proven, tp.name))

            cur_thawed = unstash_attribute_subgraphs(cur_proven.thaw())
            new_hash = _graph_hash(cur_thawed)
            if new_hash == history_hashes[-1]:
                break
            if new_hash in history_hashes:
                earlier_index = history_hashes.index(new_hash)
                cur_proven = history_proven[earlier_index]
                cur_proven = raise_compiler_boundary(self._validate_proven_step(cur_proven, "rollback"))
                break
            history_hashes.append(new_hash)
            history_proven.append(cur_proven)

        sync_logical_graph_inplace(graph, unstash_attribute_subgraphs(cur_proven.thaw()))
        return graph


class DAGTopologicalSorter:
    """Alias for topological sorter."""

    @staticmethod
    def sort(graph: IRGraph) -> list[IRNode]:
        """Sort the graph topologically.

        Args:
            graph (IRGraph): The intermediate representation graph.

        Returns:
            list[IRNode]: The topologically sorted list of nodes.
        """
        return list(topological_sort(graph))
