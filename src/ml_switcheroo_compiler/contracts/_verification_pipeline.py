"""End-to-end Eager audit, AoT module tracing, IR semantic sanity, and cross-dialect alignment."""

from __future__ import annotations

import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
    FROZEN_LOGICAL_GRAPH_EQ,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    Err,
    FullyVerifiedPhase,
    Invalid,
    LogicalGraph,
    LogicalNode,
    NodeId,
    Ok,
    ProvenGraph,
    Result,
    TensorSpec,
    freeze_graph,
    graph_from_json_result,
    is_non_bool_int,
    prove_acyclic_sorted,
    upgrade_to_fully_verified,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir.validation.grounding import audit_graph_grounding

from ml_switcheroo_compiler.backends.common.domain_eager_helpers import sanitize_graph_node_identifiers
from ml_switcheroo_compiler.contracts._verification_equivalence import (
    are_tensor_values_finite,
    check_tensor_equivalence,
    coerce_interpreter_value_to_tensor,
    extract_tensor_concrete_shape,
)
from ml_switcheroo_compiler.contracts._verification_models import (
    EQUIVALENCE_VERDICT_MONOID,
    EagerIrRunReport,
    EquivalenceVerdict,
    IrSemanticContract,
    VerifiedGraphBundle,
)
from ml_switcheroo_compiler.contracts.conversion_pipeline import trace_functionalized_module_to_proven_graph
from ml_switcheroo_compiler.contracts.frontend_dialect import (
    FrontendDialectContract,
    SpatialLayout,
    TensorTree,
    permute_4d_activation,
    tensor_tree_leaves,
)
from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    CompilerError,
    VerificationError,
    VerificationFailureKind,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
)
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.transforms.passes import (
    cse_transform,
    dce_transform,
    strip_offline_diagnostic_nodes_pass,
)

FTensorT = typing.TypeVar("FTensorT")
FDTypeT = typing.TypeVar("FDTypeT")
FDeviceT = typing.TypeVar("FDeviceT")
FModuleT = typing.TypeVar("FModuleT")
FRNGT = typing.TypeVar("FRNGT")


def verify_lossless_json_roundtrip(graph: LogicalGraph) -> bool:
    """Verify ``graph.to_json()`` round-trips losslessly and reaches a fixed point under ``FROZEN_LOGICAL_GRAPH_EQ``.

    Args:
        graph (LogicalGraph): Candidate computation graph.

    Returns:
        bool: ``True`` when every node, edge, input, output, and spec survives JSON round-trip.
    """
    rt1 = graph_from_json_result(graph.to_json())
    if isinstance(rt1, Err):
        return False
    rt2 = graph_from_json_result(rt1.value.to_json())
    if isinstance(rt2, Err):
        return False
    f_orig = freeze_graph(graph)
    f_rt1 = freeze_graph(rt1.value)
    f_rt2 = freeze_graph(rt2.value)
    structural_ok = (
        f_orig.name == f_rt1.name
        and f_orig.inputs == f_rt1.inputs
        and f_orig.outputs == f_rt1.outputs
        and dict(f_orig.nodes) == dict(f_rt1.nodes)
        and frozenset(f_orig.edges) == frozenset(f_rt1.edges)
        and dict(f_orig.input_specs) == dict(f_rt1.input_specs)
    )
    return structural_ok and FROZEN_LOGICAL_GRAPH_EQ.eq(f_rt1, f_rt2)


def upgrade_logical_graph_to_fully_verified(
    graph: LogicalGraph,
    *,
    workload: str,
    dialect: str,
) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
    """Strip diagnostics, run DCE/CSE, sort topologically, and prove ``graph`` to ``FullyVerifiedPhase``.

    Enforces ``hallucination_score == 0.0`` via ``audit_graph_grounding``.

    Args:
        graph (LogicalGraph): Candidate ``LogicalGraph`` to optimize and verify.
        workload (str): Canonical workload identifier for error context.
        dialect (str): Frontend dialect identifier for error context.

    Returns:
        Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]: Certified graph or ``Err``.
    """
    stripped = sanitize_graph_node_identifiers(strip_offline_diagnostic_nodes_pass(graph))
    optimized = cse_transform(dce_transform(stripped))
    canon_res = graph_from_json_result(optimized.to_json())
    canonical = canon_res.value if isinstance(canon_res, Ok) else optimized

    acyclic_res = prove_acyclic_sorted(canonical)
    if isinstance(acyclic_res, Err):
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                workload=workload,
                dialect_or_backend=dialect,
                reason=f"Acyclic proof failed: {acyclic_res.error}",
            )
        )
    topo_nodes: dict[str, LogicalNode] = {
        node.id: canonical.nodes[node.id] for node in acyclic_res.value.ordered_nodes if node.id in canonical.nodes
    }
    canonical.nodes.clear()
    canonical.nodes.update(topo_nodes)
    ordered_ids = tuple(NodeId(nid) for nid in topo_nodes)
    sorted_proven: ProvenGraph[AcyclicSortedPhase] = ProvenGraph(
        freeze_graph(canonical, ordered_node_ids=ordered_ids),
        ordered_ids,
    )

    schema_res = upgrade_to_schema_valid(sorted_proven)
    if isinstance(schema_res, Invalid):
        msgs = "; ".join(str(item) for item in schema_res.errors.to_tuple())
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                workload=workload,
                dialect_or_backend=dialect,
                reason=f"Schema validation failed: {msgs}",
            )
        )
    sharding_res = upgrade_to_sharding_valid(schema_res.value)
    if isinstance(sharding_res, Invalid):
        msgs = "; ".join(str(item) for item in sharding_res.errors.to_tuple())
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                workload=workload,
                dialect_or_backend=dialect,
                reason=f"Sharding validation failed: {msgs}",
            )
        )
    return _finalize_grounding_upgrade(sharding_res.value, workload=workload, dialect=dialect)


def _finalize_grounding_upgrade(
    sharding_proven: ProvenGraph[AcyclicSchemaShardingPhase],
    *,
    workload: str,
    dialect: str,
) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
    """Verify ``hallucination_score == 0.0`` and upgrade ``sharding_proven`` to ``FullyVerifiedPhase``.

    Args:
        sharding_proven (ProvenGraph[AcyclicSchemaShardingPhase]): Phase-3 proven graph.
        workload (str): Canonical workload identifier.
        dialect (str): Frontend dialect identifier.

    Returns:
        Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]: Phase-4 proven graph or ``Err``.
    """
    report = audit_graph_grounding(sharding_proven.thaw())
    grounded = upgrade_to_fully_verified(sharding_proven)
    if isinstance(grounded, Invalid) or report.hallucination_score > 0.0:
        diag_msgs = (
            tuple(str(item) for item in grounded.errors.to_tuple())
            if isinstance(grounded, Invalid)
            else tuple(str(d.message) for d in report.diagnostics)
        )
        return Err(
            VerificationError(
                kind=VerificationFailureKind.GROUNDING_HALLUCINATION,
                workload=workload,
                dialect_or_backend=dialect,
                reason=f"hallucination_score={report.hallucination_score}: {diag_msgs}",
            )
        )
    return Ok(grounded.value)


def _check_semantic_contract_topology(
    proven: ProvenGraph[FullyVerifiedPhase],
    contract: IrSemanticContract,
    dialect: str,
) -> Result[CompilerDomainError, dict[str, int]]:
    """Validate node count, arity, required/forbidden ops, SSA closedness, and JSON round-trip.

    Args:
        proven (ProvenGraph[FullyVerifiedPhase]): Certified graph under audit.
        contract (IrSemanticContract): Architectural semantic contract.
        dialect (str): Frontend dialect identifier.

    Returns:
        Result[CompilerDomainError, dict[str, int]]: ``Ok(op_histogram)`` or ``Err(VerificationError)``.
    """
    graph = proven.thaw()
    total_arity = len(graph.inputs) + len(graph.initializers)
    if total_arity < contract.min_input_arity or len(graph.outputs) == 0:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                workload=contract.workload,
                dialect_or_backend=dialect,
                reason=f"Arity {total_arity} < {contract.min_input_arity} or empty outputs {graph.outputs}.",
            )
        )
    ncount = len(graph.nodes)
    if ncount < contract.min_node_count or ncount > contract.max_node_count:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                workload=contract.workload,
                dialect_or_backend=dialect,
                reason=f"Node count {ncount} outside [{contract.min_node_count}, {contract.max_node_count}].",
            )
        )
    histogram: dict[str, int] = {}
    lower_ops: set[str] = set()
    for node in proven.ordered_nodes:
        histogram[node.op_type] = histogram.get(node.op_type, 0) + 1
        lower_ops.add(node.op_type.lower())
    return _check_op_families_and_closedness(proven, graph, contract, dialect, histogram, lower_ops)


def _check_op_families_and_closedness(
    proven: ProvenGraph[FullyVerifiedPhase],
    graph: LogicalGraph,
    contract: IrSemanticContract,
    dialect: str,
    histogram: dict[str, int],
    lower_ops: set[str],
) -> Result[CompilerDomainError, dict[str, int]]:
    """Verify required op families, forbidden substrings, SSA closedness, and JSON round-trip.

    Args:
        proven (ProvenGraph[FullyVerifiedPhase]): Certified graph under audit.
        graph (LogicalGraph): Thawed logical graph.
        contract (IrSemanticContract): Architectural semantic contract.
        dialect (str): Frontend dialect identifier.
        histogram (dict[str, int]): Computed operator histogram.
        lower_ops (set[str]): Lowercased operator mnemonics present in ``proven``.

    Returns:
        Result[CompilerDomainError, dict[str, int]]: ``Ok(histogram)`` or ``Err(VerificationError)``.
    """
    for family in contract.required_op_families:
        if len(lower_ops & {op.lower() for op in family}) == 0:
            return Err(
                VerificationError(
                    kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                    workload=contract.workload,
                    dialect_or_backend=dialect,
                    reason=f"Missing required op family {sorted(family)} in {sorted(histogram)}.",
                )
            )
    for forbidden in contract.forbidden_op_patterns:
        offending = [op for op in histogram if forbidden.lower() in op.lower()]
        if offending:
            return Err(
                VerificationError(
                    kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                    workload=contract.workload,
                    dialect_or_backend=dialect,
                    reason=f"Forbidden pattern {forbidden!r} matched ops {offending}.",
                )
            )
    available: set[str] = set(graph.inputs) | {str(k) for k in graph.initializers}
    for node in proven.ordered_nodes:
        if node.op_type != "Input":
            for inp in node.inputs:
                if inp not in available and inp.split(":", 1)[0] not in available:
                    return Err(
                        VerificationError(
                            kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                            workload=contract.workload,
                            dialect_or_backend=dialect,
                            reason=f"Dangling SSA operand {node.id}->{inp}.",
                        )
                    )
        available.add(node.id)
        available.update(node.outputs)
    if not verify_lossless_json_roundtrip(graph):
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                workload=contract.workload,
                dialect_or_backend=dialect,
                reason="LogicalGraph JSON round-trip altered FrozenLogicalGraph structure.",
            )
        )
    return Ok(histogram)


class EagerTensorCallable(typing.Protocol):
    """Structural protocol for eager workload callables accepting positional ``Tensor`` arguments."""

    def __call__(self, *inputs: Tensor) -> Tensor:
        """Execute eager forward computation over ``inputs``.

        Args:
            *inputs (Tensor): Positional ``Tensor`` operands.

        Returns:
            Tensor: Computed output ``Tensor``.
        """
        ...


def run_eager_with_ir_audit(
    fn: EagerTensorCallable,
    inputs: Sequence[Tensor],
    *,
    dialect: str = "eager",
    workload: str = "eager_workload",
    require_ir_steps: bool = True,
    contract: IrSemanticContract | None = None,
) -> Result[CompilerDomainError, EagerIrRunReport]:
    """Execute ``fn(*inputs)`` inside ``eager_ir_audit_scope`` and verify IR step telemetry and finiteness.

    Args:
        fn (EagerTensorCallable): Eager callable returning a compiler ``Tensor``.
        inputs (Sequence[Tensor]): Positional ``Tensor`` inputs.
        dialect (str): Frontend dialect identifier.
        workload (str): Canonical workload identifier.
        require_ir_steps (bool): Require ``eager_ir_steps > 0`` when ``True``.
        contract (IrSemanticContract | None): Optional contract constraining ``expected_output_shape``.

    Returns:
        Result[CompilerDomainError, EagerIrRunReport]: ``Ok(EagerIrRunReport)`` or ``Err(VerificationError)``.
    """
    eff_workload = contract.workload if contract is not None else workload
    try:
        with EagerExecutionScope(True), eager_ir_audit_scope(max_history=256):
            output = fn(*inputs)
            step_count = get_eager_ir_step_count()
            sampled = get_eager_ir_proven_graphs()
    except CompilerError as exc:
        return Err(exc.domain_error)

    if require_ir_steps and (step_count <= 0 or len(sampled) == 0):
        return Err(
            VerificationError(
                kind=VerificationFailureKind.EAGER_ZERO_STEPS,
                workload=eff_workload,
                dialect_or_backend=dialect,
                reason=f"Expected eager IR execution steps > 0, observed {step_count}.",
            )
        )
    if not are_tensor_values_finite(output):
        return Err(
            VerificationError(
                kind=VerificationFailureKind.EAGER_NON_FINITE,
                workload=eff_workload,
                dialect_or_backend=dialect,
                reason="Eager execution output contained NaN or Inf values.",
            )
        )
    if contract is not None and contract.expected_output_shape is not None:
        out_shape = extract_tensor_concrete_shape(output)
        if out_shape != contract.expected_output_shape:
            return Err(
                VerificationError(
                    kind=VerificationFailureKind.SHAPE_RANK_MISMATCH,
                    workload=eff_workload,
                    dialect_or_backend=dialect,
                    reason=f"Eager output shape {out_shape} != expected {contract.expected_output_shape}.",
                )
            )

    observed_ops = frozenset(node.op_type for pg in sampled for node in pg.ordered_nodes)
    return Ok(
        EagerIrRunReport(
            workload=eff_workload,
            dialect=dialect,
            output=output,
            eager_ir_steps=step_count,
            sampled_proven_graphs=sampled,
            observed_op_types=observed_ops,
        )
    )


def _evaluate_proven_primary_output(
    proven: ProvenGraph[FullyVerifiedPhase],
    bound_inputs: Mapping[str, Tensor],
    expected_shape: tuple[int, ...] | None,
    *,
    workload: str,
    dialect: str,
) -> Result[CompilerDomainError, Tensor]:
    """Evaluate ``proven`` via ``evaluate_graph`` and coerce its primary output into a ``Tensor``.

    Args:
        proven (ProvenGraph[FullyVerifiedPhase]): Certified graph to evaluate.
        bound_inputs (Mapping[str, Tensor]): Bound parameter, buffer, and activation ``Tensor``s.
        expected_shape (tuple[int, ...] | None): Optional expected concrete output shape.
        workload (str): Canonical workload identifier.
        dialect (str): Frontend dialect identifier.

    Returns:
        Result[CompilerDomainError, Tensor]: ``Ok(Tensor)`` or ``Err(CompilerDomainError)``.
    """
    try:
        with EagerExecutionScope(True):
            eval_map = evaluate_graph(proven, bound_inputs)
    except CompilerError as exc:
        return Err(exc.domain_error)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.INTERPRETER_MISMATCH,
                workload=workload,
                dialect_or_backend=dialect,
                reason=f"evaluate_graph raised {exc}",
            )
        )
    primary_id = proven.graph.outputs[0]
    return coerce_interpreter_value_to_tensor(
        eval_map[primary_id],
        expected_shape,
        workload=workload,
        target=dialect,
    )


def trace_and_verify_module(
    contract: FrontendDialectContract[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT],
    module: FModuleT,
    inputs: Sequence[Tensor],
    *,
    workload_name: str = "traced_workload",
    semantic_contract: IrSemanticContract | None = None,
    require_eager_ir_steps: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[CompilerDomainError, VerifiedGraphBundle]:
    """Run Eager audit, functionalize + AoT-trace ``module``, verify grounding/topology, and check parity.

    Args:
        contract (FrontendDialectContract[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]): Dialect contract.
        module (FModuleT): Initialized frontend module, layer, or PyTree model.
        inputs (Sequence[Tensor]): Ordered concrete ``Tensor`` forward inputs.
        workload_name (str): Canonical workload identifier.
        semantic_contract (IrSemanticContract | None): Optional topological/architectural IR contract.
        require_eager_ir_steps (bool): Require eager execution to record ``> 0`` IR steps.
        rtol (float): Relative tolerance for Eager vs AoT interpreter parity.
        atol (float): Absolute tolerance for Eager vs AoT interpreter parity.

    Returns:
        Result[CompilerDomainError, VerifiedGraphBundle]: Certified bundle or ``Err(CompilerDomainError)``.
    """
    dialect = contract.dialect_name
    eff_contract = semantic_contract or IrSemanticContract(workload=workload_name)
    split_res = contract.functionalize_module(module)
    if isinstance(split_res, Err):
        return split_res
    f_mod = split_res.value

    def _run_eager_forward(*in_args: Tensor) -> Tensor:
        """Execute ``f_mod.pure_forward`` eagerly and return its primary ``Tensor`` leaf.

        Args:
            *in_args (Tensor): Positional ``Tensor`` inputs.

        Returns:
            Tensor: Primary eager output ``Tensor`` leaf.
        """
        from ml_switcheroo_compiler.core.errors import raise_compiler_boundary

        fwd_out = raise_compiler_boundary(
            f_mod.pure_forward(f_mod.trainable_params, f_mod.non_trainable_buffers, tuple(in_args))
        )
        return tensor_tree_leaves(fwd_out[0])[0]

    eager_rep = run_eager_with_ir_audit(
        _run_eager_forward,
        inputs,
        dialect=dialect,
        workload=eff_contract.workload,
        require_ir_steps=require_eager_ir_steps,
        contract=eff_contract,
    )
    if isinstance(eager_rep, Err):
        return eager_rep
    return _trace_and_audit_functionalized(
        contract,
        module,
        f_mod.trainable_params,
        f_mod.non_trainable_buffers,
        inputs,
        eager_rep.value.output,
        eff_contract,
        (rtol, atol),
    )


def _trace_and_audit_functionalized(
    contract: FrontendDialectContract[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT],
    module: FModuleT,
    trainable_params: TensorTree,
    non_trainable_buffers: TensorTree,
    inputs: Sequence[Tensor],
    eager_out: Tensor,
    eff_contract: IrSemanticContract,
    tols: tuple[float, float],
) -> Result[CompilerDomainError, VerifiedGraphBundle]:
    """Trace ``module`` to ``ProvenGraph[FullyVerifiedPhase]`` and verify interpreter parity vs ``eager_out``.

    Args:
        contract (FrontendDialectContract[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]): Dialect contract.
        module (FModuleT): Source module instance.
        trainable_params: Trainable parameter ``TensorTree``.
        non_trainable_buffers: Non-trainable buffer ``TensorTree``.
        inputs (Sequence[Tensor]): Concrete forward ``Tensor`` inputs.
        eager_out (Tensor): Golden eager reference ``Tensor``.
        eff_contract (IrSemanticContract): Architectural semantic contract.
        tols (tuple[float, float]): ``(rtol, atol)`` floating-point tolerances.

    Returns:
        Result[CompilerDomainError, VerifiedGraphBundle]: Certified bundle or ``Err``.
    """
    dialect = contract.dialect_name
    param_leaves = tensor_tree_leaves(trainable_params)
    buffer_leaves = tensor_tree_leaves(non_trainable_buffers)
    bound_inputs: dict[str, Tensor] = {}
    param_ids: list[str] = []
    for idx, p_val in enumerate(param_leaves):
        pid = f"param_{idx}"
        bound_inputs[pid] = p_val
        param_ids.append(pid)
    for idx, b_val in enumerate(buffer_leaves):
        bound_inputs[f"buffer_{idx}"] = b_val
    for idx, x_val in enumerate(inputs):
        bound_inputs[f"input_{idx}"] = x_val

    specs = tuple(
        TensorSpec(
            shape=tuple(int(d) if is_non_bool_int(d) else str(d) for d in x_val.shape),
            dtype=IRDType(x_val.dtype.value),
        )
        for x_val in inputs
    )
    traced_res = trace_functionalized_module_to_proven_graph(
        contract,
        module,
        specs,
        name=f"{eff_contract.workload}_{dialect}",
    )
    if isinstance(traced_res, Err):
        return traced_res
    proven_res = upgrade_logical_graph_to_fully_verified(
        traced_res.value.thaw(),
        workload=eff_contract.workload,
        dialect=dialect,
    )
    if isinstance(proven_res, Err):
        return proven_res
    hist_res = _check_semantic_contract_topology(proven_res.value, eff_contract, dialect)
    if isinstance(hist_res, Err):
        return hist_res

    exp_shape = eff_contract.expected_output_shape or extract_tensor_concrete_shape(eager_out)
    aot_res = _evaluate_proven_primary_output(
        proven_res.value,
        bound_inputs,
        exp_shape,
        workload=eff_contract.workload,
        dialect=dialect,
    )
    if isinstance(aot_res, Err):
        return aot_res
    eq_res = check_tensor_equivalence(
        aot_res.value,
        eager_out,
        rtol=tols[0],
        atol=tols[1],
        failure_kind=VerificationFailureKind.INTERPRETER_MISMATCH,
        workload=eff_contract.workload,
        target=dialect,
    )
    if isinstance(eq_res, Err):
        return eq_res

    return Ok(
        VerifiedGraphBundle(
            workload=eff_contract.workload,
            dialect=dialect,
            spatial_layout=contract.spatial_layout,
            proven_graph=proven_res.value,
            bound_inputs=bound_inputs,
            trainable_param_ids=tuple(param_ids),
            eager_reference_output=eager_out,
            aot_interpreted_output=aot_res.value,
            canonical_op_histogram=hist_res.value,
            parity_verdict=eq_res.value,
        )
    )


def verify_cross_dialect_alignment(
    bundles: Sequence[VerifiedGraphBundle],
    *,
    layouts: Mapping[str, SpatialLayout] | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[CompilerDomainError, EquivalenceVerdict]:
    """Verify numerical and spatial-layout alignment across multiple frontend ``VerifiedGraphBundle``s.

    Args:
        bundles (Sequence[VerifiedGraphBundle]): Non-empty sequence of bundles from distinct dialects.
        layouts (Mapping[str, SpatialLayout] | None): Optional per-dialect ``SpatialLayout`` overrides.
        rtol (float): Relative floating-point tolerance.
        atol (float): Absolute floating-point tolerance.

    Returns:
        Result[CompilerDomainError, EquivalenceVerdict]: Monoidal ``EquivalenceVerdict`` or ``Err``.
    """
    if len(bundles) == 0:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                workload="unknown",
                dialect_or_backend="none",
                reason="verify_cross_dialect_alignment requires at least one VerifiedGraphBundle.",
            )
        )
    anchor = bundles[0]
    anchor_layout = layouts.get(anchor.dialect, anchor.spatial_layout) if layouts is not None else anchor.spatial_layout
    verdicts: list[EquivalenceVerdict] = []
    for cand in bundles:
        if cand.workload != anchor.workload:
            return Err(
                VerificationError(
                    kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                    workload=cand.workload,
                    dialect_or_backend=cand.dialect,
                    reason=f"Workload mismatch: {cand.workload!r} != {anchor.workload!r}.",
                )
            )
        cand_layout = layouts.get(cand.dialect, cand.spatial_layout) if layouts is not None else cand.spatial_layout
        cand_eager = permute_4d_activation(cand.eager_reference_output, cand_layout, anchor_layout)
        cand_aot = permute_4d_activation(cand.aot_interpreted_output, cand_layout, anchor_layout)
        for cand_t in (cand_eager, cand_aot):
            eq_res = check_tensor_equivalence(
                cand_t,
                anchor.eager_reference_output,
                rtol=rtol,
                atol=atol,
                failure_kind=VerificationFailureKind.CROSS_DIALECT_DRIFT,
                workload=anchor.workload,
                target=f"{anchor.dialect}->{cand.dialect}",
            )
            if isinstance(eq_res, Err):
                return eq_res
            verdicts.append(eq_res.value)
    return Ok(EQUIVALENCE_VERDICT_MONOID.mconcat(verdicts))


__all__ = [
    "run_eager_with_ir_audit",
    "trace_and_verify_module",
    "upgrade_logical_graph_to_fully_verified",
    "verify_cross_dialect_alignment",
    "verify_lossless_json_roundtrip",
]
