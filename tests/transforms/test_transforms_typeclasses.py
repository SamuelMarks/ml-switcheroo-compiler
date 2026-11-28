"""Unit tests for cumulative ProvenGraph Kleisli passes, Endo fixpoints, and Tier-1 graph folds/rewrites."""

from __future__ import annotations

import pytest
from ml_switcheroo_ir import (
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    Endo,
    Err,
    FullyVerifiedPhase,
    LogicalGraph,
    LogicalMesh,
    LogicalNode,
    Ok,
    PartitionSpec,
    ProvenGraph,
    prove_acyclic_sorted,
)
from ml_switcheroo_ir.typeclasses import INT_SUM_MONOID

from ml_switcheroo_compiler.core.errors import (
    CompilationError,
    CompilerError,
    PassExecutionFault,
    format_compiler_domain_error,
)
from ml_switcheroo_compiler.diagnostics.flop_counter import estimate_flops
from ml_switcheroo_compiler.ir.core import clone_logical_node
from ml_switcheroo_compiler.transforms import (
    LOGICAL_GRAPH_EQ,
    LOGICAL_GRAPH_PRETTY,
    LOGICAL_NODE_EQ,
    SCHEMA_PROOF_PASS,
    SHARDING_PROOF_PASS,
    TypedCompilerPass,
    build_grounding_proof_pass,
    compose_typed_passes,
    fixpoint_endo_pass,
    fold_logical_graph,
    prove_full_graph_pipeline,
    rewrite_logical_graph_bottom_up,
)
from ml_switcheroo_compiler.transforms.typeclasses import lift_endo_to_acyclic_pass


def _make_subgraph_ir() -> LogicalGraph:
    """Construct a LogicalGraph containing a nested control-flow subgraph for testing.

    Returns:
        LogicalGraph: Outer graph with an If node owning true/false subgraphs.
    """
    true_branch = LogicalGraph(
        name="true_branch",
        nodes=[
            LogicalNode(id="t_in", op_type="Input", shape_metadata=(4, 4)),
            LogicalNode(id="t_relu", op_type="Relu", inputs=["t_in"], shape_metadata=(4, 4)),
        ],
    )
    false_branch = LogicalGraph(
        name="false_branch",
        nodes=[
            LogicalNode(id="f_in", op_type="Input", shape_metadata=(4, 4)),
            LogicalNode(id="f_neg", op_type="Neg", inputs=["f_in"], shape_metadata=(4, 4)),
        ],
    )
    return LogicalGraph(
        name="outer_cfg",
        inputs=["x"],
        outputs=["if_out"],
        nodes=[
            LogicalNode(id="x", op_type="Input", shape_metadata=(4, 4)),
            LogicalNode(
                id="if_out",
                op_type="If",
                inputs=["x"],
                shape_metadata=(4, 4),
                subgraphs={"then": true_branch, "else": false_branch},
            ),
        ],
    )


def test_logical_graph_eq_pretty_rewrite_and_subgraph_fold() -> None:
    """Verify Tier-1 LOGICAL_GRAPH_EQ, LOGICAL_GRAPH_PRETTY, rewrite_logical_graph_bottom_up, and estimate_flops."""
    g1 = _make_subgraph_ir()
    g2 = _make_subgraph_ir()
    assert LOGICAL_GRAPH_EQ.eq(g1, g2)
    assert LOGICAL_NODE_EQ.eq(g1.nodes["x"], g2.nodes["x"])
    assert not LOGICAL_NODE_EQ.eq(g1.nodes["x"], g2.nodes["if_out"])

    g_diff_name = _make_subgraph_ir()
    g_diff_name.name = "other_name"
    assert not LOGICAL_GRAPH_EQ.eq(g1, g_diff_name)

    rendered = LOGICAL_GRAPH_PRETTY.render(g1)
    assert "outer_cfg" in rendered
    assert "if_out" in rendered

    def _relu_to_gelu(node: LogicalNode) -> LogicalNode:
        """Replace Relu op_type with Gelu on cloned node.

        Args:
            node (LogicalNode): Candidate node.

        Returns:
            LogicalNode: Updated or unchanged node.
        """
        cloned = clone_logical_node(node)
        if cloned.op_type == "Relu":
            cloned.op_type = "Gelu"
        return cloned

    rewritten = rewrite_logical_graph_bottom_up(_relu_to_gelu, g1)
    orig_then = g1.nodes["if_out"].subgraphs["then"]
    rewr_then = rewritten.nodes["if_out"].subgraphs["then"]
    assert isinstance(orig_then, LogicalGraph) and orig_then.nodes["t_relu"].op_type == "Relu"
    assert isinstance(rewr_then, LogicalGraph) and rewr_then.nodes["t_relu"].op_type == "Gelu"

    node_count = fold_logical_graph(INT_SUM_MONOID, lambda _n: 1, rewritten)
    assert node_count == 6
    assert estimate_flops(g1) == 48


def test_fixpoint_endo_pass_convergence_and_budget() -> None:
    """Verify fixpoint_endo_pass halts on Eq convergence, exhausts max_iterations, and rejects < 1."""
    with pytest.raises(CompilerError, match="max_iterations must be >= 1"):
        fixpoint_endo_pass(Endo(app=lambda g: g), eq_witness=LOGICAL_GRAPH_EQ, max_iterations=0)

    def _peel_identity_step(g: LogicalGraph) -> LogicalGraph:
        """Rewrite one Step2 -> Step1 -> Converged step per iteration.

        Args:
            g (LogicalGraph): Input graph.

        Returns:
            LogicalGraph: Graph stepped once toward convergence.
        """

        def _step_node(n: LogicalNode) -> LogicalNode:
            """Advance synthetic op_type countdown by 1 step.

            Args:
                n (LogicalNode): Node to update.

            Returns:
                LogicalNode: Stepped node.
            """
            c = clone_logical_node(n)
            if c.op_type == "Step2":
                c.op_type = "Step1"
            elif c.op_type == "Step1":
                c.op_type = "Converged"
            return c

        return rewrite_logical_graph_bottom_up(_step_node, g)

    g_start = LogicalGraph(name="fp", nodes=[LogicalNode(id="n0", op_type="Step2")])
    converged = fixpoint_endo_pass(
        Endo(app=_peel_identity_step),
        eq_witness=LOGICAL_GRAPH_EQ,
        max_iterations=5,
    ).app(g_start)
    assert converged.nodes["n0"].op_type == "Converged"

    budget_stopped = fixpoint_endo_pass(
        Endo(app=_peel_identity_step),
        eq_witness=LOGICAL_GRAPH_EQ,
        max_iterations=1,
    ).app(g_start)
    assert budget_stopped.nodes["n0"].op_type == "Step1"


def test_typed_compiler_pass_kleisli_and_full_proof_pipeline() -> None:
    """Verify cumulative compose_typed_passes and prove_full_graph_pipeline producing FullyVerifiedPhase."""
    valid_g = LogicalGraph(
        name="valid_pipeline",
        inputs=["x"],
        outputs=["y"],
        nodes=[LogicalNode(id="y", op_type="Relu", inputs=["x"], shape_metadata=(2,))],
    )
    ok_verified = prove_full_graph_pipeline(valid_g, snapshots_path=None)
    assert isinstance(ok_verified, Ok)
    verified_witness: ProvenGraph[FullyVerifiedPhase] = ok_verified.value
    acyclic_view: ProvenGraph[AcyclicSortedPhase] = verified_witness
    assert [n.id for n in acyclic_view.ordered_nodes] == ["y"]

    # Lift pure Endo to AcyclicSortedPhase pass (both Ok and cyclic Err paths)
    id_pass = lift_endo_to_acyclic_pass("noop", Endo(app=lambda g: g))
    assert isinstance(id_pass.run_pass(acyclic_view), Ok)
    make_cycle_pass = lift_endo_to_acyclic_pass(
        "introduce_cycle",
        Endo(
            app=lambda _g: LogicalGraph(
                name="cyc",
                nodes=[
                    LogicalNode(id="a", op_type="Relu", inputs=["b"]),
                    LogicalNode(id="b", op_type="Relu", inputs=["a"]),
                ],
            )
        ),
    )
    assert isinstance(make_cycle_pass.run_pass(acyclic_view), Err)

    # Cyclic graph fails at phase 1 (prove_acyclic_sorted)
    cyclic_g = LogicalGraph(
        name="cyclic",
        nodes=[
            LogicalNode(id="a", op_type="Relu", inputs=["b"]),
            LogicalNode(id="b", op_type="Relu", inputs=["a"]),
        ],
    )
    err_cyclic = prove_full_graph_pipeline(cyclic_g)
    assert isinstance(err_cyclic, Err)

    # Invalid schema (dangling input reference) fails at SCHEMA_PROOF_PASS and short-circuits downstream
    dangling_g = LogicalGraph(
        name="dangling",
        nodes=[LogicalNode(id="y", op_type="Relu", inputs=["missing_input"])],
    )
    err_schema = prove_full_graph_pipeline(dangling_g)
    assert isinstance(err_schema, Err)
    assert "missing_input" in format_compiler_domain_error(err_schema.error)

    # Invalid GSPMD elementwise sharding transition ('dp' -> 'tp' without collective) fails at SHARDING_PROOF_PASS
    bad_shard_g = LogicalGraph(
        name="bad_shard",
        inputs=["x"],
        outputs=["y"],
        mesh=LogicalMesh(shape={"dp": 2, "tp": 2}),
        nodes=[
            LogicalNode(
                id="a",
                op_type="Relu",
                inputs=["x"],
                sharding=PartitionSpec(axes=("dp",)),
            ),
            LogicalNode(
                id="y",
                op_type="Add",
                inputs=["a", "a"],
                sharding=PartitionSpec(axes=("tp",)),
            ),
        ],
    )
    err_shard = prove_full_graph_pipeline(bad_shard_g)
    assert isinstance(err_shard, Err)

    # Foreign ungrounded dialect op fails at build_grounding_proof_pass when manifest rejects it
    foreign_g = LogicalGraph(
        name="foreign_bad",
        inputs=["x"],
        outputs=["f"],
        nodes=[LogicalNode(id="f", op_type="nonexistent_op_xyz", domain="torch", inputs=["x"])],
    )
    err_ground = prove_full_graph_pipeline(foreign_g, snapshots_path={"torch": frozenset({"torch.add", "mul"})})
    assert isinstance(err_ground, Err)
    str_ground = build_grounding_proof_pass(snapshots_path="")
    assert str_ground.name == "prove_grounded"

    direct_ground_err = build_grounding_proof_pass(snapshots_path={"torch": frozenset({"torch.add"})}).run_pass(
        ProvenGraph[AcyclicSchemaShardingPhase].mint(foreign_g, ordered_nodes=(foreign_g.nodes["f"],))
    )
    assert isinstance(direct_ground_err, Err)
    assert "nonexistent_op_xyz" in format_compiler_domain_error(direct_ground_err.error)

    composed = compose_typed_passes(
        compose_typed_passes(SCHEMA_PROOF_PASS, SHARDING_PROOF_PASS),
        build_grounding_proof_pass(),
    )
    assert composed.name == "prove_schema_valid >>> prove_sharding_valid >>> prove_grounded"

    proven_ok = prove_acyclic_sorted(valid_g)
    assert isinstance(proven_ok, Ok)
    boom_fault = PassExecutionFault(pass_name="fail_first", node_id=None, op_type=None, reason="boom")
    custom_err_pass: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase] = TypedCompilerPass(
        name="fail_first",
        run_pass=lambda _x: Err(boom_fault),
    )
    chained = compose_typed_passes(custom_err_pass, custom_err_pass)
    chained_res = chained.run_pass(proven_ok.value)
    assert isinstance(chained_res, Err) and chained_res.error == boom_fault


def test_pass_manager_proven_endo_and_spmd_lattice() -> None:
    """Verify PassManager.to_proven_endo, to_fixpoint_endo, prove_grounded_pipeline, and SPMD lattice."""
    valid_g = LogicalGraph(
        name="valid_pipeline",
        inputs=["x"],
        outputs=["y"],
        nodes=[LogicalNode(id="y", op_type="Relu", inputs=["x"], shape_metadata=(2,))],
    )
    proven_ok = prove_acyclic_sorted(valid_g)
    assert isinstance(proven_ok, Ok)

    from ml_switcheroo_compiler.distributed import ShardingLatticeElem
    from ml_switcheroo_compiler.transforms import PassManager
    from ml_switcheroo_compiler.transforms.passes import DCE_TYPED_PASS, REGISTERED_PROVEN_ENDOS
    from ml_switcheroo_compiler.transforms.passes.spmd import (
        join_input_shardings_lattice,
        sharding_to_lattice_elem,
    )

    pm = PassManager()
    pm.add_pass(DCE_TYPED_PASS)
    pm.add_pass(REGISTERED_PROVEN_ENDOS["cse"], name="cse_endo")
    proven_after = pm.to_proven_endo().app(proven_ok.value)
    assert LOGICAL_GRAPH_EQ.eq(proven_after.thaw(), valid_g)
    fp_endo = pm.to_fixpoint_endo(max_iterations=3)
    assert LOGICAL_GRAPH_EQ.eq(fp_endo.app(valid_g), valid_g)
    pm_grounded = PassManager.prove_grounded_pipeline(valid_g)
    assert isinstance(pm_grounded, Ok)

    assert sharding_to_lattice_elem(None) == ShardingLatticeElem.bottom()
    assert sharding_to_lattice_elem(PartitionSpec(axes=("dp", None))) == ShardingLatticeElem.from_axes(["dp"])
    assert sharding_to_lattice_elem(PartitionSpec(axes=(("dp", "tp"),))) == ShardingLatticeElem.from_axes(["dp+tp"])

    spmd_g = LogicalGraph(
        name="spmd_lat",
        nodes=[
            LogicalNode(id="in_dp", op_type="Input", sharding=PartitionSpec(axes=("dp", None))),
            LogicalNode(id="in_tp", op_type="Input", sharding=PartitionSpec(axes=(None, "tp"))),
            LogicalNode(id="in_conflict", op_type="Input", sharding=PartitionSpec(axes=("tp", None))),
            LogicalNode(id="ok_join", op_type="Add", inputs=["in_dp", "in_tp", "missing_ghost"]),
            LogicalNode(id="bad_join", op_type="Add", inputs=["in_dp", "in_conflict"]),
        ],
    )
    assert join_input_shardings_lattice(spmd_g.nodes["ok_join"], spmd_g) == ShardingLatticeElem.from_axes(["dp", "tp"])
    assert join_input_shardings_lattice(spmd_g.nodes["bad_join"], spmd_g) == ShardingLatticeElem.top()


def test_tier1_acyclic_passes_and_pass_manager_fault_paths() -> None:
    """Verify AcyclicGraphPass witnesses, cse/constant_folding predicates, quantization_pass, and PassManager faults."""
    import numpy as np

    from ml_switcheroo_compiler.transforms import PassManager
    from ml_switcheroo_compiler.transforms.pass_manager import _restore_graph
    from ml_switcheroo_compiler.transforms.passes import quantization_pass
    from ml_switcheroo_compiler.transforms.passes.constant_folding import (
        COMPILER_CONSTANT_FOLDING_ACYCLIC_PASS,
        constant_folding_transform,
    )
    from ml_switcheroo_compiler.transforms.passes.cse import (
        COMPILER_CSE_ACYCLIC_PASS,
        compute_node_structural_hash,
        cse_transform,
    )
    from ml_switcheroo_compiler.transforms.passes.dce import COMPILER_DCE_ACYCLIC_PASS
    from ml_switcheroo_compiler.transforms.typeclasses import lift_callable_to_typed_pass

    sub_np = LogicalGraph(
        name="sub_np",
        outputs=["c_np"],
        nodes=[LogicalNode(id="c_np", op_type="Constant", attributes={"value": np.array([1.0])})],
    )
    g_sub = LogicalGraph(
        name="with_sub",
        inputs=["x"],
        outputs=["r1", "r2"],
        nodes=[
            LogicalNode(id="x", op_type="Input", shape_metadata=(1,)),
            LogicalNode(id="r1", op_type="If", inputs=["x"], shape_metadata=(1,), subgraphs={"then": sub_np, "k": 1}),
            LogicalNode(id="r2", op_type="If", inputs=["x"], shape_metadata=(1,), subgraphs={"then": sub_np, "k": 1}),
        ],
    )
    assert len(compute_node_structural_hash(g_sub.nodes["r1"], ["x"])) == 64
    kept = cse_transform(g_sub, side_effect_predicate=lambda n: n.op_type == "If")
    assert "r1" in kept.nodes and "r2" in kept.nodes
    folded_sub = constant_folding_transform(g_sub)
    assert "r1" in folded_sub.nodes
    assert quantization_pass(g_sub.clone()) is False

    pm = PassManager()
    pm.add_pass(COMPILER_DCE_ACYCLIC_PASS)
    pm.add_pass(COMPILER_CSE_ACYCLIC_PASS)
    pm.add_pass(COMPILER_CONSTANT_FOLDING_ACYCLIC_PASS)
    assert pm.passes[0](g_sub.clone()) is False
    cyclic = LogicalGraph(
        name="cyc",
        nodes=[
            LogicalNode(id="a", op_type="Relu", inputs=["b"], shape_metadata=(1,)),
            LogicalNode(id="b", op_type="Relu", inputs=["a"], shape_metadata=(1,)),
        ],
    )
    with pytest.raises(CompilerError):
        pm.passes[0](cyclic)
    assert isinstance(pm.run_proven(cyclic), Err)
    with pytest.raises(CompilationError):
        pm.validators = []
        pm.run_until_converged(cyclic)

    pm_val_err = PassManager()
    pm_val_err.validators = [lambda _g: (_ for _ in ()).throw(RuntimeError("validator boom"))]
    assert isinstance(pm_val_err.run_proven(g_sub), Err)

    err_comp = lift_callable_to_typed_pass("raise_comp", lambda _g: (_ for _ in ()).throw(CompilationError("c")))
    err_rt = lift_callable_to_typed_pass("raise_rt", lambda _g: (_ for _ in ()).throw(ValueError("v")))
    err_cyc = lift_callable_to_typed_pass("ret_cyc", lambda _g: cyclic)
    proven_sub = prove_acyclic_sorted(g_sub)
    assert isinstance(proven_sub, Ok)
    assert isinstance(err_comp.run_pass(proven_sub.value), Err)
    assert isinstance(err_rt.run_pass(proven_sub.value), Err)
    assert isinstance(err_cyc.run_pass(proven_sub.value), Err)

    g_restore = LogicalGraph(name="rest")
    _restore_graph(g_restore, {"nodes": {}, "inputs": {}, "outputs": {}})
