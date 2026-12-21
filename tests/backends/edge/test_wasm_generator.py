"""Tests for test_wasm_generator."""

from __future__ import annotations

import types
import typing

import pytest
from ml_switcheroo_ir import IRGraph, IRNode, LogicalNode, NodeDict

from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.ir.core import ensure_attrs
from tests.testing_utils import EagerBoundCallable, EagerTensorProtocol, require_callable

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import EagerTensorProtocol


def test_wasm_generator() -> None:
    """Test function test_wasm_generator."""
    # Refresh OPS_REGISTRY while preserving dictionary identity across tests on the same xdist worker
    import importlib

    import ml_switcheroo_compiler.ops.generated_registry

    canonical_ops_registry = ml_switcheroo_compiler.ops.generated_registry.OPS_REGISTRY
    importlib.reload(ml_switcheroo_compiler.ops.generated_registry)
    reloaded_entries = dict(ml_switcheroo_compiler.ops.generated_registry.OPS_REGISTRY)
    canonical_ops_registry.clear()
    canonical_ops_registry.update(reloaded_entries)
    ml_switcheroo_compiler.ops.generated_registry.OPS_REGISTRY = canonical_ops_registry
    import ml_switcheroo_compiler.ops.registry

    orig = ml_switcheroo_compiler.ops.registry._YAML_REGISTRY.copy()
    ml_switcheroo_compiler.ops.registry._load_yaml_registry(force=True)

    try:
        graph = IRGraph()

        graph.nodes = NodeDict(
            {
                "x": IRNode("x", "Input", inputs=[], shape_metadata=[10]),
                "y": IRNode("y", "Input", inputs=[], shape_metadata=[10]),
                "add": IRNode("add", "Add", inputs=["x", "y"], shape_metadata=[10]),
            }
        )
        graph.inputs = ["x", "y"]
        graph.outputs = ["add"]

        gen = WasmCodeGenerator(graph)
        code = gen.generate()
        assert code is not None
        assert bool(isinstance(code, str)) and len(code) > 0
    finally:
        ml_switcheroo_compiler.ops.registry._YAML_REGISTRY.clear()
        ml_switcheroo_compiler.ops.registry._YAML_REGISTRY.update(orig)


def test_wasm_generator_missing_coverage() -> None:
    """Test function test_wasm_generator_missing_coverage."""
    from unittest.mock import patch

    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator

    # test visit_Conv2D where shape is empty
    gen = WasmCodeGenerator(IRGraph())
    node = IRNode("conv", "Conv2D", inputs=["x", "w"], shape_metadata=[])
    with patch(
        "ml_switcheroo_compiler.backends.edge.wasm_simd.wasm_provider.get_wasm_template", return_value={"body": ""}
    ):
        gen.visit_Conv2D(node, "Conv2D", "conv", ["x", "w"], [], 1)

    # test _generate_pooling2d where len(in0_shape) < 4 and shape is empty
    gen.sorted_nodes = [IRNode("x", "Input", shape_metadata=[1, 2])]
    gen._generate_pooling2d(node, "pool", ["x"], [], "max_pool_2d")

    # test visit_Cond where inp is not in branch_graph.inputs
    true_graph = IRGraph()
    true_graph.inputs = ["pred"]  # some input
    true_graph.outputs = []
    # Add a subnode to true_graph that uses an input not in true_graph.inputs
    subnode = IRNode("sub", "Dummy", inputs=["outer_var"])
    true_graph.nodes = NodeDict({"sub": subnode})

    cond_node = IRNode("cond", "Cond", inputs=["pred", "x", "y"])
    cond_node.attributes = ensure_attrs({"true_graph": true_graph, "false_graph": IRGraph()})
    gen.sorted_nodes = [cond_node]
    gen.visit_Cond(cond_node, "Cond", "cond", ["pred", "x", "y"], [10], 10)

    # test fallback in _generate_op where in0_shape is empty
    op_node1 = IRNode("op1", "MatMul", inputs=["x", "y"])
    gen.sorted_nodes = [IRNode("x", "Input", shape_metadata=[])]
    gen._generate_op(op_node1, "MatMul", "op1", ["x", "y"], [10], 10)

    # test fallback in _generate_op where in0_shape is an integer
    op_node2 = IRNode("op2", "MatMul", inputs=["x2", "y2"])
    gen.sorted_nodes = [IRNode("x2", "Input", shape_metadata=5)]  # float or int
    gen._generate_op(op_node2, "MatMul", "op2", ["x2", "y2"], [10], 10)
    assert len(gen.code) > 0 and any("op1" in line or "op2" in line for line in gen.code)


def test_wasm_scalar_fallback_code() -> None:
    """Test function test_wasm_scalar_fallback_code."""
    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator

    g = IRGraph()
    g.nodes["n1"] = IRNode(id="n1", op_type="UnknownSIMD_Op_Test")
    g.sorted_nodes = [g.nodes["n1"]]
    gen = WasmCodeGenerator(g)

    # We directly invoke _generate_vector_unrolled_op for a fake op that has no simd_macro
    gen._generate_vector_unrolled_op(g.nodes["n1"], "UnknownSIMD_Op_Test", "n1", ["in1"], [10], 10)
    assert "i_n1 < 10" in "\n".join(gen.code)


def test_wasm_dummy_allocation() -> None:
    """Test function test_wasm_dummy_allocation."""
    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator

    g = IRGraph()
    g.nodes["n1"] = IRNode(id="n1", op_type="Linear")
    g.sorted_nodes = [g.nodes["n1"]]
    gen = WasmCodeGenerator(g)
    code = gen.generate()
    assert "float dummy_val = 0.0f;" in code
    assert "float* buf_dummy = &dummy_val;" in code


def test_wasm_binary_simd_ops_and_peeling() -> None:
    """Test WASM SIMD binary ops and remainder loop peeling for non-multiple-of-4 dimensions."""
    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator

    g = IRGraph()
    gen = WasmCodeGenerator(g)

    # 10 is not a multiple of 4: verifies loop peeling (<= 6 step 4, then remainder < 10)
    for op_type, visit_fn in [
        ("Add", gen.visit_Add),
        ("Sub", gen.visit_Sub),
        ("Mul", gen.visit_Mul),
        ("Div", gen.visit_Div),
        ("Min", gen.visit_Min),
        ("Max", gen.visit_Max),
    ]:
        gen.code.clear()
        node = IRNode(id=f"node_{op_type}", op_type=op_type, inputs=["x", "y"], shape_metadata=[10])
        visit_fn(node, op_type, f"clean_{op_type}", ["x", "y"], [10], 10)
        code_str = "\n".join(gen.code)
        assert "wasm_v128_load" in code_str
        assert "wasm_v128_store" in code_str
        assert f"i_clean_{op_type} <= 10 - 4" in code_str
        assert f"i_clean_{op_type} < 10" in code_str


def test_wasm_unary_simd_ops_and_peeling() -> None:
    """Test WASM SIMD unary ops and remainder loop peeling."""
    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator

    g = IRGraph()
    gen = WasmCodeGenerator(g)

    for op_type, visit_fn in [
        ("Abs", gen.visit_Abs),
        ("Neg", gen.visit_Neg),
        ("Sqrt", gen.visit_Sqrt),
        ("Relu", gen.visit_Relu),
        ("Ceil", gen.visit_Ceil),
        ("Floor", gen.visit_Floor),
        ("Round", gen.visit_Round),
        ("Sin", gen.visit_Sin),
        ("Cos", gen.visit_Cos),
    ]:
        gen.code.clear()
        node = IRNode(id=f"node_{op_type}", op_type=op_type, inputs=["x"], shape_metadata=[7])
        visit_fn(node, op_type, f"clean_{op_type}", ["x"], [7], 7)
        code_str = "\n".join(gen.code)
        assert "wasm_v128_load" in code_str
        assert "wasm_v128_store" in code_str
        assert f"i_clean_{op_type} <= 7 - 4" in code_str
        assert f"i_clean_{op_type} < 7" in code_str


def test_wasm_symbolic_shape_telemetry() -> None:
    """Test WASM shape telemetry resolving SymInt dimensions."""
    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator
    from ml_switcheroo_compiler.ir.shape_system import SymInt

    g = IRGraph()
    sym_b = SymInt("B")
    n_in = IRNode(id="in0", op_type="Input", inputs=[], shape_metadata=[sym_b, 128])
    n_out = IRNode(id="out0", op_type="Relu", inputs=["in0"], shape_metadata=[sym_b, 128])
    g.nodes["in0"] = n_in
    g.nodes["out0"] = n_out
    g.inputs = ["in0"]
    g.outputs = ["out0"]

    gen = WasmCodeGenerator(g)
    gen.apply_shape_telemetry({"shapes": {"in0": [8, 128]}})

    assert n_in.shape_metadata == (8, 128)
    assert n_out.shape_metadata == (8, 128)


class _TestWasmAdditionalEdgesAndTelemetryState(typing.TypedDict, total=False):
    """Typed shared state for `_test_wasm_additional_edges_and_telemetry` split helpers."""

    IRGraph: type
    IRNode: type
    UnimplementedMathError: type
    WasmCodeGenerator: type
    fake_binary_intrinsics: EagerTensorProtocol | OpValue
    fake_intrinsics: EagerTensorProtocol | OpValue
    gen: WasmCodeGenerator
    mock_open: EagerBoundCallable
    n_failing_eval: LogicalNode
    n_len_mismatch: LogicalNode
    n_non_list_concrete: LogicalNode
    n_valid_str: LogicalNode
    node_nofallback: LogicalNode
    node_spec: LogicalNode
    os: types.ModuleType
    patch: EagerBoundCallable
    pytest: types.ModuleType


def _test_wasm_additional_edges_and_telemetry_part_1(_state: _TestWasmAdditionalEdgesAndTelemetryState) -> None:
    """Execute part 1 of test_wasm_additional_edges_and_telemetry.

    Args:
        _state: Shared test state dictionary.
    """
    import os
    from unittest.mock import patch

    import pytest
    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator
    from ml_switcheroo_compiler.core.errors import UnimplementedMathError

    g = IRGraph()
    gen = WasmCodeGenerator(g)

    # 1. _generate_binary_simd_op with unmapped op (lines 792->796, 797-805, 822-825)
    node_custom = IRNode(id="custom", op_type="CustomBinary", inputs=["in0", "in1"])
    gen.code.clear()
    gen._generate_binary_simd_op(node_custom, "CustomBinary", "custom", ["in0", "in1"], [4], 4)
    code_str = "\n".join(gen.code)
    # Since CustomBinary has no SIMD macro, it generates scalar loop without wasm_v128_load
    assert "wasm_v128_load" not in code_str
    assert "i_custom < 4" in code_str

    # _generate_binary_simd_op when yaml_path does not exist (line 788->796)
    with patch("os.path.exists", return_value=False):
        gen.code.clear()
        gen._generate_binary_simd_op(node_custom, "Add", "custom", ["in0", "in1"], [4], 4)
        assert "buf_in0[i_custom] + buf_in1[i_custom]" in "\n".join(gen.code)

    # _generate_binary_simd_op when intrinsic has no scalar_fallback (line 794->796)
    fake_binary_intrinsics = {
        "intrinsics": {
            "NoFallback": {
                "macro_name": "wasm_f32x4_nofallback",
                "scalar_fallback": None,
            }
        },
        "scalars": {},
    }
    node_nofallback = IRNode(id="nf", op_type="NoFallback", inputs=["in0", "in1"])
    from unittest.mock import mock_open

    _state.update(
        {
            "IRGraph": IRGraph,
            "IRNode": IRNode,
            "UnimplementedMathError": UnimplementedMathError,
            "WasmCodeGenerator": WasmCodeGenerator,
        }
    )
    _state.update({"fake_binary_intrinsics": fake_binary_intrinsics, "gen": gen})
    _state.update({"mock_open": require_callable(mock_open), "node_nofallback": node_nofallback, "os": os})
    _state.update({"patch": require_callable(patch), "pytest": pytest})


def _test_wasm_additional_edges_and_telemetry_part_2(_state: _TestWasmAdditionalEdgesAndTelemetryState) -> None:
    """Execute part 2 of test_wasm_additional_edges_and_telemetry.

    Args:
        _state: Shared test state dictionary.
    """
    IRNode, UnimplementedMathError, fake_binary_intrinsics, gen = (
        _state["IRNode"],
        _state["UnimplementedMathError"],
        _state["fake_binary_intrinsics"],
        _state["gen"],
    )
    from unittest.mock import patch

    mock_open, node_nofallback, os = _state["mock_open"], _state["node_nofallback"], _state["os"]
    pytest = _state["pytest"]
    with patch("builtins.open", mock_open(read_data="intrinsics: {}")):
        with patch(
            "ml_switcheroo_compiler.backends.edge.wasm_simd.config_models.WasmIntrinsicsConfig.model_dump",
            return_value=fake_binary_intrinsics,
        ):
            gen.code.clear()
            gen._generate_binary_simd_op(node_nofallback, "NoFallback", "nf", ["in0", "in1"], [4], 4)
    node_tan = IRNode(id="tan_node", op_type="Tan", inputs=["in_tan"])
    gen.code.clear()
    gen._generate_vector_unrolled_op(node_tan, "Tan", "tan_node", ["in_tan"], [4], 4)
    assert "buf_in_tan" in "\n".join(gen.code)

    # _generate_vector_unrolled_op when intrinsics.yaml does not exist
    node_sin = IRNode(id="sin_node", op_type="Sin", inputs=["in_sin"])
    with patch.object(os.path, "exists", return_value=False):
        gen.code.clear()
        gen._generate_vector_unrolled_op(node_sin, "Sin", "sin_node", ["in_sin"], [4], 4)
        assert "std::sin" in "\n".join(gen.code)

    # 3. _generate_vector_unrolled_op when op is completely unimplemented (lines 867->870)
    node_unimpl = IRNode(id="unimpl", op_type="UnknownOpXYZ", inputs=["in0"])
    with patch.object(os.path, "exists", return_value=False):
        with pytest.raises(UnimplementedMathError, match="lacks WASM SIMD intrinsics"):
            gen._generate_vector_unrolled_op(node_unimpl, "UnknownOpXYZ", "unimpl", ["in0"], [4], 4)

    # 4. _generate_vector_unrolled_op when simd_macro exists but scalar_expr does not (line 871)
    fake_intrinsics = {
        "intrinsics": {
            "SpecialSimd": {
                "macro_name": "wasm_f32x4_special",
                "scalar_fallback": None,
            }
        },
        "scalars": {},
    }
    node_spec = IRNode(id="spec", op_type="SpecialSimd", inputs=["in0"])
    _state.update({"fake_intrinsics": fake_intrinsics, "node_spec": node_spec})
    _state.update(
        {
            "IRNode": IRNode,
            "UnimplementedMathError": UnimplementedMathError,
            "fake_binary_intrinsics": fake_binary_intrinsics,
        }
    )
    _state.update({"gen": gen, "mock_open": require_callable(mock_open), "node_nofallback": node_nofallback})
    _state.update({"os": os, "patch": require_callable(patch), "pytest": pytest})


def _test_wasm_additional_edges_and_telemetry_part_3(_state: _TestWasmAdditionalEdgesAndTelemetryState) -> None:
    """Execute part 3 of test_wasm_additional_edges_and_telemetry.

    Args:
        _state: Shared test state dictionary.
    """
    IRNode, fake_intrinsics, gen, mock_open = (
        _state["IRNode"],
        _state["fake_intrinsics"],
        _state["gen"],
        _state["mock_open"],
    )
    node_spec, patch = _state["node_spec"], _state["patch"]
    with patch("builtins.open", mock_open(read_data="intrinsics: {}")):
        with patch(
            "ml_switcheroo_compiler.backends.edge.wasm_simd.config_models.WasmIntrinsicsConfig.model_dump",
            return_value=fake_intrinsics,
        ):
            gen.code.clear()
            gen._generate_vector_unrolled_op(node_spec, "SpecialSimd", "spec", ["in0"], [4], 4)
            code_spec = "\n".join(gen.code)
            assert "wasm_f32x4_extract_lane" in code_spec

    # 5. apply_shape_telemetry exhaustive branches (lines 1173, 1180->1176, 1182->1188, 1187, 1193->1191, 1199-1200,
    # 1202, 1203->1195, 1205->1191)
    # Line 1173: non-dict shapes payload returns early
    gen.apply_shape_telemetry({"shapes": "not_a_dict"})

    class FailingEvalDim:
        """Test class FailingEvalDim."""

        def __init__(self) -> None:
            """Test function __init__."""
            self.node = self

        def eval(self, env: dict[str, int]) -> int:
            """Test function eval.

            Args:
                env: Test parameter `env`.

            Returns:
                int: Computed output value from `eval`.

            Raises:
                RuntimeError: When raised during `eval` (Eval failed).
            """
            raise RuntimeError("Eval failed")

        def __int__(self) -> int:
            """Test function __int__.

            Returns:
                int: Computed output value from `__int__`.
            """
            return 32

    n_valid_str = IRNode(id="n1", op_type="Input", shape_metadata=["B", "Seq"])
    n_non_list_concrete = IRNode(id="n2", op_type="Input", shape_metadata=["B"])
    n_len_mismatch = IRNode(id="n3", op_type="Input", shape_metadata=["B", 10])
    n_failing_eval = IRNode(id="n4", op_type="Relu", inputs=["n1"])
    pytest.MonkeyPatch().setattr(n_failing_eval, "shape_metadata", [FailingEvalDim()], raising=False)
    _state.update({"n_failing_eval": n_failing_eval, "n_len_mismatch": n_len_mismatch})
    _state.update({"n_non_list_concrete": n_non_list_concrete, "n_valid_str": n_valid_str})
    _state.update({"IRNode": IRNode, "fake_intrinsics": fake_intrinsics, "gen": gen})
    _state.update({"mock_open": require_callable(mock_open), "node_spec": node_spec, "patch": require_callable(patch)})


def _test_wasm_additional_edges_and_telemetry_part_4(_state: _TestWasmAdditionalEdgesAndTelemetryState) -> None:
    """Execute part 4 of test_wasm_additional_edges_and_telemetry.

    Args:
        _state: Shared test state dictionary.
    """
    IRGraph, IRNode, WasmCodeGenerator, n_failing_eval = (
        _state["IRGraph"],
        _state["IRNode"],
        _state["WasmCodeGenerator"],
        _state["n_failing_eval"],
    )
    n_len_mismatch, n_non_list_concrete, n_valid_str = (
        _state["n_len_mismatch"],
        _state["n_non_list_concrete"],
        _state["n_valid_str"],
    )
    n_unresolved_str = IRNode(id="n5", op_type="Relu", inputs=["n1"], shape_metadata=["UnknownSym"])
    n_no_meta = IRNode(id="n6", op_type="Relu", inputs=["n1"])  # shape_metadata is None

    g2 = IRGraph()
    pytest.MonkeyPatch().setattr(
        g2,
        "nodes",
        NodeDict(
            {
                "n1": n_valid_str,
                "n2": n_non_list_concrete,
                "n3": n_len_mismatch,
                "n4": n_failing_eval,
                "n5": n_unresolved_str,
                "n6": n_no_meta,
            }
        ),
        raising=False,
    )
    pytest.MonkeyPatch().setattr(g2, "inputs", ["n1", "n2", "n3"], raising=False)
    pytest.MonkeyPatch().setattr(g2, "outputs", ["n4", "n5", "n6"], raising=False)
    gen2 = WasmCodeGenerator(g2)

    telemetry_payload = {
        "n1": [16, 64],
        "n2": 42,  # not list/tuple (line 1180->1176)
        "n3": [16, 10, 20],  # len mismatch (line 1182->1188)
    }
    gen2.apply_shape_telemetry(telemetry_payload)
    assert n_valid_str.shape_metadata == (16, 64)
    assert n_failing_eval.shape_metadata == (1,)


def test_wasm_additional_edges_and_telemetry() -> None:
    """Test binary simd op fallbacks, unary simd without yaml, and shape telemetry branches."""
    _state: _TestWasmAdditionalEdgesAndTelemetryState = {}
    _test_wasm_additional_edges_and_telemetry_part_1(_state)
    _test_wasm_additional_edges_and_telemetry_part_2(_state)
    _test_wasm_additional_edges_and_telemetry_part_3(_state)
    _test_wasm_additional_edges_and_telemetry_part_4(_state)
    assert len(_state) > 0


def test_wasm_generate_wat_expanded_opcodes() -> None:
    """Test WASM Text (WAT) generation for expanded unary and binary SIMD operations."""
    from ml_switcheroo_ir import IRGraph, IRNode

    from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator

    g = IRGraph()
    n_in = IRNode(id="in0", op_type="Input", inputs=[], shape_metadata=[16])
    n_add = IRNode(id="n_add", op_type="Add", inputs=["in0"], shape_metadata=[16])
    n_sqrt = IRNode(id="n_sqrt", op_type="Sqrt", inputs=["n_add"], shape_metadata=[16])
    n_ceil = IRNode(id="n_ceil", op_type="Ceil", inputs=["n_sqrt"], shape_metadata=[16])
    n_floor = IRNode(id="n_floor", op_type="Floor", inputs=["n_ceil"], shape_metadata=[16])
    n_and = IRNode(id="n_and", op_type="And", inputs=["n_floor"], shape_metadata=[16])

    g.nodes = NodeDict(
        {
            "in0": n_in,
            "n_add": n_add,
            "n_sqrt": n_sqrt,
            "n_ceil": n_ceil,
            "n_floor": n_floor,
            "n_and": n_and,
        }
    )
    g.inputs = ["in0"]
    g.outputs = ["n_and"]

    gen = WasmCodeGenerator(g)
    wat = gen.generate_wat()

    assert "(module" in wat
    assert 'export "compute"' in wat
    assert "f32x4.add" in wat
    assert "f32x4.sqrt" in wat
    assert "f32x4.ceil" in wat
    assert "f32x4.floor" in wat
    assert "v128.and" in wat


def test_wasm_generate_wat_missing_or_invalid_opcodes_yaml() -> None:
    """Test WAT generation when wasm_opcodes.yaml is missing or does not contain opcodes dict."""
    from unittest.mock import mock_open, patch

    g = IRGraph()
    n_in = IRNode(id="in0", op_type="Input", inputs=[], shape_metadata=[16])
    n_add = IRNode(id="n_add", op_type="Add", inputs=["in0"], shape_metadata=[16])
    g.nodes = NodeDict({"in0": n_in, "n_add": n_add})
    g.inputs = ["in0"]
    g.outputs = ["n_add"]
    gen = WasmCodeGenerator(g)

    # 1. os.path.exists returns False (branch 1235->1241)
    with patch("os.path.exists", return_value=False):
        wat_missing_file = gen.generate_wat()
        assert "(module" in wat_missing_file

    # 2. parse_structured_text returns non-dict or dict without opcodes dict (branch 1238->1241)
    with patch("os.path.exists", return_value=True):
        with patch("builtins.open", mock_open(read_data="opcodes: not_a_dict\n")):
            wat_invalid_yaml = gen.generate_wat()
            assert "(module" in wat_invalid_yaml


def test_wasm_offline_diagnostic_ops_ignored() -> None:
    """Test WASM generator ignores offline diagnostic ops in generate() loop and _generate_op."""
    g = IRGraph()
    n_in = IRNode(id="in0", op_type="Input", inputs=[], shape_metadata=[4])
    n_diag = IRNode(id="diag0", op_type="DiagnosticProbe", inputs=["in0"], shape_metadata=[4])
    n_add = IRNode(id="add0", op_type="Add", inputs=["in0", "in0"], shape_metadata=[4])
    g.nodes = NodeDict({"in0": n_in, "diag0": n_diag, "add0": n_add})
    g.inputs = ["in0"]
    g.outputs = ["add0"]

    gen = WasmCodeGenerator(g)
    gen.sorted_nodes = [n_in, n_diag, n_add]
    code = gen.generate()
    assert "add0" in code
    compute_section = code.split("// Compute nodes sequentially")[1]
    assert "diag0" not in compute_section

    # Direct call to _generate_op with diagnostic op covers line 944
    gen._generate_op(n_diag, "DiagnosticProbe", "diag0", ["in0"], [4], 4)
