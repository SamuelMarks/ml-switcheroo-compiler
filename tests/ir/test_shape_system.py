"""Exhaustive tests for symbolic and dynamic shape inference system."""

from __future__ import annotations

import typing

import pytest
from ml_switcheroo_ir import IRGraph, IRNode, NodeDict, TensorSpec

from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import ShapeMismatchError
from ml_switcheroo_compiler.ir.shape_system import (
    ShapeTracker,
    SymBinaryOp,
    SymbolicConstraintTracker,
    SymConst,
    SymInt,
    SymNode,
    SymPiecewise,
    SymUnaryOp,
    SymVar,
    _broadcast_dim,
    _from_str_shape,
    _matmul_shape_1d,
    _matmul_shape_2d,
    _to_str_shape,
    matmul_shape,
)
from tests.testing_utils import MockGraphStub, MockTestStub

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg


def test_symint_eq() -> None:
    """Test the symint eq behavior."""
    s1 = SymInt("A")
    assert s1 != "A"
    assert s1 == SymInt("A")


def test_symint_canonical_and_rsub() -> None:
    """Test canonical and __rsub__ on SymInt."""
    s = SymInt("x + 1")
    canon = s.canonical()
    assert canon is not None

    rsub_res = 10 - SymInt("x")
    assert isinstance(rsub_res, SymInt)
    assert rsub_res.expr == "(10 - x)"


def test_to_str_shape_and_from_str_shape() -> None:
    """Test string conversions for shapes."""
    sym_var = SymVar("batch")
    sym_int = SymInt(sym_var)
    shape_mixed = (sym_int, sym_var, 16, "dim")

    str_shape = _to_str_shape(shape_mixed)
    assert str_shape == ("batch", "batch", 16, "dim")

    roundtrip = _from_str_shape(("128", "channel", 3))
    assert roundtrip[0] == 128
    assert isinstance(roundtrip[1], SymInt)
    assert roundtrip[1].name == "channel"
    assert roundtrip[2] == 3


def test_shape_tracker_infer_elementwise() -> None:
    """Test ShapeTracker elementwise inference."""
    assert ShapeTracker.infer_elementwise([]) == ()

    t1 = TensorSpec(shape=(2, "N", 1), dtype=DType.Float32)
    t2 = TensorSpec(shape=(1, "N", 4), dtype=DType.Float32)
    out = ShapeTracker.infer_elementwise([t1, t2])
    assert out[0] == 2
    assert isinstance(out[1], SymInt)
    assert out[2] == 4


def test_shape_tracker_infer_matmul() -> None:
    """Test ShapeTracker matmul inference."""
    t1 = TensorSpec(shape=(2, 3), dtype=DType.Float32)
    t2 = TensorSpec(shape=(3, 4), dtype=DType.Float32)
    out = ShapeTracker.infer_matmul(t1, t2)
    assert out == (2, 4)


def test_shape_tracker_update_from_feedback() -> None:
    """Test feedback updating with and without tracker."""
    tracker = SymbolicConstraintTracker()

    telemetry_dict = {"shapes": {"node_a": [2, 4], "node_b": (8,)}}
    res = ShapeTracker.update_from_feedback(telemetry_dict, tracker=tracker)
    assert res == {"node_a": (2, 4), "node_b": (8,)}

    flat_telemetry: dict[str, list[int] | int] = {"node_c": [1, 3], "ignored_scalar": 42}
    res_flat = ShapeTracker.update_from_feedback(flat_telemetry, tracker=None)
    assert res_flat == {"node_c": (1, 3)}


def test_shape_tracker_resolve_dynamic_bounds() -> None:
    """Test resolve_dynamic_bounds across graph nodes."""
    tracker = SymbolicConstraintTracker()
    graph = IRGraph(name="test_graph")

    n1 = IRNode(
        id="n1",
        op_type="Input",
        shape_metadata=(SymInt("B"), SymVar("H"), "W", 16, "32"),
    )
    n2 = IRNode(
        id="n2",
        op_type="Input",
        shape_metadata=None,
    )
    n2.shape = (SymInt("C"),)

    n3 = IRNode(
        id="n3",
        op_type="Input",
        shape_metadata=(10,),
    )

    n_invalid_meta = IRNode(
        id="n_invalid",
        op_type="Input",
        shape_metadata=123,
    )

    graph.nodes = NodeDict({"n1": n1, "n2": n2, "n3": n3, "n_invalid": n_invalid_meta})

    telemetry = {
        "n1": [4, 8, 16, 16, 32],
        "n2": [32],
        "n_invalid": [123],
    }

    bounds = ShapeTracker.resolve_dynamic_bounds(graph, telemetry, tracker=tracker)
    assert bounds["B"] == 4
    assert bounds["H"] == 8
    assert bounds["W"] == 16
    assert bounds["C"] == 32
    assert n1.shape_metadata == (4, 8, 16, 16, 32)
    assert n2.shape_metadata == (32,)

    # Test when tracker is None with fresh graph
    graph2 = IRGraph(name="test_graph2")
    n1_fresh = IRNode(
        id="n1",
        op_type="Input",
        shape_metadata=(SymInt("B"), SymVar("H"), "W", 16, "32"),
    )
    graph2.nodes = NodeDict({"n1": n1_fresh})
    bounds_no_tracker = ShapeTracker.resolve_dynamic_bounds(
        graph2,
        {"n1": [5, 9, 17, 16, 32]},
        tracker=None,
    )
    assert bounds_no_tracker["B"] == 5
    assert bounds_no_tracker["H"] == 9
    assert bounds_no_tracker["W"] == 17

    # Test when node has only shape (no shape_metadata attribute)
    class NodeOnlyShape(MockTestStub):
        """Mock node having only shape."""

        def __init__(self, node_id: str, shape: tuple[BackendArg, ...]) -> None:
            """Initialize mock node.

            Args:
                node_id (str): Node identifier.
                shape (tuple[BackendArg, ...]): Node shape.
            """
            self.id = node_id
            self.shape = shape

    class NodeOnlyShapeMetadata(MockTestStub):
        """Mock node having only shape_metadata."""

        def __init__(self, node_id: str, shape_metadata: tuple[BackendArg, ...]) -> None:
            """Initialize mock node.

            Args:
                node_id (str): Node identifier.
                shape_metadata (tuple[BackendArg, ...]): Node shape metadata.
            """
            self.id = node_id
            self.shape_metadata = shape_metadata

    class GraphWithListNodes(MockGraphStub):
        """Mock graph containing a list of nodes."""

        def __init__(self, nodes: list[BackendArg]) -> None:
            """Initialize mock graph.

            Args:
                nodes (list[BackendArg]): List of nodes.
            """
            pytest.MonkeyPatch().setattr(self, "nodes", nodes, raising=False)

    n_only_shape = NodeOnlyShape("n_s", (SymInt("S"),))
    n_only_meta = NodeOnlyShapeMetadata("n_m", (SymInt("M"), SymInt("K")))
    list_graph = GraphWithListNodes([n_only_shape, n_only_meta])

    bounds_list = ShapeTracker.resolve_dynamic_bounds(list_graph, {"n_s": [12], "n_m": [7]}, tracker=tracker)
    assert bounds_list["S"] == 12
    assert bounds_list["M"] == 7
    assert bounds_list["K"] == 1
    assert n_only_shape.shape == (12,)
    assert n_only_meta.shape_metadata == (7, 1)


def test_broadcast_dim_unify_tracker_and_fallbacks() -> None:
    """Test _broadcast_dim fallback branches."""
    tracker = SymbolicConstraintTracker()
    dim_a = SymVar("dim_a")
    dim_b = SymVar("dim_b")

    # With tracker
    unified = _broadcast_dim(dim_a, dim_b, tracker=tracker)
    assert unified is not None

    # Without tracker and both are symbolic/str -> returns a
    no_tracker = _broadcast_dim(dim_a, dim_b, tracker=None)
    assert no_tracker == dim_a

    # Without tracker and one is incompatible int and other is str -> raises ShapeMismatchError
    with pytest.raises(ShapeMismatchError, match="Incompatible dimensions for broadcasting"):
        _broadcast_dim(2, "X", tracker=None)


def test_matmul_shapes_errors_and_branches() -> None:
    """Test error handling and edge branches in matmul_shape."""
    with pytest.raises(ShapeMismatchError, match="Scalars cannot be matrix multiplied"):
        matmul_shape((), (2, 3))

    with pytest.raises(ValueError, match="Incompatible 1D dot product shapes"):
        _matmul_shape_1d((3,), (4,))

    assert _matmul_shape_1d((3,), (3,)) == ()

    with pytest.raises(ShapeMismatchError, match="Incompatible 2D matmul shapes"):
        _matmul_shape_2d((2, 3), (4, 5))

    assert _matmul_shape_2d((2, 3), (3, 4)) == (2, 4)

    # 3D @ 3D
    assert matmul_shape((2, 2, 3), (2, 3, 4)) == (2, 2, 4)

    # 1D @ 3D (len(shape_a) == 1, len(shape_b) > 2) -> branch 1843->1845
    assert matmul_shape((3,), (2, 3, 4)) == (2, 4)

    # 3D @ 1D (len(shape_a) > 2, len(shape_b) == 1) -> branch 1845->1848
    assert matmul_shape((2, 4, 3), (3,)) == (2, 4)


def test_symnode_eval_fallback_and_polynomial() -> None:
    """Test Polynomial.eval and SymNode.eval fallback evaluation."""
    from ml_switcheroo_compiler.ir.shape_system import Polynomial, SymNode

    # Test Polynomial eval directly
    p = Polynomial({(("x", 2),): 3, (("y", 1),): 5, (): 7})
    # 3 * x^2 + 5 * y + 7 with x=2, y=3: 3*4 + 5*3 + 7 = 12 + 15 + 7 = 34
    res = p.eval({"x": 2, "y": 3})
    assert res == 34

    with pytest.raises(KeyError, match="Variable 'y' not bound"):
        p.eval({"x": 2})

    # Test SymNode fallback evaluation via to_polynomial
    class PolySymNode(SymNode):
        """Test class PolySymNode."""

        def to_polynomial(self) -> Polynomial:
            """Test function to_polynomial.

            Returns:
                Polynomial: Computed output value from `to_polynomial`.
            """
            return p

    node = PolySymNode()
    assert node.eval({"x": 2, "y": 3}) == 34

    # Test SymNode without polynomial raising NotImplementedError
    class BareSymNode(SymNode):
        """Test class BareSymNode."""

        pass

    bare = BareSymNode()
    with pytest.raises(NotImplementedError, match="Evaluation not implemented"):
        bare.eval({"x": 1})


def test_symnode_fallback_eval_branches() -> None:
    """Test all operator branches in SymNode.eval fallback."""
    from ml_switcheroo_compiler.ir.shape_system import SymConst, SymNode

    class SimplifyDummy(SymNode):
        """Test class SimplifyDummy."""

        def simplify(self) -> SymNode:
            """Test function simplify.

            Returns:
                SymNode: Computed output value from `simplify`.
            """
            return SymConst(100)

    assert SimplifyDummy().eval({}) == 100

    ops_expected = [
        ("+", 6),
        ("-", 2),
        ("*", 8),
        ("//", 2),
        ("%", 0),
        ("**", 16),
        ("min", 2),
        ("max", 4),
        ("==", 0),
        ("!=", 1),
        ("<", 0),
        ("<=", 0),
        (">", 1),
        (">=", 1),
    ]
    for op, expected in ops_expected:
        node = SymBinaryOp(op, SymConst(4), SymConst(2))
        assert node.eval({}) == expected

    with pytest.raises(ZeroDivisionError, match="Division by zero"):
        SymBinaryOp("//", SymConst(4), SymConst(0)).eval({})

    with pytest.raises(ZeroDivisionError, match="Modulo by zero"):
        SymBinaryOp("%", SymConst(4), SymConst(0)).eval({})

    uops_expected = [
        ("abs", 5),
        ("-", 5),
    ]
    for uop, expected in uops_expected:
        unode = SymUnaryOp(uop, SymConst(-5))
        assert unode.eval({}) == expected

    with pytest.raises(ValueError, match="Unsupported operator"):
        SymBinaryOp("unknown_op", SymConst(1), SymConst(2)).eval({})

    with pytest.raises(ValueError, match="Unsupported unary operator"):
        SymUnaryOp("unknown_unary", SymConst(1)).eval({})


class _TestSymbolicSimplificationAndDunderBranchesState(typing.TypedDict, total=False):
    """Typed shared state for `_test_symbolic_simplification_and_dunder_branches` split helpers."""

    SymBinaryOp: type[SymBinaryOp]
    SymConst: type[SymConst]
    SymNode: type[SymNode]
    SymPiecewise: type[SymPiecewise]
    SymUnaryOp: type[SymUnaryOp]
    SymVar: type[SymVar]
    pw_bool_true: SymPiecewise
    x: SymVar
    y: SymVar


def _test_symbolic_simplification_and_dunder_branches_part_1(
    _state: _TestSymbolicSimplificationAndDunderBranchesState,
) -> None:
    """Execute part 1 of test_symbolic_simplification_and_dunder_branches.

    Args:
        _state: Shared test state dictionary.
    """
    from ml_switcheroo_compiler.ir.shape_system import SymBinaryOp, SymConst, SymNode, SymPiecewise, SymUnaryOp, SymVar

    x = SymVar("x")
    y = SymVar("y")

    # 1. __rmod__ and __rpow__
    rmod_node = 10 % x
    assert isinstance(rmod_node, SymBinaryOp)
    assert rmod_node.op == "%"

    rpow_node = 2**x
    assert isinstance(rpow_node, SymBinaryOp)
    assert rpow_node.op == "**"

    # 2. Division simplification with constant multiple (lines 913-915)
    # s_left.right is const: (x * 6) // 3
    div_node = SymBinaryOp("//", SymBinaryOp("*", x, SymConst(6)), SymConst(3)).simplify()
    assert div_node == SymBinaryOp("*", SymConst(2), x)

    # s_left.left is const: (6 * x) // 3
    div_node_left = SymBinaryOp("//", SymBinaryOp("*", SymConst(6), x), SymConst(3)).simplify()
    assert div_node_left == SymBinaryOp("*", SymConst(2), x)

    # 3. min simplifications
    assert (SymBinaryOp("min", SymBinaryOp("min", x, y), x)).simplify() == SymBinaryOp("min", x, y)
    assert (SymBinaryOp("min", SymBinaryOp("min", y, x), x)).simplify() == SymBinaryOp("min", y, x)
    assert (SymBinaryOp("min", x, SymBinaryOp("min", x, y))).simplify() == SymBinaryOp("min", x, y)
    assert (SymBinaryOp("min", x, SymBinaryOp("min", y, x))).simplify() == SymBinaryOp("min", y, x)
    assert SymBinaryOp("min", SymBinaryOp("+", x, SymConst(5)), x).eval({"x": 4}) == 4
    assert SymBinaryOp("min", SymBinaryOp("-", x, SymConst(5)), x).eval({"x": 8}) == 3
    _state.update({"SymBinaryOp": SymBinaryOp, "SymConst": SymConst, "SymNode": SymNode, "SymPiecewise": SymPiecewise})
    _state.update({"SymUnaryOp": SymUnaryOp, "SymVar": SymVar})
    _state.update({"x": x, "y": y})


def _test_symbolic_simplification_and_dunder_branches_part_2(
    _state: _TestSymbolicSimplificationAndDunderBranchesState,
) -> None:
    """Execute part 2 of test_symbolic_simplification_and_dunder_branches.

    Args:
        _state: Shared test state dictionary.
    """
    SymBinaryOp, SymConst, SymPiecewise, SymUnaryOp = (
        _state["SymBinaryOp"],
        _state["SymConst"],
        _state["SymPiecewise"],
        _state["SymUnaryOp"],
    )
    x, y = _state["x"], _state["y"]
    assert SymBinaryOp("min", x, SymBinaryOp("-", x, SymConst(5))).eval({"x": 8}) == 3

    # 4. max simplifications
    assert (SymBinaryOp("max", SymBinaryOp("max", x, y), x)).simplify() == SymBinaryOp("max", x, y)
    assert (SymBinaryOp("max", SymBinaryOp("max", y, x), x)).simplify() == SymBinaryOp("max", y, x)
    assert (SymBinaryOp("max", x, SymBinaryOp("max", x, y))).simplify() == SymBinaryOp("max", x, y)
    assert (SymBinaryOp("max", x, SymBinaryOp("max", y, x))).simplify() == SymBinaryOp("max", y, x)
    assert SymBinaryOp("max", SymBinaryOp("+", x, SymConst(5)), x).eval({"x": 4}) == 9
    assert SymBinaryOp("max", SymBinaryOp("-", x, SymConst(5)), x).eval({"x": 8}) == 8

    # 5. SymUnaryOp.simplify returning SymUnaryOp (line 1120)
    u_simp = SymUnaryOp("abs", x).simplify()
    assert isinstance(u_simp, SymUnaryOp)

    # 6. SymPiecewise bool conditions, __eq__, __hash__ (lines 1214, 1242, 1252)
    pw_true = SymPiecewise([(True, SymConst(42))], default=SymConst(0))
    assert pw_true.eval({}) == 42
    pw_false = SymPiecewise([(False, SymConst(42))], default=SymConst(0))
    assert pw_false.eval({}) == 0

    pw1 = SymPiecewise([(True, SymConst(42))], default=SymConst(0))
    pw2 = SymPiecewise([(True, SymConst(42))], default=SymConst(0))
    assert pw1 == pw2
    assert hash(pw1) == hash(pw2)
    assert pw1 != 123
    _state.update({"SymBinaryOp": SymBinaryOp, "SymConst": SymConst, "SymPiecewise": SymPiecewise})
    _state.update({"SymUnaryOp": SymUnaryOp, "x": x, "y": y})


def _test_symbolic_simplification_and_dunder_branches_part_3(
    _state: _TestSymbolicSimplificationAndDunderBranchesState,
) -> None:
    """Execute part 3 of test_symbolic_simplification_and_dunder_branches.

    Args:
        _state: Shared test state dictionary.
    """
    from ml_switcheroo_compiler.ir.shape_system import SymBinaryOp as _SymBinaryOpCls
    from ml_switcheroo_compiler.ir.shape_system import SymNode as _SymNodeCls

    SymBinaryOp, SymConst, SymNode, SymPiecewise = (
        _state["SymBinaryOp"],
        _state["SymConst"],
        _state["SymNode"],
        _state["SymPiecewise"],
    )
    _ = SymNode
    SymUnaryOp, SymVar, x, y = _state["SymUnaryOp"], _state["SymVar"], _state["x"], _state["y"]

    class UnsimplifyingMul(_SymBinaryOpCls):
        """Test class UnsimplifyingMul."""

        def simplify(self) -> _SymNodeCls:
            """Test function simplify.

            Returns:
                _SymNodeCls: Computed output value from `simplify`.
            """
            return self

    raw_mul = UnsimplifyingMul("*", x, SymConst(6))
    assert SymBinaryOp("//", raw_mul, SymConst(3)).simplify() == SymBinaryOp("*", SymConst(2), x)

    # Division remainder != 0 (line 914->965 false branch)
    assert SymBinaryOp("//", SymBinaryOp("*", x, SymConst(5)), SymConst(3)).simplify() == SymBinaryOp(
        "//", SymBinaryOp("*", SymConst(5), x), SymConst(3)
    )

    # min / max with negative constant offset
    assert SymBinaryOp("min", SymBinaryOp("+", x, SymConst(-5)), x).eval({"x": 10}) == 5
    assert SymBinaryOp("min", x, SymBinaryOp("+", x, SymConst(-5))).eval({"x": 10}) == 5
    assert SymBinaryOp("max", SymBinaryOp("+", x, SymConst(-5)), x).eval({"x": 10}) == 10
    assert SymBinaryOp("max", x, SymBinaryOp("+", x, SymConst(-5))).eval({"x": 10}) == 10

    # Line 1118: SymUnaryOp '-' with SymConst
    assert SymUnaryOp("-", SymConst(7)).simplify() == SymConst(-7)

    # 7. Remaining partial branches (935->937, 938->940, 945->965, 955->957, 958->960, 1118->1120, 1214->1216)
    z = SymVar("z")
    assert SymBinaryOp("min", SymBinaryOp("+", x, y), z).simplify() == SymBinaryOp("min", SymBinaryOp("+", x, y), z)
    assert SymBinaryOp("min", z, SymBinaryOp("+", x, y)).simplify() == SymBinaryOp("min", z, SymBinaryOp("+", x, y))
    assert SymBinaryOp("max", SymBinaryOp("+", x, y), z).simplify() == SymBinaryOp("max", SymBinaryOp("+", x, y), z)
    assert SymBinaryOp("max", z, SymBinaryOp("+", x, y)).simplify() == SymBinaryOp("max", z, SymBinaryOp("+", x, y))

    # Binary op not in (+, -, *, //, %, min, max), e.g. '=='
    assert SymBinaryOp("==", x, y).simplify() == SymBinaryOp("==", x, y)

    # SymUnaryOp unknown op with SymConst operand
    u_cust = SymUnaryOp("custom_unary", SymConst(5)).simplify()
    assert isinstance(u_cust, SymUnaryOp)
    assert u_cust.op == "custom_unary" and u_cust.operand == SymConst(5)

    # SymPiecewise cond not callable, SymNode, or bool
    # Boolean conditions (True and False) hitting both 1215->1216 (True) and 1215->1216 (False)
    pw_bool_true = SymPiecewise([(True, SymConst(42))], default=SymConst(0))
    _state.update({"pw_bool_true": pw_bool_true})
    _state.update({"SymBinaryOp": SymBinaryOp, "SymConst": SymConst, "SymNode": SymNode})
    _state.update({"SymPiecewise": SymPiecewise, "SymUnaryOp": SymUnaryOp, "SymVar": SymVar})
    _state.update({"x": x, "y": y})


def _test_symbolic_simplification_and_dunder_branches_part_4(
    _state: _TestSymbolicSimplificationAndDunderBranchesState,
) -> None:
    """Execute part 4 of test_symbolic_simplification_and_dunder_branches.

    Args:
        _state: Shared test state dictionary.
    """
    SymConst, SymPiecewise, pw_bool_true = _state["SymConst"], _state["SymPiecewise"], _state["pw_bool_true"]
    assert pw_bool_true.eval({}) == 42
    pw_bool_false = SymPiecewise([(False, SymConst(42))], default=SymConst(0))
    assert pw_bool_false.eval({}) == 0
    pw_str_false = SymPiecewise([("x > 0", SymConst(42))], default=SymConst(0))
    assert pw_str_false.eval({"x": -3}) == 0
    assert pw_str_false.eval({"x": 5}) == 42


def test_symbolic_simplification_and_dunder_branches() -> None:
    """Test missing branch simplifications for min, max, div, pow, mod, piecewise."""
    _state: _TestSymbolicSimplificationAndDunderBranchesState = {}
    _test_symbolic_simplification_and_dunder_branches_part_1(_state)
    _test_symbolic_simplification_and_dunder_branches_part_2(_state)
    _test_symbolic_simplification_and_dunder_branches_part_3(_state)
    _test_symbolic_simplification_and_dunder_branches_part_4(_state)
    assert len(_state) > 0


def test_compiler_shape_registry_witnesses() -> None:
    """Test COMPILER_SHAPE_REGISTRY transfer witnesses across concrete and symbolic shapes."""
    from ml_switcheroo_ir import DType, Err, Ok, TensorSpec
    from ml_switcheroo_ir.shapes import ShapeTransferContext

    from ml_switcheroo_compiler.ir.shape_system import (
        SymbolicConstraintTracker,
        SymInt,
        SymVar,
        _is_purely_symbolic_dim,
        _narrow_dim_elem,
        _seq_ints,
        _transfer_conv,
        _transfer_dense_shape_attr,
        _transfer_depth_space,
        _transfer_gather,
        _transfer_global_pool,
        _transfer_pool,
        _transfer_preserve_first,
        infer_compiler_op_specs_result,
    )

    class _SymbolicIntDummy:
        """Minimal SymbolicIntWrapperProtocol test double."""

        @property
        def node(self) -> SymVar:
            """Return underlying symbolic expression node.

            Returns:
                SymVar: Symbolic variable node.
            """
            return SymVar("M")

        def __str__(self) -> str:
            """Return string representation.

            Returns:
                str: Symbolic identifier string.
            """
            return "M"

    assert _narrow_dim_elem(4) == 4
    assert _narrow_dim_elem(_SymbolicIntDummy()) == "M"
    assert (_is_purely_symbolic_dim(SymInt(4)), _is_purely_symbolic_dim(SymInt("N"))) == (False, True)
    assert (_is_purely_symbolic_dim("16"), _is_purely_symbolic_dim("batch"), _is_purely_symbolic_dim(SymVar("H"))) == (
        False,
        True,
        True,
    )
    assert (_seq_ints(2, 2, 1), _seq_ints([3, 4], 2, 1), _seq_ints(None, 2, 1)) == ((2, 2), (3, 4), (1, 1))
    assert (_seq_ints([1, 2, 1, 2], 2, 0), _seq_ints([1, 2, 3], 2, 0)) == ((2, 4), (0, 0))

    spec_x = TensorSpec(shape=(2, 3, 8, 8), dtype=DType.float32)
    spec_w = TensorSpec(shape=(16, 3, 3, 3), dtype=DType.float32)
    conv_res = infer_compiler_op_specs_result(
        "Conv2D",
        [spec_x, spec_w],
        {"strides": 2, "pads": [1, 1, 1, 1]},
        node_id="conv0",
    )
    assert isinstance(conv_res, Ok) and conv_res.value[0].shape == (2, 16, 4, 4)

    sym_x = TensorSpec(shape=(2, 3, "H", 8), dtype=DType.float32)
    conv_sym = infer_compiler_op_specs_result("Conv2D", [sym_x, spec_w], {"strides": [1, 1]})
    assert isinstance(conv_sym, Ok) and len(conv_sym.value[0].shape) == 4

    pool_res = infer_compiler_op_specs_result(
        "MaxPool2D",
        [spec_x],
        {"kernel_shape": [2, 2], "strides": [2, 2], "pads": 0},
    )
    assert isinstance(pool_res, Ok) and pool_res.value[0].shape == (2, 3, 4, 4)

    gpool_res = infer_compiler_op_specs_result("GlobalAveragePool", [spec_x])
    assert isinstance(gpool_res, Ok) and gpool_res.value[0].shape == (2, 3, 1, 1)

    d2s_in = [TensorSpec(shape=(2, 12, 4, 4), dtype=DType.float32)]
    d2s_res = infer_compiler_op_specs_result("DepthToSpace", d2s_in, {"blocksize": 2})
    assert isinstance(d2s_res, Ok) and d2s_res.value[0].shape == (2, 3, 8, 8)
    d2s_sym_in = [TensorSpec(shape=(2, "C", 4, 4), dtype=DType.float32)]
    assert isinstance(infer_compiler_op_specs_result("DepthToSpace", d2s_sym_in, {"blocksize": 2}), Ok)

    s2d_in = [TensorSpec(shape=(2, 3, 8, 8), dtype=DType.float32)]
    s2d_res = infer_compiler_op_specs_result("SpaceToDepth", s2d_in, {"block_size": 2})
    assert isinstance(s2d_res, Ok) and s2d_res.value[0].shape == (2, 12, 4, 4)
    s2d_sym_in = [TensorSpec(shape=(2, 3, "H", "W"), dtype=DType.float32)]
    assert isinstance(infer_compiler_op_specs_result("SpaceToDepth", s2d_sym_in, {"block_size": 2}), Ok)

    gather_res = infer_compiler_op_specs_result(
        "Gather",
        [TensorSpec(shape=(10, 4, 8), dtype=DType.float32), TensorSpec(shape=(2, 3), dtype=DType.int64)],
        {"axis": -2},
    )
    assert isinstance(gather_res, Ok) and gather_res.value[0].shape == (10, 2, 3, 8)
    gather_oob = infer_compiler_op_specs_result(
        "Gather",
        [TensorSpec(shape=(10, 4), dtype=DType.float32), TensorSpec(shape=(2,), dtype=DType.int64)],
        {"axis": 5},
    )
    assert isinstance(gather_oob, Err)
    assert isinstance(infer_compiler_op_specs_result("ScatterND", [spec_x]), Ok)
    assert isinstance(infer_compiler_op_specs_result("SparseToDense", [spec_x], {"dense_shape": [4, "K"]}), Ok)
    assert isinstance(infer_compiler_op_specs_result("SparseToDense", [spec_x], {}), Ok)

    empty_ctx = ShapeTransferContext(
        node_id="n",
        input_shapes=(),
        attributes={},
        num_outputs=1,
        tracker=SymbolicConstraintTracker(),
    )
    assert _transfer_conv(empty_ctx) is None
    assert _transfer_pool(empty_ctx) is None
    assert _transfer_global_pool(empty_ctx) is None
    assert _transfer_depth_space(True)(empty_ctx) is None
    assert _transfer_gather(empty_ctx) is None
    assert _transfer_preserve_first(empty_ctx) is None
    assert _transfer_dense_shape_attr(empty_ctx) is None


def test_compiler_shape_errors_and_runtime_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test shape Result errors, broadcast lattice bounds, and runtime shape adapters.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from collections.abc import Mapping, Sequence

    from ml_switcheroo_ir import DType, Err, IRNode, LogicalNode, TensorSpec

    from ml_switcheroo_compiler.core._shape_rules import (
        _to_shape_dim,
        validate_matrix_multiply_shapes,
    )
    from ml_switcheroo_compiler.core._shape_rules import (
        broadcast_shapes as runtime_broadcast_shapes,
    )
    from ml_switcheroo_compiler.core.errors import CompilerError
    from ml_switcheroo_compiler.ir.shape_system import (
        COMPILER_BROADCAST_LATTICE,
        BroadcastShapeElem,
        ShapeDimElem,
        ShapeTracker,
        SymbolicConstraintTracker,
        SymInt,
        SymVar,
        _ShapeAttrNodeProtocol,
        _ShapeMetadataNodeProtocol,
        _TrackableGraphNodeProtocol,
        broadcast_shapes_result,
        infer_compiler_op_specs_result,
        matmul_shape_result,
        normalize_axis_result,
    )
    from ml_switcheroo_compiler.transforms.passes.dce import dce_pass
    from ml_switcheroo_compiler.transforms.passes.shape_inference import (
        _infer_op_shape,
        _infer_via_compiler_registry,
        _normalize_shape_tuple,
    )

    spec_x = TensorSpec(shape=(2, 3, 8, 8), dtype=DType.float32)
    spec_w = TensorSpec(shape=(16, 3, 3, 3), dtype=DType.float32)
    assert isinstance(infer_compiler_op_specs_result("NonExistentOpXYZ", [spec_x]), Err)
    assert isinstance(infer_compiler_op_specs_result("Conv2D", [spec_x]), Err)
    assert isinstance(
        infer_compiler_op_specs_result("Conv2D", [TensorSpec(shape=(2, 3), dtype=DType.float32), spec_w]),
        Err,
    )
    assert isinstance(broadcast_shapes_result((2, 3), (4, 3)), Err)
    assert isinstance(broadcast_shapes_result((2, 3), (4, 3), tracker=SymbolicConstraintTracker()), Err)
    assert isinstance(matmul_shape_result((2, 3), (4, 5)), Err)
    assert isinstance(normalize_axis_result(5, 2), Err)

    top = BroadcastShapeElem.top()
    s_elem = BroadcastShapeElem(dims=(2, 3))
    assert COMPILER_BROADCAST_LATTICE.join(top, s_elem) == top
    assert COMPILER_BROADCAST_LATTICE.meet(top, s_elem) == s_elem
    assert COMPILER_BROADCAST_LATTICE.meet(s_elem, top) == s_elem

    class _NoIdNode:
        """Trackable node test double without id attribute."""

        op: str = "NoId"
        inputs: Sequence[_TrackableGraphNodeProtocol] = ()
        shape: tuple[ShapeDimElem, ...] | None = None

    class _MetaNoneNode:
        """Shape-metadata node test double with None metadata."""

        id: str = "n0"
        shape_metadata: Sequence[ShapeDimElem | None] | int | None = None

    class _ShapeOnlyNode:
        """Shape-attribute node test double carrying symbolic shape."""

        id: str = "n1"
        shape: Sequence[ShapeDimElem | None] | None = ("B", 3)

    class _DummyGraph:
        """Graph container test double holding heterogeneous protocol nodes."""

        nodes: (
            Mapping[
                str,
                LogicalNode | _ShapeMetadataNodeProtocol | _ShapeAttrNodeProtocol | _TrackableGraphNodeProtocol,
            ]
            | Sequence[LogicalNode | _ShapeMetadataNodeProtocol | _ShapeAttrNodeProtocol | _TrackableGraphNodeProtocol]
        ) = (_NoIdNode(), _MetaNoneNode(), _ShapeOnlyNode())

    dg = _DummyGraph()
    SymbolicConstraintTracker().track_graph(dg)
    assert ShapeTracker.resolve_dynamic_bounds(dg, {"n0": [2, 3], "n1": [4, 3], "scalar": 1}) == {"B": 4}
    assert ShapeTracker.update_from_feedback({"shapes": {"n0": [2, 3], "bad": 5}}) == {"n0": (2, 3)}

    assert _to_shape_dim(SymVar("K")) == SymVar("K")
    assert _to_shape_dim("K") == "K"
    assert runtime_broadcast_shapes(("B", 1), ("B", 4)) == ("B", 4)
    assert validate_matrix_multiply_shapes((2, 3, "?"), (1, "?", 5)) == (2, 3, 5)

    class _DuckNonIRGraph:
        """Non-IRGraph container test double for dce_pass guard."""

        nodes: dict[str, IRNode] = {}

    assert dce_pass(_DuckNonIRGraph()) is False

    add_node = IRNode(id="add0", op_type="Add", inputs=["x", "y"])
    assert _infer_via_compiler_registry(add_node, {"x": None, "y": (2, 3)}) is None
    sym_inferred = _infer_via_compiler_registry(add_node, {"x": (SymInt("B"), 3), "y": (SymInt("B"), 3)})
    assert sym_inferred == (SymInt("B"), 3)
    assert _normalize_shape_tuple([SymInt("B"), 4]) == (SymInt("B"), 4)

    class _UncallableInferOp:
        """Op test double with non-callable infer_shape attribute."""

        infer_shape: int = 123

    monkeypatch.setattr(
        "ml_switcheroo_compiler.transforms.passes.shape_inference.get_op",
        lambda _name: _UncallableInferOp,
    )
    with pytest.raises(CompilerError):
        _infer_op_shape(IRNode(id="bad", op_type="Add", inputs=[]), {})
