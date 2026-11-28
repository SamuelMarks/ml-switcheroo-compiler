"""Unit tests for Workstream 4: DifferentiableOpDictionary, TangentMonoid, ProvenGraph AD, and grad Result core."""

from __future__ import annotations

import ast
import inspect
import tempfile

import pytest
from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    Err,
    IRGraph,
    LogicalGraph,
    LogicalNode,
    Ok,
    ProvenGraph,
)

from ml_switcheroo_compiler.core.config import ConfigContext
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import (
    CompilerError,
    InvariantViolationFault,
    MissingJVPRuleError,
)
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.grad._jvp_vjp_helpers import _unpack_pair
from ml_switcheroo_compiler.grad.api import _as_div_float, _as_mul_float
from ml_switcheroo_compiler.grad.checkpointing import checkpoint_call_result, get_rematerialization_policy
from ml_switcheroo_compiler.grad.custom_jvp_ops import (
    CustomJVPFunction,
    _run_custom_jvp_rule,
    _run_custom_jvp_rule_result,
    _to_constant_attr,
)
from ml_switcheroo_compiler.grad.custom_vjp_ops import custom_vjp
from ml_switcheroo_compiler.grad.jacobian import hvp_result
from ml_switcheroo_compiler.grad.jit import eval_shape_result, jit
from ml_switcheroo_compiler.grad.jvp_vjp import jvp_result, vjp_result
from ml_switcheroo_compiler.grad.options import GradOptions
from ml_switcheroo_compiler.grad.symbolic_compiler import SymbolicExpressionCompiler
from ml_switcheroo_compiler.grad.testing import _as_mutable_ravel_array, _as_supports_float
from ml_switcheroo_compiler.grad.typeclasses import DifferentiableOpDictionary
from ml_switcheroo_compiler.grad.utils import (
    _check_scalar_result,
    _compute_grad_and_value_result,
    _ensure_grad_tensor,
    as_primal_tree,
    require_unflattened_args_kwargs,
    require_variadic_callable,
)
from ml_switcheroo_compiler.ops import sum as ops_sum
from ml_switcheroo_compiler.transforms._autodiff_grad_api import _prove_acyclic_ad_graph
from ml_switcheroo_compiler.transforms._autodiff_jvp_core import (
    _emit_jvp_binop,
    _fold_scalar_add_tangents,
    _invoke_style2_jvp_rule,
    _process_jvp_node,
    _scalar_tangent_for_node,
)
from ml_switcheroo_compiler.transforms.autodiff import (
    get_jvp_dictionary,
    get_vjp_dictionary,
    grad,
    grad_proven,
    hvp,
    hvp_proven,
    jvp,
    jvp_proven,
)
from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_cf_jvp import _if_jvp
from ml_switcheroo_compiler.transforms.autodiff_rules._custom_rules_cf_vjp import checkpoint_vjp
from ml_switcheroo_compiler.transforms.autodiff_rules.autodiff_provider import (
    _resolve_variable_ref,
    get_differentiable_op_from_data,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.common import (
    get_registered_op_witness,
    register_differentiable_op_witness,
    snapshot_registered_op_witnesses,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.custom_rules import CUSTOM_OP_DICTIONARIES
from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import (
    _JVP_REGISTRY,
    _adapt_jvp_witness,
    load_primitive_jvp_rules,
)


def _make_square_graph() -> LogicalGraph:
    """Build a simple ``y = x * x`` ``LogicalGraph`` for AD tests.

    Returns:
        LogicalGraph: Acyclic forward graph.
    """
    g = LogicalGraph(name="sq")
    g.nodes["x"] = LogicalNode(id="x", op_type="Input", inputs=[], shape_metadata=())
    g.nodes["y"] = LogicalNode(id="y", op_type="Multiply", inputs=["x", "x"], shape_metadata=())
    g.inputs = ["x"]
    g.outputs = ["y"]
    return g


def test_differentiable_op_dictionary_graph_witnesses_and_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test DifferentiableOpDictionary graph rule witnesses, custom ops catalog, and data lookups.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from tests.testing_utils import require_callable

    w0 = DifferentiableOpDictionary.from_graph_rules("TestOpCustomWitness")
    assert w0.primal_fn([1.0, 2.0]) == (1.0, 2.0)
    assert w0.jvp_fn([1.0], [3.0]) == (0.0,)
    assert w0.vjp_fn([1.0], [3.0]) == (0.0,)

    def _dummy_vjp(g: LogicalGraph, n: LogicalNode, c: str) -> tuple[str, ...]:
        """Return dummy cotangent tuple.

        Args:
            g (LogicalGraph): Target graph.
            n (LogicalNode): Target node.
            c (str): Cotangent node ID.

        Returns:
            tuple[str, ...]: Single-element cotangent tuple.
        """
        _ = g, n
        return (c,)

    w1 = register_differentiable_op_witness("TestOpCustomWitness", vjp_rule=_dummy_vjp)
    assert w1.vjp_rule is _dummy_vjp
    assert get_registered_op_witness("TestOpCustomWitness") == w1
    assert "TestOpCustomWitness" in snapshot_registered_op_witnesses()
    assert "Cond" in CUSTOM_OP_DICTIONARIES

    assert isinstance(get_jvp_dictionary("Multiply"), Ok)
    monkeypatch.setattr(
        "ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry.get_jvp_from_data", lambda _: None
    )
    assert isinstance(get_jvp_dictionary("UnknownOpXYZ"), Err)

    def _lazy_jvp_pop(name: str) -> None:
        """Lazily populate ``_JVP_REGISTRY`` for ``name``.

        Args:
            name (str): Operation name.
        """
        _JVP_REGISTRY[name] = lambda _g, _n, _t: ""

    monkeypatch.setattr(
        "ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry.get_jvp_from_data", _lazy_jvp_pop
    )
    assert isinstance(get_jvp_dictionary("LazyJvpDictOp"), Ok)
    monkeypatch.undo()

    assert isinstance(get_vjp_dictionary("Multiply"), Ok)
    assert isinstance(get_vjp_dictionary("UnknownOpXYZ"), Err)

    data_sin = get_differentiable_op_from_data("Sin", require_jvp=True, require_vjp=True)
    assert data_sin is not None and data_sin.vjp_rule is not None and data_sin.jvp_rule is not None
    assert get_differentiable_op_from_data("UnknownOpXYZ", require_vjp=True) is None
    monkeypatch.setattr(
        "ml_switcheroo_compiler.transforms.autodiff_rules.autodiff_provider.get_jvp_from_data", lambda _: None
    )
    assert get_differentiable_op_from_data("UnknownOpXYZ", require_jvp=True) is None
    assert get_differentiable_op_from_data("UnknownOpXYZ") is None
    monkeypatch.undo()

    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as tf:
        tf.write("- not_a_dict")
        tf.flush()
        assert load_primitive_jvp_rules(tf.name) == {}
    assert isinstance(load_primitive_jvp_rules("/nonexistent/path/primitive_jvps_missing.yaml"), dict)

    with pytest.raises(CompilerError):
        require_callable(_adapt_jvp_witness)(123)


def test_proven_graph_autodiff_apis_and_error_branches() -> None:
    """Test grad_proven, jvp_proven, and hvp_proven returning ProvenGraph[AcyclicSortedPhase] and AutodiffFaults."""
    g = _make_square_graph()
    grad_res = grad_proven(g, ["x"], "y")
    assert isinstance(grad_res, Ok) and isinstance(grad_res.value, ProvenGraph)
    _: ProvenGraph[AcyclicSortedPhase] = grad_res.value

    assert isinstance(grad_proven(g, ["x"], "missing_out"), Err)
    assert isinstance(grad_proven(g, ["missing_wrt"], "y"), Err)

    cyc = LogicalGraph(name="cyc")
    cyc.nodes["a"] = LogicalNode(id="a", op_type="Add", inputs=["b", "b"])
    cyc.nodes["b"] = LogicalNode(id="b", op_type="Add", inputs=["a", "a"])
    cyc.outputs = ["b"]
    assert isinstance(_prove_acyclic_ad_graph(cyc, "grad"), Err)
    assert isinstance(grad_proven(cyc, ["a"], "b"), Err)
    with pytest.raises(ValueError, match="Cycle detected"):
        grad(cyc, ["a"], "b")

    g_tan = _make_square_graph()
    g_tan.nodes["dx"] = LogicalNode(id="dx", op_type="Constant", attributes={"value": 1.0}, shape_metadata=())
    jvp_res = jvp_proven(g_tan, ["x"], ["dx"], ["y"])
    assert isinstance(jvp_res, Ok) and isinstance(jvp_res.value, ProvenGraph)
    assert isinstance(jvp_proven(g_tan, ["x"], ["dx", "dx"], ["y"]), Err)
    assert isinstance(jvp_proven(g_tan, ["x"], ["dx"], ["missing"]), Err)
    assert isinstance(jvp_proven(cyc, ["a"], ["b"], ["b"]), Err)
    with pytest.raises(ValueError, match="Cycle detected"):
        jvp(cyc, ["a"], ["b"], ["b"])

    hvp_for = hvp_proven(g_tan, ["x"], ["dx"], ["y"], mode="forward-over-reverse")
    assert isinstance(hvp_for, Ok)
    hvp_rof = hvp_proven(g_tan, ["x"], ["dx"], ["y"], mode="reverse-over-forward")
    assert isinstance(hvp_rof, Ok)
    assert isinstance(hvp_proven(g_tan, ["x"], ["dx"], ["x", "y"], mode="forward-over-reverse"), Err)
    assert isinstance(hvp_proven(g_tan, ["x"], ["dx"], ["x", "y"], mode="reverse-over-forward"), Err)
    assert isinstance(hvp_proven(g_tan, ["x"], ["dx"], ["y"], mode="invalid_mode"), Err)
    with pytest.raises(ValueError, match="Unknown HVP mode"):
        hvp(g_tan, ["x"], ["dx"], ["y"], mode="invalid_mode")

    bad_g = LogicalGraph(name="bad")
    bad_g.nodes["x"] = LogicalNode(id="x", op_type="Input", inputs=[])
    bad_g.nodes["u"] = LogicalNode(id="u", op_type="NoSuchOpForAD", inputs=["x"])
    bad_g.nodes["dx"] = LogicalNode(id="dx", op_type="Constant", attributes={"value": 1.0})
    bad_g.inputs = ["x"]
    bad_g.outputs = ["u"]
    assert isinstance(hvp_proven(bad_g, ["x"], ["dx"], ["u"], mode="forward-over-reverse"), Err)
    with pytest.raises(MissingJVPRuleError):
        hvp(bad_g, ["x"], ["dx"], ["u"], mode="forward-over-reverse")


def test_scalar_tangent_folding_and_custom_cf_fault_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test SCALAR_TANGENT_MONOID constant folding and custom rule fault boundaries.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from tests.testing_utils import require_callable

    g = IRGraph(
        name="fold",
        nodes={
            "z": LogicalNode(id="z", op_type="Constant", attributes={"value": 0.0}),
            "c2": LogicalNode(id="c2", op_type="Constant", attributes={"value": 2.0}),
            "c3": LogicalNode(id="c3", op_type="Constant", attributes={"value": 3.0}),
            "s": LogicalNode(id="s", op_type="Constant", attributes={"value": "text"}),
            "in0": LogicalNode(id="in0", op_type="Input", inputs=[]),
        },
    )

    assert _scalar_tangent_for_node(g, "missing") is None
    assert _scalar_tangent_for_node(g, "in0") is None
    assert _scalar_tangent_for_node(g, "s") is None
    assert _fold_scalar_add_tangents(g, "z", "in0") == "in0"
    assert _fold_scalar_add_tangents(g, "in0", "z") == "in0"
    folded = _fold_scalar_add_tangents(g, "c2", "c3")
    assert folded is not None and g.nodes[folded].attributes["value"] == 5.0
    assert _fold_scalar_add_tangents(g, "in0", "in0") is None
    assert _emit_jvp_binop(g, ast.Add(), "z", "c3", ()) == "c3"

    with pytest.raises(ValueError, match="Unsupported binary operator"):
        _emit_jvp_binop(g, ast.Mod(), "c2", "c3", ())

    with pytest.raises(MissingJVPRuleError):
        require_callable(_invoke_style2_jvp_rule)(
            123, inspect.Signature(), g, LogicalNode(id="n", op_type="Add", inputs=[]), []
        )

    def _bad_sig_jvp(*_unused: OpValue) -> str:
        """Raise inside JVP invocation without graph/node/tangent parameters.

        Args:
            *_unused (OpValue): Unused arguments.

        Returns:
            str: Unreachable.
        """
        return ""

    require_callable(_JVP_REGISTRY.setdefault)("BadSigJvpOp", _bad_sig_jvp)
    try:
        bad_sig_g = LogicalGraph(
            name="bsg",
            nodes={
                "z": g.nodes["z"],
                "bs": LogicalNode(id="bs", op_type="BadSigJvpOp", inputs=["z"]),
            },
            inputs=["z"],
            outputs=["bs"],
        )
        with pytest.raises(MissingJVPRuleError):
            jvp(bad_sig_g, ["z"], ["c2"], ["bs"])
    finally:
        _JVP_REGISTRY.pop("BadSigJvpOp", None)

    monkeypatch.setattr(
        "ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry.get_jvp_from_data", lambda _: None
    )
    bad_jvp_node = LogicalNode(id="n_bad", op_type="UnregisteredJVPXYZ", inputs=["z"])
    with pytest.raises(ValueError, match="Missing JVP rule"):
        _process_jvp_node(g, bad_jvp_node, {"z": "c2"})
    with pytest.raises(ValueError, match="Missing JVP rule"):
        jvp(
            LogicalGraph(
                name="jg",
                nodes={"z": g.nodes["z"], "n_bad": bad_jvp_node},
                inputs=["z"],
                outputs=["n_bad"],
            ),
            ["z"],
            ["c2"],
            ["n_bad"],
        )
    monkeypatch.undo()

    n_ref = LogicalNode(id="nr", op_type="Sin", inputs=["in0"])
    with pytest.raises(CompilerError):
        _resolve_variable_ref("$cotangent", n_ref, cotangent=None, tangents=None)
    with pytest.raises(CompilerError):
        _resolve_variable_ref("$input[bad]", n_ref, cotangent="c", tangents=None)
    with pytest.raises(CompilerError):
        _resolve_variable_ref("$tangent[0]", n_ref, cotangent=None, tangents=None)

    bad_if = LogicalNode(id="if0", op_type="If", inputs=["in0"], attributes={"then_branch": 1, "else_branch": 2})
    with pytest.raises(CompilerError):
        _if_jvp(g, bad_if, ["c2"])

    bad_ckpt = LogicalNode(id="ck0", op_type="Checkpoint", inputs=["in0"], attributes={"subgraph": 123})
    with pytest.raises(CompilerError):
        checkpoint_vjp(g, bad_ckpt, "c2")


def test_grad_invariant_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test invariant boundary narrowing helpers across grad/*.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    with pytest.raises(CompilerError):
        require_variadic_callable(123, "grad.test", "not_callable")
    with pytest.raises(CompilerError):
        require_unflattened_args_kwargs("not_a_pair", "grad.test")
    with pytest.raises(CompilerError):
        _ensure_grad_tensor(pytest)
    with pytest.raises(CompilerError):
        _unpack_pair(123)
    with pytest.raises(CompilerError):
        _as_mul_float(None)
    with pytest.raises(CompilerError):
        _as_div_float(None)
    with pytest.raises(CompilerError):
        _as_mutable_ravel_array(pytest)
    with pytest.raises(CompilerError):
        _as_supports_float(None)

    class _FakeBackend:
        """Fake backend returning non-array string from asarray."""

        def asarray(self, _v: str) -> str:
            """Return invalid string leaf.

            Args:
                _v (str): Input string.

            Returns:
                str: String sentinel.
            """
            return "not_a_shape_or_scalar"

    monkeypatch.setattr("ml_switcheroo_compiler.grad.utils.get_active_backend", lambda: _FakeBackend())
    with pytest.raises(CompilerError):
        as_primal_tree("raw_str")
    monkeypatch.undo()

    assert isinstance(_check_scalar_result(Tensor([1.0, 2.0], TensorConfig((2,), DType.Float32, Device("cpu")))), Err)
    assert isinstance(_check_scalar_result(Tensor(1.0, TensorConfig((), DType.Float32, Device("cpu")))), Ok)


def test_grad_result_apis_and_symbolic_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test Result-returning grad APIs and SymbolicExpressionCompiler Result methods.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from tests.testing_utils import require_callable

    cfg2 = TensorConfig((2,), DType.Float32, Device("cpu"))
    x = Tensor([2.0, 3.0], cfg2)
    v = Tensor([1.0, 1.0], cfg2)
    assert isinstance(jvp_result(lambda t: t * t, (x,), (v,)), Ok)
    assert isinstance(require_callable(jvp_result)(123, (x,), (v,)), Err)

    assert isinstance(vjp_result(lambda t: ops_sum(t * t), x), Ok)
    assert isinstance(require_callable(vjp_result)(123, x), Err)

    assert isinstance(hvp_result(lambda t: ops_sum(t * t), x, v), Ok)
    assert isinstance(require_callable(hvp_result)(123, x, v), Err)

    assert isinstance(eval_shape_result(lambda t: t + t, x), Ok)
    assert isinstance(require_callable(eval_shape_result)(123, x), Err)
    with pytest.raises(CompilerError):
        require_callable(jit)(123)(x)

    pol = get_rematerialization_policy(None)
    with ConfigContext(eager_mode=True):
        assert isinstance(checkpoint_call_result(lambda t: t + t, pol, (x,), {}), Ok)
        assert isinstance(require_callable(checkpoint_call_result)(123, pol, (x,), {}), Err)

    cj = CustomJVPFunction(lambda t: t)
    assert isinstance(_run_custom_jvp_rule_result(cj, (x,), (v,)), Err)
    with pytest.raises(CompilerError):
        _run_custom_jvp_rule(cj, (x,), (v,))
    cj_bad = CustomJVPFunction(lambda t: t)
    require_callable(cj_bad.defjvp)(123)
    assert isinstance(_run_custom_jvp_rule_result(cj_bad, (x,), (v,)), Err)
    assert _to_constant_attr([cj]) == [str(cj)]

    cv = custom_vjp(lambda t: require_variadic_callable(123)(t))
    with ConfigContext(eager_mode=True):
        assert isinstance(cv.call_result(x), Err)

    bad_grad_res = require_callable(_compute_grad_and_value_result)(123, GradOptions(), (x,))
    assert isinstance(bad_grad_res, Err)

    def _bad_vjp_pullback(_f: OpValue, *_a: OpValue, **_k: OpValue) -> tuple[float, int]:
        """Return non-callable pullback sentinel.

        Args:
            _f (OpValue): Function.
            *_a (OpValue): Positional args.
            **_k (OpValue): Keyword args.

        Returns:
            tuple[float, int]: Primal value and invalid non-callable pullback.
        """
        _ = _f, _a, _k
        return (1.0, 999)

    monkeypatch.setattr("ml_switcheroo_compiler.grad.jvp_vjp.vjp", _bad_vjp_pullback)
    err_pullback = _compute_grad_and_value_result(lambda t: t, GradOptions(), (x,))
    assert isinstance(err_pullback, Err) and isinstance(err_pullback.error, InvariantViolationFault)
    monkeypatch.undo()

    comp = SymbolicExpressionCompiler()
    vjp_key = next(iter(comp.load_manifest().vjp_rules.keys()))
    jvp_key = next(iter(comp.load_manifest().jvp_rules.keys()))
    g = IRGraph(
        name="sc",
        nodes={
            "x": LogicalNode(id="x", op_type="Input", inputs=[]),
            "y": LogicalNode(id="y", op_type="Input", inputs=[]),
            "c": LogicalNode(id="c", op_type="Constant", attributes={"value": 1.0}),
        },
    )
    n_op = LogicalNode(id="s", op_type=vjp_key, inputs=["x", "y"])
    assert isinstance(comp.compile_vjp_result(g, vjp_key, n_op, "c"), Ok)
    assert isinstance(comp.compile_vjp_result(g, "UnknownOpXYZ", n_op, "c"), Err)
    assert isinstance(comp.compile_jvp_result(g, jvp_key, n_op, ["c", "c"]), Ok)
    assert isinstance(comp.compile_jvp_result(g, "UnknownOpXYZ", n_op, ["c", "c"]), Err)
