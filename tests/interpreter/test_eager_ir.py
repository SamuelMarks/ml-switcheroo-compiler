"""Tests for routing eager operations through Tier-1 ``ml-switcheroo-ir`` proven graphs."""

from __future__ import annotations

import pytest
from ml_switcheroo_ir import ProvenGraph

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.numpy.generator import NumpyGenerator
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerError
from ml_switcheroo_compiler.core.shape import IRAttrValue, OpValue, is_backend_buffer
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter import (
    build_eager_proven_graph,
    eager_ir_audit_scope,
    evaluate_eager_op_ir,
    evaluate_eager_submodule_ir,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
    record_eager_proven_graph,
    reset_eager_ir_telemetry,
)
from ml_switcheroo_compiler.interpreter.eager_ir import (
    _IN_EAGER_IR_EVAL,
    _call_backend_execute_op,
    _is_direct_typeclass_eligible,
    _is_eval_compatible_value,
    _is_exact_primitive_attr,
    _PartitionedEagerCall,
    _try_mint_single_op_proven,
)
from ml_switcheroo_compiler.ops import add
from ml_switcheroo_compiler.ops.dispatcher import dispatch_submodule_op, execute_eager_backend_op
from ml_switcheroo_compiler.ops.linalg.matmul import matmul
from ml_switcheroo_compiler.ops.nn.activations import softmax
from ml_switcheroo_compiler.ops.shape.api import reshape
from ml_switcheroo_compiler.ops.shape.splitting import split


class _DummyNoExecuteBackend:
    """Test double lacking an ``execute_op`` method."""


class _DummyRelayBackend:
    """Test double recording ``execute_op`` calls and returning a configurable payload."""

    def __init__(self, result: OpValue, reentrant_op: str | None = None) -> None:
        """Initialize the dummy relay backend.

        Args:
            result (OpValue): Payload returned by ``execute_op``.
            reentrant_op (str | None): Optional nested op name to trigger inside ``execute_op``.
        """
        self.result: OpValue = result
        self.reentrant_op: str | None = reentrant_op
        self.calls: list[tuple[str, tuple[OpValue, ...], dict[str, OpValue]]] = []

    def execute_op(self, op_type: str, /, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Record the operation call and optionally trigger a re-entrant eager IR call.

        Args:
            op_type (str): Operation name.
            *args (OpValue): Positional operands.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Configured return payload.
        """
        self.calls.append((op_type, args, dict(kwargs)))
        if self.reentrant_op is not None and op_type != self.reentrant_op:
            evaluate_eager_op_ir(self.reentrant_op, args, kwargs, backend=self)
        return self.result


class _BareBaseGenerator(BaseGenerator):
    """Minimal ``BaseGenerator`` subclass with no ``CoreEagerTypeclass`` dictionary."""


class _SubmoduleCallableHolder:
    """Callable wrapper returning a configured value for submodule relay tests."""

    def __init__(self, result: OpValue, reentrant: bool = False) -> None:
        """Initialize the callable holder.

        Args:
            result (OpValue): Result returned when invoked.
            reentrant (bool): Whether to invoke ``evaluate_eager_submodule_ir`` recursively.
        """
        self.result: OpValue = result
        self.reentrant: bool = reentrant
        self.calls: list[tuple[tuple[OpValue, ...], dict[str, OpValue]]] = []

    def __call__(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Record call arguments and return the configured result.

        Args:
            *args (OpValue): Positional operands.
            **kwargs (OpValue): Keyword attributes.

        Returns:
            OpValue: Configured payload.
        """
        self.calls.append((args, dict(kwargs)))
        if self.reentrant and len(self.calls) == 1:
            return evaluate_eager_submodule_ir("linalg", "nested_helper", args, kwargs, self)
        return self.result


def test_eager_ir_telemetry_and_audit_scope() -> None:
    """Verify ``eager_ir_audit_scope``, ring buffer bounding, zero limit, and telemetry reset."""
    proven_a, _, _ = build_eager_proven_graph("Add", (1.0, 2.0))
    proven_b, _, _ = build_eager_proven_graph("Mul", (3.0, 4.0))
    proven_c, _, _ = build_eager_proven_graph("Sub", (5.0, 6.0))

    reset_eager_ir_telemetry()
    assert get_eager_ir_step_count() == 0
    assert get_eager_ir_proven_graphs() == ()

    with eager_ir_audit_scope(max_history=2):
        record_eager_proven_graph(proven_a)
        record_eager_proven_graph(proven_b)
        record_eager_proven_graph(proven_c)
        assert get_eager_ir_step_count() == 3
        hist = get_eager_ir_proven_graphs()
        assert len(hist) == 2
        assert hist[0].ordered_nodes[0].op_type == "Mul"
        assert hist[1].ordered_nodes[0].op_type == "Sub"

    assert get_eager_ir_step_count() == 0
    assert get_eager_ir_proven_graphs() == ()

    with eager_ir_audit_scope(max_history=0):
        record_eager_proven_graph(proven_a)
        assert get_eager_ir_step_count() == 1
        assert get_eager_ir_proven_graphs() == ()


def test_eager_ir_value_predicates_and_partitioning() -> None:
    """Verify eval-compatibility, primitive attribute predicates, and tensor/scalar partitioning."""
    assert _is_eval_compatible_value(None) is True
    assert _is_eval_compatible_value(3) is True
    assert _is_eval_compatible_value([1, (2.0, "x")]) is True
    assert _is_eval_compatible_value(b"raw") is False
    assert _is_eval_compatible_value([1, b"raw"]) is False

    assert _is_exact_primitive_attr(None) is True
    assert _is_exact_primitive_attr((1, "a", True)) is True
    assert _is_exact_primitive_attr(complex(1.0, 2.0)) is False
    assert _is_exact_primitive_attr([1, complex(1.0, 2.0)]) is False

    config.backend = "numpy"
    arr = NumpyGenerator.array([1.0, 2.0])
    t = Tensor(arr, TensorConfig((2,), DType.Float32, None))

    proven, inputs_map, part = build_eager_proven_graph(
        "CustomTensorKwargOp",
        (t, b"opaque"),
        {"weight": t, "exact": 2, "complex_attr": complex(1.0, 2.0)},
    )
    assert isinstance(proven, ProvenGraph)
    assert part.all_pos_as_inputs is False
    assert part.all_kwargs_exact_attrs is False
    assert "in_0" in inputs_map
    assert "in_1" in inputs_map
    assert part.attributes["arg_1"] == b"opaque"
    assert part.attributes["weight"] == "in_1"
    assert part.attributes["exact"] == 2
    assert isinstance(part.attributes["complex_attr"], str)


def test_build_eager_proven_graph_three_tiers_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 3-tier schema minting (canonical, tensor-only pos, custom fallback) and error boundary.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    config.backend = "numpy"
    x = NumpyGenerator.array([[[[1.0]]]])

    # Tier 1: canonical ONNX Add
    proven_add, _, _ = build_eager_proven_graph("Add", (x, x))
    assert proven_add.ordered_nodes[0].op_type == "Add"
    assert proven_add.ordered_nodes[0].domain == "ai.onnx"

    # Tier 2: ConvTranspose with scalar/string trailing positional args moved to attributes
    proven_ct, _, part_ct = build_eager_proven_graph("ConvTranspose", (x, x, 1, "VALID"))
    assert proven_ct.ordered_nodes[0].op_type == "ConvTranspose"
    assert len(part_ct.node_inputs) == 2
    assert part_ct.attributes["arg_2"] == 1
    assert part_ct.attributes["arg_3"] == "VALID"

    # Tier 3: Too many tensor inputs for canonical ONNX schema -> ai.custom eager.<op>
    proven_add_extra, _, _ = build_eager_proven_graph("Add", (x, x, x, x))
    assert proven_add_extra.ordered_nodes[0].domain == "ai.custom"
    assert proven_add_extra.ordered_nodes[0].op_type == "eager.Add"

    # Tier 3 with pre-prefixed op name
    proven_prefixed, _, _ = build_eager_proven_graph("eager.CustomStep", (x,))
    assert proven_prefixed.ordered_nodes[0].domain == "ai.custom"
    assert proven_prefixed.ordered_nodes[0].op_type == "eager.CustomStep"

    # Self-cycle in _try_mint_single_op_proven triggers prove_acyclic_sorted -> Err
    cyclic_part = _PartitionedEagerCall(
        graph_inputs=[],
        node_inputs=["op_0"],
        inputs_map={},
        attributes={},
        all_pos_as_inputs=True,
        all_kwargs_exact_attrs=True,
    )
    assert _try_mint_single_op_proven("Add", "ai.onnx", cyclic_part) is None

    # All three tiers failing raises typed CompilerError
    import ml_switcheroo_compiler.interpreter.eager_ir as eager_ir_mod

    monkeypatch.setattr(eager_ir_mod, "_try_mint_single_op_proven", lambda _op, _dom, _part: None)
    with pytest.raises(CompilerError):
        build_eager_proven_graph("Add", (1.0, 2.0))


def test_direct_typeclass_eligibility_and_error_guards() -> None:
    """Verify every branch of ``_is_direct_typeclass_eligible`` and ``_call_backend_execute_op``."""
    with pytest.raises(CompilerError):
        _call_backend_execute_op(_DummyNoExecuteBackend(), "Add", (1.0, 2.0), {})

    config.backend = "numpy"
    a = NumpyGenerator.array([1.0, 2.0])
    b = NumpyGenerator.array([3.0, 4.0])
    t = Tensor(a, TensorConfig((2,), DType.Float32, None))

    # Eligible binary (Add) and unary (Abs)
    p_add, _, part_add = build_eager_proven_graph("Add", (a, b))
    assert _is_direct_typeclass_eligible(p_add, (a, b), part_add, NumpyGenerator) is True
    p_abs, _, part_abs = build_eager_proven_graph("Abs", (a,))
    assert _is_direct_typeclass_eligible(p_abs, (a,), part_abs, NumpyGenerator) is True

    # Incompatible arg (Tensor)
    p_tensor, _, part_tensor = build_eager_proven_graph("Add", (t, t))
    assert _is_direct_typeclass_eligible(p_tensor, (t, t), part_tensor, NumpyGenerator) is False

    # Instance backend (not a BaseGenerator subclass)
    assert _is_direct_typeclass_eligible(p_add, (a, b), part_add, _DummyRelayBackend(0)) is False

    # BaseGenerator subclass without CoreEagerTypeclass dict
    assert _is_direct_typeclass_eligible(p_add, (a, b), part_add, _BareBaseGenerator) is False

    # Non-typeclass op (Relu)
    p_relu, _, part_relu = build_eager_proven_graph("Relu", (a,))
    assert _is_direct_typeclass_eligible(p_relu, (a,), part_relu, NumpyGenerator) is False

    # Typeclass op with attributes (e.g. Neg is typeclass-dispatched in evaluator, not in direct unary/binary set)
    p_neg, _, part_neg = build_eager_proven_graph("Neg", (a,))
    assert _is_direct_typeclass_eligible(p_neg, (a,), part_neg, NumpyGenerator) is False

    # Direct op with extra attr falls back to relay
    p_add_attr, _, part_add_attr = build_eager_proven_graph("Add", (a, b), {"extra": 1})
    assert _is_direct_typeclass_eligible(p_add_attr, (a, b), part_add_attr, NumpyGenerator) is False


def test_evaluate_eager_op_ir_paths_and_reentry() -> None:
    """Verify direct typeclass, special graph op, relay (eval & bytes), default backend, and re-entry guard."""
    config.backend = "numpy"
    a = NumpyGenerator.array([1.0, 2.0])
    b = NumpyGenerator.array([3.0, 4.0])

    with eager_ir_audit_scope():
        # Default backend (None) + direct typeclass Add
        res_add = evaluate_eager_op_ir("Add", (a, b))
        assert is_backend_buffer(res_add)
        assert res_add.tolist() == [4.0, 6.0]
        assert get_eager_ir_step_count() == 1

        # Special graph op (Constant) routed after proving & recording
        relay_const = _DummyRelayBackend(42)
        assert evaluate_eager_op_ir("Constant", (), {"value": 42}, backend=relay_const) == 42
        assert get_eager_ir_step_count() == 2

        # Relay with eval-compatible output and re-entrant nested call (guard prevents double-counting)
        relay_eval = _DummyRelayBackend(7, reentrant_op="Mul")
        assert evaluate_eager_op_ir("Relu", (a,), backend=relay_eval) == 7
        assert get_eager_ir_step_count() == 3
        assert [c[0] for c in relay_eval.calls] == ["Relu", "Mul"]

        # Relay with non-eval-compatible output (bytes)
        relay_bytes = _DummyRelayBackend(b"opaque-bytes")
        assert evaluate_eager_op_ir("CustomBytesOp", (a,), backend=relay_bytes) == b"opaque-bytes"
        assert get_eager_ir_step_count() == 4
        assert _IN_EAGER_IR_EVAL.get() is False


def test_evaluate_eager_submodule_ir_paths_and_reentry() -> None:
    """Verify ``evaluate_eager_submodule_ir`` for eval-compatible, opaque, and re-entrant invocations."""
    with eager_ir_audit_scope():
        holder_eval = _SubmoduleCallableHolder(99, reentrant=True)
        res = evaluate_eager_submodule_ir("linalg", "norm", (1.0,), {"ord": 2}, holder_eval)
        assert res == 99
        assert len(holder_eval.calls) == 2
        assert get_eager_ir_step_count() == 1

        holder_bytes = _SubmoduleCallableHolder(b"sub-bytes", reentrant=False)
        res_b = evaluate_eager_submodule_ir("linalg", "opaque", (1.0,), {}, holder_bytes)
        assert res_b == b"sub-bytes"
        assert get_eager_ir_step_count() == 2


def test_real_ops_lower_through_eager_ir() -> None:
    """Verify end-to-end eager ops lower through ``ProvenGraph[AcyclicAndSchemaPhase]`` and increment telemetry."""
    prev_eager = config.eager_mode
    prev_backend = config.backend
    config.eager_mode = True
    config.backend = "numpy"
    try:
        x = Tensor(NumpyGenerator.array([[1.0, 2.0], [3.0, 4.0]]), TensorConfig((2, 2), DType.Float32, None))
        y = Tensor(NumpyGenerator.array([[5.0, 6.0], [7.0, 8.0]]), TensorConfig((2, 2), DType.Float32, None))

        with eager_ir_audit_scope(max_history=32):
            _ = add(x, y)
            _ = matmul(x, y)
            _ = softmax(x, axis=-1)
            _ = reshape(x, (4,))
            _ = split(x, 2, axis=0)
            kw_op: dict[str, OpValue] = {"op_type": "sum"}
            dummy = _DummyRelayBackend(1)
            assert execute_eager_backend_op(dummy, "NcclAllReduce", 1, **kw_op) == 1

            sub_kw: dict[str, IRAttrValue] = {}
            _ = dispatch_submodule_op("linalg", "det", (x.data,), sub_kw)

            count = get_eager_ir_step_count()
            graphs = get_eager_ir_proven_graphs()
            assert count >= 7
            assert len(graphs) >= 7
            for g in graphs:
                assert isinstance(g, ProvenGraph)
                assert g.graph.name == "EagerStep"
                assert len(g.ordered_nodes) == 1
    finally:
        config.eager_mode = prev_eager
        config.backend = prev_backend
