"""Tests for test_binary_math."""

from __future__ import annotations

import typing
from unittest.mock import patch

import pytest
from ml_switcheroo_ir import AttributeValue, LogicalNode

from ml_switcheroo_compiler.core.errors import describe_callable_name
from tests.testing_utils import MockTestStub, adapt_backend_module

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg


def test_binary_math_extra_coverage() -> None:
    """Test function test_binary_math_extra_coverage."""
    import ml_switcheroo_compiler.backends.registry as reg
    from ml_switcheroo_compiler.core.config import config
    from ml_switcheroo_compiler.ops.binary.math import Clip, rem

    class DummyBackend:
        """Test class DummyBackend."""

        def execute_op(self, op: BackendArg, *a: BackendArg, **k: BackendArg) -> BackendArg:
            """Test function execute_op.

            Args:
                op: Test parameter `op`.
                a: Test parameter `a`.
                k: Test parameter `k`.

            Returns:
                BackendArg: Computed output value from `execute_op`.
            """
            return op

    pytest.MonkeyPatch().setattr(reg, "_ACTIVE_BACKEND", DummyBackend(), raising=False)
    type("T", (), {"shape": (2, 2)})()
    type("T", (), {"shape": (2,)})()
    assert Clip().infer_shape() == ()
    config.eager_mode = True
    with pytest.raises(TypeError):
        rem(1, 2)


def test_eager_eval_branches() -> None:
    """Test function test_eager_eval_branches."""
    from ml_switcheroo_compiler.ops.binary.math import (
        ArrayEquiv,
        Betainc,
        Diff,
        Digitize,
        Poly,
        Polyadd,
        Polyder,
        Polydiv,
        Polyfit,
        Polyint,
        Polymul,
        Polysub,
        Polyval,
        Roots,
    )

    ops_and_names: list[tuple[str, str]] = [
        (Diff().op_name, describe_callable_name(Diff)),
        (Digitize().op_name, describe_callable_name(Digitize)),
        (ArrayEquiv().op_name, describe_callable_name(ArrayEquiv)),
        (Betainc().op_name, describe_callable_name(Betainc)),
        (Polyadd().op_name, describe_callable_name(Polyadd)),
        (Polysub().op_name, describe_callable_name(Polysub)),
        (Polymul().op_name, describe_callable_name(Polymul)),
        (Polydiv().op_name, describe_callable_name(Polydiv)),
        (Polyval().op_name, describe_callable_name(Polyval)),
        (Poly().op_name, describe_callable_name(Poly)),
        (Polyder().op_name, describe_callable_name(Polyder)),
        (Polyfit().op_name, describe_callable_name(Polyfit)),
        (Polyint().op_name, describe_callable_name(Polyint)),
        (Roots().op_name, describe_callable_name(Roots)),
    ]
    for op_name, expected in ops_and_names:
        assert str(op_name) == expected


def test_binary_math_shapes_again() -> None:
    """Test function test_binary_math_shapes_again."""
    from ml_switcheroo_compiler.ops.binary.math import ArrayEquiv, Betainc, Clip, Diff, Digitize, clip

    class DummyTensor(MockTestStub):
        """Test class DummyTensor."""

        shape = (1,)
        attributes: dict[str, AttributeValue] = {}
        shape_metadata = (1,)

    assert Diff().infer_shape() == ()
    assert Digitize().infer_shape(DummyTensor()) == (1,)
    assert Digitize().infer_shape() == ()
    assert ArrayEquiv().infer_shape() == ()
    assert Betainc().infer_shape(DummyTensor(), DummyTensor(), DummyTensor()) == (1,)
    assert Clip().infer_shape(DummyTensor()) == (1,)
    from ml_switcheroo_compiler.core.config import config

    config.eager_mode = True
    with patch("ml_switcheroo_compiler.backends.registry.get_active_backend") as m:
        m.return_value.execute_op.return_value = "Clip"
        assert clip(DummyTensor()) == "Clip"
    config.eager_mode = False
    import ml_switcheroo_compiler.tracing.state as state

    class DummyGraph:
        """Test class DummyGraph."""

        def __init__(self) -> None:
            """Test function __init__."""
            self.nodes: dict[str, LogicalNode] = {}

        def add_node(self, node: BackendArg) -> None:
            """Test function add_node.

            Args:
                node: Test parameter `node`.
            """
            pass

    state.global_tracing_state.is_tracing = True
    pytest.MonkeyPatch().setattr(state.global_tracing_state, "active_graph", DummyGraph(), raising=False)
    pytest.MonkeyPatch().setattr(
        state.global_tracing_state,
        "add_node",
        adapt_backend_module(state.global_tracing_state.active_graph).require_symbol("add_node"),
        raising=False,
    )
    with patch("ml_switcheroo_compiler.ops.base.LogicalNode", return_value="node_str", create=True):
        pass
        pass
    config.eager_mode = True
