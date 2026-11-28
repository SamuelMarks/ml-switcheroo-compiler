"""Tests for test_device."""

from __future__ import annotations

import typing
from unittest.mock import patch

import pytest
from pytest_mock import MockerFixture

from ml_switcheroo_compiler.ops.device import (
    DeviceContextOp,
    DeviceTransferOp,
    device_transfer,
    get_peak_memory,
    synchronize,
)
from tests.testing_utils import MockTensorStub, MockTestStub

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg


def test_device() -> None:
    """Test function test_device."""

    class DummyBackend1:
        """Test class DummyBackend1."""

        pass

    class DummyBackend2:
        """Test class DummyBackend2."""

        def eval(self, *a: BackendArg) -> None:
            """Test function eval.

            Args:
                a: Test parameter `a`.
            """
            self.eval_called = True

        def synchronize(self) -> None:
            """Test function synchronize."""
            self.sync_called = True

        def get_peak_memory(self) -> BackendArg:
            """Test function get_peak_memory.

            Returns:
                BackendArg: Computed output value from `get_peak_memory`.
            """
            return 100

    class DummyArg(MockTestStub):
        """Test class DummyArg."""

        data = "data"

    arg = DummyArg()

    with patch("ml_switcheroo_compiler.ops.device.get_active_backend", return_value=DummyBackend1(), create=True):
        pass  # Doesn't work, imported inside function

    import ml_switcheroo_compiler.ops.device as device_ops

    with patch("ml_switcheroo_compiler.backends.registry.get_active_backend", return_value=DummyBackend1()):
        device_ops.eval(arg)
        synchronize()
        assert get_peak_memory() == 0

    b2 = DummyBackend2()
    with patch("ml_switcheroo_compiler.backends.registry.get_active_backend", return_value=b2):
        device_ops.eval(arg)
        assert b2.eval_called
        synchronize()
        assert b2.sync_called
        assert get_peak_memory() == 100

    class DummyTensor(MockTensorStub):
        """Test class DummyTensor."""

        def __init__(self) -> None:
            """Initialize stub attributes."""
            super().__init__()
            self.shape = (1,)
            self.dtype = type("D", (), {"value": "float32"})()

    t = DummyTensor()
    assert DeviceContextOp().infer_shape(t) == (1,)
    assert DeviceTransferOp().infer_shape(t) == (1,)

    with patch("ml_switcheroo_compiler.ops.device._emit_shape_node", return_value="emitted"):
        assert device_transfer(t, "cpu") == "emitted"


def test_device_clear_cache_fallback(mocker: MockerFixture) -> None:
    """Test function test_device_clear_cache_fallback.

    Args:
        mocker: Test parameter `mocker`.
    """
    with pytest.raises(RuntimeError, match="Failed"):
        from ml_switcheroo_compiler.core.device import clear_cache

        mocker.patch(
            "ml_switcheroo_compiler.backends.registry.get_active_backend",
            side_effect=RuntimeError("Failed"),
        )
        clear_cache()
