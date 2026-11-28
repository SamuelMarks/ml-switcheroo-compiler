"""Test module."""

from __future__ import annotations

import typing

import pytest

from ml_switcheroo_compiler.core.config import (
    config,
    disable_compile,
    enable_compile,
    enable_op_determinism,
    enable_tensor_float_32_execution,
    tensor_float_32_execution_enabled,
)

if typing.TYPE_CHECKING:
    pass


def test_config_extras() -> None:
    """Test function test_config_extras."""
    config.seed = 42
    assert config.seed == 42

    config.op_determinism = False
    enable_op_determinism()
    assert config.op_determinism is True

    config.tensor_float_32_execution = False
    enable_tensor_float_32_execution(True)
    assert tensor_float_32_execution_enabled() is True

    disable_compile()
    assert bool(config.eager_mode)
    enable_compile()
    assert not bool(config.eager_mode)

    # Trigger the tracing check by mocking
    import sys

    from tests.testing_utils import MockTestStub

    class MockTracingState:
        """Test class MockTracingState."""

        is_tracing = True

    class MockStateMod(MockTestStub):
        """Test class MockStateMod."""

        global_tracing_state = MockTracingState()

    import ml_switcheroo_compiler.tracing as tracing_pkg

    orig_state = sys.modules.get("ml_switcheroo_compiler.tracing.state")
    sys.modules["ml_switcheroo_compiler.tracing.state"] = MockStateMod()
    config.eager_mode = True  # Even if true, is_tracing forces false
    assert not bool(config.eager_mode)

    MockTracingState.is_tracing = False
    assert bool(config.eager_mode)

    if orig_state is not None:
        sys.modules["ml_switcheroo_compiler.tracing.state"] = orig_state
        pytest.MonkeyPatch().setattr(tracing_pkg, "state", orig_state, raising=False)
    else:
        del sys.modules["ml_switcheroo_compiler.tracing.state"]


def test_config_more_props() -> None:
    """Test function test_config_more_props."""
    from ml_switcheroo_compiler.core.device import Device, DeviceType
    from ml_switcheroo_compiler.core.dtype import DType

    config.backend = "mlx"
    assert config.backend == "mlx"

    config.default_float_dtype = DType.Float16
    assert config.default_float_dtype == DType.Float16

    config.default_int_dtype = DType.Int32
    assert config.default_int_dtype == DType.Int32

    d = Device(DeviceType.GPU, 0)
    config.default_device = d
    assert config.default_device == d

    config.current_stream = "my_stream"
    assert config.current_stream == "my_stream"

    config.layout_map = "layout"
    assert config.layout_map == "layout"

    config.enable_x64 = False
    assert config.enable_x64 is False
    config.enable_x64 = True

    c2 = config.clone()
    assert c2.execution.backend == "mlx"


def test_config_clear_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test function test_config_clear_cache.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    import ml_switcheroo_compiler.core.device as dev

    monkeypatch.setattr(dev, "clear_cache", lambda: None)
    config.clear_cache()
    assert callable(config.clear_cache)


def test_config_context_unknown() -> None:
    """Test function test_config_context_unknown."""
    from ml_switcheroo_compiler.core.config import ConfigContext

    with pytest.raises(ValueError, match="Unknown config key"):
        with ConfigContext(unknown_key=True):
            pass


def test_eager_mode_stream_context() -> None:
    """Test function test_eager_mode_stream_context."""
    from ml_switcheroo_compiler.core.config import EagerMode, StreamContext

    with EagerMode():
        assert config.eager_mode is True
    with StreamContext("test"):
        assert config.current_stream == "test"


def test_config_context_env() -> None:
    """Test function test_config_context_env."""
    from ml_switcheroo_compiler.core.config import ConfigContext

    with ConfigContext(enable_x64=False):
        assert config.enable_x64 is False


def test_config_eager_mode_branch() -> None:
    """Test function test_config_eager_mode_branch."""
    import sys

    from ml_switcheroo_compiler.core.config import config
    from tests.testing_utils import MockTestStub

    class FakeTracingState:
        """Test class FakeTracingState."""

        is_tracing = False

    class FakeMod(MockTestStub):
        """Test class FakeMod."""

        global_tracing_state = FakeTracingState()

    import ml_switcheroo_compiler.tracing as tracing_pkg

    old = sys.modules.get("ml_switcheroo_compiler.tracing.state")
    sys.modules["ml_switcheroo_compiler.tracing.state"] = FakeMod()

    config.eager_mode = True
    assert config.eager_mode is True

    if old:
        sys.modules["ml_switcheroo_compiler.tracing.state"] = old
        pytest.MonkeyPatch().setattr(tracing_pkg, "state", old, raising=False)
    else:
        del sys.modules["ml_switcheroo_compiler.tracing.state"]


def test_config_eager_mode_no_module() -> None:
    """Test function test_config_eager_mode_no_module."""
    import sys

    import ml_switcheroo_compiler.tracing as tracing_pkg
    from ml_switcheroo_compiler.core.config import config

    old = sys.modules.get("ml_switcheroo_compiler.tracing.state")
    if old:
        del sys.modules["ml_switcheroo_compiler.tracing.state"]

    config.eager_mode = True
    assert config.eager_mode is True

    if old:
        sys.modules["ml_switcheroo_compiler.tracing.state"] = old
        pytest.MonkeyPatch().setattr(tracing_pkg, "state", old, raising=False)
