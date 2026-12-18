"""Profiler synthetic backend module installers for isolated test environments."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from ml_switcheroo_compiler.backends.eager_registry import BackendArg, BackendOperand, require_callable
from tests.fixtures.backend_stubs import (
    _MockJaxArray,
    _MockNNLinear,
    _MockNNModule,
    _MockTorchDevice,
    _MockTorchTensor,
)


class ExportedProgramStub:
    """Typed ``torch.export.ExportedProgram`` test double exposing ``module()``."""

    def __init__(self, exported_fn: BackendArg) -> None:
        """Initialize exported program wrapper around ``exported_fn``.

        Args:
            exported_fn (BackendArg): Executable callable returned by ``module()``.
        """
        self._exported_fn: BackendArg = exported_fn

    def module(self) -> BackendArg:
        """Return the wrapped executable graph callable.

        Returns:
            BackendArg: Wrapped executable callable.
        """
        return self._exported_fn


class LegacyJitTraceStub:
    """Typed legacy ``torch.jit`` test double implementing ``trace`` for fallback verification."""

    def __init__(self, traced_fn: BackendArg = None, should_fail: bool = False) -> None:
        """Initialize legacy TorchScript trace stub behavior.

        Args:
            traced_fn (BackendArg): Callable returned when ``should_fail`` is ``False``.
            should_fail (bool): Whether ``trace`` should raise ``RuntimeError``.
        """
        self._traced_fn: BackendArg = traced_fn
        self._should_fail: bool = should_fail
        self.call_count: int = 0

    def trace(
        self,
        func: BackendOperand,
        example_inputs: Sequence[BackendArg],
    ) -> BackendArg:
        """Simulate legacy ``torch.jit.trace`` execution or failure.

        Args:
            func (BackendOperand): Module or callable being traced.
            example_inputs (Sequence[BackendArg]): Example positional tensor inputs.

        Returns:
            BackendArg: Configured traced callable or ``func``.

        Raises:
            RuntimeError: If ``self._should_fail`` is ``True``.
        """
        self.call_count += 1
        _ = example_inputs
        if self._should_fail:
            raise RuntimeError("trace fail")
        if self._traced_fn is not None:
            return self._traced_fn
        return require_callable(func)


def _install_torch_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install NumPy-backed mock torch module when torch is not installed.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest MonkeyPatch instance.
    """
    import sys
    from unittest.mock import MagicMock

    import ml_switcheroo_compiler.backends.pytorch.eager as pt_eager
    import ml_switcheroo_compiler.backends.pytorch.profiler as pt_prof
    import ml_switcheroo_compiler.backends.pytorch.types as pt_types

    mock_torch = MagicMock()
    mock_torch.Tensor = _MockTorchTensor
    mock_torch.device = _MockTorchDevice
    mock_torch.float32 = np.float32
    mock_torch.tensor.side_effect = lambda v, dtype=np.float32, device=None: np.asarray(v, dtype=np.float32).view(
        _MockTorchTensor
    )
    mock_torch.as_tensor.side_effect = lambda v, dtype=None, device=None: np.asarray(v, dtype=np.float32).view(
        _MockTorchTensor
    )
    mock_torch.from_numpy.side_effect = lambda v: np.asarray(v).view(_MockTorchTensor)
    mock_torch.zeros.side_effect = lambda *s, **kw: np.zeros(
        s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s, dtype=np.float32
    ).view(_MockTorchTensor)
    mock_torch.ones.side_effect = lambda *s, **kw: np.ones(
        s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s, dtype=np.float32
    ).view(_MockTorchTensor)
    mock_torch.zeros_like.side_effect = lambda x, **kw: np.zeros_like(np.asarray(x)).view(_MockTorchTensor)
    mock_torch.empty_like.side_effect = lambda x, **kw: np.empty_like(np.asarray(x)).view(_MockTorchTensor)
    mock_torch.add.side_effect = lambda a, b: np.add(np.asarray(a), np.asarray(b)).view(_MockTorchTensor)
    mock_torch.sub.side_effect = lambda a, b: np.subtract(np.asarray(a), np.asarray(b)).view(_MockTorchTensor)
    mock_torch.mul.side_effect = lambda a, b: np.multiply(np.asarray(a), np.asarray(b)).view(_MockTorchTensor)
    mock_torch.matmul.side_effect = lambda a, b: np.matmul(np.asarray(a), np.asarray(b)).view(_MockTorchTensor)
    mock_torch.relu.side_effect = lambda x: np.maximum(np.asarray(x), 0.0).view(_MockTorchTensor)
    mock_torch.exp.side_effect = lambda x: np.exp(np.asarray(x)).view(_MockTorchTensor)
    mock_torch.sin.side_effect = lambda x: np.sin(np.asarray(x)).view(_MockTorchTensor)
    mock_torch.sum.side_effect = lambda x, dim=None, keepdim=False: np.asarray(
        np.sum(np.asarray(x), axis=dim, keepdims=keepdim)
    ).view(_MockTorchTensor)
    mock_torch.stack.side_effect = lambda xs, dim=0: np.stack([np.asarray(t) for t in xs], axis=dim).view(
        _MockTorchTensor
    )
    mock_torch.chunk.side_effect = lambda x, chunks, dim=0: [
        t.view(_MockTorchTensor) for t in np.array_split(np.asarray(x), max(1, int(chunks)), axis=dim)
    ]
    mock_torch.nn.Module = _MockNNModule
    mock_torch.nn.Linear = _MockNNLinear
    mock_torch.nn.Parameter.side_effect = lambda x, **kw: np.asarray(x, dtype=np.float32).view(_MockTorchTensor)
    mock_torch.nn.functional.relu.side_effect = lambda x: np.maximum(np.asarray(x), 0.0).view(_MockTorchTensor)
    mock_torch.nn.functional.linear.side_effect = lambda x, w, b=None: (
        np.matmul(np.asarray(x), np.swapaxes(np.asarray(w), -1, -2)) + (np.asarray(b) if b is not None else 0.0)
    ).view(_MockTorchTensor)
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    mock_torch.mps.is_available.return_value = False
    mock_torch.compile.side_effect = lambda m, *a, **kw: m
    mock_torch.export.export.side_effect = lambda m, *a, **kw: ExportedProgramStub(m)
    mock_torch.jit = MagicMock(spec=[])
    mock_torch.distributed.is_available.return_value = False
    mock_torch.distributed.is_initialized.return_value = False
    for mod_name, mod_obj in (
        ("torch", mock_torch),
        ("torch.nn", mock_torch.nn),
        ("torch.nn.functional", mock_torch.nn.functional),
        ("torch.export", mock_torch.export),
        ("torch.jit", mock_torch.jit),
        ("torch.distributed", mock_torch.distributed),
        ("torch.fft", mock_torch.fft),
        ("torch.linalg", mock_torch.linalg),
        ("torch.special", mock_torch.special),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    for target_mod in (pt_prof, pt_eager, pt_types):
        monkeypatch.setattr(target_mod, "torch", mock_torch)
    monkeypatch.setattr(pt_eager, "F", mock_torch.nn.functional)


def _install_jax_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install NumPy-backed mock jax module when jax is not installed.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest MonkeyPatch instance.
    """
    import sys
    from unittest.mock import MagicMock

    import ml_switcheroo_compiler.backends.jax.eager as jax_eager
    import ml_switcheroo_compiler.backends.jax.profiler as jax_prof
    import ml_switcheroo_compiler.backends.jax.types as jax_types

    mock_jnp = MagicMock()
    mock_jnp.ndarray = _MockJaxArray
    mock_jnp.float32 = np.float32
    mock_jnp.asarray.side_effect = lambda v, dtype=None: np.asarray(v, dtype=np.float32).view(_MockJaxArray)
    mock_jnp.array.side_effect = lambda v, dtype=None: np.array(v, dtype=np.float32).view(_MockJaxArray)
    mock_jnp.zeros.side_effect = lambda s, dtype=None: np.zeros(s, dtype=np.float32).view(_MockJaxArray)
    mock_jnp.ones.side_effect = lambda s, dtype=None: np.ones(s, dtype=np.float32).view(_MockJaxArray)
    mock_jnp.zeros_like.side_effect = lambda x, dtype=None: np.zeros_like(np.asarray(x)).view(_MockJaxArray)
    mock_jnp.add.side_effect = lambda a, b: np.add(np.asarray(a), np.asarray(b)).view(_MockJaxArray)
    mock_jnp.subtract.side_effect = lambda a, b: np.subtract(np.asarray(a), np.asarray(b)).view(_MockJaxArray)
    mock_jnp.multiply.side_effect = lambda a, b: np.multiply(np.asarray(a), np.asarray(b)).view(_MockJaxArray)
    mock_jnp.matmul.side_effect = lambda a, b: np.matmul(np.asarray(a), np.asarray(b)).view(_MockJaxArray)
    mock_jnp.dot.side_effect = lambda a, b: np.dot(np.asarray(a), np.asarray(b)).view(_MockJaxArray)
    mock_jnp.maximum.side_effect = lambda a, b: np.maximum(np.asarray(a), np.asarray(b)).view(_MockJaxArray)
    mock_jnp.exp.side_effect = lambda x: np.exp(np.asarray(x)).view(_MockJaxArray)
    mock_jnp.sin.side_effect = lambda x: np.sin(np.asarray(x)).view(_MockJaxArray)
    mock_jnp.sum.side_effect = lambda x, axis=None, keepdims=False: np.asarray(
        np.sum(np.asarray(x), axis=axis, keepdims=keepdims)
    ).view(_MockJaxArray)

    mock_jax = MagicMock()
    mock_jax.Array = _MockJaxArray
    mock_jax.numpy = mock_jnp
    mock_jax.nn.relu.side_effect = lambda x: np.maximum(np.asarray(x), 0.0).view(_MockJaxArray)
    mock_jax.jit.side_effect = lambda fn, *a, **kw: fn
    mock_jax.default_backend.return_value = "cpu"
    mock_jax.devices.return_value = []
    mock_jax.local_devices.return_value = []
    mock_jax.tree_util.tree_leaves.side_effect = lambda x: (
        list(x.values()) if isinstance(x, dict) else (list(x) if isinstance(x, (list, tuple)) else [x])
    )
    for mod_name, mod_obj in (
        ("jax", mock_jax),
        ("jax.numpy", mock_jnp),
        ("jax.lax", mock_jax.lax),
        ("jax.nn", mock_jax.nn),
        ("jax.ops", mock_jax.ops),
        ("jax.scipy", mock_jax.scipy),
        ("jax.scipy.special", mock_jax.scipy.special),
        ("jax.scipy.signal", mock_jax.scipy.signal),
        ("jax.scipy.stats", mock_jax.scipy.stats),
        ("jax.scipy.linalg", mock_jax.scipy.linalg),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    for target_mod in (jax_prof, jax_eager):
        monkeypatch.setattr(target_mod, "jax", mock_jax)
        monkeypatch.setattr(target_mod, "jnp", mock_jnp)
    monkeypatch.setattr(jax_eager, "lax", mock_jax.lax)
    monkeypatch.setattr(jax_types, "jnp", mock_jnp)


def _has_working_mlx() -> bool:
    """Check whether mlx.core can be imported and loaded cleanly.

    Returns:
        bool: True if mlx.core imports without error.
    """
    import importlib

    try:
        return importlib.import_module("mlx.core") is not None
    except Exception:
        return False


def _install_mlx_and_sparse_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install NumPy-backed mock mlx and sparse modules when not installed.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest MonkeyPatch instance.
    """
    import importlib.util
    import sys
    from unittest.mock import MagicMock

    if not _has_working_mlx():
        import ml_switcheroo_compiler.backends.mlx.eager as mlx_eager
        import ml_switcheroo_compiler.backends.mlx.profiler as mlx_prof
        import ml_switcheroo_compiler.backends.mlx.types as mlx_types

        mock_mx = MagicMock()
        mock_mx.float32 = np.float32
        mock_mx.array.side_effect = lambda v, dtype=None: np.array(v, dtype=np.float32)
        mock_mx.zeros.side_effect = lambda s, dtype=None: np.zeros(s, dtype=np.float32)
        mock_mx.zeros_like.side_effect = lambda x: np.zeros_like(np.asarray(x))
        mock_mx.add.side_effect = lambda a, b: np.add(np.asarray(a), np.asarray(b))
        mock_mx.subtract.side_effect = lambda a, b: np.subtract(np.asarray(a), np.asarray(b))
        mock_mx.multiply.side_effect = lambda a, b: np.multiply(np.asarray(a), np.asarray(b))
        mock_mx.matmul.side_effect = lambda a, b: np.matmul(np.asarray(a), np.asarray(b))
        mock_mx.maximum.side_effect = lambda a, b: np.maximum(np.asarray(a), np.asarray(b))
        mock_mx.exp.side_effect = lambda x: np.exp(np.asarray(x))
        mock_mx.sin.side_effect = lambda x: np.sin(np.asarray(x))
        mock_mx.eval.side_effect = lambda *a: None
        mock_mx.compile.side_effect = lambda fn, *a, **kw: fn
        mock_mx.metal.is_available.return_value = False
        mock_mx.metal.get_peak_memory.return_value = 0
        mock_mx.metal.reset_peak_memory.return_value = None
        mock_mlx = MagicMock()
        mock_mlx.core = mock_mx
        for mod_name, mod_obj in (("mlx", mock_mlx), ("mlx.core", mock_mx), ("mlx.nn", mock_mlx.nn)):
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)
        monkeypatch.setattr(mlx_prof, "mx", mock_mx)
        monkeypatch.setattr(mlx_types, "mx", mock_mx)
        monkeypatch.setattr(mlx_eager, "mx", mock_mx)

    if importlib.util.find_spec("sparse") is None:
        import ml_switcheroo_compiler.backends.sparse.profiler as sp_prof

        mock_sparse = MagicMock()
        mock_sparse.COO.from_numpy.side_effect = lambda arr: MagicMock(
            coords=np.zeros((np.asarray(arr).ndim, 1), dtype=np.int64),
            data=np.zeros((1,), dtype=np.float32),
            shape=np.asarray(arr).shape,
        )
        mock_sparse.GCXS.from_numpy.side_effect = lambda arr: MagicMock(
            shape=np.asarray(arr).shape,
            todense=lambda: np.asarray(arr),
        )
        monkeypatch.setitem(sys.modules, "sparse", mock_sparse)
        monkeypatch.setattr(sp_prof, "sparse", mock_sparse)


def install_profiler_backend_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install NumPy-backed mock modules for optional profiler backends when not installed.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest MonkeyPatch instance.
    """
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        _install_torch_stub(monkeypatch)
    if importlib.util.find_spec("jax") is None:
        _install_jax_stub(monkeypatch)
    _install_mlx_and_sparse_stubs(monkeypatch)
