"""Unit tests ensuring 100% test and branch coverage for backend type helper modules."""

from __future__ import annotations

import importlib
import sys
import types
import typing

import numpy as np
import pytest

from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module


def test_dask_types_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 100% line and branch coverage for dask/types.py.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test parameter `monkeypatch`.
    """
    import ml_switcheroo_compiler.backends.dask.types as dask_types

    # 1. ImportError branch coverage
    monkeypatch.setitem(sys.modules, "dask", None)
    monkeypatch.setitem(sys.modules, "dask.array", None)
    importlib.reload(dask_types)
    assert adapt_backend_module(dask_types).resolve_symbol("da")[1] is None

    # 2. Restore and normal execution
    monkeypatch.undo()
    importlib.reload(dask_types)
    if adapt_backend_module(dask_types).resolve_symbol("da")[1] is None:
        import types

        mock_dask = types.ModuleType("dask")
        mock_da = types.ModuleType("dask.array")

        class _MockDaskArr:
            """Mock Dask array."""

            def __init__(self, arr: BackendArg) -> None:
                """Initialize _MockDaskArr.

                Args:
                    arr (BackendArg): Underlying numpy array.
                """
                self._arr = np.asarray(arr)

            def compute(self) -> BackendArg:
                """Compute numpy array.

                Returns:
                    BackendArg: Computed array.
                """
                return self._arr

        pytest.MonkeyPatch().setattr(mock_da, "zeros", lambda shape, **kw: _MockDaskArr(np.zeros(shape)), raising=False)
        pytest.MonkeyPatch().setattr(
            mock_da, "array", lambda data, dtype=None, **kw: _MockDaskArr(np.array(data, dtype=dtype)), raising=False
        )
        pytest.MonkeyPatch().setattr(
            mock_da, "asarray", lambda data, **kw: _MockDaskArr(np.asarray(data)), raising=False
        )
        pytest.MonkeyPatch().setattr(mock_dask, "array", mock_da, raising=False)
        monkeypatch.setitem(sys.modules, "dask", mock_dask)
        monkeypatch.setitem(sys.modules, "dask.array", mock_da)
        importlib.reload(dask_types)
    assert adapt_backend_module(dask_types).resolve_symbol("da")[1] is not None

    z = dask_types.zeros(type, (2, 2))
    assert z is not None
    arr_no_dtype = dask_types.array(type, [1, 2, 3])
    assert arr_no_dtype is not None
    arr_dtype = dask_types.array(type, [1.0, 2.0], dtype="float32")
    assert arr_dtype is not None
    as_arr = dask_types.asarray(type, [4, 5])
    assert as_arr is not None
    val = dask_types.item(type, np.array(42.0))
    assert val == 42.0
    monkeypatch.undo()
    importlib.reload(dask_types)


def test_mlx_types_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 100% line and branch coverage for mlx/types.py.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test parameter `monkeypatch`.
    """
    import types

    import ml_switcheroo_compiler.backends.mlx.types as mlx_types

    @typing.runtime_checkable
    class _MlxModProto(typing.Protocol):
        """Protocol exposing `mx` module attribute."""

        @property
        def mx(self) -> types.ModuleType | None:
            """Return `mx` module reference.

            Returns:
                types.ModuleType | None: Current `mx` attribute.
            """
            ...

    def _get_mx(m: types.ModuleType) -> types.ModuleType | None:
        """Read `m.mx` without narrowing across reload.

        Args:
            m (types.ModuleType): MLX types module.

        Returns:
            types.ModuleType | None: Current `mx` module reference.
        """
        assert isinstance(m, _MlxModProto)
        val = m.mx
        return val if isinstance(val, types.ModuleType) else None

    # 1. Exception/ImportError branch coverage
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    importlib.reload(mlx_types)
    assert _get_mx(mlx_types) is None

    # 2. Restore and normal execution
    monkeypatch.undo()
    importlib.reload(mlx_types)
    if _get_mx(mlx_types) is None:
        import types

        mock_mlx = types.ModuleType("mlx")
        mock_mx = types.ModuleType("mlx.core")
        pytest.MonkeyPatch().setattr(mock_mx, "zeros", np.zeros, raising=False)
        pytest.MonkeyPatch().setattr(mock_mx, "array", np.array, raising=False)
        pytest.MonkeyPatch().setattr(mock_mx, "float32", np.float32, raising=False)
        pytest.MonkeyPatch().setattr(mock_mlx, "core", mock_mx, raising=False)
        monkeypatch.setitem(sys.modules, "mlx", mock_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", mock_mx)
        importlib.reload(mlx_types)
    orig_mx = _get_mx(mlx_types)
    assert orig_mx is not None

    z = mlx_types.zeros(type, (2, 2))
    assert z is not None
    arr = mlx_types.array(type, [1, 2, 3], dtype=None)
    assert arr is not None
    arr_str_dtype = mlx_types.array(type, [1.0, 2.0], dtype="float32")
    assert arr_str_dtype is not None
    as_arr = mlx_types.asarray(type, [4, 5])
    assert as_arr is not None
    val = mlx_types.item(type, np.array(10.0))
    assert val == 10.0

    # 3. Branch when mx has asarray
    class MockMxWithAsarray:
        """Mock mlx module with asarray function."""

        @staticmethod
        def asarray(data: BackendArg) -> BackendArg:
            """Create asarray.

            Args:
                data (BackendArg): Test parameter `data`.

            Returns:
                BackendArg: Computed output value from `asarray`.
            """
            return np.array(data)

    monkeypatch.setattr(mlx_types, "mx", MockMxWithAsarray, raising=False)
    res_mx_asarray = mlx_types.asarray(type, [1, 2])
    assert res_mx_asarray is not None

    # 4. Fallback branch when mx does not have asarray (native mlx)
    monkeypatch.setattr(mlx_types, "mx", orig_mx, raising=False)
    res_native = mlx_types.asarray(type, [1, 2])
    assert res_native is not None
    monkeypatch.undo()
    importlib.reload(mlx_types)


def test_keras_types_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 100% line and branch coverage for keras/types.py.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test parameter `monkeypatch`.
    """
    import types

    import ml_switcheroo_compiler.backends.keras.types as keras_types

    @typing.runtime_checkable
    class _KopsModProto(typing.Protocol):
        """Protocol exposing `kops` module attribute."""

        @property
        def kops(self) -> types.ModuleType | None:
            """Return `kops` module reference.

            Returns:
                types.ModuleType | None: Current `kops` attribute.
            """
            ...

    def _get_kops(m: types.ModuleType) -> types.ModuleType | None:
        """Read `kops` attribute via `_KopsModProto`.

        Args:
            m (types.ModuleType): Keras types module.

        Returns:
            types.ModuleType | None: Current `kops` attribute.
        """
        assert isinstance(m, _KopsModProto)
        val = m.kops
        return val if isinstance(val, types.ModuleType) else None

    # 1. Exception/ImportError branch coverage
    monkeypatch.setitem(sys.modules, "keras", None)
    monkeypatch.setitem(sys.modules, "keras.ops", None)
    importlib.reload(keras_types)
    assert _get_kops(keras_types) is None

    # 2. Restore and normal execution
    monkeypatch.undo()
    importlib.reload(keras_types)
    if _get_kops(keras_types) is None:
        import types

        mock_keras = types.ModuleType("keras")
        mock_kops = types.ModuleType("keras.ops")
        pytest.MonkeyPatch().setattr(mock_kops, "zeros", np.zeros, raising=False)
        pytest.MonkeyPatch().setattr(mock_kops, "array", np.array, raising=False)
        pytest.MonkeyPatch().setattr(mock_kops, "convert_to_tensor", np.asarray, raising=False)
        pytest.MonkeyPatch().setattr(mock_keras, "ops", mock_kops, raising=False)
        monkeypatch.setitem(sys.modules, "keras", mock_keras)
        monkeypatch.setitem(sys.modules, "keras.ops", mock_kops)
        importlib.reload(keras_types)
    assert _get_kops(keras_types) is not None

    z = keras_types.zeros(type, (2, 2))
    assert z is not None
    arr = keras_types.array(type, [1, 2, 3], dtype="float32")
    assert arr is not None
    as_arr = keras_types.asarray(type, [4, 5])
    assert as_arr is not None
    val = keras_types.item(type, np.array(7.0))
    assert val == 7.0

    # 3. Test asarray when kops has asarray
    class MockKopsWithAsarray:
        """Mock kops with asarray method."""

        @staticmethod
        def asarray(data: BackendArg) -> BackendArg:
            """Asarray.

            Args:
                data (BackendArg): Test parameter `data`.

            Returns:
                BackendArg: Computed output value from `asarray`.
            """
            return np.array(data)

    monkeypatch.setattr(keras_types, "kops", MockKopsWithAsarray, raising=False)
    res_kops_asarray = keras_types.asarray(type, [1, 2])
    assert res_kops_asarray is not None
    monkeypatch.undo()
    importlib.reload(keras_types)


def test_jax_pytorch_tf_import_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover ``ImportError`` reload paths in JAX, PyTorch, TensorFlow, and Dask backend modules.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    import ml_switcheroo_compiler.backends.dask.eager as dask_eager
    import ml_switcheroo_compiler.backends.jax.eager as jax_eager
    import ml_switcheroo_compiler.backends.jax.profiler as jax_profiler
    import ml_switcheroo_compiler.backends.jax.types as jax_types
    import ml_switcheroo_compiler.backends.pytorch.eager as pt_eager
    import ml_switcheroo_compiler.backends.pytorch.profiler as pt_profiler
    import ml_switcheroo_compiler.backends.pytorch.types as pt_types
    import ml_switcheroo_compiler.backends.tensorflow.types as tf_types
    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "jax", None)
        mp.setitem(sys.modules, "jax.numpy", None)
        importlib.reload(jax_types)
        importlib.reload(jax_eager)
        importlib.reload(jax_profiler)
        assert (
            jax_types.jnp is None
            and adapt_backend_module(jax_eager).get_symbol("jax", "missing") is None
            and jax_profiler.jax is None
        )
    importlib.reload(jax_types)
    importlib.reload(jax_eager)
    importlib.reload(jax_profiler)

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch", None)
        importlib.reload(pt_types)
        importlib.reload(pt_eager)
        importlib.reload(pt_profiler)
        assert pt_types.torch is None and pt_eager.torch is None and pt_profiler.torch is None
    importlib.reload(pt_types)
    importlib.reload(pt_eager)
    importlib.reload(pt_profiler)

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "tensorflow", None)
        importlib.reload(tf_types)
        assert tf_types.tf is None
    importlib.reload(tf_types)

    real_import = importlib.import_module

    def _fail_dask_eager(name: str, package: str | None = None) -> types.ModuleType:
        """Raise ``ImportError`` only when importing ``backends.dask.eager``.

        Args:
            name (str): Module name to import.
            package (str | None): Optional anchor package.

        Returns:
            types.ModuleType: Imported module.

        Raises:
            ImportError: When ``name`` matches ``ml_switcheroo_compiler.backends.dask.eager``.
        """
        if name == "ml_switcheroo_compiler.backends.dask.eager":
            raise ImportError("mock dask eager unavailable")
        return real_import(name, package)

    with monkeypatch.context() as mp:
        mp.setattr(importlib, "import_module", _fail_dask_eager)
        mp.setattr(dask_eager, "da", None)
        with pytest.raises(BackendNotSupportedError):
            dask_eager.execute_op(None, "Add", 1, 2)


def test_backend_adapters_wgsl_and_jaxpr_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover remaining branches across backend adapters, WGSL AST, and JAXpr ingestion.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    import inspect

    from ml_switcheroo_ir import LogicalGraph

    from ml_switcheroo_compiler.backends.eager.types_utils import generic_item
    from ml_switcheroo_compiler.backends.eager.vision_utils import _resolve_backend_name
    from ml_switcheroo_compiler.backends.eager_registry.coercion import _can_unwrap_item, _is_backend_array
    from ml_switcheroo_compiler.backends.edge.wgsl_ast import WGSLNode, WGSLRaw
    from ml_switcheroo_compiler.backends.jax.jaxpr_ingest import _translate_jax_equation
    from ml_switcheroo_compiler.backends.mapping_loader import _resolve_custom_code
    from ml_switcheroo_compiler.backends.protocols import StaticEagerBackendAdapter
    from tests.testing_utils import MockTestStub

    assert generic_item(None, 3.5) == 3.5
    assert _resolve_backend_name(None) == "numpy"
    assert _resolve_backend_name(int) == "int"

    class _NamedBackendObj(MockTestStub):
        """Stub object exposing ``backend_name``."""

        backend_name = "custom_be"

    assert _resolve_backend_name(123) == "numpy"
    monkeypatch.setattr(_NamedBackendObj, "backend_name", "custom_be", raising=False)
    assert _resolve_backend_name((1, 2)) == "numpy"

    class _PlainNamedHolder:
        """Non-ModuleType holder exposing ``backend_name``."""

        backend_name = "holder_be"

    assert _resolve_backend_name(_PlainNamedHolder()) == "holder_be"

    plain_mod = types.ModuleType("plain_mod")
    assert _can_unwrap_item(plain_mod) is False
    assert _is_backend_array(plain_mod) is False

    class _MixedChildrenWGSL(WGSLNode):
        """WGSL node carrying both a ``WGSLNode`` and a string in ``children``."""

        def __init__(self) -> None:
            """Initialize mixed child list."""
            self.children: list[WGSLNode | str] = [WGSLRaw("x"), "literal"]

    mixed_wgsl = _MixedChildrenWGSL()
    mixed_wgsl.validate()
    assert len(mixed_wgsl.children) == 2

    g_jax = LogicalGraph()
    _translate_jax_equation("non_eqn_payload", g_jax)
    assert "out" in g_jax.nodes
    assert _resolve_custom_code("unknown_symbol_xyz + 1", None) is None

    cls_adapter = StaticEagerBackendAdapter("cls_be", module=int)
    assert cls_adapter.adapter_display_name() == "int"
    assert cls_adapter.get_op("nonexistent.dotted_op") is None
    name_props = [
        a.object
        for a in inspect.classify_class_attrs(StaticEagerBackendAdapter)
        if a.name.strip("_") == "name" and isinstance(a.object, property)
    ]
    assert name_props and name_props[0].fget is not None and name_props[0].fget(cls_adapter) == "int"


def test_backend_loader_and_typeclass_fault_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover generated module cache eviction and ``CoreEagerTypeclass`` fault branches.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from unittest.mock import patch

    from ml_switcheroo_ir import Invalid, LogicalGraph

    import ml_switcheroo_compiler.backends._module_loader as mod_loader
    import ml_switcheroo_compiler.backends.typeclasses as btc
    from ml_switcheroo_compiler.backends.pure_python.generator import PurePythonGenerator
    from ml_switcheroo_compiler.backends.typeclasses import (
        require_core_eager_typeclass,
        verify_core_eager_candidate,
        verify_core_eager_typeclass,
    )
    from ml_switcheroo_compiler.core.errors import BackendCapabilityFault, CapabilityKind, CompilerError

    bad_tc: BackendArg = "not_a_typeclass"
    assert isinstance(verify_core_eager_candidate(bad_tc), Invalid)
    real_tc = PurePythonGenerator(LogicalGraph()).capability_bundle().core_eager
    assert real_tc is not None
    cap_fault = BackendCapabilityFault(
        backend="test_be",
        missing_capability=CapabilityKind.CORE_EAGER,
        op_type=None,
        reason="forced missing trait",
    )
    with patch.object(btc, "_collect_missing_core_eager_traits", return_value=[cap_fault]):
        assert isinstance(verify_core_eager_typeclass(real_tc), Invalid)
        with pytest.raises(CompilerError):
            require_core_eager_typeclass(real_tc)

    monkeypatch.setattr(mod_loader, "_MAX_CACHED_GENERATED_MODULES", 1)
    mod_loader.load_generated_code("a = 1\n")
    mod_loader.load_generated_code("b = 2\n")
    assert len(mod_loader._GENERATED_MODULES) == 1
    assert mod_loader._GENERATED_FINDER.find_spec("definitely_missing_kernel_mod", None) is None
