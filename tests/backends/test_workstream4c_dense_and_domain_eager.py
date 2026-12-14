"""Tests for Workstream 4C: op-name casing alias alignment and DOMAIN_EAGER capability enforcement."""

from __future__ import annotations

import importlib
import sys
import types
from unittest import mock

import numpy as np
import pytest
from ml_switcheroo_ir import IRGraph, IRNode

from ml_switcheroo_compiler.backends.awkward.eager import is_supported_op as awkward_is_supported_op
from ml_switcheroo_compiler.backends.awkward.generator import AwkwardGenerator
from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    bind_aot_positional_inputs,
    raise_backend_capability_fault,
    raise_backend_emit_fault,
    validate_domain_graph_ops,
)
from ml_switcheroo_compiler.backends.dpnp.eager import is_supported_op as dpnp_is_supported_op
from ml_switcheroo_compiler.backends.dpnp.generator import DPNPGenerator
from ml_switcheroo_compiler.backends.eager_registry import (
    CANONICAL_OP_CASING_ALIASES,
    BackendArg,
    EagerOpRegistry,
    global_eager_registry,
)
from ml_switcheroo_compiler.backends.jax.generator import JaxGenerator
from ml_switcheroo_compiler.backends.keras.generator import KerasCodeGenerator
from ml_switcheroo_compiler.backends.mapping_loader import _MAPPING_CACHE, load_backend_mappings
from ml_switcheroo_compiler.backends.mlx.generator import MLXGenerator
from ml_switcheroo_compiler.backends.numpy.generator import NumpyGenerator
from ml_switcheroo_compiler.backends.pyarrow_compute.eager import is_supported_op as pyarrow_is_supported_op
from ml_switcheroo_compiler.backends.pyarrow_compute.generator import PyArrowComputeGenerator
from ml_switcheroo_compiler.backends.pytorch.generator import PyTorchGenerator
from ml_switcheroo_compiler.backends.sparse.eager import is_supported_op as sparse_is_supported_op
from ml_switcheroo_compiler.backends.sparse.generator import SparseGenerator
from ml_switcheroo_compiler.core.errors import (
    BackendCapabilityFault,
    BackendEmitFault,
    BackendNotSupportedError,
    CapabilityKind,
    CompilationError,
)


def test_eager_registry_and_mapping_loader_casing_aliases() -> None:
    """Verify canonical op-name casing aliases resolve across eager registries and mapping loader."""
    importlib.import_module("ml_switcheroo_compiler.backends.eager")
    custom_reg = EagerOpRegistry()

    def _dummy_op(*args: BackendArg, **kwargs: BackendArg) -> BackendArg:
        """Return first positional arg for alias lookup testing.

        Args:
            *args (BackendArg): Positional arguments.
            **kwargs (BackendArg): Keyword arguments.

        Returns:
            BackendArg: First argument or ``None``.
        """
        del kwargs
        return args[0] if args else None

    custom_reg.register("RMSNorm")(_dummy_op)
    assert custom_reg.get_local("RMSNorm") is _dummy_op
    assert custom_reg.get_local("RmsNorm") is _dummy_op
    assert custom_reg.get_local("UnknownCasingOp") is None
    assert custom_reg.get("RmsNorm") is _dummy_op
    assert custom_reg.get("CompletelyNonexistentOpXYZ") is None

    for op_a, aliases in CANONICAL_OP_CASING_ALIASES.items():
        if global_eager_registry.get(op_a) is not None:
            for op_b in aliases:
                assert global_eager_registry.get(op_b) is not None

    # Clear mapping cache to ensure fresh load exercises alias mirroring across dense backends
    _MAPPING_CACHE.clear()
    for backend in ("pytorch", "mlx", "tensorflow", "keras", "numpy", "cupy", "dask", "numba"):
        schema = load_backend_mappings(backend)
        assert "MatMul" in schema.operations
        assert "Matmul" in schema.operations
    for backend in ("tensorflow", "keras", "cupy", "dask"):
        schema = load_backend_mappings(backend)
        for pair in (
            ("RMSNorm", "RmsNorm"),
            ("BatchNorm", "BatchNormalization"),
            ("LayerNorm", "LayerNormalization"),
            ("Silu", "SiLU"),
        ):
            assert pair[0] in schema.operations and pair[1] in schema.operations


def test_dense_generator_visit_casing_aliases() -> None:
    """Verify code generators resolve aliased visitor methods and op templates across casings."""
    g = IRGraph(name="alias_codegen")
    n_ln = IRNode(id="ln", op_type="LayerNormalization", inputs=["x"])
    n_rms = IRNode(id="rms", op_type="RmsNorm", inputs=["x"])
    n_bn = IRNode(id="bn", op_type="BatchNormalization", inputs=["x"])
    n_rope = IRNode(id="rp", op_type="RoPE", inputs=["x"])
    n_mm = IRNode(id="mm", op_type="MatMul", inputs=["a", "b"])

    for gen in (JaxGenerator(g), PyTorchGenerator(g), MLXGenerator(g)):
        assert gen.visit(n_ln, ["x"])
        assert gen.visit(n_rms, ["x"])
        assert gen.visit(n_bn, ["x"])
    assert MLXGenerator(g).visit(n_rope, ["x"])
    assert "matmul" in JaxGenerator(g).visit(n_mm, ["a", "b"]).lower()
    assert "matmul" in KerasCodeGenerator(g).visit(n_mm, ["a", "b"]).lower()
    assert "matmul" in NumpyGenerator(g).visit(n_mm, ["a", "b"]).lower()

    # Eager execution on NumPy for both casings
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    w = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(
        np.asarray(NumpyGenerator.execute_op("MatMul", x, w)),
        np.asarray(NumpyGenerator.execute_op("Matmul", x, w)),
    )
    np.testing.assert_allclose(
        np.asarray(NumpyGenerator.execute_op("RmsNorm", x)),
        np.asarray(NumpyGenerator.execute_op("RMSNorm", x)),
    )
    np.testing.assert_allclose(
        np.asarray(NumpyGenerator.execute_op("LayerNormalization", x)),
        np.asarray(NumpyGenerator.execute_op("LayerNorm", x)),
    )
    np.testing.assert_allclose(
        np.asarray(NumpyGenerator.execute_op("BatchNormalization", x)),
        np.asarray(NumpyGenerator.execute_op("BatchNorm", x)),
    )
    np.testing.assert_allclose(
        np.asarray(NumpyGenerator.execute_op("RoPE", x)),
        np.asarray(NumpyGenerator.execute_op("Rope", x)),
    )
    np.testing.assert_allclose(
        np.asarray(NumpyGenerator.execute_op("Silu", x)),
        np.asarray(NumpyGenerator.execute_op("SiLU", x)),
    )


def test_domain_eager_helpers_and_capability_faults() -> None:
    """Verify domain_eager_helpers and typed BackendCapabilityFault enforcement across all 4 DOMAIN_EAGER backends."""
    with pytest.raises(BackendNotSupportedError) as cap_exc:
        raise_backend_capability_fault("sparse", "BogusOp", "not supported", capability=CapabilityKind.AOT_COMPILE)
    assert isinstance(cap_exc.value.domain_error, BackendCapabilityFault)
    assert cap_exc.value.domain_error.backend == "sparse"

    with pytest.raises(BackendNotSupportedError) as cap_none:
        raise_backend_capability_fault("sparse", None, "missing cap")
    assert isinstance(cap_none.value.domain_error, BackendCapabilityFault)
    assert cap_none.value.domain_error.op_type is None

    with pytest.raises(CompilationError) as emit_exc:
        raise_backend_emit_fault("llvm_cpp", "n0", "BogusOp", "cannot emit")
    assert isinstance(emit_exc.value.domain_error, BackendEmitFault)

    with pytest.raises(CompilationError) as emit_none:
        raise_backend_emit_fault("llvm_cpp", None, None, "cannot emit")
    assert isinstance(emit_none.value.domain_error, BackendEmitFault)

    # Positional binding works for graphs with graph.inputs (no Input nodes) AND with Input nodes
    g_proven = IRGraph(name="proven_style", inputs=["x", "y"], outputs=["z"])
    g_proven.add_node(IRNode(id="z", op_type="Add", inputs=["x", "y"]))
    bound = bind_aot_positional_inputs(g_proven, [1.0], lambda v: v)
    assert bound == {"x": 1.0}
    validate_domain_graph_ops(g_proven, "test_be", lambda op: op == "Add")

    # Unsupported ops raise BackendNotSupportedError with BackendCapabilityFault across all 4 DOMAIN_EAGER backends
    g_bad = IRGraph(name="bad_domain_op", inputs=["x"], outputs=["y"])
    g_bad.add_node(IRNode(id="x", op_type="Input"))
    g_bad.add_node(IRNode(id="y", op_type="TotallyUnsupportedDomainOpXYZ", inputs=["x"]))

    for gen_cls in (SparseGenerator, AwkwardGenerator, DPNPGenerator, PyArrowComputeGenerator):
        gen = gen_cls(g_bad)
        with pytest.raises(BackendNotSupportedError) as exc_info:
            gen.compile_aot(g_bad)
        assert isinstance(exc_info.value.domain_error, BackendCapabilityFault)

    # PyArrow explicitly rejects Conv2D / MatMul via BackendCapabilityFault rather than silent fallback
    g_conv = IRGraph(name="pa_conv", inputs=["x", "w"], outputs=["y"])
    g_conv.add_node(IRNode(id="y", op_type="Conv2D", inputs=["x", "w"]))
    with pytest.raises(BackendNotSupportedError) as pa_exc:
        PyArrowComputeGenerator(g_conv).compile_aot(g_conv)
    assert isinstance(pa_exc.value.domain_error, BackendCapabilityFault)

    # Direct is_supported_op branch coverage
    assert sparse_is_supported_op("MatMul")
    assert sparse_is_supported_op("Add")
    assert not sparse_is_supported_op("TotallyUnsupportedDomainOpXYZ")
    assert awkward_is_supported_op("Add")
    assert awkward_is_supported_op("raggedsum")
    assert awkward_is_supported_op("RMSNorm")
    assert not awkward_is_supported_op("TotallyUnsupportedDomainOpXYZ")
    assert dpnp_is_supported_op("Add")
    assert not dpnp_is_supported_op("TotallyUnsupportedDomainOpXYZ")
    assert pyarrow_is_supported_op("Add")
    assert pyarrow_is_supported_op("groupby")
    assert not pyarrow_is_supported_op("TotallyUnsupportedDomainOpXYZ")

    # Simulate missing pyarrow.compute import branch in pyarrow_is_supported_op
    fake_mod = types.ModuleType("pyarrow.compute")
    with mock.patch.dict(sys.modules, {"pyarrow.compute": fake_mod}):
        assert not pyarrow_is_supported_op("TotallyUnsupportedDomainOpXYZ")
    with mock.patch("importlib.import_module", side_effect=ImportError("no pyarrow")):
        assert not pyarrow_is_supported_op("TotallyUnsupportedDomainOpXYZ")
