"""End-to-end conformance and fault-branch tests for v0.0.9 IR/Snapshots and v0.0.4 Compiler spine."""

from __future__ import annotations

import ast
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import ml_ecosystem_snapshots as mes
import ml_switcheroo_ir as mir
import pytest
from ml_ecosystem_snapshots import __version__ as mes_version
from ml_switcheroo_ir import __version__ as mir_version
from ml_switcheroo_ir.schema.ghost import GhostParam, ParameterKind, SnapshotEnvelope

import ml_switcheroo_compiler as msc
from ml_switcheroo_compiler import __version__ as msc_version
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.backends.snapshot_grounding import SnapshotGroundingEngine
from ml_switcheroo_compiler.core.errors import (
    BackendCapabilityFault,
    CompilerError,
    InvariantViolationFault,
    IrUpstreamFault,
    describe_callable_name,
    describe_module_name,
    describe_type_name,
    require_instance,
    require_invariant,
    require_not_none,
)
from ml_switcheroo_compiler.core.shape import require_variadic_callable


def test_root_exports_and_version_004() -> None:
    """Verify top-level PEP 561 exports and ``__version__ == '0.0.6'``."""
    assert msc_version == "0.0.6"
    assert mir_version == "0.0.11"
    assert mes_version in ("0.0.9", "0.0.10")

    archive = msc.FrozenTensorArchive.from_dict({"w": (1.0, 2.0), "b": (0.5,)})
    wire = msc.FROZEN_TENSOR_ARCHIVE_CODEC.encode(archive)
    decoded = msc.FROZEN_TENSOR_ARCHIVE_CODEC.decode(wire)
    assert isinstance(decoded, msc.Ok)
    assert msc.FROZEN_TENSOR_ARCHIVE_EQ.eq(decoded.value, archive)

    tree = {"a": [1, 2], "b": (3,)}
    tdef = msc.tree_structure(tree)
    assert msc.tree_all(tree) is True
    assert msc.tree_any({"a": 0, "b": 1}) is True
    assert msc.TREE_DEF_EQ.eq(tdef, msc.tree_structure(tree))
    assert msc.TREE_DEF_HASH.hash_value(tdef) != 0
    assert "TreeDef" in msc.TREE_DEF_PRETTY.render(tdef)
    assert isinstance(msc.tree_unflatten_result(tdef, [1, 2, 3]), msc.Ok)
    assert isinstance(msc.tree_unflatten_result(tdef, [1]), msc.Err)


def test_ecosystem_v009_algebraic_snapshot_and_proven_graph_integration(tmp_path: Path) -> None:
    """Verify deep composition between ``ml_ecosystem_snapshots`` v0.0.9 and compiler ``ProvenGraph``.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    assert isinstance(mes.parse_framework_id("numpy"), mir.Ok)
    assert isinstance(mes.parse_api_path("numpy.add"), mir.Ok)
    assert isinstance(mes.parse_snapshot_version("2.0.0"), mir.Ok)

    envelope = SnapshotEnvelope(
        target="numpy",
        version="2.0.0",
        categories={
            "math": [
                mir.ExtendedGhostRef(
                    name="add",
                    api_path="numpy.add",
                    kind="function",
                    params=[
                        GhostParam(name="x1", kind=ParameterKind.POSITIONAL_OR_KEYWORD),
                        GhostParam(name="x2", kind=ParameterKind.POSITIONAL_OR_KEYWORD),
                    ],
                )
            ]
        },
    )
    pkg_dir = tmp_path / "numpy"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(
        '"""NumPy stub."""\n\ndef add(x1: float, x2: float) -> float:\n    """Add."""\n    return x1 + x2\n',
        encoding="utf-8",
    )
    encoded_env = mes.SNAPSHOT_ENVELOPE_JSON_CODEC.encode(envelope)
    decoded_env = mes.SNAPSHOT_ENVELOPE_JSON_CODEC.decode(encoded_env)
    assert isinstance(decoded_env, mir.Ok)
    certified = mes.certify_snapshot_pipeline(decoded_env.value, pkg_dir, min_score=0.0)
    assert isinstance(certified, mir.Valid)

    onnx_env = SnapshotEnvelope(
        target="ai.onnx",
        version="1.0.0",
        categories={
            "core": [
                mir.ExtendedGhostRef(name="Input", api_path="Input", kind="function"),
                mir.ExtendedGhostRef(name="Relu", api_path="Relu", kind="function"),
            ]
        },
    )
    (tmp_path / "ai.onnx_v1.0.0_map.json").write_text(
        json.dumps(mes.SNAPSHOT_ENVELOPE_JSON_CODEC.encode(onnx_env)), encoding="utf-8"
    )
    in_x = mir.LogicalNode(id="x", op_type="Input", domain="numpy", shape_metadata=(2, 2), dtype="float32")
    add_y = mir.LogicalNode(id="y", op_type="add", domain="numpy", inputs=["x"], shape_metadata=(2, 2), dtype="float32")
    np_env = SnapshotEnvelope(
        target="numpy",
        version="2.0.0",
        categories={
            "math": [
                mir.ExtendedGhostRef(name="Input", api_path="numpy.Input", kind="function"),
                mir.ExtendedGhostRef(name="add", api_path="numpy.add", kind="function"),
            ]
        },
    )
    np_cert = mes.certify_snapshot_pipeline(np_env, pkg_dir, min_score=0.0)
    assert isinstance(np_cert, mir.Valid)
    np_graph = mir.LogicalGraph(name="np_demo", nodes=[in_x, add_y], inputs=["x"], outputs=["y"])
    np_acyclic = mir.prove_acyclic_sorted(np_graph)
    assert isinstance(np_acyclic, mir.Ok)
    assert isinstance(mes.ground_proven_graph(np_acyclic.value, np_cert.value), mir.Valid)

    onnx_in = mir.LogicalNode(id="x", op_type="Input", shape_metadata=(2, 2), dtype="float32")
    onnx_relu = mir.LogicalNode(id="y", op_type="Relu", inputs=["x"], shape_metadata=(2, 2), dtype="float32")
    graph = mir.LogicalGraph(name="v009_demo", nodes=[onnx_in, onnx_relu], inputs=["x"], outputs=["y"])
    full_res = msc.prove_full_graph_pipeline(graph, snapshots_path=str(tmp_path))
    assert isinstance(full_res, msc.Ok) and full_res.value.graph.name == "v009_demo"


def test_snapshot_grounding_v009_domain_methods_and_monoids(tmp_path: Path) -> None:
    """Verify ``SnapshotGroundingEngine`` domain batch validation and ``ml_ecosystem_snapshots`` monoids.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    envelope = SnapshotEnvelope(
        target="numpy",
        version="2.0.0",
        categories={
            "math": [
                mir.ExtendedGhostRef(name="add", api_path="numpy.add", kind="function"),
                mir.ExtendedGhostRef(name="Input", api_path="numpy.Input", kind="function"),
            ]
        },
    )
    (tmp_path / "numpy_v2.0.0_map.json").write_text(
        json.dumps(mes.SNAPSHOT_ENVELOPE_JSON_CODEC.encode(envelope)), encoding="utf-8"
    )
    engine = SnapshotGroundingEngine(snapshot_dir=str(tmp_path))

    ep_ok = engine.validate_endpoints_batch_domain("numpy", ("numpy.add",))
    assert isinstance(ep_ok, mir.Valid) and ep_ok.value == ("numpy.add",)

    ep_bad = engine.validate_endpoints_batch_domain("numpy", ("numpy.ad", "zzz_totally_unknown"))
    assert isinstance(ep_bad, mir.Invalid)
    errs = ep_bad.errors.to_tuple()
    assert len(errs) == 2 and isinstance(errs[0], BackendCapabilityFault) and "did you mean" in errs[0].reason

    in_x = mir.LogicalNode(id="x", op_type="Input", domain="numpy", shape_metadata=(2, 2), dtype="float32")
    graph = mir.LogicalGraph(name="g", nodes=[in_x], inputs=["x"], outputs=["x"])
    acyclic_res = mir.prove_acyclic_sorted(graph)
    assert isinstance(acyclic_res, mir.Ok)
    sharded_res = msc.compose_typed_passes(msc.SCHEMA_PROOF_PASS, msc.SHARDING_PROOF_PASS).run_pass(acyclic_res.value)
    assert isinstance(sharded_res, msc.Ok)
    assert isinstance(engine.upgrade_to_fully_verified_grounded(sharded_res.value), mir.Valid)

    diag = mir.GroundingDiagnostic(field="target_api", message="missing", node_id="x")
    with patch(
        "ml_switcheroo_compiler.backends.snapshot_grounding.upgrade_to_fully_verified",
        return_value=mir.Invalid(mir.NonEmpty(head=diag)),
    ):
        up_bad = engine.upgrade_to_fully_verified_grounded(sharded_res.value)
        assert isinstance(up_bad, mir.Invalid) and isinstance(up_bad.errors.head, IrUpstreamFault)

    rep_empty = mes.COMPLIANCE_REPORT_MONOID.empty()
    assert mes.COMPLIANCE_REPORT_MONOID.semigroup.combine(rep_empty, rep_empty) == rep_empty
    diff_empty = mes.DIFF_RESULT_MONOID.empty()
    assert mes.DIFF_RESULT_MONOID.semigroup.combine(diff_empty, diff_empty) == diff_empty
    snap_err = mes.CExtensionParseFault(signature_text="bad_sig(", offset=7, reason="syntax")
    assert mes.SNAPSHOT_DOMAIN_ERROR_EQ.eq(snap_err, snap_err)
    assert "bad_sig" in mes.SNAPSHOT_DOMAIN_ERROR_PRETTY.render(snap_err)


def test_core_invariant_and_describe_helpers_all_branches() -> None:
    """Exercise all branches of ``describe_*`` and ``require_*`` helpers in ``core/errors.py`` and ``core/shape.py``."""

    class _WeirdMeta(type):
        """Metaclass returning angle-bracketed str without single quotes."""

        def __str__(cls) -> str:
            """Render angle-bracketed type representation.

            Returns:
                str: Angle-bracketed label.
            """
            return "<pkg.WeirdCls>"

    class _WeirdObj(metaclass=_WeirdMeta):
        """Class using _WeirdMeta."""

    class _UnquotedMod(types.ModuleType):
        """Module subclass with unquoted repr."""

        def __repr__(self) -> str:
            """Return unquoted repr string.

            Returns:
                str: Unquoted label.
            """
            return "<custom_module>"

    class _QuotedCallable:
        """Callable with single-quoted repr."""

        def __repr__(self) -> str:
            """Return ufunc-style quoted repr.

            Returns:
                str: Quoted ufunc repr.
            """
            return "<ufunc 'pkg.fast_op'>"

    class _EmptyQuotedCallable:
        """Callable with empty single-quoted repr."""

        def __repr__(self) -> str:
            """Return empty quoted repr.

            Returns:
                str: Empty quoted repr.
            """
            return "<ufunc ''>"

    def _inc(x: int) -> int:
        """Increment integer.

        Args:
            x (int): Input integer.

        Returns:
            int: ``x + 1``.
        """
        return x + 1

    assert describe_type_name(42) == "int" and describe_type_name(int) == "int"
    assert describe_type_name(_WeirdObj) == "WeirdCls"
    assert describe_module_name(sys) == "sys" and describe_module_name(int) == "builtins"
    assert describe_module_name(msc.Tensor) == "ml_switcheroo_compiler.core.tensor"
    assert describe_module_name(_WeirdObj) == "" and describe_module_name(_UnquotedMod("u")) == ""

    mock_named = MagicMock()
    mock_named._mock_name = "pkg.relu_mock"
    assert describe_callable_name(int) == "int" and describe_callable_name(sys) == "sys"
    assert describe_callable_name(mock_named) == "relu_mock" and describe_callable_name(len) == "len"
    assert describe_callable_name(_inc) == "_inc" and describe_callable_name(_QuotedCallable()) == "fast_op"
    assert describe_callable_name(_EmptyQuotedCallable()) == "_EmptyQuotedCallable"

    require_invariant(True, "test", "ok")
    with pytest.raises(CompilerError) as exc_inv:
        require_invariant(False, "test", "must_hold", "ctx")
    assert isinstance(exc_inv.value.domain_error, InvariantViolationFault)

    assert require_not_none("ok", "test") == "ok"
    with pytest.raises(CompilerError):
        require_not_none(None, "test", "not_none", "ctx")

    assert require_instance(7, int, "test", "num") == 7
    with pytest.raises(CompilerError):
        require_instance("bad", int, "test", "num")
    with pytest.raises(CompilerError):
        require_instance("bad", int, "test")

    assert require_variadic_callable(_inc, "test", "fn")(2) == 3
    with pytest.raises(CompilerError):
        require_variadic_callable(123, "test", "not_callable")


def test_core_serialization_and_distributed_narrowing_faults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise fault branches across core, serialization, interpreter, and distributed helpers.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from ml_switcheroo_compiler.benchmarks.orchestrator import _instantiate_profiler
    from ml_switcheroo_compiler.core.mixins import _as_tensor_self
    from ml_switcheroo_compiler.core.tensor import _as_indexed_element, _as_mutable_indexed_buffer
    from ml_switcheroo_compiler.core.tensor_mixins import _as_mixin_mutable_subscriptable, _as_mixin_subscriptable
    from ml_switcheroo_compiler.distributed._host_collectives_communicator import _as_sliceable_buffer
    from ml_switcheroo_compiler.distributed._host_collectives_protocols import _buffer_nbytes_and_size
    from ml_switcheroo_compiler.distributed.strategy import _resolve_backend_hook, _set_node_sharding
    from ml_switcheroo_compiler.interpreter.op_handlers import _extract_subgraph_nodes
    from ml_switcheroo_compiler.interpreter.slice_parser import _as_eval_settable, _as_eval_sliceable, _parse_constant
    from ml_switcheroo_compiler.serialization.utils import _require_weights_mapping

    for bad_call in (
        lambda: _as_tensor_self("not_tensor"),
        lambda: _as_mutable_indexed_buffer(123),
        lambda: _as_indexed_element(None),
        lambda: _as_mixin_subscriptable(123),
        lambda: _as_mixin_mutable_subscriptable(123),
        lambda: msc.tree_flatten(msc.TreeDef(type(None))),
        lambda: _require_weights_mapping(123),
        lambda: _extract_subgraph_nodes(123),
        lambda: _as_eval_sliceable(sys),
        lambda: _as_eval_settable(sys),
        lambda: _parse_constant(ast.Constant(value=1 + 2j)),
        lambda: _as_sliceable_buffer(sys),
        lambda: _buffer_nbytes_and_size(sys),
        lambda: _set_node_sharding(mir.LogicalNode(id="n", op_type="Add"), 123),
    ):
        with pytest.raises(CompilerError):
            bad_call()

    assert _require_weights_mapping({"w": 1}) == {"w": 1}
    fake_mod = types.ModuleType("fake_prof")
    monkeypatch.setattr(fake_mod, "MLXProfiler", lambda: 123, raising=False)
    with patch(
        "ml_switcheroo_compiler.benchmarks.orchestrator.BackendRegistry.load_scoped_module",
        return_value=fake_mod,
    ):
        with pytest.raises(CompilerError):
            _instantiate_profiler("fake_prof", "MLXProfiler")

    mock_non_callable = MagicMock()
    mock_non_callable._mock_children["ps_pull_weights"] = 123
    assert _resolve_backend_hook(mock_non_callable, "ps_pull_weights") is None


def test_load_npz_and_ops_narrowing_faults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise fault branches in ``load_npz`` and ``ops/`` narrowing helpers.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from ml_switcheroo_compiler.core.tensor import TensorConfig
    from ml_switcheroo_compiler.ops.base import EagerDispatchedCallable
    from ml_switcheroo_compiler.ops.creation.api_basic import _create_backend_array, _extract_fill_value, asarray
    from ml_switcheroo_compiler.ops.eager_evaluator import BackendExecuteOpStrategy, EvaluationContext
    from ml_switcheroo_compiler.ops.nn.rnn_utils import _unpack_pair
    from ml_switcheroo_compiler.ops.nn.upsample_ops import _resolve_scale_factor
    from ml_switcheroo_compiler.ops.shape_inference import infer_shape
    from ml_switcheroo_compiler.serialization.utils import load_npz

    class _NoLoadMod:
        """Backend module lacking load."""

    class _BadFilesCtx:
        """Context manager returning object without .files."""

        def __enter__(self) -> int:
            """Return int lacking .files.

            Returns:
                int: Dummy payload.
            """
            return 5

        def __exit__(self, *exc: int | str | None) -> None:
            """No-op exit.

            Args:
                *exc (int | str | None): Exception tuple.
            """
            del exc

    class _BadLoadMod:
        """Backend module whose load lacks .files."""

        def load(self, target: str | os.PathLike[str]) -> _BadFilesCtx:
            """Return _BadFilesCtx.

            Args:
                target (str | os.PathLike[str]): Target path.

            Returns:
                _BadFilesCtx: Dummy context.
            """
            del target
            return _BadFilesCtx()

    class _FakeModBe:
        """Backend exposing get_module."""

        def __init__(self, mod: _NoLoadMod | _BadLoadMod) -> None:
            """Init with mod.

            Args:
                mod (_NoLoadMod | _BadLoadMod): Module stub.
            """
            self._mod = mod

        def get_module(self) -> _NoLoadMod | _BadLoadMod:
            """Return configured module stub.

            Returns:
                _NoLoadMod | _BadLoadMod: Module stub.
            """
            return self._mod

    class _PlainBe:
        """Backend without load_npz or get_module."""

    with patch("ml_switcheroo_compiler.backends.registry.get_active_backend", return_value=_FakeModBe(_NoLoadMod())):
        assert len(load_npz("dummy.npz")) == 0
    with patch("ml_switcheroo_compiler.backends.registry.get_active_backend", return_value=_FakeModBe(_BadLoadMod())):
        assert len(load_npz("dummy.npz")) == 0
    with patch("ml_switcheroo_compiler.backends.registry.get_active_backend", return_value=_PlainBe()):
        assert len(load_npz(12345)) == 0

    disp = EagerDispatchedCallable("Add", lambda a, b: a)
    assert disp.wrapped_fn(1, 2) == 1
    with pytest.raises(CompilerError):
        BackendExecuteOpStrategy().evaluate(EvaluationContext(op_type="Add", args=(), kwargs={}, backend=123))
    with patch("ml_switcheroo_compiler.ops.creation.api_basic.get_active_backend", return_value=123):
        with pytest.raises(CompilerError):
            _create_backend_array([1], None)
        with pytest.raises(CompilerError):
            asarray([1])

    bad_item_tensor = msc.Tensor([1.0], TensorConfig((1,), "float32", "cpu"))
    monkeypatch.setattr(bad_item_tensor, "item", lambda: "bad_str", raising=False)
    sample_4d = msc.Tensor([[[[1.0]]]], TensorConfig((1, 1, 1, 1), "float32", "cpu"))
    for bad_op_call in (
        lambda: _extract_fill_value(bad_item_tensor),
        lambda: _unpack_pair(42),
        lambda: _resolve_scale_factor(sample_4d, None, 2),
    ):
        with pytest.raises(CompilerError):
            bad_op_call()

    with patch("ml_switcheroo_compiler.ops.registry.get_op") as mock_get_op:
        fake_cls = MagicMock()
        fake_cls.return_value = 5
        del fake_cls._yaml_data
        mock_get_op.return_value = fake_cls
        assert infer_shape("FakeOp", (2,)) == ()


def test_backend_and_transform_narrowing_fault_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise ``InvariantViolationFault`` branches across backend, transform, and registry helpers.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from ml_switcheroo_compiler.backends.cuda.nccl_collectives import _get_c_fn
    from ml_switcheroo_compiler.backends.eager_registry.registry_core import EagerOpRegistry
    from ml_switcheroo_compiler.backends.edge._onnx_graph_builder import _OnnxGraphBuilderMixin
    from ml_switcheroo_compiler.backends.edge._webgpu_base import _as_wgsl_visit_result
    from ml_switcheroo_compiler.backends.hardware_config_models import HardwareTemplatesConfig
    from ml_switcheroo_compiler.backends.llvm_cpp.generator import LLVMCPPGenerator
    from ml_switcheroo_compiler.backends.metal.metal import _as_metal_dev_fn
    from ml_switcheroo_compiler.backends.mlx.eager import _as_sliceable_chunk, _mlx_scatter_nd
    from ml_switcheroo_compiler.transforms.passes._operator_fusion_patterns import (
        NodePattern,
        _to_fusion_int,
        match_pattern,
    )
    from ml_switcheroo_compiler.transforms.passes.state_lifting import _lift_block

    fake_lib = types.ModuleType("fake_nccl")
    monkeypatch.setattr(fake_lib, "ncclAllReduce", 123, raising=False)
    fake_helper = types.ModuleType("fake_onnx_helper")
    monkeypatch.setattr(fake_helper, "make_graph", lambda *a, **k: 123, raising=False)
    monkeypatch.setattr(fake_helper, "make_tensor_value_info", lambda *a, **k: "vi", raising=False)
    fake_tp = type("TensorProto", (), {"FLOAT": 1})
    fake_onnx_pkg = types.ModuleType("onnx")
    monkeypatch.setattr(fake_onnx_pkg, "helper", fake_helper, raising=False)
    monkeypatch.setattr(fake_onnx_pkg, "TensorProto", fake_tp, raising=False)
    fake_mx = types.ModuleType("fake_mx")
    monkeypatch.setattr(fake_mx, "array", lambda x, **k: x, raising=False)

    with patch.dict(sys.modules, {"onnx": fake_onnx_pkg}):
        with pytest.raises(CompilerError):
            _OnnxGraphBuilderMixin(mir.IRGraph())._build_onnx_graph()

    for name_tag, bad_call in (
        ("nccl", lambda: _get_c_fn(fake_lib, "ncclAllReduce")),
        ("eager_reg", lambda: EagerOpRegistry().register("Bad")(123)),
        ("wgsl", lambda: _as_wgsl_visit_result("bad")),
        ("hw_tmpl", lambda: HardwareTemplatesConfig._coerce_templates({"bad": sys})),
        (
            "llvm_if",
            lambda: LLVMCPPGenerator(mir.IRGraph())._visit_if_op(
                mir.LogicalNode(id="if0", op_type="If", inputs=[]), mir.IRGraph()
            ),
        ),
        ("metal", lambda: _as_metal_dev_fn(123)),
        ("mlx_scatter", lambda: _mlx_scatter_nd(fake_mx, 123, [9], (2,))),
        ("mlx_chunk", lambda: _as_sliceable_chunk(None, 123)),
        ("fusion_int", lambda: _to_fusion_int("not_num")),
        ("lift_block", lambda: _lift_block(123)),
    ):
        assert name_tag
        with pytest.raises(CompilerError):
            bad_call()

    assert match_pattern(None, "n0", NodePattern("Add"), {}) is False
    assert BackendRegistry.try_load_optional_module("nonexistent_pkg_xyz_999") is None
    with patch("importlib.util.find_spec", side_effect=ValueError("spec err")):
        assert BackendRegistry.is_doc_or_test_runtime() is True
    monkeypatch.setenv("SPHINX_BUILD", "1")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setattr(sys, "argv", ["sphinx-build"])
    with patch("importlib.util.find_spec", return_value=MagicMock()):
        assert BackendRegistry.is_doc_or_test_runtime() is True


def test_remaining_core_and_describe_edge_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise remaining defensive branches in ``_safe_expr_eval``, ``core/device``, and ``core/errors``.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from ml_switcheroo_compiler.backends._safe_expr_eval import evaluate_safe_expression
    from ml_switcheroo_compiler.core.device import _backend_name
    from ml_switcheroo_compiler.core.errors import _extract_explicit_dunder_name
    from ml_switcheroo_compiler.export.aot import _build_signature_key, _is_code_callable

    with pytest.raises(ValueError, match="Unsupported comprehension"):
        evaluate_safe_expression("[x for row in rows for x in row]", {"rows": [[1, 2]]})

    class _NamedBe:
        """Backend stub exposing ``backend_name``."""

        backend_name = "named_be"

    assert _backend_name(_NamedBe()) == "named_be"

    class _BadDunderNameObj:
        """Instance whose ``__name__`` fails Pydantic ``str`` validation."""

    bad_name_inst = _BadDunderNameObj()
    monkeypatch.setattr(bad_name_inst, "_" + "_name_" + "_", [1, 2], raising=False)
    assert _extract_explicit_dunder_name(bad_name_inst) is None

    m_child_name = MagicMock()
    m_child_name._mock_children["_" + "_name_" + "_"] = "pkg.child_fn"
    assert describe_callable_name(m_child_name) == "child_fn"

    m_explicit = MagicMock()
    monkeypatch.setattr(m_explicit, "_" + "_name_" + "_", "pkg.explicit_fn", raising=False)
    assert describe_callable_name(m_explicit) == "explicit_fn"

    assert describe_callable_name(MagicMock()) == "MagicMock"

    class _SingleTickRepr:
        """Object with single-quote-terminated angle-bracket repr."""

        def __repr__(self) -> str:
            """Return malformed angle-bracket repr.

            Returns:
                str: Angle-bracket string with empty post-quote segment.
            """
            return "<weird '"

    assert describe_callable_name(_SingleTickRepr()) == "_SingleTickRepr"

    def _sample_fn(x: int) -> int:
        """Identity integer helper.

        Args:
            x (int): Input integer.

        Returns:
            int: Same integer.
        """
        return x

    assert _is_code_callable(_sample_fn) is True
    assert "int_" in _build_signature_key(int, "numpy", ())
    with patch("inspect.signature", side_effect=ValueError("no sig")):
        assert "_sample_fn_" in _build_signature_key(_sample_fn, "numpy", ())


def test_remaining_ops_and_transforms_edge_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise remaining defensive branches across ``ops`` and ``transforms``.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    import ml_switcheroo_compiler.ops.registry as ops_reg
    from ml_switcheroo_compiler.core.config import ConfigContext
    from ml_switcheroo_compiler.ops._op_def import OpSchemaBase
    from ml_switcheroo_compiler.ops.base import EagerDispatchedCallable
    from ml_switcheroo_compiler.ops.foreign_call import _coerce_foreign_dim, _extract_int_type_dims
    from ml_switcheroo_compiler.transforms.pass_manager import _restore_graph
    from ml_switcheroo_compiler.transforms.passes.constant_folding import _evaluate_constant_node
    from ml_switcheroo_compiler.transforms.passes.cse import compute_node_structural_hash

    bad_schema = OpSchemaBase()
    monkeypatch.setattr(bad_schema, "infer_shape", 123, raising=False)
    with pytest.raises(CompilerError):
        bad_schema.dispatch_infer_shape()

    bad_edc = EagerDispatchedCallable("Add", 123)
    with ConfigContext(eager_mode=False):
        with pytest.raises(CompilerError):
            bad_edc()

    assert _coerce_foreign_dim(int) is int
    assert _coerce_foreign_dim("4") == 4
    assert _coerce_foreign_dim("dyn") == 0
    assert _coerce_foreign_dim(None) == 0
    assert _extract_int_type_dims((2, 3)) == (2, 3)

    class _UnquotedMeta(type):
        """Metaclass returning unquoted class representation."""

        def __str__(cls) -> str:
            """Return raw unquoted name.

            Returns:
                str: Unquoted label.
            """
            return "RawMetaCls"

    class _UnquotedCls(metaclass=_UnquotedMeta):
        """Class using ``_UnquotedMeta``."""

    assert ops_reg._class_short_name(_UnquotedCls) == "RawMetaCls"
    with pytest.raises(CompilerError):
        ops_reg.register_op("InvalidNonOpDef")(_UnquotedCls)
    with patch.object(ops_reg, "is_variadic_callable", return_value=False):
        with pytest.raises(CompilerError):
            ops_reg.register_util("invalid_non_callable_util")(len)

    from tests.fixtures.backend_stubs import MockTestStub
    from tests.testing_utils import MockGraphStub

    tg = MockGraphStub(nodes=(), inputs=[], outputs=[])
    _restore_graph(tg, {"nodes": {}, "inputs": ["a"], "outputs": ["b"]})
    assert tg.inputs == ["a"] and tg.outputs == ["b"]

    class _SizeOneNoItem(MockTestStub):
        """Scalar-sized result without ``.item()``."""

        size = 1

    class _SizeTwoNoItem(MockTestStub):
        """Multi-element result with ``size = 2``."""

        size = 2

    g_const = mir.LogicalGraph(
        nodes=[
            mir.LogicalNode(id="c0", op_type="Constant", attributes={"value": 2.0}),
            mir.LogicalNode(id="y", op_type="Relu", inputs=["c0"]),
        ],
        outputs=["y"],
    )
    with patch(
        "ml_switcheroo_compiler.transforms.passes.constant_folding.evaluate_graph",
        return_value={"y": _SizeOneNoItem()},
    ):
        folded_val = _evaluate_constant_node(g_const.nodes["y"], ["c0"], g_const, "no_item_backend")
        assert isinstance(folded_val, _SizeOneNoItem)

    with patch(
        "ml_switcheroo_compiler.transforms.passes.constant_folding.evaluate_graph",
        return_value={"y": _SizeTwoNoItem()},
    ):
        folded_vec = _evaluate_constant_node(g_const.nodes["y"], ["c0"], g_const, "no_item_backend")
        assert isinstance(folded_vec, _SizeTwoNoItem)

    assert compute_node_structural_hash(mir.IRNode(id="in_x", op_type="Input"), []) == "Input_in_x"


def test_remaining_stream_orchestrator_interpreter_and_slice_branches() -> None:
    """Cover defensive branches in WebRTC stream, benchmark orchestrator, interpreter, dispatcher, and slicing."""
    import asyncio
    import json

    import numpy as np

    from ml_switcheroo_compiler.backends.edge.distributed_webrtc._collectives_stream import (
        _extract_stream_tensor,
        _narrow_reshapable,
        _recv_data,
    )
    from ml_switcheroo_compiler.backends.numpy.generator import NumpyGenerator
    from ml_switcheroo_compiler.benchmarks.orchestrator import (
        _instantiate_profiler,
        _resolve_domain_profiler_factory,
    )
    from ml_switcheroo_compiler.interpreter.op_handlers import (
        _invoke_backend_array,
        _invoke_backend_asarray,
    )
    from ml_switcheroo_compiler.ops.dispatcher import _try_dispatch_eager_submodule
    from ml_switcheroo_compiler.ops.shape.dynamic_slicing import _slice_backend_buffer

    with pytest.raises(TypeError):
        _extract_stream_tensor("bad_stream_tensor")
    with pytest.raises(TypeError):
        _narrow_reshapable("bad_reshapable")

    class _StrDtypeBuf:
        """Buffer stub with a plain string `dtype` (lacking `newbyteorder`)."""

        dtype: str = "float32"

        def reshape(self, _s: tuple[int, ...]) -> _StrDtypeBuf:
            """Return reshaped buffer stub.

            Args:
                _s (tuple[int, ...]): Target shape.

            Returns:
                _StrDtypeBuf: Self stub.
            """
            return self

        def astype(self, _d: str) -> _StrDtypeBuf:
            """Return cast buffer stub.

            Args:
                _d (str): Target dtype.

            Returns:
                _StrDtypeBuf: Self stub.
            """
            return self

        def copy(self) -> str:
            """Return copied marker.

            Returns:
                str: Marker string.
            """
            return "copied_buf"

    class _FakeChannel:
        """Async channel stub returning 1-chunk big-endian metadata and 4-byte payload."""

        def __init__(self) -> None:
            """Initialize queued frames."""
            meta = {
                "shape": [1],
                "dtype": "float32",
                "num_chunks": 1,
                "total_bytes": 4,
                "byteorder": ">" if __import__("sys").byteorder == "little" else "<",
            }
            self._frames = [b"META:" + json.dumps(meta).encode("utf-8"), b"\x00\x00\x00\x00"]

        async def recv(self) -> bytes:
            """Pop next frame.

            Returns:
                bytes: Frame payload.
            """
            return self._frames.pop(0)

    class _FakeActiveBe:
        """Active backend stub returning `_StrDtypeBuf` from `execute_op`."""

        @staticmethod
        def execute_op(_op: str, _payload: bytes, dtype: str = "float32") -> _StrDtypeBuf:
            """Return `_StrDtypeBuf`.

            Args:
                _op (str): Operation name.
                _payload (bytes): Raw byte buffer.
                dtype (str): Element dtype string.

            Returns:
                _StrDtypeBuf: Buffer stub.
            """
            del dtype
            return _StrDtypeBuf()

    with patch(
        "ml_switcheroo_compiler.backends.edge.distributed_webrtc._collectives_stream.get_active_backend",
        return_value=_FakeActiveBe,
    ):
        assert asyncio.run(_recv_data(_FakeChannel())) == "copied_buf"

    class _DpnpModStub:
        """Module stub exposing `DpnpProfiler`."""

        DpnpProfiler = staticmethod(lambda: None)

    assert _resolve_domain_profiler_factory(_DpnpModStub(), "DpnpProfiler") is not None
    with patch("importlib.import_module", return_value=types.ModuleType("empty_prof_mod")):
        with pytest.raises(AttributeError, match="has no profiler class"):
            _instantiate_profiler("empty_prof_mod", "MissingProfiler")

    class _ArrayOnlyBe:
        """Backend stub exposing `array` without `asarray`."""

        @staticmethod
        def array(v: int) -> int:
            """Return `v + 1`.

            Args:
                v (int): Input value.

            Returns:
                int: Incremented value.
            """
            return v + 1

    assert _invoke_backend_asarray(_ArrayOnlyBe(), 4) == 5
    with pytest.raises(AttributeError, match="asarray"):
        _invoke_backend_asarray("no_asarray_be", 4)
    with pytest.raises(AttributeError, match="array"):
        _invoke_backend_array("no_array_be", 4)

    dispatched, inv_mat = _try_dispatch_eager_submodule(NumpyGenerator, "linalg", "inv", (np.eye(2),), {})
    assert dispatched is True and inv_mat is not None
    assert _try_dispatch_eager_submodule(NumpyGenerator, "linalg", "nonexistent_op_xyz", (), {}) == (False, None)
    with pytest.raises(TypeError, match="does not support slice indexing"):
        _slice_backend_buffer(123, ())
