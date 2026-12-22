"""Exhaustive edge-branch tests for Wave 03 manifest loaders, scripts, and Tier-0 adapters."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import ml_switcheroo_types as mst
import numpy as np
import pytest
from ml_switcheroo_ir import IRGraph, IRNode, Ok

from ml_switcheroo_compiler._manifests import parse_structured_text
from ml_switcheroo_compiler.backends.cuda.cuda import CUDARunner
from ml_switcheroo_compiler.backends.eager.reference_math.math_log_exp import _np_expand_dims_
from ml_switcheroo_compiler.backends.edge.config_models import (
    load_bindgroup_schemas,
    load_dtype_emulation_config,
    load_edge_control_flow_templates,
)
from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator
from ml_switcheroo_compiler.backends.edge.wasm_simd import wasm_provider
from ml_switcheroo_compiler.backends.edge.wgsl import wgsl_provider
from ml_switcheroo_compiler.backends.hardware_config_models import (
    HardwareTemplatesConfig,
    _populate_templates_from_payload,
    load_hardware_execution_schema,
)
from ml_switcheroo_compiler.backends.llvm_cpp import cpp_provider
from ml_switcheroo_compiler.backends.mapping_loader import _MAPPING_CACHE, load_backend_mappings
from ml_switcheroo_compiler.backends.numpy.eager.indexing import _coerce_single_numpy_index
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module
from ml_switcheroo_compiler.backends.pytorch.profiler import TorchGraphModule, _try_aot_fallback_compile
from ml_switcheroo_compiler.backends.rocm.rocm import ROCmRunner
from ml_switcheroo_compiler.backends.snapshot_grounding import (
    SnapshotGroundingEngine,
    load_backend_snapshot_targets,
)
from ml_switcheroo_compiler.backends.transpiler_config_models import (
    SyntacticPatternsConfig,
    _load_framework_configs,
    _load_method_rewrites,
    _merge_domain_rule_payload,
    load_argument_rewrites,
    load_cst_rewrite_rules,
    load_transpiler_config,
)
from ml_switcheroo_compiler.backends.typeclass_verifier import (
    _collect_manifest_mapping_faults,
    _validate_single_mapping_file_faults,
)
from ml_switcheroo_compiler.benchmarks import config_models as bench_cfg
from ml_switcheroo_compiler.core.device import Device, DeviceType
from ml_switcheroo_compiler.core.dtype import DType, parse_dtype_result
from ml_switcheroo_compiler.diagnostics import shape_debugger
from ml_switcheroo_compiler.diagnostics.types_registry import load_types_registry
from ml_switcheroo_compiler.distributed import config_models as dist_cfg
from ml_switcheroo_compiler.distributed.device_mesh import DeviceMesh
from ml_switcheroo_compiler.grad import checkpointing as grad_ckpt
from ml_switcheroo_compiler.grad.symbolic_compiler import SymbolicExpressionCompiler
from ml_switcheroo_compiler.ir.shape_system import load_algebraic_rules
from ml_switcheroo_compiler.ops import generated_registry as ops_reg
from ml_switcheroo_compiler.serialization.ir_format import _to_initializer_value
from ml_switcheroo_compiler.transforms._autodiff_pre_post_norm import _lower_broadcast_reduce_nodes
from ml_switcheroo_compiler.transforms.autodiff_rules import autodiff_provider, jvp_registry, vjp_registry
from ml_switcheroo_compiler.transforms.pass_manager import PassManager
from ml_switcheroo_compiler.transforms.passes import (
    _operator_fusion_cost_yaml as fusion_yaml,
)
from ml_switcheroo_compiler.transforms.passes import (
    loop_unrolling,
    spmd,
    vectorization,
)
from scripts import validate_backend_mappings as vbm
from scripts import validate_parameters as vparam
from scripts import validate_rules as vrules

_COMPILER_SRC = Path(__file__).resolve().parent.parent / "src" / "ml_switcheroo_compiler"


def test_script_validators_manifest_edge_branches() -> None:
    """Exercise fallback and malformed-entry branches in `scripts/validate_*.py`."""
    engine = SnapshotGroundingEngine()
    single_op = vbm._extract_ops_from_mapping_file({"operation": "Add", "target_api": "np.add"})
    assert "Add" in single_op
    assert vbm._validate_manifest_auxiliary_eager_mappings({"_auxiliary": "not_map"}, engine) == []
    assert (
        vbm._validate_manifest_auxiliary_eager_mappings(
            {"_auxiliary": {"unknown_be": {}, "numpy": "bad", "pytorch": {"eager_mappings": "bad"}}},
            engine,
        )
        == []
    )
    with patch(
        "scripts.validate_backend_mappings.get_manifest_dict",
        return_value={"_auxiliary": "bad", "unknown_be": {}, "numpy": "not_map", "pytorch": {"operations": None}},
    ):
        assert vbm._validate_manifest_backend_mappings(engine) == []

    with patch(
        "scripts.validate_parameters.get_manifest_dict",
        return_value={"numpy": {"operations": None}, "pytorch": {"operations": {"Bad": "not_map"}}},
    ):
        assert vparam.validate_backend_mappings_parameters(engine) == []
    with patch(
        "scripts.validate_parameters.get_manifest_dict",
        return_value={"Bad1": "not_map", "Bad2": {"variants": None}},
    ):
        assert vparam.validate_op_definitions_parameters(engine) == []

    counts: dict[str, list[str]] = {}
    with patch(
        "scripts.validate_rules.get_manifest_dict",
        return_value={"_auxiliary": "not_map", "bad_be": "not_map"},
    ):
        vrules._populate_counts_from_manifest(counts)
    with patch(
        "scripts.validate_rules.get_manifest_dict",
        return_value={"_auxiliary": {"a": "not_map", "b": {"eager_mappings": None}}},
    ):
        vrules._populate_counts_from_manifest(counts)
    assert counts == {}


def test_manifests_flow_and_tier0_core_edges() -> None:
    """Cover empty flow segments, set-like flow literals, `Device` Tier-0 equality, and `'int'` DType parsing."""
    parsed = parse_structured_text('seq: "[x, , y, ]"\nset_like: "{1, 2}"\n')
    assert parsed == {"seq": ["x", "y"], "set_like": "{1, 2}"}

    dev_custom_idx = Device("custom_hw:2")
    assert dev_custom_idx.type == "custom_hw" and dev_custom_idx.index == 2
    dev_custom_colon = Device("custom_hw:alpha")
    assert dev_custom_colon.type == "custom_hw:alpha"
    tier0_cpu = mst.Device(device_type=DeviceType.CPU, index=0)
    assert Device(DeviceType.CPU, 0) == tier0_cpu

    dt_res = parse_dtype_result("int")
    assert isinstance(dt_res, Ok) and dt_res.value == DType.int64
    assert _coerce_single_numpy_index(Ellipsis) is Ellipsis
    assert _to_initializer_value({"nested": None}) == {"nested": ""}


def test_cuda_rocm_eager_onnx_and_pytorch_edges() -> None:
    """Cover CUDA/ROCm limits, `_np_expand_dims_` `axes`, ONNX lowering, and PyTorch fallback."""
    for mod_path, runner_cls in (
        ("ml_switcheroo_compiler.backends.cuda.cuda.cupy", CUDARunner),
        ("ml_switcheroo_compiler.backends.rocm.rocm.cupy", ROCmRunner),
    ):
        with (
            patch(mod_path, None),
            patch("ctypes.util.find_library", return_value=None),
            patch("os.path.exists", return_value=True),
            patch("builtins.open", MagicMock()),
            patch("ml_switcheroo_compiler._manifests.parse_structured_text", return_value=["not_map"]),
        ):
            assert runner_cls().limits == {}
        with (
            patch(mod_path, None),
            patch("ctypes.util.find_library", return_value=None),
            patch("os.path.exists", return_value=True),
            patch("builtins.open", MagicMock()),
            patch("ml_switcheroo_compiler._manifests.parse_structured_text", return_value={"flt": 1.5}),
        ):
            assert runner_cls().limits == {}

    arr = _np_expand_dims_(np, np.zeros((2, 3)), axes=[0])
    assert np.asarray(arr).shape == (1, 2, 3)

    g = IRGraph(name="onnx_lower_test")
    g.nodes["x"] = IRNode(id="x", op_type="Input", shape_metadata=(2,))
    g.inputs = ["x"]
    g.outputs = ["x"]
    lowered_clone = IRGraph(name="onnx_lowered_clone")
    lowered_clone.nodes["x"] = IRNode(id="x", op_type="Input", shape_metadata=(2,))
    lowered_clone.inputs = ["x"]
    lowered_clone.outputs = ["x"]
    with patch(
        "ml_switcheroo_compiler.backends.common.domain_eager_helpers.lower_graph_for_backend",
        return_value=lowered_clone,
    ):
        onnx_bytes = ONNXCodeGenerator(g).serialize_model_to_bytes()
        assert len(onnx_bytes) > 0

    class _StubNNModule:
        """Stub `torch.nn.Module` base class for `TorchGraphModule` initialization without PyTorch."""

    class _StubCompiledModel(_StubNNModule):
        """Stub generated `CompiledModel` subclassing `_StubNNModule`."""

    class _StubNNNamespace:
        """Stub `torch.nn` namespace exposing `Module`."""

        Module: type[_StubNNModule] = _StubNNModule

    class _EmptyTorchStub:
        """Minimal empty backend stub exposing `nn.Module` and neither `export.export` nor `jit.trace`."""

        nn: _StubNNNamespace = _StubNNNamespace()

    empty_torch = _EmptyTorchStub()
    with (
        patch("ml_switcheroo_compiler.backends.pytorch.profiler.torch", empty_torch),
        patch(
            "ml_switcheroo_compiler.backends._module_loader.load_generated_code",
            return_value={"CompiledModel": _StubCompiledModel},
        ),
    ):
        tgm = TorchGraphModule(IRGraph())
    assert _try_aot_fallback_compile(adapt_backend_module(empty_torch), tgm, ()) is tgm


def test_edge_wasm_wgsl_hardware_and_cpp_provider_edges(tmp_path: Path) -> None:
    """Cover edge config loaders, `wasm_provider`, `wgsl_provider`, `hardware_config_models`, and `cpp_provider`.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    cf = load_edge_control_flow_templates("wgsl_virtual")
    assert cf is not None
    bg_file = tmp_path / "bg.json"
    bg_file.write_text("{}", encoding="utf-8")
    assert load_bindgroup_schemas(str(bg_file)).version == "1.0.0"
    de_file = tmp_path / "de.json"
    de_file.write_text("{}", encoding="utf-8")
    assert load_dtype_emulation_config(str(de_file)).version == "1.0.0"

    loaded_wasm = wasm_provider.load_yaml("wasm_templates.yaml")
    assert "templates" in loaded_wasm
    acc: dict[str, dict[str, str] | list[str]] = {}
    wasm_provider._merge_template_entry({"templates": "not_map"}, acc)
    wasm_provider._merge_template_entry({"templates": {"num": 42}}, acc)
    assert acc == {}
    empty_dir = tmp_path / "empty_wasm"
    empty_dir.mkdir()
    assert wasm_provider.load_yaml_dir(str(empty_dir)) == {"templates": {}}
    with patch(
        "ml_switcheroo_compiler.backends.edge.wasm_simd.wasm_provider.get_manifest_dict",
        return_value={"bad": "not_map"},
    ):
        assert wasm_provider.load_yaml_dir("wasm_templates") == {"templates": {}}

    wgsl_dir = tmp_path / "wgsl_mod"
    wgsl_dir.mkdir()
    wgsl_provider._merge_modular_dir(str(wgsl_dir), {})
    (wgsl_dir / "valid.json").write_text(json.dumps({"templates": {"k": {"body": "fn m() {}"}}}), encoding="utf-8")
    (wgsl_dir / "non_map.json").write_text("[1, 2]", encoding="utf-8")
    (wgsl_dir / "broken.yaml").write_text("bad:\n\t- tab\n", encoding="utf-8")
    merged_wgsl: dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None] = {}
    wgsl_provider._merge_modular_dir(str(wgsl_dir), merged_wgsl)
    assert "templates" in merged_wgsl
    with patch(
        "ml_switcheroo_compiler.backends.edge.wgsl.wgsl_provider.get_manifest_entry_dict",
        return_value={"a": "not_map", "b": {"templates": "invalid"}},
    ):
        wgsl_provider._merge_modular_dir(str(tmp_path / "missing_wgsl"), {})

    wgsl_provider._merge_modular_templates({"templates": "not_dict", "js_orchestration": "not_dict"})
    saved_ops = dict(wgsl_provider._WEBGPU_OPS)
    try:
        wgsl_provider._WEBGPU_OPS = {}
        with patch(
            "ml_switcheroo_compiler.backends.edge.wgsl.wgsl_provider._read_optional_wgsl_dict",
            return_value={"num_entry": 5, "str_map": {"x": "expr"}},
        ):
            wgsl_provider._load_webgpu_ops()
            assert wgsl_provider._WEBGPU_OPS == {"str_map": {"x": "expr"}}
    finally:
        wgsl_provider._WEBGPU_OPS = saved_ops


def test_hardware_rulebook_and_cpp_provider_edges() -> None:
    """Cover `hardware_config_models` non-template entries/rulebook fallback and `cpp_provider` disk override."""
    hw_cfg = HardwareTemplatesConfig(templates={})
    assert _populate_templates_from_payload({"templates": {"bad": {"nested": {"a": "b"}}}}, hw_cfg, is_dir=False)
    hw_default_path = str(_COMPILER_SRC / "backends" / "hardware_execution_schemas.yaml")
    assert load_hardware_execution_schema(hw_default_path) is not None

    saved_cpp = cpp_provider._CPP_CONFIG
    try:
        cpp_provider._CPP_CONFIG = None
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("ml_switcheroo_compiler.backends.llvm_cpp.cpp_provider.read_structured_file", return_value={}),
        ):
            assert cpp_provider.load_cpp_config() is not None
    finally:
        cpp_provider._CPP_CONFIG = saved_cpp


def test_transpiler_mapping_verifier_and_snapshot_edges(tmp_path: Path) -> None:
    """Cover `mapping_loader`, `snapshot_grounding`, `transpiler_config_models`, and `typeclass_verifier` edges.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    _MAPPING_CACHE.pop("__test_none_ops__", None)
    with patch(
        "ml_switcheroo_compiler.backends.mapping_loader.get_manifest_dict",
        return_value={"__test_none_ops__": {"operations": None}},
    ):
        schema = load_backend_mappings("__test_none_ops__")
        assert schema.operations == {}
    _MAPPING_CACHE.pop("__test_none_ops__", None)

    non_map_file = tmp_path / "list.json"
    non_map_file.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid snapshot targets"):
        load_backend_snapshot_targets(str(non_map_file))

    assert load_transpiler_config() is not None
    _merge_domain_rule_payload({"ir_to_ast_ops": {"Add": "not_map"}}, {}, {})
    tr_file = tmp_path / "tr.json"
    tr_file.write_text(json.dumps({"frameworks": {}, "ir_to_ast_ops": {"Add": "not_map"}}), encoding="utf-8")
    assert "Add" in load_transpiler_config(str(tr_file)).ir_to_ast_ops
    with patch(
        "ml_switcheroo_compiler.backends.transpiler_config_models.get_manifest_dict",
        return_value={"rules/frameworks/bad": {"imports": 123}},
    ):
        _load_framework_configs({})
    with (
        patch("os.path.isfile", return_value=True),
        patch(
            "ml_switcheroo_compiler.backends.transpiler_config_models.read_structured_file",
            return_value=["not_map"],
        ),
    ):
        _load_method_rewrites(SyntacticPatternsConfig())

    backends_dir = str(_COMPILER_SRC / "backends")
    assert load_cst_rewrite_rules(os.path.join(backends_dir, "cst_rewrite_rules.yaml")) is not None
    cst_override = tmp_path / "cst.json"
    cst_override.write_text(json.dumps({"cst_rewrite_rules": {}}), encoding="utf-8")
    assert load_cst_rewrite_rules(str(cst_override)) is not None
    arg_override = tmp_path / "arg.json"
    arg_override.write_text(json.dumps({"argument_rewrites": {}}), encoding="utf-8")
    assert load_argument_rewrites(str(arg_override)) is not None

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("bad:\n\t- tab_error\n", encoding="utf-8")
    faults = _validate_single_mapping_file_faults(str(bad_yaml))
    assert len(faults) == 1
    with patch(
        "ml_switcheroo_compiler.backends.typeclass_verifier.get_manifest_dict",
        return_value={"a": "not_map", "b": {"operations": None}},
    ):
        assert _collect_manifest_mapping_faults() == []


def test_benchmarks_diagnostics_distributed_and_ir_edges(tmp_path: Path) -> None:
    """Cover `benchmarks/config_models`, `diagnostics/*`, `distributed/*`, and `ir/shape_system` override edges.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    with patch("os.path.relpath", side_effect=ValueError("cross-drive")):
        assert bench_cfg._bundled_benchmark_manifest_key("C:/other.yaml") is None

    bench_dir = str(_COMPILER_SRC / "benchmarks")
    perf_bundled = os.path.join(bench_dir, "manifests", "perf_baselines.yaml")
    assert bench_cfg.load_perf_baselines(perf_bundled) is not None
    with pytest.raises(FileNotFoundError):
        bench_cfg.load_perf_baselines(str(tmp_path / "missing_perf.yaml"))

    with patch(
        "ml_switcheroo_compiler.benchmarks.config_models.get_manifest_entry_dict",
        return_value={"name": "p", "models": ["m"], "batch_sizes": [1], "targets": [{"backend": "numpy"}]},
    ):
        plan = bench_cfg.load_benchmark_plan(os.path.join(bench_dir, "manifests", "bundled_plan.yaml"))
        assert plan.name == "p"

    prof_bundled = os.path.join(bench_dir, "manifests", "backend_profiles.yaml")
    assert bench_cfg.load_backend_profiles_manifest(prof_bundled) is not None

    wl_payload = json.dumps({"workloads": {}})
    with (
        patch("os.path.exists", return_value=True),
        patch(
            "ml_switcheroo_compiler.benchmarks.config_models.read_structured_file",
            return_value=json.loads(wl_payload),
        ),
    ):
        assert bench_cfg.load_model_workloads(None) == {}

    saved_fmt = dict(shape_debugger._FORMATTERS)
    try:
        shape_debugger._FORMATTERS = {}
        with (
            patch("os.path.exists", return_value=True),
            patch("ml_switcheroo_compiler.diagnostics.shape_debugger.read_structured_file", return_value=["bad"]),
        ):
            shape_debugger._load_formatters()
            assert shape_debugger._FORMATTERS == {}
    finally:
        shape_debugger._FORMATTERS = saved_fmt

    tr_non_map = tmp_path / "types_list.json"
    tr_non_map.write_text("[1]", encoding="utf-8")
    assert load_types_registry(str(tr_non_map)).types == {}
    tr_valid = tmp_path / "types_dict.json"
    tr_valid.write_text(json.dumps({"types": {}}), encoding="utf-8")
    assert load_types_registry(str(tr_valid)).types == {}

    dist_file = tmp_path / "dist_entry.json"
    dist_file.write_text(json.dumps({"ok": 1}), encoding="utf-8")
    assert dist_cfg._load_distributed_entry_or_file(str(tmp_path), "dist_entry.json", "unused") == {"ok": 1}
    assert dist_cfg.load_consolidated_topology(str(tmp_path / "nonexistent_topo.yaml")).version == "1.0"

    mesh_file = tmp_path / "mesh.json"
    mesh_file.write_text(
        json.dumps(
            {
                "version": "1.0",
                "cluster_meshes": {"m0": {"shape": [2], "axis_names": ["dp"], "devices": [0, 1], "topology": "ring"}},
                "communication_topologies": {},
            }
        ),
        encoding="utf-8",
    )
    assert DeviceMesh.from_yaml("m0", yaml_path=str(mesh_file)).shape == (2,)

    bad_alg = tmp_path / "bad_alg.yaml"
    bad_alg.write_text("bad:\n\t- tab\n", encoding="utf-8")
    assert load_algebraic_rules(str(bad_alg)).rules == []
    good_alg = tmp_path / "good_alg.json"
    good_alg.write_text(json.dumps({"version": "1.0.0", "description": "ok", "rules": []}), encoding="utf-8")
    assert load_algebraic_rules(str(good_alg)).version == "1.0.0"


def test_grad_ops_and_transforms_manifest_edges(tmp_path: Path) -> None:
    """Cover `grad/*`, `ops/generated_registry`, `autodiff_rules/*`, `pass_manager`, and `transforms/passes/*`.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    grad_ckpt._CACHED_REMAT_RULES = None
    with patch(
        "ml_switcheroo_compiler.grad.checkpointing.get_manifest_entry_dict",
        side_effect=[{}, {"default_policy": "recompute_all"}],
    ):
        assert grad_ckpt.load_rematerialization_rules(None).default_policy == "recompute_all"
    grad_ckpt._CACHED_REMAT_RULES = None

    remat_file = tmp_path / "remat.json"
    remat_file.write_text(json.dumps({"default_policy": "selective"}), encoding="utf-8")
    assert grad_ckpt.load_rematerialization_rules(str(remat_file)).default_policy == "selective"
    cost_file = tmp_path / "cost.json"
    cost_file.write_text(json.dumps({"memory_sizes": {"float32": 4}}), encoding="utf-8")
    assert grad_ckpt.load_cost_models(str(cost_file))["memory_sizes"] == {"float32": 4}

    with patch(
        "ml_switcheroo_compiler.grad.symbolic_compiler.get_manifest_entry_dict",
        return_value={"jvp_rules": None, "vjp_rules": {}, "higher_order_rules": {}},
    ):
        assert SymbolicExpressionCompiler().load_manifest() is not None
    ad_dir = tmp_path / "ad_dir"
    ad_dir.mkdir()
    (ad_dir / "jvp_rules.json").write_text("{}", encoding="utf-8")
    assert SymbolicExpressionCompiler(manifest_path=str(ad_dir)).load_manifest() is not None

    with patch(
        "ml_switcheroo_compiler.ops.generated_registry.get_manifest_dict",
        return_value={"_auxiliary": {}, "bad": "not_map", "empty_be": {"operations": None}},
    ):
        assert ops_reg._load_backend_mappings_from_manifest() == {}
    ops_reg._read_mapping_override_file(str(tmp_path / "missing_map.json"), {})
    with patch(
        "ml_switcheroo_compiler.ops.generated_registry.get_manifest_dict",
        return_value={"NoOpKey": {"description": "not an op"}},
    ):
        assert ops_reg._build_ops_registry() == {}

    g_br = IRGraph()
    g_br.nodes["inp"] = IRNode(id="inp", op_type="Input", shape_metadata=(2,))
    g_br.nodes["br_short"] = IRNode(id="br_short", op_type="BroadcastReduce", inputs=["inp"])
    _lower_broadcast_reduce_nodes(g_br)
    assert "inp" in g_br.nodes


def test_autodiff_rules_pass_manager_and_passes_edges(tmp_path: Path) -> None:
    """Cover `autodiff_rules/*`, `pass_manager`, `fusion_patterns`, `loop_unrolling`, `vectorization`, and `spmd`.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    with (
        patch("os.path.exists", return_value=True),
        patch(
            "ml_switcheroo_compiler._manifests.read_structured_file",
            side_effect=[["not_map"], {"Other": {}}, ["not_map"], ["not_map"]],
        ),
    ):
        assert autodiff_provider._load_rule_from_disk_overrides(str(tmp_path), "vjp", ("Add", "add", "Add")) is None

    jvp_registry._DECLARATIVE_JVP_CACHE = None
    vjp_registry._DECLARATIVE_VJP_CACHE = None
    with patch("os.path.exists", return_value=False):
        assert jvp_registry.load_primitive_jvp_rules(None) == {}
        assert vjp_registry.load_primitive_vjp_rules(None) == {}
    jvp_registry._DECLARATIVE_JVP_CACHE = None
    vjp_registry._DECLARATIVE_VJP_CACHE = None
    bad_rules_file = tmp_path / "bad_ad.json"
    bad_rules_file.write_text(json.dumps({"Op": {"jvp": 123, "vjp": "not_list"}}), encoding="utf-8")
    assert jvp_registry.load_primitive_jvp_rules(str(bad_rules_file)) == {}
    assert vjp_registry.load_primitive_vjp_rules(str(bad_rules_file)) == {}

    pm_file = tmp_path / "pipeline.json"
    pm_file.write_text(json.dumps({"passes": []}), encoding="utf-8")
    with patch.object(PassManager, "_resolve_config_path", return_value=str(pm_file)):
        pm = PassManager()
        pm.load_from_config()
        assert pm.passes == []

    fus_dir = tmp_path / "fus_dir"
    fus_dir.mkdir()
    (fus_dir / "broken.yaml").write_text("bad:\n\t- tab\n", encoding="utf-8")
    assert fusion_yaml._load_yaml_fusion_dir(str(fus_dir)) == []
    default_fus_dir = str(_COMPILER_SRC / "transforms" / "passes" / "fusion_patterns")
    with patch(
        "ml_switcheroo_compiler.transforms.passes._operator_fusion_cost_yaml.get_manifest_dict",
        return_value={"transforms/passes/fusion_patterns/bad": {"bad_rule": {"pattern": 123, "replacement": 456}}},
    ):
        assert fusion_yaml._load_yaml_fusion_dir(default_fus_dir) == []
    assert fusion_yaml._parse_global_fusion_payload(["not_map"]) == []
    assert fusion_yaml._parse_global_fusion_payload({"patterns": ["not_map"]}) == []
    assert fusion_yaml._load_global_fusion_patterns(str(tmp_path / "non_default_missing.yaml")) == []

    with (
        patch("os.path.exists", return_value=True),
        patch("ml_switcheroo_compiler.transforms.passes.loop_unrolling.read_structured_file", return_value={}),
    ):
        assert loop_unrolling._load_config() == {}
    with (
        patch("os.path.exists", return_value=True),
        patch("ml_switcheroo_compiler.transforms.passes.vectorization.read_structured_file", return_value=["bad"]),
    ):
        assert vectorization._load_vmap_rules() == {}

    with patch(
        "ml_switcheroo_compiler.transforms.passes.spmd.get_manifest_dict",
        return_value={"transforms/passes/spmd_mappings/bad": "not_map"},
    ):
        assert spmd._load_spmd_rules_from_manifest() == {}
    spmd._SPMD_RULES = None
    with (
        patch("pathlib.Path.exists", side_effect=[False, True]),
        patch("ml_switcheroo_compiler.transforms.passes.spmd.read_structured_file", return_value=["not_map"]),
    ):
        assert spmd._get_spmd_rules() == {}
    spmd._SPMD_RULES = None
