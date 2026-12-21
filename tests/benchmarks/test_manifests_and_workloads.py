"""Tests for benchmark manifests, declarative workloads, and graph construction."""

from __future__ import annotations

import os
import tempfile
import typing
from pathlib import Path

import pytest

from ml_switcheroo_compiler.benchmarks.config_models import (
    BackendProfile,
    BaselinePerformanceTarget,
    BenchmarkPlan,
    BenchmarkSuite,
    BenchmarkTarget,
    ModelWorkload,
    WorkloadNodeSpec,
    WorkloadTensorSpec,
    build_ir_graph_from_workload,
    load_backend_profiles,
    load_backend_profiles_manifest,
    load_benchmark_plan,
    load_benchmark_suite,
    load_model_workloads,
    load_perf_baselines,
    load_workloads,
)
from ml_switcheroo_compiler.benchmarks.orchestrator import BenchmarkOrchestrator
from tests.testing_utils import install_profiler_backend_stubs

if typing.TYPE_CHECKING:
    pass


@pytest.fixture(autouse=True)
def _ensure_profiler_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure optional profiler backend stubs are installed when packages are missing.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture for temporary attribute and environment overrides.
    """
    install_profiler_backend_stubs(monkeypatch)


def test_load_default_manifests() -> None:
    """Verify loading default model workloads and backend profiles."""
    workloads = load_model_workloads()
    assert "mlp_model" in workloads
    assert "conv_net" in workloads
    assert "attention_block" in workloads

    workloads_alias = load_workloads()
    assert "mlp_model" in workloads_alias

    profiles = load_backend_profiles()
    assert "numpy" in profiles
    assert "pytorch" in profiles
    assert "jax" in profiles
    assert "mlx" in profiles
    assert "cupy" in profiles
    assert isinstance(profiles["numpy"], BackendProfile)


def test_load_perf_baselines_and_backend_manifest() -> None:
    """Verify loading declarative performance baselines and backend profiles manifest."""
    manifest = load_backend_profiles_manifest()
    assert "numpy" in manifest.profiles
    assert "pytorch" in manifest.profiles
    numpy_profile = manifest.profiles["numpy"]
    assert numpy_profile.profiler_module == "ml_switcheroo_compiler.backends.numpy.profiler"
    assert numpy_profile.profiler_class == "NumpyProfiler"

    baselines_manifest = load_perf_baselines()
    assert "mlp_model_numpy_cpu" in baselines_manifest.baselines
    assert "mlp_model_pytorch_cpu" in baselines_manifest.baselines
    target = baselines_manifest.baselines["mlp_model_numpy_cpu"]
    assert isinstance(target, BaselinePerformanceTarget)
    assert target.workload_name == "mlp_model"
    assert target.backend == "numpy"
    assert target.baseline_mean_latency_ms > 0
    assert target.regression_threshold_percent > 0


def test_manifest_file_not_found() -> None:
    """Verify FileNotFoundError is raised for non-existent manifest files."""
    with pytest.raises(FileNotFoundError):
        load_model_workloads("/non/existent/path/workloads.yaml")

    with pytest.raises(FileNotFoundError):
        load_backend_profiles("/non/existent/path/profiles.yaml")

    with pytest.raises(FileNotFoundError):
        load_benchmark_suite("/non/existent/path/suite.yaml")

    with pytest.raises(FileNotFoundError):
        load_benchmark_plan("/non/existent/path/plan.yaml")


def test_manifest_invalid_structure() -> None:
    """Verify ValueError is raised when manifest content is not a mapping."""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write("- item_1\n- item_2\n")
        tmp_path = f.name

    try:
        with pytest.raises(ValueError, match="Invalid model workloads YAML"):
            load_model_workloads(tmp_path)

        with pytest.raises(ValueError, match="Invalid backend profiles YAML"):
            load_backend_profiles(tmp_path)

        with pytest.raises(ValueError, match="Invalid benchmark suite YAML"):
            load_benchmark_suite(tmp_path)

        with pytest.raises(ValueError, match="Invalid benchmark YAML structure"):
            load_benchmark_plan(tmp_path)
    finally:
        os.remove(tmp_path)


def test_load_benchmark_plan_valid() -> None:
    """Verify loading a valid benchmark plan YAML."""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(
            "name: test_plan\nmodels: [mlp_model]\nbatch_sizes: [1]\nwarmup_iterations: "
            "2\nbenchmark_iterations: 5\ntargets: []\n"
        )
        tmp_path = f.name

    try:
        plan = load_benchmark_plan(tmp_path)
        assert plan.name == "test_plan"
        assert plan.warmup_iterations == 2
        assert plan.models == ["mlp_model"]
    finally:
        os.remove(tmp_path)


def test_build_ir_graph_from_workload() -> None:
    """Test constructing LogicalGraph from declarative ModelWorkload."""
    workload = ModelWorkload(
        description="Simple add workload",
        inputs={"in_0": WorkloadTensorSpec(shape=[10, 20], dtype="float32")},
        weights={"w_0": WorkloadTensorSpec(shape=[10, 20], dtype="float32")},
        nodes=[
            WorkloadNodeSpec(
                id="add_0",
                op_type="Add",
                inputs=["in_0", "w_0"],
                attributes={},
            )
        ],
        outputs=["add_0"],
    )

    graph = build_ir_graph_from_workload(workload, name="test_add_graph")
    assert graph.name == "test_add_graph"
    assert "in_0" in graph.nodes
    assert "w_0" in graph.nodes
    assert "add_0" in graph.nodes
    assert graph.nodes["w_0"].attributes.get("is_weight") is True
    assert graph.outputs == ["add_0"]


def test_orchestrator_executes_manifest_workload() -> None:
    """Test BenchmarkOrchestrator running with mlp_model from manifest."""
    plan = BenchmarkPlan(
        name="manifest_mlp_test",
        models=["mlp_model"],
        batch_sizes=[2],
        targets=[BenchmarkTarget(backend="numpy", device="cpu")],
        num_iterations=3,
        warmup_iterations=1,
    )

    orchestrator = BenchmarkOrchestrator(plan)
    results = orchestrator.execute()

    assert len(results) == 1
    res = results[0]
    assert res.model == "mlp_model"
    assert res.batch_size == 2
    assert res.backend == "numpy"
    assert res.mean_latency_ms > 0.0
    assert res.throughput_items_per_sec > 0.0


def test_orchestrator_manifest_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test orchestrator execution when load_model_workloads fails.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    monkeypatch.setattr(
        "ml_switcheroo_compiler.benchmarks.config_models.load_model_workloads",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Disk failure")),
    )

    plan = BenchmarkPlan(
        name="fallback_test",
        models=["unknown_model"],
        batch_sizes=[1],
        targets=[BenchmarkTarget(backend="numpy", device="cpu")],
        num_iterations=2,
        warmup_iterations=1,
    )

    orchestrator = BenchmarkOrchestrator(plan)
    results = orchestrator.execute()
    assert len(results) == 1
    assert results[0].model == "unknown_model"


def test_load_valid_benchmark_suite() -> None:
    """Test loading a valid BenchmarkSuite from YAML."""
    suite_yaml = """
benchmarks:
  - name: "suite_plan"
    models: ["mlp_model"]
    batch_sizes: [1]
    targets:
      - backend: "numpy"
"""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(suite_yaml)
        tmp_path = f.name

    try:
        suite = load_benchmark_suite(tmp_path)
        assert isinstance(suite, BenchmarkSuite)
        assert len(suite.benchmarks) == 1
        assert suite.benchmarks[0].name == "suite_plan"
    finally:
        os.remove(tmp_path)


def test_standard_workloads_manifest() -> None:
    """Verify bundled `standard_workloads` manifest contains all required model workloads."""
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    manifest_path = os.path.join(
        base_dir, "src", "ml_switcheroo_compiler", "benchmarks", "manifests", "standard_workloads.yaml"
    )
    workloads = load_model_workloads(manifest_path)
    expected = [
        "mlp",
        "mlp_model",
        "cnn_resnet_block",
        "conv_net",
        "nanogpt_transformer_block",
        "attention_block",
        "diffusion_resblock",
    ]
    for m in expected:
        assert m in workloads
        assert workloads[m].inputs
        assert workloads[m].nodes
        assert workloads[m].outputs


def test_cross_framework_benchmarking_runs_without_synthetic_fallback_warnings() -> None:
    """Validate cross-framework benchmarking runs across backends without synthetic fallback warnings."""
    import sys
    import warnings

    targets = [
        BenchmarkTarget(backend="numpy", device="cpu"),
        BenchmarkTarget(backend="pytorch", device="cpu"),
        BenchmarkTarget(backend="jax", device="cpu"),
    ]
    has_mlx = sys.platform == "darwin"
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        has_mlx = False
    if has_mlx:
        targets.append(BenchmarkTarget(backend="mlx", device="cpu"))

    plan = BenchmarkPlan(
        name="cross_framework_validation",
        models=["mlp_model"],
        batch_sizes=[1],
        targets=targets,
        num_iterations=2,
        warmup_iterations=1,
    )

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        orchestrator = BenchmarkOrchestrator(plan)
        results = orchestrator.execute()

    for w in recorded_warnings:
        msg = str(w.message).lower()
        assert "synthetic" not in msg
        assert "fallback" not in msg

    assert len(results) == len(targets)
    backend_names = {r.backend for r in results}
    expected_backends = {"numpy", "pytorch", "jax"}
    if has_mlx:
        expected_backends.add("mlx")
    assert backend_names == expected_backends
    for res in results:
        assert res.mean_latency_ms > 0.0
        assert res.p50_latency_ms >= 0.0
        assert res.p95_latency_ms >= 0.0
        assert res.p99_latency_ms >= 0.0
        assert res.throughput_items_per_sec > 0.0
        assert res.peak_memory_mb is not None and res.peak_memory_mb > 0.0


def test_load_model_workloads_fallback_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test load_model_workloads falling back to primary and fallback manifests.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    from ml_switcheroo_types.types import JsonValue

    import ml_switcheroo_compiler.benchmarks.config_models as cm
    from ml_switcheroo_compiler._manifests import get_manifest_entry_dict as real_get_entry

    def mock_get_no_standard(manifest_name: str, entry_key: str) -> dict[str, JsonValue]:
        """Skip `standard_workloads` entry to exercise `workloads` fallback.

        Args:
            manifest_name (str): Manifest name.
            entry_key (str): Entry key.

        Returns:
            dict[str, JsonValue]: Resolved entry or empty dict.
        """
        if entry_key.endswith("/standard_workloads"):
            return {}
        return real_get_entry(manifest_name, entry_key)

    monkeypatch.setattr(cm, "get_manifest_entry_dict", mock_get_no_standard)
    w_primary = load_model_workloads(None)
    assert "mlp_model" in w_primary

    def mock_get_fallback(manifest_name: str, entry_key: str) -> dict[str, JsonValue]:
        """Skip `standard_workloads` and `workloads` to exercise `model_workloads` fallback.

        Args:
            manifest_name (str): Manifest name.
            entry_key (str): Entry key.

        Returns:
            dict[str, JsonValue]: Resolved entry or empty dict.
        """
        if entry_key.endswith("/standard_workloads") or entry_key.endswith("/workloads"):
            return {}
        return real_get_entry(manifest_name, entry_key)

    monkeypatch.setattr(cm, "get_manifest_entry_dict", mock_get_fallback)
    w_fallback = load_model_workloads(None)
    assert "mlp_model" in w_fallback


def test_benchmark_specs_and_constraints() -> None:
    """Test DeviceConstraintSpec, PrecisionTargetSpec, LatencyThresholdSpec instantiation and validation."""
    from ml_switcheroo_compiler.benchmarks.config_models import (
        DeviceConstraintSpec,
        LatencyThresholdSpec,
        PrecisionTargetSpec,
    )

    dc = DeviceConstraintSpec(
        min_memory_mb=1024.0,
        max_memory_mb=8192.0,
        device_types=["cuda", "mps"],
        require_accelerator=True,
    )
    assert dc.min_memory_mb == 1024.0
    assert dc.require_accelerator is True
    assert "mps" in dc.device_types

    pt = PrecisionTargetSpec(
        target_dtype="float16",
        atol=1e-4,
        rtol=1e-3,
    )
    assert pt.target_dtype == "float16"
    assert pt.atol == 1e-4

    lt = LatencyThresholdSpec(
        max_mean_latency_ms=10.0,
        max_p95_latency_ms=15.0,
        max_p99_latency_ms=25.0,
        min_throughput_items_per_sec=100.0,
    )
    assert lt.max_mean_latency_ms == 10.0
    assert lt.min_throughput_items_per_sec == 100.0

    target = BenchmarkTarget(
        backend="numpy",
        device="cpu",
        device_constraints=dc,
        precision_target=pt,
    )
    assert target.device_constraints is not None
    assert target.precision_target is not None

    plan = BenchmarkPlan(
        name="constrained_bench",
        models=["mlp"],
        batch_sizes=[1],
        targets=[target],
        device_constraints=dc,
        precision_target=pt,
        latency_thresholds=lt,
    )
    assert plan.latency_thresholds is not None
    assert plan.latency_thresholds.max_mean_latency_ms == 10.0


def test_perf_baselines_custom_path(tmp_path: Path) -> None:
    """Test load_perf_baselines with an explicit path argument.

    Args:
        tmp_path: Temporary path fixture.
    """
    from ml_switcheroo_compiler.benchmarks.config_models import load_perf_baselines

    custom_yaml = tmp_path / "custom_perf.yaml"
    custom_yaml.write_text(
        """
baselines:
  relu:
    workload_name: "relu_workload"
    backend: "pytorch"
    baseline_mean_latency_ms: 10.0
""",
        encoding="utf-8",
    )
    manifest = load_perf_baselines(path=str(custom_yaml))
    assert "relu" in manifest.baselines


def test_benchmarks_orchestrator_invalid_profile_branch() -> None:
    """Test _load_manifest_profiles with invalid non-dict profiles entry."""
    from unittest.mock import MagicMock, patch

    from ml_switcheroo_compiler.benchmarks.orchestrator import BenchmarkOrchestrator

    mock_manifest = {"profiles": {"invalid_backend": "not_a_dict_payload"}}
    with (
        patch("pathlib.Path.exists", return_value=True),
        patch("builtins.open", MagicMock()),
        patch("ml_switcheroo_compiler._manifests.parse_structured_text", return_value=mock_manifest),
    ):
        specs = BenchmarkOrchestrator._load_manifest_profiles()
        assert specs == {}
