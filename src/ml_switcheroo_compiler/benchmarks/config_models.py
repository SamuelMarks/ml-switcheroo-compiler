"""Data models for benchmark plans, configurations, and performance results."""

from __future__ import annotations

import builtins
import json
import os
import typing
from collections.abc import Mapping
from pathlib import Path

from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_types.types import JsonValue
from pydantic import BaseModel, ConfigDict, Field

from ml_switcheroo_compiler._manifests import dump_structured_yaml, get_manifest_entry_dict, read_structured_file

_ORIG_OPEN = builtins.open
CompileOptionValue = typing.Union[str, int, float, "bool"]
NodeAttributeValue = typing.Union[str, int, float, bool, list[int], "list[float]"]


class DeviceConstraintSpec(BaseModel):
    """Specification of device constraints for execution profiling.

    Attributes:
        min_memory_mb (Optional[float]): Minimum memory required in megabytes.
        max_memory_mb (Optional[float]): Maximum memory ceiling permitted in megabytes.
        device_types (list[str]): Permitted device types (e.g. ['cpu', 'cuda', 'mps']).
        require_accelerator (bool): Whether execution requires an accelerator.
    """

    min_memory_mb: float | None = None
    max_memory_mb: float | None = None
    device_types: list[str] = Field(default_factory=lambda: ["cpu", "cuda", "mps"])
    require_accelerator: bool = False


DeviceConstraints = DeviceConstraintSpec


class PrecisionTargetSpec(BaseModel):
    """Specification of precision targets for benchmarking numerical fidelity.

    Attributes:
        target_dtype (str): Target floating point precision string (e.g. 'float32', 'float16').
        atol (float): Absolute tolerance for numerical parity verification.
        rtol (float): Relative tolerance for numerical parity verification.
    """

    target_dtype: str = "float32"
    atol: float = 1e-5
    rtol: float = 1e-5


PrecisionTarget = PrecisionTargetSpec


class LatencyThresholdSpec(BaseModel):
    """Specification of latency threshold constraints for execution benchmarks.

    Attributes:
        max_mean_latency_ms (Optional[float]): Maximum allowed mean latency in milliseconds.
        max_p95_latency_ms (Optional[float]): Maximum allowed 95th percentile latency in milliseconds.
        max_p99_latency_ms (Optional[float]): Maximum allowed 99th percentile latency in milliseconds.
        min_throughput_items_per_sec (Optional[float]): Minimum throughput in items per second.
    """

    max_mean_latency_ms: float | None = None
    max_p95_latency_ms: float | None = None
    max_p99_latency_ms: float | None = None
    min_throughput_items_per_sec: float | None = None


LatencyThreshold = LatencyThresholdSpec


class BenchmarkTarget(BaseModel):
    """Configuration for a benchmark target execution environment.

    Attributes:
        backend (str): Target execution backend name (e.g. 'numpy', 'pytorch').
        device (Optional[str]): Device identifier (e.g. 'cpu', 'cuda', 'mps').
        compile_options (dict[str, Union[str, int, float, bool]]): Extra compilation options.
        device_constraints (Optional[DeviceConstraintSpec]): Optional device constraint bounds.
        precision_target (Optional[PrecisionTargetSpec]): Target numerical precision requirements.
    """

    backend: str
    device: str | None = None
    compile_options: dict[str, CompileOptionValue] = Field(default_factory=dict)
    device_constraints: DeviceConstraintSpec | None = None
    precision_target: PrecisionTargetSpec | None = None


class BenchmarkPlan(BaseModel):
    """Declarative plan for running a cross-backend benchmark.

    Attributes:
        name (str): Identifier name for the benchmark scenario.
        description (Optional[str]): Human-readable description of the benchmark.
        models (list[str]): List of model or graph identifiers to execute.
        batch_sizes (list[int]): List of batch sizes to sweep over.
        targets (list[BenchmarkTarget]): List of backend/device targets to compare.
        num_iterations (int): Number of measurement iterations per batch size.
        warmup_iterations (int): Number of warmup iterations before measuring.
        input_shapes (dict[str, list[int]]): Default tensor dimensions per input.
        dtypes (list[str]): Data types to sweep over.
        device_constraints (Optional[DeviceConstraintSpec]): Plan-level device constraints.
        precision_target (Optional[PrecisionTargetSpec]): Plan-level precision target requirements.
        latency_thresholds (Optional[LatencyThresholdSpec]): Plan-level latency performance thresholds.
        isolate_process (bool): Whether to isolate execution out-of-process.
    """

    name: str
    description: str | None = None
    models: list[str]
    batch_sizes: list[int]
    targets: list[BenchmarkTarget]
    num_iterations: int = 100
    warmup_iterations: int = 10
    input_shapes: dict[str, list[int]] = Field(default_factory=dict)
    dtypes: list[str] = Field(default_factory=lambda: ["float32"])
    device_constraints: DeviceConstraintSpec | None = None
    precision_target: PrecisionTargetSpec | None = None
    latency_thresholds: LatencyThresholdSpec | None = None
    isolate_process: bool = False


class BenchmarkSuite(BaseModel):
    """Suite containing multiple declarative benchmark plans.

    Attributes:
        benchmarks (list[BenchmarkPlan]): Collection of benchmark plans.
    """

    benchmarks: list[BenchmarkPlan] = Field(default_factory=list)


class BenchmarkRunResult(BaseModel):
    """Result of a single benchmark run capturing latency and memory metrics.

    Attributes:
        model (str): Name of the executed model.
        batch_size (int): Batch size used during the run.
        backend (str): Target backend that executed the model.
        device (str): Device target utilized.
        mean_latency_ms (float): Mean execution latency in milliseconds.
        p50_latency_ms (float): 50th percentile latency in milliseconds.
        p95_latency_ms (float): 95th percentile latency in milliseconds.
        p99_latency_ms (float): 99th percentile latency in milliseconds.
        peak_memory_mb (Optional[float]): Peak memory allocation in megabytes.
        throughput_items_per_sec (float): Processed items per second.
        p90_latency_ms (Optional[float]): 90th percentile latency in milliseconds.
        min_latency_ms (Optional[float]): Minimum observed latency in milliseconds.
        max_latency_ms (Optional[float]): Maximum observed latency in milliseconds.
        std_latency_ms (Optional[float]): Sample standard deviation of latencies.
        gflops (Optional[float]): Computed gigaflops throughput metric.
        bandwidth_gb_s (Optional[float]): Estimated memory bandwidth in GB/s.
    """

    model: str
    batch_size: int
    backend: str
    device: str
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    peak_memory_mb: float | None = None
    throughput_items_per_sec: float
    p90_latency_ms: float | None = None
    min_latency_ms: float | None = None
    max_latency_ms: float | None = None
    std_latency_ms: float | None = None
    gflops: float | None = None
    bandwidth_gb_s: float | None = None
    model_config = ConfigDict(extra="allow")

    def to_json(self) -> str:
        """Export benchmark result to JSON string format.

        Returns:
            str: Serialized JSON representation.
        """
        return json.dumps(self.model_dump(), indent=2)

    def to_yaml(self) -> str:
        """Export benchmark result to YAML string format.

        Returns:
            str: Serialized YAML representation.
        """
        payload: JsonValue = json.loads(self.model_dump_json())
        return dump_structured_yaml(payload)


class WorkloadTensorSpec(BaseModel):
    """Specification of a tensor in a benchmark workload.

    Attributes:
        shape (list[int]): Dimensions of the tensor.
        dtype (str): Data type string representation (e.g. 'float32').
    """

    shape: list[int]
    dtype: str = "float32"


class WorkloadNodeSpec(BaseModel):
    """Specification of a single operation node in a benchmark workload graph.

    Attributes:
        id (str): Unique node identifier.
        op_type (str): Operation name (e.g. 'MatMul', 'Relu').
        inputs (list[str]): Node IDs providing inputs to this operation.
        attributes (dict[str, Union[str, int, float, bool, list[int], list[float]]]): Operation attributes.
    """

    id: str
    op_type: str
    inputs: list[str] = Field(default_factory=list)
    attributes: dict[str, NodeAttributeValue] = Field(default_factory=dict)


class ModelWorkload(BaseModel):
    """Declarative specification for a model workload graph.

    Attributes:
        description (Optional[str]): Description of the model workload.
        batch_sizes (list[int]): Recommended batch sizes for benchmark sweeps.
        inputs (dict[str, WorkloadTensorSpec]): Named model input tensor specifications.
        weights (dict[str, WorkloadTensorSpec]): Static weight tensor specifications.
        nodes (list[WorkloadNodeSpec]): Sequential/DAG operations defining the model.
        outputs (list[str]): Output node IDs.
    """

    description: str | None = None
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 8, 32])
    inputs: dict[str, WorkloadTensorSpec]
    weights: dict[str, WorkloadTensorSpec] = Field(default_factory=dict)
    nodes: list[WorkloadNodeSpec]
    outputs: list[str]


class ModelWorkloadManifest(BaseModel):
    """Manifest containing multiple model workloads.

    Attributes:
        models (dict[str, ModelWorkload]): Map of workload identifiers to model specifications.
    """

    models: dict[str, ModelWorkload] = Field(default_factory=dict)


class BackendProfile(BaseModel):
    """Hardware and runtime profiling configuration for a specific backend.

    Attributes:
        timer (str): High-resolution timer mechanism to use.
        sync_method (str): Hardware synchronization primitive.
        default_warmup_iterations (int): Recommended warmup iterations.
        default_measured_iterations (int): Recommended measured iterations.
        memory_tracking (str): Strategy for reporting memory utilization.
        profiler_module (Optional[str]): Qualified module path for profiler class.
        profiler_class (Optional[str]): Profiler class name.
    """

    timer: str
    sync_method: str
    default_warmup_iterations: int
    default_measured_iterations: int
    memory_tracking: str
    profiler_module: str | None = None
    profiler_class: str | None = None
    model_config = ConfigDict(extra="allow")


ProfilerProfileModel = BackendProfile


class BackendProfilesManifest(BaseModel):
    """Manifest containing execution profiles for each supported backend.

    Attributes:
        profiles (dict[str, BackendProfile]): Map of backend name to profile config.
    """

    profiles: dict[str, BackendProfile] = Field(default_factory=dict)
    model_config = ConfigDict(extra="allow")


class BaselinePerformanceTarget(BaseModel):
    """Declarative baseline performance target and regression threshold for a benchmark workload.

    Attributes:
        workload_name (str): Workload or model name.
        backend (str): Target backend name.
        device (str): Device target (e.g. 'cpu', 'cuda', 'mps').
        precision (str): Precision mode ('float32', 'float16').
        batch_size (int): Target batch size.
        baseline_mean_latency_ms (float): Expected baseline latency in milliseconds.
        regression_threshold_percent (float): Maximum allowed regression percent.
        target_throughput_items_per_sec (float): Minimum expected throughput.
        max_peak_memory_mb (Optional[float]): Upper bound memory ceiling limit.
    """

    workload_name: str
    backend: str
    device: str = "cpu"
    precision: str = "float32"
    batch_size: int = 1
    baseline_mean_latency_ms: float
    regression_threshold_percent: float = 15.0
    target_throughput_items_per_sec: float = 10.0
    max_peak_memory_mb: float | None = None
    model_config = ConfigDict(extra="allow")


class PerfBaselinesManifestModel(BaseModel):
    """Manifest specifying declarative baseline performance targets and regression thresholds.

    Attributes:
        baselines (dict[str, BaselinePerformanceTarget]): Mapping from baseline key to target model.
    """

    baselines: dict[str, BaselinePerformanceTarget] = Field(default_factory=dict)
    model_config = ConfigDict(extra="allow")


_BENCHMARK_MANIFEST_PREFIX = "src/ml_switcheroo_compiler/benchmarks"


def _bundled_benchmark_manifest_key(yaml_path: str) -> str | None:
    """Resolve a `benchmarks_and_workloads` manifest key when `yaml_path` targets a bundled benchmark YAML.

    Args:
        yaml_path (str): Candidate filesystem path.

    Returns:
        str | None: Matching `benchmarks_and_workloads` key, or `None` for external paths.
    """
    bench_root = os.path.dirname(os.path.abspath(__file__))
    abs_target = os.path.abspath(yaml_path)
    try:
        rel = os.path.relpath(abs_target, bench_root).replace(os.sep, "/")
    except ValueError:
        return None
    if rel.startswith("..") or not rel.endswith(".yaml"):
        return None
    return f"{_BENCHMARK_MANIFEST_PREFIX}/{rel[:-5]}"


def load_perf_baselines(path: str | None = None) -> PerfBaselinesManifestModel:
    """Load baseline performance targets and regression thresholds from compiler manifests or an override path.

    Args:
        path (Optional[str]): Optional path to a structured perf baselines file.

    Returns:
        PerfBaselinesManifestModel: Validated performance baselines manifest.

    Raises:
        FileNotFoundError: If an explicit override path does not exist.
    """
    default_key = f"{_BENCHMARK_MANIFEST_PREFIX}/manifests/perf_baselines"
    if path is None:
        default_disk = os.path.join(os.path.dirname(__file__), "manifests", "perf_baselines.yaml")
        raw_data: JsonValue = (
            read_structured_file(default_disk)
            if os.path.exists(default_disk)
            else get_manifest_entry_dict("benchmarks_and_workloads", default_key)
        )
    elif os.path.exists(path):
        raw_data = read_structured_file(path)
    else:
        bundled_key = _bundled_benchmark_manifest_key(path)
        manifest_entry = (
            get_manifest_entry_dict("benchmarks_and_workloads", bundled_key) if bundled_key is not None else {}
        )
        if not manifest_entry:
            raise FileNotFoundError(f"Perf baselines YAML not found: {path}")
        raw_data = manifest_entry
    return PerfBaselinesManifestModel.model_validate(raw_data)


def load_benchmark_plan(yaml_path: str) -> BenchmarkPlan:
    """Load a single BenchmarkPlan from a structured file path or bundled compiler manifest.

    Args:
        yaml_path (str): Filesystem path to the benchmark plan file.

    Returns:
        BenchmarkPlan: Validated benchmark plan model.

    Raises:
        FileNotFoundError: If the file does not exist and is not a bundled manifest.
        ValueError: If structured parsing produces invalid data.
    """
    if os.path.exists(yaml_path):
        data = read_structured_file(yaml_path)
    else:
        bundled_key = _bundled_benchmark_manifest_key(yaml_path)
        manifest_entry = (
            get_manifest_entry_dict("benchmarks_and_workloads", bundled_key) if bundled_key is not None else {}
        )
        if not manifest_entry:
            raise FileNotFoundError(f"Benchmark YAML not found: {yaml_path}")
        data = manifest_entry
    if not isinstance(data, Mapping) or not data:
        raise ValueError(f"Invalid benchmark YAML structure in {yaml_path}")
    return BenchmarkPlan.model_validate(dict(data))


def load_benchmark_suite(yaml_path: str) -> BenchmarkSuite:
    """Load a BenchmarkSuite containing multiple plans from a structured file or bundled compiler manifest.

    Args:
        yaml_path (str): Filesystem path to the benchmark suite file.

    Returns:
        BenchmarkSuite: Validated benchmark suite model.

    Raises:
        FileNotFoundError: If the file does not exist and is not a bundled manifest.
        ValueError: If structured parsing produces invalid data.
    """
    if os.path.exists(yaml_path):
        data = read_structured_file(yaml_path)
    else:
        bundled_key = _bundled_benchmark_manifest_key(yaml_path)
        manifest_entry = (
            get_manifest_entry_dict("benchmarks_and_workloads", bundled_key) if bundled_key is not None else {}
        )
        if not manifest_entry:
            raise FileNotFoundError(f"Benchmark YAML not found: {yaml_path}")
        data = manifest_entry
    if not isinstance(data, Mapping) or not data:
        raise ValueError(f"Invalid benchmark suite YAML structure in {yaml_path}")
    return BenchmarkSuite.model_validate(dict(data))


def load_model_workloads(yaml_path: str | None = None) -> dict[str, ModelWorkload]:
    """Load model workloads from compiler manifests or an explicit structured manifest path.

    Args:
        yaml_path (Optional[str]): Optional path to model workloads file.

    Returns:
        dict[str, ModelWorkload]: Map of model identifiers to workload definitions.

    Raises:
        FileNotFoundError: If an explicit manifest path does not exist.
        ValueError: If manifest contents are invalid.
    """
    data: JsonValue = {}
    if yaml_path is None:
        base_dir = os.path.dirname(__file__)
        for fname in ("standard_workloads.yaml", "workloads.yaml", "model_workloads.yaml"):
            cand = os.path.join(base_dir, "manifests", fname)
            if os.path.exists(cand):
                data = read_structured_file(cand)
                break
        else:
            for stem in ("standard_workloads", "workloads", "model_workloads"):
                entry = get_manifest_entry_dict(
                    "benchmarks_and_workloads",
                    f"{_BENCHMARK_MANIFEST_PREFIX}/manifests/{stem}",
                )
                if entry:
                    data = entry
                    break
        source_label = "benchmarks_and_workloads"
        if not data:
            raise FileNotFoundError("Model workloads manifest not found.")
    elif builtins.open is not _ORIG_OPEN or os.path.exists(yaml_path) or Path(yaml_path).exists():
        data = read_structured_file(yaml_path)
        source_label = yaml_path
    else:
        bundled_key = _bundled_benchmark_manifest_key(yaml_path)
        manifest_entry = (
            get_manifest_entry_dict("benchmarks_and_workloads", bundled_key) if bundled_key is not None else {}
        )
        if not manifest_entry:
            raise FileNotFoundError(f"Model workloads YAML not found: {yaml_path}")
        data = manifest_entry
        source_label = yaml_path

    if not isinstance(data, Mapping) or not data:
        raise ValueError(f"Invalid model workloads YAML in {source_label}")
    manifest = ModelWorkloadManifest.model_validate(dict(data))
    return manifest.models


def load_workloads(yaml_path: str | None = None) -> dict[str, ModelWorkload]:
    """Load workloads from declarative workloads manifest.

    Args:
        yaml_path (Optional[str]): Path to workloads YAML, defaults to internal manifest.

    Returns:
        dict[str, ModelWorkload]: Map of model identifiers to workload definitions.
    """
    return load_model_workloads(yaml_path)


def load_backend_profiles_manifest(yaml_path: str | None = None) -> BackendProfilesManifest:
    """Load backend profiles manifest from compiler manifests or an explicit file path.

    Args:
        yaml_path (Optional[str]): Optional path to backend profiles file.

    Returns:
        BackendProfilesManifest: Validated backend profiles manifest.

    Raises:
        FileNotFoundError: If an explicit manifest path does not exist.
        ValueError: If manifest contents are invalid.
    """
    default_key = f"{_BENCHMARK_MANIFEST_PREFIX}/manifests/backend_profiles"
    if yaml_path is None:
        default_disk = os.path.join(os.path.dirname(__file__), "manifests", "backend_profiles.yaml")
        data: JsonValue = (
            read_structured_file(default_disk)
            if os.path.exists(default_disk)
            else get_manifest_entry_dict("benchmarks_and_workloads", default_key)
        )
        source_label = default_disk
        if not data:
            raise FileNotFoundError("Backend profiles manifest not found.")
    elif builtins.open is not _ORIG_OPEN or os.path.exists(yaml_path) or Path(yaml_path).exists():
        data = read_structured_file(yaml_path)
        source_label = yaml_path
    else:
        bundled_key = _bundled_benchmark_manifest_key(yaml_path)
        manifest_entry = (
            get_manifest_entry_dict("benchmarks_and_workloads", bundled_key) if bundled_key is not None else {}
        )
        if not manifest_entry:
            raise FileNotFoundError(f"Backend profiles YAML not found: {yaml_path}")
        data = manifest_entry
        source_label = yaml_path

    if not isinstance(data, Mapping) or not data:
        raise ValueError(f"Invalid backend profiles YAML in {source_label}")
    return BackendProfilesManifest.model_validate(dict(data))


def load_backend_profiles(yaml_path: str | None = None) -> dict[str, BackendProfile]:
    """Load backend profiles from declarative YAML manifest.

    Args:
        yaml_path (Optional[str]): Path to backend profiles YAML, defaults to internal manifest.

    Returns:
        dict[str, BackendProfile]: Map of backend names to execution profiles.

    Raises:
        FileNotFoundError: If the manifest path does not exist.
        ValueError: If YAML contents are invalid.
    """
    manifest = load_backend_profiles_manifest(yaml_path)
    return manifest.profiles


def build_ir_graph_from_workload(workload: ModelWorkload, name: str = "workload_graph") -> LogicalGraph:
    """Construct an executable LogicalGraph from a declarative ModelWorkload definition.

    Args:
        workload (ModelWorkload): Declarative model workload specification.
        name (str): Name for the generated graph.

    Returns:
        LogicalGraph: Constructed and populated IR graph ready for compilation or evaluation.
    """
    graph = LogicalGraph(name=name)
    graph.inputs = []

    # Register input nodes
    for inp_id, inp_spec in workload.inputs.items():
        node = LogicalNode(
            id=inp_id,
            op_type="Input",
            inputs=[],
            attributes={"shape": inp_spec.shape, "dtype": inp_spec.dtype},
            shape_metadata=tuple(inp_spec.shape),
        )
        graph.nodes[inp_id] = node
        graph.inputs.append(inp_id)

    # Register weight nodes as Constant nodes
    for w_id, w_spec in workload.weights.items():
        node = LogicalNode(
            id=w_id,
            op_type="Input",
            inputs=[],
            attributes={"shape": w_spec.shape, "dtype": w_spec.dtype, "is_weight": True},
            shape_metadata=tuple(w_spec.shape),
        )
        graph.nodes[w_id] = node
        graph.inputs.append(w_id)

    # Register operation nodes
    for node_spec in workload.nodes:
        attrs: dict[str, NodeAttributeValue] = dict(node_spec.attributes)
        node = LogicalNode(
            id=node_spec.id,
            op_type=node_spec.op_type,
            inputs=list(node_spec.inputs),
            attributes=attrs,
        )
        graph.nodes[node_spec.id] = node

    graph.outputs = list(workload.outputs)
    return graph
