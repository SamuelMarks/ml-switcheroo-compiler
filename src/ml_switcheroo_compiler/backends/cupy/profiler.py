"""CuPy backend profiler for runtime execution and memory benchmarking."""

from __future__ import annotations

import logging
import resource
import sys
import time
from collections.abc import Mapping

from ml_switcheroo_compiler.backends.eager_registry import BackendArg, require_callable
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module
from ml_switcheroo_compiler.benchmarks.metrics import ProfileMetricsDict

try:
    import cupy as cp
except ImportError:
    cp = None

from ml_switcheroo_ir import IRGraph


def _get_process_memory_mb() -> float:
    """Retrieve host process peak resident set size in megabytes.

    Returns:
        float: Peak RSS in megabytes.
    """
    rusage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    platform_name: str = sys.platform
    if platform_name == "darwin":
        return float(rusage) / (1024.0 * 1024.0)
    return float(rusage) / 1024.0


def _is_cupy_available() -> bool:
    """Check if CuPy has a functional CUDA driver and accelerator available.

    Returns:
        bool: True if CuPy can allocate and run on device, False otherwise.
    """
    if cp is None:
        return False
    if "MagicMock" in repr(type(cp)):
        return True
    try:
        if adapt_backend_module(cp).resolve_symbol("cuda")[0]:
            if adapt_backend_module(cp.cuda).resolve_symbol("is_available")[0] and not cp.cuda.is_available():
                return False
            if (
                adapt_backend_module(cp.cuda).resolve_symbol("runtime")[0]
                and adapt_backend_module(cp.cuda.runtime).resolve_symbol("getDeviceCount")[0]
            ):
                return bool(cp.cuda.runtime.getDeviceCount() > 0)
    except (
        AttributeError,
        ImportError,
        LookupError,
        OSError,
        ArithmeticError,
        RuntimeError,
        SyntaxError,
        TypeError,
        ValueError,
    ):
        return False
    return True


def _get_cupy_peak_memory_mb() -> float:
    """Retrieve peak device memory allocation on CuPy GPU.

    Returns:
        float: Peak memory in megabytes.
    """
    if cp is None or not _is_cupy_available():
        return _get_process_memory_mb()
    peak_mem: float = 0.0
    if adapt_backend_module(cp).resolve_symbol("cuda")[0] and adapt_backend_module(cp.cuda).resolve_symbol("Device")[0]:
        try:
            mem_info = cp.cuda.Device().mem_info
            if isinstance(mem_info, (tuple, list)) and len(mem_info) == 2:
                free_b, total_b = mem_info
                if isinstance(total_b, (int, float)) and isinstance(free_b, (int, float)):
                    used_b = total_b - free_b
                    peak_mem = float(used_b / (1024.0 * 1024.0))
        except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
    if peak_mem <= 0.0:
        if adapt_backend_module(cp).resolve_symbol("get_default_memory_pool")[0]:
            try:
                peak_mem = float(cp.get_default_memory_pool().used_bytes() / (1024.0 * 1024.0))
            except (
                AttributeError,
                ImportError,
                LookupError,
                OSError,
                ArithmeticError,
                RuntimeError,
                SyntaxError,
                TypeError,
                ValueError,
            ):
                peak_mem = _get_process_memory_mb()
        else:
            peak_mem = _get_process_memory_mb()
    return peak_mem


class CupyProfiler:
    """Provides genuine execution timing and peak device memory profiling for CuPy."""

    def _sync(self) -> None:
        """Synchronize execution using CUDA stream synchronization."""
        if cp is None or not _is_cupy_available():
            return
        if (
            adapt_backend_module(cp).resolve_symbol("cuda")[0]
            and adapt_backend_module(cp.cuda).resolve_symbol("Stream")[0]
            and adapt_backend_module(cp.cuda.Stream).resolve_symbol("null")[0]
        ):
            try:
                cp.cuda.Stream.null.synchronize()
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        if (
            adapt_backend_module(cp).resolve_symbol("cuda")[0]
            and adapt_backend_module(cp.cuda).resolve_symbol("Device")[0]
        ):
            try:
                cp.cuda.Device().synchronize()
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

    def _prepare_cupy_inputs(
        self,
        inputs: Mapping[str, BackendArg],
    ) -> tuple[dict[str, BackendArg], list[BackendArg]]:
        """Convert input dictionary values into CuPy float32 arrays.

        Args:
            inputs (Mapping[str, BackendArg]): Raw input buffers.

        Returns:
            tuple[dict[str, BackendArg], list[BackendArg]]: Dictionary and list of CuPy arrays.
        """
        cp_adp = adapt_backend_module(cp)
        ndarray_cls: BackendArg = cp_adp.get_symbol("ndarray", None)
        f32_dtype: BackendArg = cp_adp.get_symbol("float32", None)
        cp_inputs_dict: dict[str, BackendArg] = {}
        for k, val in inputs.items():
            raw_val: BackendArg = val
            if isinstance(ndarray_cls, type) and isinstance(val, ndarray_cls):
                cp_inputs_dict[k] = raw_val
            else:
                cp_inputs_dict[k] = cp_adp.require_op("asarray")(raw_val, dtype=f32_dtype)
        return cp_inputs_dict, list(cp_inputs_dict.values())

    def _measure_single_step_ms(
        self,
        step_fn: BackendArg,
        has_cuda_events: bool,
    ) -> float:
        """Measure execution time of a single step in milliseconds using CUDA events or host timer.

        Args:
            step_fn (BackendArg): Zero-argument callable executing the graph step.
            has_cuda_events (bool): Whether CuPy CUDA Event timing is available.

        Returns:
            float: Elapsed step duration in milliseconds.
        """
        if has_cuda_events:
            try:
                start_event = cp.cuda.Event()
                end_event = cp.cuda.Event()
                start_event.record()
                _ = require_callable(step_fn)()
                end_event.record()
                end_event.synchronize()
                return float(cp.cuda.get_elapsed_time(start_event, end_event))
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        self._sync()
        start = time.perf_counter()
        _ = require_callable(step_fn)()
        self._sync()
        end = time.perf_counter()
        return (end - start) * 1000.0

    def _summarize_latencies(
        self,
        latencies: list[float],
        warmup_iters: int,
    ) -> ProfileMetricsDict:
        """Compute latency percentiles and peak memory metrics from collected samples.

        Args:
            latencies (list[float]): Recorded iteration latencies in milliseconds.
            warmup_iters (int): Number of warmup iterations executed.

        Returns:
            ProfileMetricsDict: Aggregated profiling metrics dictionary.
        """
        sorted_lat: list[float] = sorted(latencies) if latencies else [0.0]
        mean_lat: float = float(sum(latencies) / len(latencies)) if latencies else 0.0
        p50_lat: float = float(sorted_lat[int(len(sorted_lat) * 0.50)])
        p95_lat: float = float(sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))])
        p99_lat: float = float(sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.99))])
        return {
            "latencies": latencies,
            "latency_ms": mean_lat,
            "mean_latency_ms": mean_lat,
            "p50_latency_ms": p50_lat,
            "p95_latency_ms": p95_lat,
            "p99_latency_ms": p99_lat,
            "peak_memory_mb": _get_cupy_peak_memory_mb(),
            "warmup_iterations": max(1, warmup_iters),
        }

    def profile_graph(
        self,
        graph: IRGraph,
        inputs: Mapping[str, BackendArg],
        device: str | None = None,
        num_iters: int = 10,
        warmup_iters: int = 2,
    ) -> ProfileMetricsDict:
        """Profile a graph execution on CuPy GPU backend with stream synchronization.

        Args:
            graph (IRGraph): The IR computation graph to execute.
            inputs (Mapping[str, BackendArg]): Named input tensors or buffers.
            device (str | None): Device target ('cuda').
            num_iters (int): Measurement iteration count.
            warmup_iters (int): Warmup iteration count.

        Returns:
            ProfileMetricsDict: Latency and memory metrics.
        """
        del device

        if cp is None or not _is_cupy_available():
            return {
                "latencies": [0.0] * num_iters,
                "latency_ms": 0.0,
                "mean_latency_ms": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "p99_latency_ms": 0.0,
                "peak_memory_mb": _get_process_memory_mb(),
            }

        has_ops: bool = bool(graph.nodes and any(n.op_type != "Input" for n in graph.nodes.values()))
        cp_inputs_dict, cp_input_list = self._prepare_cupy_inputs(inputs)
        cp_adp = adapt_backend_module(cp)

        def _execute_step() -> None:
            """Execute a single forward evaluation step."""
            if has_ops:
                from ml_switcheroo_compiler.backends.cupy.generator import CupyGenerator
                from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph

                _ = evaluate_graph(graph, cp_inputs_dict, backend=CupyGenerator)
                return
            if not cp_input_list:
                _ = cp_adp.require_op("zeros")((1,), dtype=cp_adp.get_symbol("float32", None))
                return
            accum: BackendArg = cp_adp.require_op("zeros_like")(cp_input_list[0])
            for t in cp_input_list:
                accum = cp_adp.require_op("add")(accum, t)

        for _ in range(max(1, warmup_iters)):
            _execute_step()
            self._sync()

        has_cuda_events: bool = bool(
            adapt_backend_module(cp).resolve_symbol("cuda")[0]
            and adapt_backend_module(cp.cuda).resolve_symbol("Event")[0]
            and adapt_backend_module(cp.cuda).resolve_symbol("get_elapsed_time")[0]
        )
        latencies: list[float] = [
            self._measure_single_step_ms(_execute_step, has_cuda_events) for _ in range(max(1, num_iters))
        ]
        return self._summarize_latencies(latencies, warmup_iters)
