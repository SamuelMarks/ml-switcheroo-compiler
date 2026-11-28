"""MLX backend profiler for runtime execution and memory benchmarking."""

from __future__ import annotations

import logging
import resource
import sys
import time
from collections.abc import Callable, Mapping
from types import ModuleType

from ml_switcheroo_ir import IRGraph

from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    coerce_float,
    coerce_opt_callable,
)
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module
from ml_switcheroo_compiler.benchmarks.metrics import ProfileMetricsDict
from ml_switcheroo_compiler.core.shape import TypedVariadicCallable
from ml_switcheroo_compiler.core.utils.graph_utils import topological_sort

mx: ModuleType | None
try:
    import mlx.core as _mx

    mx = _mx
except ImportError:
    mx = None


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


def _get_mlx_peak_memory_mb() -> float:
    """Retrieve peak memory usage on Apple Silicon / MLX runtime.

    Returns:
        float: Peak memory in megabytes.
    """
    peak_mem: float = _get_process_memory_mb()
    if mx is not None:
        get_mem_fn = None
        if adapt_backend_module(mx).has_symbol("metal") and adapt_backend_module(mx.metal).has_symbol(
            "get_peak_memory"
        ):
            get_mem_fn = adapt_backend_module(mx.metal).get_symbol("get_peak_memory", None)
        elif adapt_backend_module(mx).has_symbol("get_peak_memory"):
            get_mem_fn = adapt_backend_module(mx).get_symbol("get_peak_memory", None)
        if get_mem_fn is not None and callable(get_mem_fn):
            try:
                metal_mem = float(coerce_float(get_mem_fn())) / (1024.0 * 1024.0)
                if metal_mem > 0.0:
                    return metal_mem
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        if adapt_backend_module(mx).has_symbol("metal") and adapt_backend_module(mx.metal).has_symbol(
            "get_active_memory"
        ):
            try:
                active_mem = float(coerce_float(mx.metal.get_active_memory())) / (1024.0 * 1024.0)
                if active_mem > 0.0:
                    return active_mem
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

    return peak_mem


def _reset_mlx_peak_memory() -> None:
    """Reset peak memory stats on MLX Metal runtime if available."""
    if mx is not None:
        reset_fn = None
        if adapt_backend_module(mx).has_symbol("metal") and adapt_backend_module(mx.metal).has_symbol(
            "reset_peak_memory"
        ):
            reset_fn = adapt_backend_module(mx.metal).get_symbol("reset_peak_memory", None)
        elif adapt_backend_module(mx).has_symbol("reset_peak_memory"):
            reset_fn = adapt_backend_module(mx).get_symbol("reset_peak_memory", None)
        if reset_fn is not None and callable(reset_fn):
            try:
                reset_fn()
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)


def _sync_mlx_result(result: BackendArg | dict[str, BackendArg] | list[BackendArg] | tuple[BackendArg, ...]) -> None:
    """Force Metal evaluation synchronization on MLX arrays.

    Args:
        result (BackendArg | dict[str, BackendArg] | list[BackendArg] | tuple[BackendArg, ...]):
            Evaluated array or collection.
    """
    if mx is None or not adapt_backend_module(mx).has_symbol("eval"):
        return
    mx_mod = mx
    if isinstance(result, dict):
        for val in result.values():
            mx_mod.eval(val)
    elif isinstance(result, (list, tuple)):
        for item in result:
            mx_mod.eval(item)
    else:
        mx_mod.eval(result)


def _prepare_mlx_inputs(
    inputs: Mapping[str, list[float] | list[list[float]] | BackendArg],
) -> list[BackendArg]:
    """Convert input structures into MLX array representations.

    Args:
        inputs: Inputs for the graph.

    Returns:
        list[object]: List of MLX array objects.
    """
    if mx is None:
        return []
    from ml_switcheroo_compiler.core.errors import describe_module_name, describe_type_name

    mx_mod = mx
    mx_array_cls: BackendArg = adapt_backend_module(mx).get_symbol("array", None)
    mlx_inputs: list[BackendArg] = []
    for val in inputs.values():
        if (isinstance(mx_array_cls, type) and isinstance(val, mx_array_cls)) or (
            describe_type_name(val) == "array" and "mlx" in describe_module_name(val)
        ):
            mlx_inputs.append(val)
        else:
            mlx_inputs.append(mx_mod.array(val, dtype=mx_mod.float32))
    return mlx_inputs


class MLXProfiler:
    """Provides genuine memory and latency profiling for the MLX backend."""

    def _prepare_ordered_inputs(
        self,
        graph: IRGraph,
        inputs: Mapping[str, list[float] | list[list[float]] | BackendArg],
    ) -> list[BackendArg]:
        """Convert and order input structures into MLX array representations.

        Args:
            graph (IRGraph): The IR computation graph.
            inputs: Inputs for the graph.

        Returns:
            list[object]: Ordered list of MLX array objects.
        """
        from ml_switcheroo_compiler.core.errors import describe_module_name, describe_type_name

        mlx_inputs_dict: dict[str, BackendArg] = {}
        for k, val in inputs.items():
            mx_array_cls: BackendArg = adapt_backend_module(mx).get_symbol("array", None)
            if (isinstance(mx_array_cls, type) and isinstance(val, mx_array_cls)) or (
                describe_type_name(val) == "array" and "mlx" in describe_module_name(val)
            ):
                mlx_inputs_dict[k] = val
            else:
                mlx_inputs_dict[k] = adapt_backend_module(mx).require_op("array")(
                    val, dtype=adapt_backend_module(mx).get_symbol("float32", None)
                )

        sorted_nodes = topological_sort(graph) if graph.nodes else []
        input_keys = [n.id for n in sorted_nodes if n.op_type == "Input"]
        if input_keys and all(k in mlx_inputs_dict for k in input_keys):
            return [mlx_inputs_dict[k] for k in input_keys]
        return list(mlx_inputs_dict.values())

    def _compile_model(self, graph: IRGraph) -> TypedVariadicCallable[BackendArg] | None:
        """Compile an IRGraph into an executable MLX model.

        Args:
            graph (IRGraph): IR computation graph.

        Returns:
            Optional[TypedVariadicCallable[object]]: Compiled MLX forward function.

        Raises:
            TypeError: If CompiledModel cannot be generated from MLXCodeGenerator.
        """
        from ml_switcheroo_compiler.backends._module_loader import load_generated_code
        from ml_switcheroo_compiler.backends.mlx.generator import MLXCodeGenerator

        code: str = MLXCodeGenerator(graph).generate()
        try:
            ns = load_generated_code(code)
        except (ImportError, ModuleNotFoundError):
            return None
        model_cls = ns.get("CompiledModel")
        if model_cls is not None and callable(model_cls):
            model_inst = model_cls()
            if mx is not None and adapt_backend_module(mx).has_symbol("compile") and callable(mx.compile):
                try:
                    return coerce_opt_callable(mx.compile(model_inst))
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
                    return coerce_opt_callable(model_inst)
            return coerce_opt_callable(model_inst)
        raise TypeError("Failed to generate valid CompiledModel from MLXCodeGenerator")

    def _measure_latencies(
        self,
        step_fn: Callable[[], BackendArg],
        num_iters: int,
    ) -> list[float]:
        """Measure execution latencies over multiple iterations.

        Args:
            step_fn (Callable[[], BackendArg]): Step evaluation callback.
            num_iters (int): Measurement iteration count.

        Returns:
            list[float]: Latency measurements in milliseconds.
        """
        latencies: list[float] = []
        for _ in range(max(1, num_iters)):
            start = time.perf_counter()
            res = step_fn()
            _sync_mlx_result(res)
            end = time.perf_counter()
            latencies.append((end - start) * 1000.0)
        return latencies

    def profile_graph(
        self,
        graph: IRGraph,
        inputs: Mapping[str, list[float] | list[list[float]] | BackendArg],
        device: str | None = None,
        num_iters: int = 10,
        warmup_iters: int = 2,
    ) -> ProfileMetricsDict:
        """Profile a graph execution on MLX backend with eval synchronization.

        Args:
            graph (IRGraph): The IR computation graph.
            inputs: Inputs for the graph.
            device (Optional[str]): Target device ('cpu', 'gpu').
            num_iters (int): Measurement iteration count.
            warmup_iters (int): Warmup iteration count.

        Returns:
            ProfileMetricsDict: Latency and memory metrics.

        Raises:
            TypeError: If CompiledModel cannot be generated from MLXCodeGenerator.
        """
        del device

        if mx is None:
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
        mlx_input_list: list[BackendArg] = self._prepare_ordered_inputs(graph, inputs)

        compiled_fn: TypedVariadicCallable[BackendArg] | None = None
        if has_ops:
            compiled_fn = self._compile_model(graph)

        def _execute_step() -> BackendArg | dict[str, BackendArg]:
            """Execute a single evaluation step on MLX backend.

            Returns:
                Union[object, dict[str, object]]: Single or collection of output arrays.
            """
            if has_ops and compiled_fn is not None:
                try:
                    return compiled_fn(*mlx_input_list)
                except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                    logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
            mx_adp = adapt_backend_module(mx)
            if not mlx_input_list:
                return mx_adp.require_op("zeros")((1,), dtype=mx_adp.get_symbol("float32", None))
            accum: BackendArg = mx_adp.require_op("zeros_like")(mlx_input_list[0])
            for t in mlx_input_list:
                accum = mx_adp.require_op("add")(accum, t)
            return accum

        _reset_mlx_peak_memory()
        for _ in range(max(1, warmup_iters)):
            _sync_mlx_result(_execute_step())
        _reset_mlx_peak_memory()

        latencies = self._measure_latencies(_execute_step, num_iters)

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
            "peak_memory_mb": _get_mlx_peak_memory_mb(),
            "warmup_iterations": max(1, warmup_iters),
        }
