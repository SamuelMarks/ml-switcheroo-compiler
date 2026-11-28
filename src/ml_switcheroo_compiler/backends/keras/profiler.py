"""Keras backend profiler for runtime execution and memory benchmarking."""

from __future__ import annotations

import logging
import resource
import sys
import time
import typing
from collections.abc import Callable, Mapping

from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    coerce_int,
    coerce_opt_callable,
)
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module
from ml_switcheroo_compiler.benchmarks.metrics import ProfileMetricsDict
from ml_switcheroo_compiler.core.shape import TypedVariadicCallable

try:
    import keras as keras
except ImportError:
    keras = None

from ml_switcheroo_ir import IRGraph

from ml_switcheroo_compiler.core.utils.graph_utils import topological_sort


@typing.runtime_checkable
class _NumpyCallableProtocol(typing.Protocol):
    """Protocol for tensors exposing `.numpy()`."""

    def numpy(self) -> BackendArg:
        """Convert tensor to host NumPy array.

        Returns:
            BackendArg: Host NumPy array.
        """
        ...


def _is_numpy_callable(val: BackendArg) -> typing.TypeGuard[_NumpyCallableProtocol]:
    """Check whether `val` exposes a `.numpy` attribute.

    Args:
        val (BackendArg): Candidate tensor value.

    Returns:
        bool: True if `val` has a `.numpy` attribute.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _NumpyCallableProtocol)
    return found or is_mock_with_attrs(val, "numpy")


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


def _get_keras_peak_memory_mb() -> float:
    """Retrieve peak device memory usage in megabytes for Keras backend.

    Returns:
        float: Peak memory allocation in megabytes.
    """
    if keras is not None and adapt_backend_module(keras).resolve_symbol("backend")[0]:
        from ml_switcheroo_compiler.backends.registry import BackendRegistry

        try:
            torch_mod = BackendRegistry.try_load_optional_module("torch")
            if (
                torch_mod is not None
                and adapt_backend_module(torch_mod).has_symbol("cuda.is_available")
                and bool(adapt_backend_module(torch_mod).require_op("cuda.is_available")())
            ):
                alloc = adapt_backend_module(torch_mod).require_op("cuda.max_memory_allocated")()
                return float(coerce_int(alloc) / (1024.0 * 1024.0))
        except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        try:
            tf_mod = BackendRegistry.try_load_optional_module("tensorflow")
            if tf_mod is not None and adapt_backend_module(tf_mod).has_symbol("config.experimental.get_memory_info"):
                mem_info: BackendArg = adapt_backend_module(tf_mod).require_op("config.experimental.get_memory_info")(
                    "GPU:0"
                )
                if isinstance(mem_info, Mapping) and "peak" in mem_info and coerce_int(mem_info["peak"]) > 0:
                    return float(coerce_int(mem_info["peak"])) / (1024.0 * 1024.0)
        except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
    return _get_process_memory_mb()


def _sync_keras_result(result: BackendArg | list[BackendArg] | tuple[BackendArg, ...] | dict[str, BackendArg]) -> None:
    """Force evaluation synchronization of Keras execution output.

    Args:
        result (BackendArg | list[BackendArg] | tuple[BackendArg, ...] | dict[str, BackendArg]):
            Evaluated tensor or collection.
    """
    if keras is None:
        return
    if isinstance(result, dict):
        for val in result.values():
            _sync_keras_result(val)
    elif isinstance(result, (list, tuple)):
        for item in result:
            _sync_keras_result(item)
    elif (
        adapt_backend_module(keras).resolve_symbol("ops")[0]
        and adapt_backend_module(keras.ops).resolve_symbol("convert_to_numpy")[0]
        and callable(keras.ops.convert_to_numpy)
    ):
        try:
            _ = keras.ops.convert_to_numpy(result)
        except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
    else:
        raw_res: BackendArg = result
        if _is_numpy_callable(raw_res) and callable(raw_res.numpy):
            try:
                _ = raw_res.numpy()
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)


def _compute_metrics(
    latencies: list[float],
    peak_mem: float,
    warmup_iters: int,
) -> ProfileMetricsDict:
    """Compute statistical latency percentiles and format metrics payload.

    Args:
        latencies (list[float]): Raw measured step latencies in milliseconds.
        peak_mem (float): Measured peak memory usage in megabytes.
        warmup_iters (int): Warmup iteration count.

    Returns:
        ProfileMetricsDict: Aggregated metrics.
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
        "peak_memory_mb": peak_mem,
        "warmup_iterations": max(1, warmup_iters),
    }


class KerasProfiler:
    """Provides execution timing and peak memory profiling for Keras models."""

    def _prepare_inputs(
        self,
        graph: IRGraph,
        inputs: Mapping[str, list[float] | list[list[float]] | BackendArg],
    ) -> list[BackendArg]:
        """Convert inputs into topologically ordered Keras-compatible tensor inputs.

        Args:
            graph (IRGraph): IR computation graph.
            inputs: Named input data structures.

        Returns:
            list[object]: Topologically ordered list of tensor inputs.
        """
        if keras is None:
            return []

        keras_inputs_dict: dict[str, BackendArg] = {}
        for k, val in inputs.items():
            if (
                adapt_backend_module(keras).resolve_symbol("ops")[0]
                and adapt_backend_module(keras.ops).resolve_symbol("convert_to_tensor")[0]
            ):
                keras_inputs_dict[k] = keras.ops.convert_to_tensor(val, dtype="float32")
            else:
                keras_inputs_dict[k] = val

        sorted_nodes = topological_sort(graph) if graph.nodes else []
        input_keys = [n.id for n in sorted_nodes if n.op_type == "Input"]
        if input_keys and all(k in keras_inputs_dict for k in input_keys):
            return [keras_inputs_dict[k] for k in input_keys]
        return list(keras_inputs_dict.values())

    def _compile_model(self, graph: IRGraph) -> TypedVariadicCallable[BackendArg] | None:
        """Compile an IRGraph into an executable Keras Model or callable.

        Args:
            graph (IRGraph): The IR computation graph.

        Returns:
            Optional[TypedVariadicCallable[object]]: Executable model callable.

        Raises:
            TypeError: If get_model cannot be resolved from the generated code.
        """
        from ml_switcheroo_compiler.backends._module_loader import load_generated_code
        from ml_switcheroo_compiler.backends.keras.generator import KerasCodeGenerator

        code: str = KerasCodeGenerator(graph).generate()
        ns = load_generated_code(code)
        get_model = ns.get("get_model")
        if not callable(get_model):
            raise TypeError("Failed to generate valid get_model function from KerasCodeGenerator")
        model = get_model()
        return coerce_opt_callable(model)

    def _build_step_fn(
        self,
        has_ops: bool,
        compiled_model: TypedVariadicCallable[BackendArg] | None,
        keras_inputs: list[BackendArg],
    ) -> Callable[[], BackendArg]:
        """Build a single evaluation step callable for Keras backend.

        Args:
            has_ops (bool): Whether graph has operations.
            compiled_model (TypedVariadicCallable[BackendArg] | None): Compiled model callable.
            keras_inputs (list[BackendArg]): List of prepared Keras tensor inputs.

        Returns:
            Callable[[], object]: Step execution callable.
        """

        def _execute_step() -> BackendArg:
            """Execute a single evaluation step on Keras backend.

            Returns:
                BackendArg: Output tensor or accumulation.
            """
            if has_ops and compiled_model is not None:
                if len(keras_inputs) == 1:
                    res = compiled_model(keras_inputs[0])
                else:
                    res = compiled_model(keras_inputs)
                _sync_keras_result(res)
                return res

            if not keras_inputs:
                if (
                    adapt_backend_module(keras).resolve_symbol("ops")[0]
                    and adapt_backend_module(keras.ops).resolve_symbol("zeros")[0]
                ):
                    from ml_switcheroo_compiler.backends.eager_registry import require_callable

                    return require_callable(keras.ops.zeros)((1,), dtype="float32")
                return 0.0

            accum: BackendArg = keras_inputs[0]
            if (
                adapt_backend_module(keras).resolve_symbol("ops")[0]
                and adapt_backend_module(keras.ops).resolve_symbol("add")[0]
            ):
                from ml_switcheroo_compiler.backends.eager_registry import require_callable

                accum = require_callable(keras.ops.zeros_like)(keras_inputs[0])
                for t in keras_inputs:
                    accum = require_callable(keras.ops.add)(accum, t)
            _sync_keras_result(accum)
            return accum

        return _execute_step

    def profile_graph(
        self,
        graph: IRGraph,
        inputs: Mapping[str, list[float] | list[list[float]] | BackendArg],
        device: str | None = None,
        num_iters: int = 10,
        warmup_iters: int = 2,
    ) -> ProfileMetricsDict:
        """Profile a graph execution on Keras backend with synchronization.

        Args:
            graph (IRGraph): The IR computation graph.
            inputs: Named input tensors or buffers.
            device (Optional[str]): Execution device identifier.
            num_iters (int): Measurement iteration count.
            warmup_iters (int): Warmup iteration count.

        Returns:
            ProfileMetricsDict: Latency and peak memory metrics.
        """
        del device

        if keras is None:
            return _compute_metrics([0.0] * num_iters, _get_process_memory_mb(), warmup_iters)

        keras_inputs = self._prepare_inputs(graph, inputs)
        has_ops: bool = bool(graph.nodes and any(n.op_type != "Input" for n in graph.nodes.values()))

        compiled_model: TypedVariadicCallable[BackendArg] | None = None
        if has_ops:
            try:
                compiled_model = self._compile_model(graph)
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
                compiled_model = None

        step_fn = self._build_step_fn(has_ops, compiled_model, keras_inputs)

        for _ in range(max(1, warmup_iters)):
            _ = step_fn()

        latencies: list[float] = []
        for _ in range(max(1, num_iters)):
            start = time.perf_counter()
            _ = step_fn()
            end = time.perf_counter()
            latencies.append((end - start) * 1000.0)

        return _compute_metrics(latencies, _get_keras_peak_memory_mb(), warmup_iters)
