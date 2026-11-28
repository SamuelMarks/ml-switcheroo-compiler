"""Public package exports and initialization for `ml_switcheroo_compiler.tracing`."""

from __future__ import annotations

from ml_switcheroo_compiler.tracing.autograph import (
    LoopOptions,
    do_not_convert,
    set_loop_options,
)
from ml_switcheroo_compiler.tracing.tracer import (
    OnDeviceTraceTensor,
    OnDeviceTraceTensorProtocol,
    ProxyTensor,
    TracerSession,
    TracerTape,
    get_trace_count,
    global_tracing_state,
    increment_trace_count,
    reset_trace_count,
    trace_callable_to_proven_graph,
)

__all__ = [
    "LoopOptions",
    "OnDeviceTraceTensor",
    "OnDeviceTraceTensorProtocol",
    "ProxyTensor",
    "TracerSession",
    "TracerTape",
    "do_not_convert",
    "get_trace_count",
    "global_tracing_state",
    "increment_trace_count",
    "reset_trace_count",
    "set_loop_options",
    "trace_callable_to_proven_graph",
]
