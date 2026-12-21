"""Provide utilities for debugging tensor shapes and visualizing logical IR graphs.

This module includes functions to trace model execution shapes into Markdown tables, as
well as export logical graphs to Graphviz DOT and HTML formats for visualization
"""

from __future__ import annotations

import os
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_ir import LogicalGraph

from ml_switcheroo_compiler import ops
from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, ShapeDim
from ml_switcheroo_compiler.tracing.state import global_tracing_state

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.core.tensor import Tensor


@typing.runtime_checkable
class _ShapedOutputProtocol(typing.Protocol):
    """Protocol for traced outputs exposing a `shape` attribute."""

    @property
    def shape(self) -> Sequence[ShapeDim]:
        """Return output shape.

        Returns:
            Sequence[ShapeDim]: Shape sequence.
        """
        ...


_FORMATTERS: dict[str, dict[str, str]] = {}


def _load_formatters() -> None:
    """Load formatters dictionary from compiler manifests or disk override."""
    global _FORMATTERS
    if not _FORMATTERS:
        yaml_path = os.path.join(os.path.dirname(__file__), "formatters.yaml")
        loaded = (
            read_structured_file(yaml_path)
            if os.path.exists(yaml_path)
            else get_manifest_entry_dict("runtime_schemas", "diagnostics/formatters")
        )
        if isinstance(loaded, Mapping):
            _FORMATTERS = {
                str(section): {str(k): str(v) for k, v in val.items()}
                for section, val in loaded.items()
                if isinstance(val, Mapping)
            }


def debug_shapes(
    model_func: Callable[[Tensor], OpValue] | OpValue,
    input_shape: tuple[int, ...],
) -> str:
    """Trace the execution of a model function to debug and document tensor shapes.

    Args:
        model_func (Callable[[Tensor], OpValue] | OpValue): Model callable taking a dummy input
            tensor and returning an output.
        input_shape (tuple[int, ...]): Input `input_shape` argument (input shape).

    Returns:
        str: Computed `str` output.
    """
    _load_formatters()
    fmt = _FORMATTERS.get("markdown_table", {})
    header = fmt.get("header", "| Node | Shape | DType |\n|---|---|---|\n")
    row_fmt = fmt.get("row", "| {name} | {shape} | {dtype} |\n")

    res = header
    global_tracing_state.start_tracing()
    try:
        dummy_input = ops.zeros(input_shape, dtype=DType.Float64)
        res += row_fmt.format(name="input", shape=input_shape, dtype="float64")

        from ml_switcheroo_compiler.core.shape import require_variadic_callable

        callable_model = require_variadic_callable(model_func, "diagnostics.shape_debugger", "model_func")
        raw_out = callable_model(dummy_input)
        if isinstance(raw_out, _ShapedOutputProtocol):
            res += row_fmt.format(name="output", shape=raw_out.shape, dtype="float64")
        else:
            res += row_fmt.format(name="output", shape="unknown", dtype="float64")
    except RuntimeError:
        res = header
    finally:
        global_tracing_state.stop_tracing()

    return res


def to_graphviz(graph: LogicalGraph) -> str:
    """Convert a logical IR graph into a Graphviz DOT format string.

    Args:
        graph (LogicalGraph): Input `graph` argument (graph).

    Returns:
        str: Computed `str` output.
    """
    _load_formatters()
    fmt = _FORMATTERS.get("graphviz", {})
    header = fmt.get("header", "digraph G {\n")
    node_fmt = fmt.get("node", '  "{nid}" [label="{op_type}"];\n')
    edge_fmt = fmt.get("edge", '  "{inp}" -> "{nid}";\n')
    footer = fmt.get("footer", "}\n")

    dot = header
    for nid, node in graph.nodes.items():
        dot += node_fmt.format(nid=nid, op_type=node.op_type)
        for inp in node.inputs:
            dot += edge_fmt.format(inp=inp, nid=nid)
    dot += footer
    return dot


def to_html(graph: LogicalGraph) -> str:
    """Convert a logical IR graph into an HTML visualization.

    Args:
        graph (LogicalGraph): Input `graph` argument (graph).

    Returns:
        str: Computed `str` output.
    """
    _load_formatters()
    fmt = _FORMATTERS.get("html", {})
    return fmt.get("template", "<html><body><h1>IR Graph</h1></body></html>")
