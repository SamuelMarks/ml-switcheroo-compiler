"""ISO C++17 code generator and native compilation runner for CPU fallback.

This backend compiles computational graphs into ISO C++17 compute kernels using
system C++ compilers (clang++ or g++) with OpenMP SIMD vectorization and aligned
memory allocations into dynamically loaded shared libraries via ctypes.
"""

from __future__ import annotations

import ctypes as ctypes
import os as os
import subprocess as subprocess
import tempfile as tempfile
from collections.abc import Sequence

import yaml
from ml_switcheroo_ir import IRGraph, IRNode, LogicalGraph, LogicalNode, is_non_bool_int

from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    AttrType as AttrType,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    _as_attr_d1 as _as_attr_d1,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    _as_attr_leaf as _as_attr_leaf,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    _as_attr_val as _as_attr_val,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    _AttrD1 as _AttrD1,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    _AttrLeaf as _AttrLeaf,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    _CppGenBase as _CppGenBase,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    _node_attrs_dict as _node_attrs_dict,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    _node_inputs_list as _node_inputs_list,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    get_supported_mlir_dialects as get_supported_mlir_dialects,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_base import (
    validate_mlir_operation as validate_mlir_operation,
)
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_gen_dispatch import _CppGenDispatch as _CppGenDispatch
from ml_switcheroo_compiler.backends.llvm_cpp._cpp_runner import LLVMCPPRunner as LLVMCPPRunner
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module
from ml_switcheroo_compiler.backends.registry import register_backend
from ml_switcheroo_compiler.core.shape import VariadicCallableProtocol
from ml_switcheroo_compiler.ir.core import as_opt_graph, clone_logical_node

_CPP_RANK_SENSITIVE_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "Sub",
        "Subtract",
        "Mul",
        "Multiply",
        "Div",
        "Divide",
        "TrueDivide",
        "Max",
        "Maximum",
        "Min",
        "Minimum",
        "Pow",
        "Power",
        "Equal",
        "Greater",
        "GreaterOrEqual",
        "GreaterEqual",
        "Less",
        "LessOrEqual",
        "LessEqual",
        "Where",
    }
)


def _extract_cpp_concrete_shape(raw_shape: BackendArg) -> tuple[int, ...]:
    """Extract an all-integer concrete shape tuple from ``shape_metadata`` or ``TensorSpec.shape``.

    Args:
        raw_shape (BackendArg): Candidate shape metadata sequence.

    Returns:
        tuple[int, ...]: Concrete integer dimensions or ``()`` if symbolic/empty.
    """
    if isinstance(raw_shape, Sequence) and not isinstance(raw_shape, (str, bytes)):
        dims = [int(d) for d in raw_shape if is_non_bool_int(d)]
        if len(dims) == len(raw_shape):
            return tuple(dims)
    return ()


def _flatten_cpp_constant_floats(raw_val: BackendArg) -> list[float]:
    """Flatten a nested numeric sequence attribute into row-major C++ ``float`` values.

    Args:
        raw_val (BackendArg): Scalar or nested sequence value from a ``Constant`` node.

    Returns:
        list[float]: Flattened numeric values.
    """
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return [float(raw_val)]
    if isinstance(raw_val, bool):
        return [1.0 if raw_val else 0.0]
    if isinstance(raw_val, (list, tuple)):
        acc: list[float] = []
        for item in raw_val:
            acc.extend(_flatten_cpp_constant_floats(item))
        return acc
    return []


def align_elementwise_ranks_for_cpp(graph: IRGraph) -> IRGraph:
    """Pad lower-rank broadcast operands with leading-``1`` ``Reshape`` nodes for ``NDArrayView``.

    Args:
        graph (IRGraph): Lowered computation graph for ``llvm_cpp``.

    Returns:
        IRGraph: Cloned graph with rank-aligned elementwise operands (or ``graph`` if unchanged).
    """
    if not graph.nodes:
        return graph
    known_shapes: dict[str, tuple[int, ...]] = {
        inp_id: _extract_cpp_concrete_shape(spec.shape) for inp_id, spec in graph.input_specs.items()
    }
    rebuilt_nodes: dict[str, LogicalNode] = {}
    pad_idx = 0
    changed = False

    for node_id, raw_node in graph.nodes.items():
        node = clone_logical_node(raw_node)
        node_shape = _extract_cpp_concrete_shape(node.shape_metadata)
        if node.op_type in ("Input", "Constant", "Parameter"):
            if node_id not in known_shapes or len(node_shape) > 0:
                known_shapes[node_id] = node_shape
            rebuilt_nodes[node_id] = node
            continue

        target_rank = len(node_shape)
        if node.op_type in _CPP_RANK_SENSITIVE_OPS and target_rank >= 1:
            updated_inputs: list[str] = []
            for inp_ref in node.inputs:
                base_ref = inp_ref.split(":", 1)[0]
                in_shape = known_shapes.get(base_ref)
                if in_shape is not None and 0 < len(in_shape) < target_rank:
                    padded_shape = (1,) * (target_rank - len(in_shape)) + in_shape
                    reshape_id = f"bcast_pad_{pad_idx}"
                    pad_idx += 1
                    changed = True
                    rebuilt_nodes[reshape_id] = LogicalNode(
                        id=reshape_id,
                        op_type="Reshape",
                        domain="ai.onnx",
                        inputs=[inp_ref],
                        outputs=[reshape_id],
                        attributes={"shape": list(padded_shape)},
                        shape_metadata=padded_shape,
                    )
                    known_shapes[reshape_id] = padded_shape
                    updated_inputs.append(reshape_id)
                else:
                    updated_inputs.append(inp_ref)
            node.inputs = updated_inputs

        rebuilt_nodes[node_id] = node
        known_shapes[node_id] = node_shape
        for out_name in node.outputs:
            known_shapes[out_name] = node_shape

    if not changed:
        return graph
    cloned = LogicalGraph(
        name=graph.name,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        input_specs=dict(graph.input_specs),
        initializers=dict(graph.initializers),
        attributes=dict(graph.attributes),
        metadata=dict(graph.metadata),
    )
    cloned.nodes.update(rebuilt_nodes)
    return cloned


@register_backend("llvm_cpp")
class CppGenerator(_CppGenDispatch):
    """High-performance C++17 backend generator compiling kernels via system compilers (clang++/g++)."""

    def _emit_undeclared_graph_inputs(self, graph_to_use: IRGraph) -> int:
        """Emit ``NDArrayView`` declarations for ``graph_to_use.inputs`` lacking explicit ``Input`` nodes.

        Args:
            graph_to_use (IRGraph): Target lowered computation graph.

        Returns:
            int: Next available input buffer index.
        """
        inp_idx = 0
        declared_inputs: set[str] = {n.id for n in graph_to_use.nodes.values() if n.op_type == "Input"}
        for raw_inp in graph_to_use.inputs:
            if raw_inp not in declared_inputs:
                spec = graph_to_use.input_specs.get(raw_inp)
                dims = [int(d) if isinstance(d, int) else 1 for d in spec.shape] if spec is not None else [1]
                shape_str = "{" + ",".join(map(str, dims or [1])) + "}"
                self.lines.append(f"    NDArrayView<float> {raw_inp}({shape_str}); // Input")
                self.lines.append(f"    if (inputs && inputs[{inp_idx}]) {{")
                self.lines.append(
                    f"        std::memcpy({raw_inp}.data.data(), inputs[{inp_idx}], {raw_inp}.size() * sizeof(float));"
                )
                self.lines.append("    }")
                inp_idx += 1
        return inp_idx

    def generate(self, graph: IRGraph | None = None) -> str:
        """Generate C++ code from an IR graph.

        Args:
            graph (IRGraph | None): The logical graph to convert.

        Returns:
            str: The generated C++ source code.
        """
        tmpl_path: str = os.path.join(os.path.dirname(__file__), "cpp_templates.yaml")
        with open(tmpl_path) as f:
            data: dict[str, str] = yaml.safe_load(f)
        prelude: str = data.get("prelude", "")
        self.lines = prelude.strip().split("\n")

        self.lines.append(
            'extern "C" void compute_graph(const float** inputs = nullptr, float** outputs = nullptr, '
            "const int64_t* shapes = nullptr) {"
        )

        graph_to_use: IRGraph | None = graph if graph is not None else self.graph
        if not graph_to_use:
            graph_to_use = IRGraph()
        else:
            from ml_switcheroo_compiler.transforms.passes.decompose_composite_nn import (
                canonicalize_op_names_pass,
                decompose_composite_nn_ops_pass,
            )

            graph_to_use = align_elementwise_ranks_for_cpp(
                decompose_composite_nn_ops_pass(
                    canonicalize_op_names_pass(graph_to_use, target_backend="llvm_cpp"),
                    capability_bundle="llvm_cpp",
                )
            )

        max_offset: int = 0
        for node in graph_to_use.nodes.values():
            raw_offset = node.attributes.get("buffer_offset")
            raw_size = node.attributes.get("buffer_size")
            offset: int | None = int(raw_offset) if isinstance(raw_offset, (int, float)) else None
            size: int | None = int(raw_size) if isinstance(raw_size, (int, float)) else None
            if offset is not None and size is not None:
                max_offset = max(max_offset, offset + size)

        if max_offset > 0:
            self.lines.append(f"    // Allocate global arena buffer of size {max_offset} bytes")
            self.lines.append(f"    AlignedBuffer<uint8_t> global_arena({max_offset});")

        inp_idx = self._emit_undeclared_graph_inputs(graph_to_use)
        for _, node in graph_to_use.nodes.items():
            if node.op_type == "Input":
                self._visit_node(node, graph_to_use)
                self.lines.append(f"    if (inputs && inputs[{inp_idx}]) {{")
                self.lines.append(
                    f"        std::memcpy({node.id}.data.data(), inputs[{inp_idx}], {node.id}.size() * sizeof(float));"
                )
                self.lines.append("    }")
                inp_idx += 1
            else:
                self._visit_node(node, graph_to_use)

        out_idx = 0
        raw_outs = adapt_backend_module(graph_to_use).get_symbol("outputs", [])
        for out_name_raw in raw_outs if isinstance(raw_outs, (list, tuple)) else []:
            out_name = str(out_name_raw)
            if out_name in graph_to_use.nodes:
                clean_out = graph_to_use.nodes[out_name].id
                self.lines.append(f"    if (outputs && outputs[{out_idx}]) {{")
                self.lines.append(
                    f"        std::memcpy(outputs[{out_idx}], {clean_out}.data.data(), {clean_out}.size() * "
                    "sizeof(float));"
                )
                self.lines.append("    }")
                out_idx += 1

        self.lines.append("}")
        return "\n".join(self.lines)

    def _visit_if_op(self, node: IRNode, graph_to_use: IRGraph | None = None) -> None:
        """Execute visit if op for compiler processing.

        Args:
            node (IRNode): Input `node` argument (node).
            graph_to_use (IRGraph | None): Input `graph_to_use` argument (graph to use).
        """
        from ml_switcheroo_compiler.backends.llvm_cpp.cpp_provider import get_cpp_template
        from ml_switcheroo_compiler.core.errors import require_invariant

        require_invariant(len(node.inputs) >= 1, "backends.llvm_cpp", "if_op_has_cond_input", node.id)
        cond_var: str = node.inputs[0]

        then_lines: list[str] = []
        then_graph: IRGraph | None = as_opt_graph(node.attributes.get("then_branch"))
        if then_graph:
            old_lines = self.lines
            self.lines = then_lines
            for _, sub_node in then_graph.nodes.items():
                self._visit_node(sub_node, graph_to_use)
            self.lines = old_lines

        else_lines: list[str] = []
        else_graph: IRGraph | None = as_opt_graph(node.attributes.get("else_branch"))
        if else_graph:
            old_lines = self.lines
            self.lines = else_lines
            for _, sub_node in else_graph.nodes.items():
                self._visit_node(sub_node, graph_to_use)
            self.lines = old_lines

        template = get_cpp_template("if_op")
        body = str(template["body"]).format(
            cond_var=cond_var,
            then_body="\n".join(then_lines) + "\n" if then_lines else "",
            else_body="\n".join(else_lines) + "\n" if else_lines else "",
        )
        self.lines.extend(body.strip().split("\n"))

    def _collect_subgraph_lines(self, subgraph: IRGraph | None, graph_to_use: IRGraph | None) -> list[str]:
        """Collect emitted C++ lines for a subgraph branch.

        Args:
            subgraph (IRGraph | None): The branch subgraph to traverse.
            graph_to_use (IRGraph | None): The enclosing computational graph.

        Returns:
            list[str]: Collected C++ source lines for the subgraph.
        """
        branch_lines: list[str] = []
        if subgraph:
            old_lines = self.lines
            self.lines = branch_lines
            for _, sub_node in subgraph.nodes.items():
                self._visit_node(sub_node, graph_to_use)
            self.lines = old_lines
        return branch_lines

    def _emit_loop_annotations(self, attrs: dict[str, AttrType]) -> None:
        """Emit loop option comments and OpenMP pragma directives.

        Args:
            attrs (dict[str, AttrType]): Loop node attributes dictionary.
        """
        max_iters = attrs.get("maximum_iterations") or attrs.get("max_iters")
        parallel_iters = attrs.get("parallel_iterations")
        swap_memory = attrs.get("swap_memory")
        shape_invariants = attrs.get("shape_invariants")
        annotations: list[str] = []
        for key, val in (
            ("parallel_iterations", parallel_iters),
            ("swap_memory", swap_memory),
            ("maximum_iterations", max_iters),
            ("shape_invariants", shape_invariants),
        ):
            if val is not None:
                annotations.append(f"{key}={val}")
        if annotations:
            self.lines.append(f"    // Loop annotations: {', '.join(annotations)}")
        if parallel_iters is not None:
            self.lines.append(f"    #pragma omp parallel for num_threads({parallel_iters})")

    def _visit_loop_op(self, node: IRNode, graph_to_use: IRGraph | None = None) -> None:
        """Generate Loop or WhileLoop C++ code with dynamic loop options propagation.

        Args:
            node (IRNode): The loop IR node.
            graph_to_use (IRGraph | None): The computational graph to reference.
        """
        from ml_switcheroo_compiler.backends.llvm_cpp.cpp_provider import get_cpp_template

        attrs: dict[str, AttrType] = _node_attrs_dict(node)
        self._emit_loop_annotations(attrs)

        raw_attrs_e = adapt_backend_module(node).get_symbol("attributes", {})
        raw_cond: BackendArg = raw_attrs_e.get("cond") if isinstance(raw_attrs_e, dict) else None
        cond_graph: IRGraph | None = raw_cond if isinstance(raw_cond, IRGraph) else None
        cond_lines = self._collect_subgraph_lines(cond_graph, graph_to_use)

        raw_body: BackendArg = raw_attrs_e.get("body") if isinstance(raw_attrs_e, dict) else None
        body_graph: IRGraph | None = raw_body if isinstance(raw_body, IRGraph) else None
        body_lines = self._collect_subgraph_lines(body_graph, graph_to_use)

        template = get_cpp_template("loop_op")
        body = str(template["body"]).format(
            cond_body="\n".join(cond_lines) + "\n" if cond_lines else "",
            loop_body="\n".join(body_lines) + "\n" if body_lines else "",
        )
        self.lines.extend(body.strip().split("\n"))

    def _visit_node(self, node: IRNode, graph_to_use: IRGraph | None = None) -> None:
        """Visit a node and emit C++ code.

        Args:
            node (IRNode): The IR node to visit.
            graph_to_use (IRGraph | None): The graph.
        """
        op: str = node.op_type

        if op == "Input":
            raw_offset = node.attributes.get("buffer_offset")
            offset: int | None = int(raw_offset) if isinstance(raw_offset, (int, float, str)) else None
            offset_str: str = f", global_arena.data() + {offset}" if offset is not None else ""
            out_shape_str: str = "{" + ",".join(map(str, self._get_shape(node))) + "}"
            self.lines.append(f"    NDArrayView<float> {node.id}({out_shape_str}{offset_str}); // Input")
            return
        if op in ("Constant", "Parameter"):
            raw_val = node.attributes.get("value", 0.0)
            out_shape_str = "{" + ",".join(map(str, self._get_shape(node))) + "}"
            self.lines.append(f"    NDArrayView<float> {node.id}({out_shape_str});")
            if isinstance(raw_val, (list, tuple)):
                flat_vals = _flatten_cpp_constant_floats(raw_val)
                if flat_vals:
                    init_lit = ", ".join(
                        (f"{v:.8g}f" if ("." in f"{v:.8g}" or "e" in f"{v:.8g}") else f"{v:.8g}.0f") for v in flat_vals
                    )
                    self.lines.append(f"    {{ const float _init_{node.id}[] = {{{init_lit}}};")
                    self.lines.append(
                        f"      for(size_t i=0; i<{node.id}.size() && i<{len(flat_vals)}; ++i) "
                        f"{node.id}.data[i] = _init_{node.id}[i]; }}"
                    )
                    return
            val: float = float(raw_val) if isinstance(raw_val, (int, float, str)) else 0.0
            self.lines.append(f"    for(size_t i=0; i<{node.id}.size(); ++i) {node.id}.data[i] = {val};")
            return
        if op == "Output":
            self.lines.append(f"    // Output {node.inputs[0]}")
            return
        if self._dispatch_named_op(node, graph_to_use):
            return

        mapping = self._resolve_cpp_op_mapping(node, op)
        if not mapping:
            self._dispatch_unmapped_op_fallback(node, op)
        else:
            self._emit_mapped_cpp_template(node, graph_to_use, mapping)

    def compile(self, code: str) -> VariadicCallableProtocol:
        """Compile the generated C++ code into a shared library.

        Args:
            code (str): The C++ source code.

        Returns:
            VariadicCallableProtocol: An executable function that wraps the compiled library.
        """
        runner = LLVMCPPRunner()
        return runner.compile_and_load(code, entry_point="compute_graph")

    def execute(self, graph: IRGraph, *args: AttrType, **kwargs: AttrType) -> str:
        """Execute the graph using the C++ generator.

        Args:
            graph (IRGraph): The IR Graph.
            *args (AttrType): Args.
            **kwargs (AttrType): Kwargs.

        Returns:
            str: Result of execution.
        """
        code: str = self.generate(graph)
        executable = self.compile(code)
        return str(executable())

    def _compile_aot_impl(self, graph: IRGraph, **kwargs: BackendArg) -> VariadicCallableProtocol:
        """Compile IRGraph into a native shared library and return callable C++ execution wrapper.

        Args:
            graph (IRGraph): Target computational graph.
            **kwargs (BackendArg): Compiler options.

        Returns:
            VariadicCallableProtocol: Executable wrapper.
        """
        code = self.generate(graph)
        comp = str(kwargs["compiler"]) if "compiler" in kwargs and kwargs["compiler"] else None
        runner = LLVMCPPRunner(compiler=comp)
        return runner.compile_and_load(code, entry_point="compute_graph")


LLVMCPPGenerator = CppGenerator
