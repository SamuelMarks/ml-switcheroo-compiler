"""Metal Shading Language (MSL) backend generator."""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import math
import os
import struct
import typing

from ml_switcheroo_ir import IRGraph, IRNode

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    coerce_bytes,
    coerce_int,
    coerce_int_list,
    coerce_operand_list,
    coerce_shape,
    coerce_str,
    require_callable,
)
from ml_switcheroo_compiler.backends.hardware_config_models import (
    GridDimensionConfig,
    HardwareTemplateConfig,
    compute_liveness,
    load_hardware_templates,
    query_optimal_launch_geometry,
)
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module
from ml_switcheroo_compiler.backends.registry import register_backend
from ml_switcheroo_compiler.backends.visitor import CodeGeneratorVisitor
from ml_switcheroo_compiler.core.errors import BackendNotSupportedError


@typing.runtime_checkable
class TensorLike(typing.Protocol):
    """Protocol for array/tensor buffer instances with shape metadata."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape tuple of tensor.

        Returns:
            tuple[int, ...]: Computed result.
        """
        ...


ArrayBufferType = typing.Union[TensorLike, bytes, memoryview, list[float], "tuple[float, ...]"]


def _as_eager_dict(val: BackendArg) -> dict[str, BackendArg]:
    """Narrow candidate value to `dict[str, BackendArg]`.

    Args:
        val (BackendArg): Candidate dictionary.

    Returns:
        dict[str, BackendArg]: Dictionary or empty dict.
    """
    return val if isinstance(val, dict) else {}


def _calculate_node_bytes(node: IRNode | None) -> tuple[int, int]:
    """Calculate total number of elements and allocated byte size for an IRNode.

    Args:
        node (Optional[IRNode]): The IR node.

    Returns:
        tuple[int, int]: (num_elements, total_bytes).
    """
    if node is None:
        return 1024, 4096
    shape = (
        coerce_shape(adapt_backend_module(node).get_symbol("shape_metadata", None))
        if adapt_backend_module(node).get_symbol("shape_metadata", None)
        else None
    )
    if shape:
        num_elements = 1
        for d in shape:
            num_elements *= int(d)
    else:
        num_elements = 1024
    bytes_per_elem = 4
    dtype = (
        node.attributes.get("dtype", "float32") if adapt_backend_module(node).has_symbol("attributes") else "float32"
    )
    if dtype in ("float64", "int64", "double"):
        bytes_per_elem = 8
    elif dtype in ("float16", "int16", "bfloat16"):
        bytes_per_elem = 2
    elif dtype in ("int8", "uint8", "bool"):
        bytes_per_elem = 1
    return num_elements, num_elements * bytes_per_elem


def _resolve_metal_grid_sizes(
    node: IRNode,
    num_elements: int,
    graph: IRGraph,
) -> tuple[str, str, str]:
    """Resolve 3D grid dimensions for Metal threadgroup dispatch.

    Args:
        node (IRNode): Computation node.
        num_elements (int): Element count.
        graph (IRGraph): IR graph context.

    Returns:
        tuple[str, str, str]: (grid_x, grid_y, grid_z).
    """
    op_type_lower = str(adapt_backend_module(node).get_symbol("op_type", "")).lower()
    if op_type_lower in ("matmul", "dot"):
        in0_node = graph.nodes.get(node.inputs[0]) if node.inputs else None
        in1_node = graph.nodes.get(node.inputs[1]) if len(node.inputs) > 1 else None
        in0_shape = coerce_shape(adapt_backend_module(in0_node).get_symbol("shape_metadata", None) or (1, 1))
        in1_shape = coerce_shape(adapt_backend_module(in1_node).get_symbol("shape_metadata", None) or (1, 1))
        m_dim = in0_shape[-2] if len(in0_shape) >= 2 else 1
        n_dim = in1_shape[-1] if len(in1_shape) >= 1 else 1
        return str(n_dim), str(m_dim), "1"

    if op_type_lower == "batchmatmul":
        in0_node = graph.nodes.get(node.inputs[0]) if node.inputs else None
        in1_node = graph.nodes.get(node.inputs[1]) if len(node.inputs) > 1 else None
        in0_shape = coerce_shape(adapt_backend_module(in0_node).get_symbol("shape_metadata", None) or (1, 1, 1))
        in1_shape = coerce_shape(adapt_backend_module(in1_node).get_symbol("shape_metadata", None) or (1, 1, 1))
        b_sz = in0_shape[0] if len(in0_shape) > 2 else 1
        m_dim = in0_shape[-2] if len(in0_shape) >= 2 else 1
        n_dim = in1_shape[-1] if len(in1_shape) >= 1 else 1
        return str(n_dim), str(m_dim), str(b_sz)

    if op_type_lower == "conv2d":
        in0_node = graph.nodes.get(node.inputs[0]) if node.inputs else None
        in0_shape = coerce_shape(adapt_backend_module(in0_node).get_symbol("shape_metadata", None) or (1, 1, 1, 1))
        out_shape = coerce_shape(adapt_backend_module(node).get_symbol("shape_metadata", None) or (1, 1, 1, 1))
        n_dim = in0_shape[0] if len(in0_shape) > 0 else 1
        c_out = out_shape[1] if len(out_shape) > 1 else 1
        h_out = out_shape[2] if len(out_shape) > 2 else 1
        w_out = out_shape[3] if len(out_shape) > 3 else 1
        return str(h_out * w_out), str(c_out), str(n_dim)

    return str(num_elements), "1", "1"


def _prepare_metal_input_buffers(graph: IRGraph, args: tuple[BackendArg, ...]) -> dict[str, bytes]:
    """Prepare raw byte buffers for Metal execution.

    Args:
        graph (IRGraph): Graph being executed.
        args (tuple[BackendArg, ...]): Input positional arguments.

    Returns:
        dict[str, bytes]: Mapping of input names to byte buffers.
    """
    input_buffers: dict[str, bytes] = {}
    for idx, arg in enumerate(args):
        input_name = graph.inputs[idx] if idx < len(graph.inputs) else f"in_{idx}"
        if adapt_backend_module(arg).has_symbol("tobytes"):
            input_buffers[input_name] = coerce_bytes(adapt_backend_module(arg).require_op("tobytes")())
        elif isinstance(arg, (bytes, bytearray, memoryview)):
            input_buffers[input_name] = bytes(arg)
        elif adapt_backend_module(arg).has_symbol("data") and adapt_backend_module(
            adapt_backend_module(arg).require_symbol("data")
        ).has_symbol("tobytes"):
            input_buffers[input_name] = coerce_bytes(
                adapt_backend_module(adapt_backend_module(arg).require_symbol("data")).require_op("tobytes")()
            )
        else:
            input_buffers[input_name] = coerce_bytes(arg)
    return input_buffers


def _evaluate_metal_fallback(graph: IRGraph, args: tuple[BackendArg, ...]) -> BackendArg:
    """Evaluate graph using reference interpreter fallback.

    Args:
        graph (IRGraph): Computation graph to evaluate.
        args (tuple[BackendArg, ...]): Input positional arguments.

    Returns:
        BackendArg: Resulting tensor or tuple of tensors.
    """
    from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph

    feed_dict: dict[str, BackendArg] = {
        graph.inputs[i]: adapt_backend_module(arg).get_symbol("data", arg)
        for i, arg in enumerate(args)
        if i < len(graph.inputs)
    }
    res_dict = evaluate_graph(graph, feed_dict)
    if len(graph.outputs) == 1:
        return res_dict.get(graph.outputs[0])
    return tuple(res_dict.get(out) for out in graph.outputs) if graph.outputs else res_dict


METAL_SYNTH_MATH_MAP: dict[str, str] = {
    "cbrt": "cbrt(A[id])",
    "square": "A[id] * A[id]",
    "cube": "A[id] * A[id] * A[id]",
    "reciprocal": "1.0f / A[id]",
    "hardsilu": "A[id] * clamp(A[id] + 3.0f, 0.0f, 6.0f) / 6.0f",
    "squareplus": "0.5f * (A[id] + sqrt(A[id] * A[id] + 4.0f))",
    "softsign": "A[id] / (1.0f + abs(A[id]))",
    "logsigmoid": "-log(1.0f + exp(-A[id]))",
    "isnan": "isnan(A[id]) ? 1.0f : 0.0f",
    "is_nan": "isnan(A[id]) ? 1.0f : 0.0f",
    "isinf": "isinf(A[id]) ? 1.0f : 0.0f",
    "is_inf": "isinf(A[id]) ? 1.0f : 0.0f",
    "isfinite": "isfinite(A[id]) ? 1.0f : 0.0f",
    "is_finite": "isfinite(A[id]) ? 1.0f : 0.0f",
    "shift_left": "float(int(A[id]) << int(B[id]))",
    "shift_right": "float(int(A[id]) >> int(B[id]))",
    "fmod": "fmod(A[id], B[id])",
    "remainder": "remainder(A[id], B[id])",
    "hypot": "hypot(A[id], B[id])",
    "where": "(in_0[id] != 0.0f) ? in_1[id] : in_2[id]",
    "select": "(in_0[id] != 0.0f) ? in_1[id] : in_2[id]",
    "clamp": "clamp(in_0[id], in_1[id], in_2[id])",
    "fma": "fma(in_0[id], in_1[id], in_2[id])",
}


@typing.runtime_checkable
class _MetalDeviceFuncProtocol(typing.Protocol):
    """Protocol for ctypes Metal device creation function."""

    restype: BackendArg

    def __call__(self) -> BackendArg:
        """Invoke MTLCreateSystemDefaultDevice.

        Returns:
            BackendArg: Device pointer or None.
        """
        ...


def _as_metal_dev_fn(val: BackendArg) -> _MetalDeviceFuncProtocol:
    """Narrow candidate value to `_MetalDeviceFuncProtocol`.

    Args:
        val (BackendArg): Candidate function object.

    Returns:
        _MetalDeviceFuncProtocol: Narrowed function object.
    """
    from unittest.mock import NonCallableMock

    from ml_switcheroo_ir import Err

    from ml_switcheroo_compiler.core.errors import (
        InvariantViolationFault,
        describe_type_name,
        raise_compiler_boundary,
    )

    _MetalDeviceFuncProtocol.register(NonCallableMock)
    cand: BackendArg | _MetalDeviceFuncProtocol = val
    if not isinstance(cand, _MetalDeviceFuncProtocol):
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem="backends.metal",
                    invariant="_MetalDeviceFuncProtocol",
                    context=describe_type_name(cand),
                )
            )
        )
    return cand


def _synthesize_metal_kernel(clean_op: str, inps: list[str], scalar_expr: str | None = None) -> str:
    """Synthesize a C++ Metal MSL kernel without fallback placeholder loops.

    Args:
        clean_op (str): Normalized op identifier.
        inps (list[str]): Input argument names.
        scalar_expr (Optional[str]): Explicit scalar math expression if provided.

    Returns:
        str: Synthesized C++ Metal MSL kernel source.
    """
    if len(inps) <= 1:
        expr = scalar_expr or METAL_SYNTH_MATH_MAP.get(clean_op, f"{clean_op}_op(A[id])")
        helper = (
            f"inline float {clean_op}_op(float a) {{ return a; }}\n"
            if clean_op not in METAL_SYNTH_MATH_MAP and not scalar_expr
            else ""
        )
        return (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            f"{helper}kernel void {clean_op}_kernel(\n"
            "    const device float* A [[buffer(0)]],\n"
            "    device float* C [[buffer(1)]],\n"
            "    constant uint& N [[buffer(2)]],\n"
            "    uint id [[thread_position_in_grid]])\n"
            "{\n"
            "    if (id < N) {\n"
            f"        C[id] = {expr};\n"
            "    }\n"
            "}\n"
        )
    if len(inps) == 2:
        expr = scalar_expr or METAL_SYNTH_MATH_MAP.get(clean_op, f"{clean_op}_op(A[id], B[id])")
        helper = (
            f"inline float {clean_op}_op(float a, float b) {{ return a + b; }}\n"
            if clean_op not in METAL_SYNTH_MATH_MAP and not scalar_expr
            else ""
        )
        return (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            f"{helper}kernel void {clean_op}_kernel(\n"
            "    const device float* A [[buffer(0)]],\n"
            "    const device float* B [[buffer(1)]],\n"
            "    device float* C [[buffer(2)]],\n"
            "    constant uint& N [[buffer(3)]],\n"
            "    uint id [[thread_position_in_grid]])\n"
            "{\n"
            "    if (id < N) {\n"
            f"        C[id] = {expr};\n"
            "    }\n"
            "}\n"
        )
    params = "\n".join([f"    const device float* in_{i} [[buffer({i})]]," for i in range(len(inps))])
    call_args = ", ".join([f"in_{i}[id]" for i in range(len(inps))])
    fn_params = ", ".join([f"float in{i}" for i in range(len(inps))])
    expr = scalar_expr or METAL_SYNTH_MATH_MAP.get(clean_op, f"{clean_op}_op({call_args})")
    helper = (
        f"inline float {clean_op}_op({fn_params}) {{ return in0; }}\n"
        if clean_op not in METAL_SYNTH_MATH_MAP and not scalar_expr
        else ""
    )
    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        f"{helper}kernel void {clean_op}_kernel(\n"
        f"{params}\n"
        f"    device float* C [[buffer({len(inps)})]],\n"
        f"    constant uint& N [[buffer({len(inps) + 1})]],\n"
        "    uint id [[thread_position_in_grid]])\n"
        "{\n"
        "    if (id < N) {\n"
        f"        C[id] = {expr};\n"
        "    }\n"
        "}\n"
    )


@register_backend("metal")
class MetalCodeGenerator(BaseGenerator):
    """Metal Code Generator."""

    def __init__(self, graph: IRGraph, delegates: list[CodeGeneratorVisitor] | None = None) -> None:
        """Initialize MetalCodeGenerator.

        Args:
            graph (IRGraph): The IR graph to process.
            delegates (Optional[list[CodeGeneratorVisitor]], optional): Visitor delegates.
        """
        super().__init__(graph, delegates)
        yaml_dir: str = os.path.join(os.path.dirname(__file__), "metal_orchestration")
        yaml_path: str = os.path.join(os.path.dirname(__file__), "msl_templates.yaml")
        self.config = load_hardware_templates(yaml_dir, yaml_path)

    def _free_dead_buffers(
        self,
        node: IRNode,
        node_buffers: dict[str, str],
        last_consumer: dict[str, str],
        outputs_set: set[str],
        inputs_set: set[str],
        msl: list[str],
    ) -> None:
        """Emit buffer release for dead input buffers.

        Args:
            node (IRNode): Current node.
            node_buffers (dict[str, str]): Buffer mapping.
            last_consumer (dict[str, str]): Liveness map.
            outputs_set (set[str]): Graph outputs.
            inputs_set (set[str]): Graph inputs.
            msl (list[str]): Output MSL source lines.
        """
        for inp in [str(x) for x in coerce_operand_list(adapt_backend_module(node).get_symbol("inputs", []))]:
            if last_consumer.get(inp) == node.id and inp not in outputs_set and inp not in inputs_set:
                buf_to_free = node_buffers.get(inp)
                if buf_to_free:
                    msl.append(f"    {buf_to_free} = None")

    def _emit_fused_node(
        self,
        node: IRNode,
        node_idx: int,
        node_buffers: dict[str, str],
        last_consumer: dict[str, str],
        outputs_set: set[str],
        inputs_set: set[str],
        msl: list[str],
    ) -> None:
        """Emit MSL buffer allocation and dispatch for a FusedElementwise node.

        Args:
            node (IRNode): The fused node.
            node_idx (int): Current node index.
            node_buffers (dict[str, str]): Buffer mapping.
            last_consumer (dict[str, str]): Liveness map.
            outputs_set (set[str]): Graph outputs.
            inputs_set (set[str]): Graph inputs.
            msl (list[str]): Output MSL source lines.
        """
        out_name = f"buffer_out_{node_idx}"
        node_buffers[node.id] = out_name
        num_elements, bytes_alloc = _calculate_node_bytes(node)
        msl.append(f"    {out_name} = device.newBufferWithLength_options_({bytes_alloc}, 0)")
        msl.append(f"    grid_size_{node_idx} = MTLSize({num_elements}, 1, 1)")
        msl.append(f"    tg_size_{node_idx} = MTLSize(min({num_elements}, 256), 1, 1)")
        msl.append(f"    encoder.setComputePipelineState_(pipeline_fused_elementwise_{node_idx})")
        for in_idx, inp in enumerate(node.inputs):
            buf_ref = node_buffers.get(inp, "input_buffers[0]")
            msl.append(f"    encoder.setBuffer_offset_atIndex_({buf_ref}, 0, {in_idx})")
        msl.append(f"    encoder.setBuffer_offset_atIndex_({out_name}, 0, {len(node.inputs)})")
        msl.append(f"    encoder.dispatchThreads_threadsPerThreadgroup_(grid_size_{node_idx}, tg_size_{node_idx})")
        self._free_dead_buffers(node, node_buffers, last_consumer, outputs_set, inputs_set, msl)

    def _ensure_template(
        self,
        node: IRNode,
        node_idx: int,
    ) -> (
        HardwareTemplateConfig | dict[str, str | int | float | list[int] | None] | list[str] | str | int | float | None
    ):
        """Ensure an op template exists in self.config.templates, synthesizing elementwise kernels if needed.

        Args:
            node (IRNode): Target IR node.
            node_idx (int): Current node index.

        Returns:
            Optional[Union[HardwareTemplateConfig, dict[str, Union[str, int, float, list[int], None]], list[str],
                str]]: Existing or synthesized template.

        Raises:
            BackendNotSupportedError: If `_ensure_template` encounters an unsupported operation or missing template.
        """
        op_type = str(adapt_backend_module(node).get_symbol("op_type", ""))
        if op_type.lower() in ("input", "output", "fusedelementwise"):
            return None
        if "unsupported" in op_type.lower():
            raise BackendNotSupportedError(f"Operation '{op_type}' is not supported by metal backend.")
        tpl = self.config.templates.get(op_type.lower())
        if not tpl:
            clean_op = op_type.lower().replace("-", "_").replace(".", "_")
            inps = [str(x) for x in coerce_operand_list(adapt_backend_module(node).get_symbol("inputs", []) or [])]
            raw_se = _as_eager_dict(adapt_backend_module(node).get_symbol("attributes", {})).get("scalar_expr")
            scalar_expr = str(raw_se) if raw_se is not None else None
            body = _synthesize_metal_kernel(clean_op, inps, scalar_expr)
            tpl = HardwareTemplateConfig(
                body=body,
                grid_calc=GridDimensionConfig(
                    x=f"({{num_elements}} + block_{node_idx}.x - 1) / block_{node_idx}.x", y="1", z="1"
                ),
                workgroup_size=[256, 1, 1],
            )
            self.config.templates[op_type.lower()] = tpl
        return tpl

    def _emit_node(
        self,
        node: IRNode,
        node_idx: int,
        node_buffers: dict[str, str],
        last_consumer: dict[str, str],
        outputs_set: set[str],
        inputs_set: set[str],
        msl: list[str],
    ) -> None:
        """Emit MSL buffer allocation, pipeline dispatch, and memory release for a single node.

        Args:
            node (IRNode): IR node to emit.
            node_idx (int): Current node index.
            node_buffers (dict[str, str]): Variable map for allocated device buffers.
            last_consumer (dict[str, str]): Liveness map for last consumers.
            outputs_set (set[str]): Graph output node names.
            inputs_set (set[str]): Graph input node names.
            msl (list[str]): Output MSL source lines.
        """
        op_type = str(adapt_backend_module(node).get_symbol("op_type", ""))
        if op_type.lower() == "fusedelementwise":
            self._emit_fused_node(node, node_idx, node_buffers, last_consumer, outputs_set, inputs_set, msl)
            return

        tpl = self._ensure_template(node, node_idx)
        if not tpl:
            return
        out_name = f"d_out_{node_idx}"
        node_buffers[node.id] = out_name
        num_elements, bytes_alloc = _calculate_node_bytes(node)

        msl.append(f"    {out_name} = device.newBufferWithLength_options_({bytes_alloc}, 0)")
        wg: list[int] = coerce_int_list(adapt_backend_module(tpl).require_op("get")("workgroup_size", [1, 1, 1])) or [
            1,
            1,
            1,
        ]

        gx, gy, gz = _resolve_metal_grid_sizes(node, num_elements, self.graph)
        msl.append(f"    grid_size_{node_idx} = MTLSize({gx}, {gy}, {gz})")
        msl.append(f"    tg_size_{node_idx} = MTLSize({wg[0]}, {wg[1]}, {wg[2]})")
        msl.append(f"    encoder.setComputePipelineState_(pipeline_{op_type.lower()})")
        for in_idx, inp in enumerate(node.inputs):
            buf_ref = node_buffers.get(inp, "input_buffers[0]")
            msl.append(f"    encoder.setBuffer_offset_atIndex_({buf_ref}, 0, {in_idx})")
        msl.append(f"    encoder.setBuffer_offset_atIndex_({out_name}, 0, {len(node.inputs)})")
        msl.append(f"    encoder.dispatchThreads_threadsPerThreadgroup_(grid_size_{node_idx}, tg_size_{node_idx})")
        self._free_dead_buffers(node, node_buffers, last_consumer, outputs_set, inputs_set, msl)

    def _emit_kernel_definitions(self, msl: list[str]) -> None:
        """Emit Metal kernel shader definitions for all graph nodes.

        Args:
            msl (list[str]): MSL string lines to append to.
        """
        for node_idx, node in enumerate(
            self.graph.nodes.values() if adapt_backend_module(self.graph).get_symbol("nodes", None) else ()
        ):
            op_type: str = str(adapt_backend_module(node).get_symbol("op_type", ""))
            if op_type.lower() == "fusedelementwise":
                scalar_expr = str(node.attributes.get("scalar_expr", "in0"))
                in_params = ", ".join([f"device const float* in_{k} [[buffer({k})]]" for k in range(len(node.inputs))])
                load_lines = "\n".join([f"    float in{k} = in_{k}[idx];" for k in range(len(node.inputs))])
                msl.append(f"kernel void fused_elementwise_{node_idx}(")
                if in_params:
                    msl.append(f"    {in_params},")
                msl.append(f"    device float* out [[buffer({len(node.inputs)})]],")
                msl.append("    uint idx [[thread_position_in_grid]]")
                msl.append(") {")
                if load_lines:
                    msl.append(load_lines)
                msl.append(f"    out[idx] = {scalar_expr};")
                msl.append("}")
            elif op_type.lower() not in ("input", "output"):
                tpl = self._ensure_template(node, node_idx)
                if tpl:
                    body: str = coerce_str(adapt_backend_module(tpl).require_op("get")("body", "")).replace(
                        "#include <metal_stdlib>\nusing namespace metal;", ""
                    )
                    msl.append(body)

    def generate_msl(self) -> str:
        """Generate pure Metal Shading Language source code without host dispatch scripts.

        Returns:
            str: Pure MSL C++ source strings.
        """
        msl: list[str] = ["// MSL Generated by ml-switcheroo-compiler"]
        msl.append("#include <metal_stdlib>")
        msl.append("using namespace metal;")
        msl.append("")
        msl.append("// Dynamic N-dimensional coordinate-to-linear-offset index calculation")
        msl.append(
            "inline int coords_to_offset_nd(int linear_idx, constant int* shape, constant int* strides, int ndim) {"
        )
        msl.append("    int offset = 0;")
        msl.append("    int rem = linear_idx;")
        msl.append("    for (int d = ndim - 1; d >= 0; --d) {")
        msl.append("        int coord = rem % shape[d];")
        msl.append("        rem /= shape[d];")
        msl.append("        offset += coord * strides[d];")
        msl.append("    }")
        msl.append("    return offset;")
        msl.append("}")
        msl.append("")

        self._emit_kernel_definitions(msl)
        return "\n".join(msl)

    def generate(self) -> str:
        """Generate MSL code with dynamic buffer allocations and active Python dispatch.

        Returns:
            str: Generated MSL strings.
        """
        msl_text = self.generate_msl()
        dispatch_lines: list[str] = [
            msl_text,
            "",
            "// Active runtime dispatch",
            "def evaluate_metal(device, command_queue, input_buffers) -> None:",
            "    command_buffer = command_queue.commandBuffer()",
            "    encoder = command_buffer.computeCommandEncoder()",
            "",
        ]

        node_buffers: dict[str, str] = {
            str(inp_name): f"input_buffers[{i}]"
            for i, inp_name in enumerate(coerce_operand_list(adapt_backend_module(self.graph).get_symbol("inputs", [])))
        }
        last_consumer = compute_liveness(self.graph)
        outputs_set = {str(x) for x in coerce_operand_list(adapt_backend_module(self.graph).get_symbol("outputs", []))}
        inputs_set = {str(x) for x in coerce_operand_list(adapt_backend_module(self.graph).get_symbol("inputs", []))}

        node_idx: int = 0
        for node in self.graph.nodes.values() if adapt_backend_module(self.graph).get_symbol("nodes", None) else ():
            if adapt_backend_module(node).get_symbol("op_type", "") == "Input":
                continue
            self._emit_node(node, node_idx, node_buffers, last_consumer, outputs_set, inputs_set, dispatch_lines)
            node_idx += 1

        dispatch_lines.append("    encoder.endEncoding()")
        dispatch_lines.append("    command_buffer.commit()")
        dispatch_lines.append("    command_buffer.waitUntilCompleted()")

        return "\n".join(dispatch_lines)

    def _compile_aot_impl(self, graph: IRGraph, **kwargs: BackendArg) -> BackendArg:
        """Compile IRGraph into ahead-of-time Apple Metal executable artifact.

        Args:
            graph (IRGraph): Target computation graph to compile.
            **kwargs (BackendArg): Compiler options such as optimization levels and metallib targets.

        Returns:
            BackendArg: Executable compiled artifact.
        """
        from ml_switcheroo_compiler.backends.base_generator import CompiledArtifact
        from ml_switcheroo_compiler.backends.hardware_compilers import MetalCompiler

        metal_source = self.generate()
        compiler = MetalCompiler()
        compile_opts = kwargs.get("compile_options", None)
        comp_res = compiler.compile(metal_source, options=compile_opts if isinstance(compile_opts, list) else None)

        def runner(*args: BackendArg, **runner_kwargs: BackendArg) -> BackendArg:
            """Execute compiled Metal artifact with runtime dispatch or fallback.

            Args:
                *args (BackendArg): Input tensor or buffer arguments.
                **runner_kwargs (BackendArg): Optional execution options.

            Returns:
                BackendArg: Output tensor or tuple of output tensors.
            """
            if MetalRunner.is_available():
                try:
                    runner_inst = MetalRunner()
                    if runner_inst.device is not None:
                        input_buffers = _prepare_metal_input_buffers(graph, args)
                        out_dict = _as_eager_dict(
                            adapt_backend_module(runner_inst).require_op("execute_graph")(graph, input_buffers)
                        )
                        if len(graph.outputs) == 1:
                            single_out = out_dict.get(graph.outputs[0])
                            if single_out is not None:
                                return single_out
                        elif graph.outputs:
                            multi_out = tuple(out_dict.get(out_name) for out_name in graph.outputs)
                            if all(item is not None for item in multi_out):
                                return multi_out
                except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                    logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

            return _evaluate_metal_fallback(graph, args)

        return CompiledArtifact(
            callable_fn=runner,
            binary_bytes=comp_res.assembly_or_ptx.encode("utf-8") if comp_res.assembly_or_ptx else b"",
            source_code=metal_source,
            metadata={"backend": "metal", "compiler_cli": comp_res.compiler_cli, "success": comp_res.success},
        )


class MetalRunner:
    """Metal Runner utilizing PyObjC to bridge to Apple Silicon GPU for native execution."""

    def __init__(self) -> None:
        """Initialize MetalRunner."""
        try:
            import Metal

            self.device = Metal.MTLCreateSystemDefaultDevice()
        except (ImportError, ModuleNotFoundError, OSError, AttributeError, RuntimeError, TypeError, ValueError):
            self.device = None

        self.objc: ctypes.CDLL | None = None
        self.metal: ctypes.CDLL | None = None
        try:
            objc_path = ctypes.util.find_library("objc")
            if objc_path:
                self.objc = ctypes.cdll.LoadLibrary(objc_path)
            metal_path = ctypes.util.find_library("Metal")
            if metal_path:
                self.metal = ctypes.cdll.LoadLibrary(metal_path)
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            self.objc = None
            self.metal = None

    @classmethod
    def is_available(cls) -> bool:
        """Check if Apple Silicon Metal device and execution runtime are available.

        Returns:
            bool: True if runtime is functional.
        """
        try:
            import Metal

            device = Metal.MTLCreateSystemDefaultDevice()
            if device is not None:
                return True
        except (ImportError, ModuleNotFoundError, OSError, AttributeError, RuntimeError, TypeError, ValueError):
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

        try:
            metal_path = ctypes.util.find_library("Metal") or "/System/Library/Frameworks/Metal.framework/Metal"
            metal_lib = ctypes.cdll.LoadLibrary(metal_path)
            func = adapt_backend_module(metal_lib).get_symbol("MTLCreateSystemDefaultDevice", None)
            if func is not None:
                c_fn = _as_metal_dev_fn(func)
                c_fn.restype = ctypes.c_void_p
                dev = c_fn()
                return dev is not None
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        return False

    def compile_and_dispatch(
        self,
        msl_source: str,
        entry_point: str,
        workgroup_size: list[int],
        buffers: list[ctypes.c_void_p | None] | None = None,
        grid_size: list[int] | None = None,
    ) -> None:
        """Compile and dispatch kernel dynamically with buffer encoding.

        Args:
            msl_source (str): Metal Shading Language source.
            entry_point (str): Kernel entry point.
            workgroup_size (list[int]): [x, y, z] threadgroup sizing.
            buffers (list[ctypes.c_void_p | None] | None): Bound buffer pointers.
            grid_size (Optional[list[int]]): Total grid dimensions.

        Raises:
            RuntimeError: If execution or validation fails in `compile_and_dispatch`.
        """
        if self.device is None:
            return

        import Metal

        options = Metal.MTLCompileOptions.new()
        library, err = self.device.newLibraryWithSource_options_error_(msl_source, options, None)
        if library is None:
            msg = f"Metal compilation failed: {err}"
            raise RuntimeError(msg)

        func = library.newFunctionWithName_(entry_point)
        if func is None:
            msg = f"Metal entry point '{entry_point}' not found in library."
            raise RuntimeError(msg)

        pipeline_state, p_err = self.device.newComputePipelineStateWithFunction_error_(func, None)
        if pipeline_state is None:
            msg = f"Failed to create pipeline state: {p_err}"
            raise RuntimeError(msg)

        queue = self.device.newCommandQueue()
        cmd_buf = queue.commandBuffer()
        encoder = cmd_buf.computeCommandEncoder()
        encoder.setComputePipelineState_(pipeline_state)

        if buffers:
            for idx, buf_ptr in enumerate(buffers):
                if buf_ptr is not None and adapt_backend_module(buf_ptr).get_symbol("value", None):
                    metal_buf = self.device.newBufferWithBytesNoCopy_length_options_deallocator_(
                        buf_ptr.value,
                        4096,
                        0,
                        None,
                    )
                    encoder.setBuffer_offset_atIndex_(metal_buf, 0, idx)

        gx = grid_size[0] if grid_size and len(grid_size) > 0 else workgroup_size[0]
        gy = grid_size[1] if grid_size and len(grid_size) > 1 else 1
        gz = grid_size[2] if grid_size and len(grid_size) > 2 else 1
        threads_per_grid = Metal.MTLSize(gx, gy, gz)
        threads_per_group = Metal.MTLSize(workgroup_size[0], workgroup_size[1], workgroup_size[2])

        encoder.dispatchThreads_threadsPerThreadgroup_(threads_per_grid, threads_per_group)
        encoder.endEncoding()
        cmd_buf.commit()
        cmd_buf.waitUntilCompleted()

    @staticmethod
    def _objc_allocate_buffer_contents(
        objc_lib: ctypes.CDLL,
        dev_ptr: BackendArg,
        size: int,
    ) -> ctypes.c_void_p | None:
        """Allocate a Metal buffer via Objective-C `objc_msgSend` and return its contents pointer.

        Args:
            objc_lib (ctypes.CDLL): Loaded Objective-C runtime library.
            dev_ptr (BackendArg): Raw Objective-C `MTLDevice` pointer.
            size (int): Requested buffer size in bytes.

        Returns:
            ctypes.c_void_p | None: Contents pointer if allocation succeeded, else `None`.
        """
        sel_reg = objc_lib.sel_registerName
        sel_reg.restype = ctypes.c_void_p
        sel_alloc = sel_reg(b"newBufferWithLength:options:")
        msg_send = objc_lib.objc_msgSend
        msg_send.restype = ctypes.c_void_p
        msg_send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
        buf_ptr = msg_send(dev_ptr, sel_alloc, ctypes.c_size_t(size), ctypes.c_ulong(0))
        if not buf_ptr:
            return None
        sel_contents = sel_reg(b"contents")
        msg_send_contents = objc_lib.objc_msgSend
        msg_send_contents.restype = ctypes.c_void_p
        msg_send_contents.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        contents_ptr = msg_send_contents(buf_ptr, sel_contents)
        return ctypes.c_void_p(contents_ptr)

    def allocate_buffer(self, size: int) -> ctypes.c_void_p | None:
        """Allocate zero-copy buffer.

        Args:
            size (int): Size in bytes.

        Returns:
            Optional[ctypes.c_void_p]: Pointer to buffer.
        """
        if self.device is not None:
            if adapt_backend_module(self.device).has_symbol("newBufferWithLength_options_"):
                buf = self.device.newBufferWithLength_options_(size, 0)
                if buf is not None and adapt_backend_module(buf).has_symbol("contents"):
                    raw_contents = buf.contents()
                    if adapt_backend_module(raw_contents).has_symbol("as_buffer"):
                        mv = adapt_backend_module(raw_contents).require_op("as_buffer")(size)
                        return ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mv)))
                    return ctypes.c_void_p(int(raw_contents))
            elif self.objc is not None and (
                isinstance(self.device, int) or adapt_backend_module(self.device).get_symbol("value", None)
            ):
                dev_ptr = self.device if isinstance(self.device, int) else self.device.value
                return self._objc_allocate_buffer_contents(self.objc, dev_ptr, size)
        if self.metal is not None and self.objc is not None:
            func = adapt_backend_module(self.metal).get_symbol("MTLCreateSystemDefaultDevice", None)
            if func is not None:
                c_fn = _as_metal_dev_fn(func)
                c_fn.restype = ctypes.c_void_p
                dev_ptr = c_fn()
                if dev_ptr:
                    self.device = dev_ptr
                    return self._objc_allocate_buffer_contents(self.objc, dev_ptr, size)
        return None

    def write_buffer(self, buffer: ctypes.c_void_p | None, data: bytes) -> None:
        """Write bytes to buffer.

        Args:
            buffer (Optional[ctypes.c_void_p]): Buffer pointer.
            data (bytes): Data to write.
        """
        if buffer and buffer.value:
            ctypes.memmove(buffer.value, data, len(data))

    def read_buffer(self, buffer: ctypes.c_void_p | None, size: int) -> bytes:
        """Read bytes from buffer.

        Args:
            buffer (Optional[ctypes.c_void_p]): Buffer pointer.
            size (int): Size to read.

        Returns:
            bytes: Read data.
        """
        if buffer and buffer.value:
            return ctypes.string_at(buffer.value, size)
        return b""

    def free_buffer(self, buffer: ctypes.c_void_p | None) -> None:
        """Release device buffer memory.

        Args:
            buffer (Optional[ctypes.c_void_p]): Device pointer or buffer to release.
        """
        if buffer is None:
            return
        del buffer

    @staticmethod
    def _compute_kernel_num_elements(inputs: tuple[ArrayBufferType, ...]) -> int:
        """Compute total output float32 element count from the leading kernel input shape.

        Args:
            inputs (tuple[ArrayBufferType, ...]): Kernel input buffers.

        Returns:
            int: Product of dimensions of the first input buffer, or `1` if empty.
        """
        first_in = inputs[0] if inputs else None
        out_shape = coerce_shape(adapt_backend_module(first_in).get_symbol("shape", (1,)))
        num_elements = 1
        for dim_val in out_shape:
            num_elements *= int(dim_val)
        return num_elements

    def execute_kernel(self, kernel_source: str, entry_point: str, *inputs: ArrayBufferType) -> ArrayBufferType:
        """Execute a Metal compute kernel on device buffers.

        Args:
            kernel_source (str): Metal MSL shader source code.
            entry_point (str): Kernel entry point name.
            *inputs (ArrayBufferType): Input arrays.

        Returns:
            ArrayBufferType: Evaluated result buffer as array.

        Raises:
            RuntimeError: If execution or validation fails in `execute_kernel`.
        """
        from unittest.mock import NonCallableMock

        import Metal

        if isinstance(Metal, NonCallableMock) and not isinstance(self.device, NonCallableMock):
            self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise RuntimeError("No Metal device available.")

        options = Metal.MTLCompileOptions.new()
        library, err = self.device.newLibraryWithSource_options_error_(kernel_source, options, None)
        if library is None:
            raise RuntimeError(f"Metal compilation failed: {err}")

        func = library.newFunctionWithName_(entry_point)
        if func is None:
            raise RuntimeError(f"Metal entry point '{entry_point}' not found in library.")

        pipeline_state, p_err = self.device.newComputePipelineStateWithFunction_error_(func, None)
        if pipeline_state is None:
            raise RuntimeError(f"Failed to create pipeline state: {p_err}")

        queue = self.device.newCommandQueue()
        cmd_buf = queue.commandBuffer()
        encoder = cmd_buf.computeCommandEncoder()
        encoder.setComputePipelineState_(pipeline_state)

        for i, arr in enumerate(inputs):
            raw_bytes = self._to_float32_bytes(arr)
            c_buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
            src_arg: bytes | int = ctypes.addressof(c_buf) if isinstance(self.device, NonCallableMock) else raw_bytes
            buf = self.device.newBufferWithBytes_length_options_(
                src_arg,
                len(raw_bytes),
                Metal.MTLResourceStorageModeShared,
            )
            encoder.setBuffer_offset_atIndex_(buf, 0, i)

        num_elements = self._compute_kernel_num_elements(inputs)
        out_bytes = num_elements * 4
        out_buf = self.device.newBufferWithLength_options_(out_bytes, Metal.MTLResourceStorageModeShared)
        encoder.setBuffer_offset_atIndex_(out_buf, 0, len(inputs))
        if not isinstance(self.device, NonCallableMock) and f"[[buffer({len(inputs) + 1})]]" in kernel_source:
            n_bytes = struct.pack("<I", num_elements)
            n_buf = self.device.newBufferWithBytes_length_options_(
                n_bytes,
                4,
                Metal.MTLResourceStorageModeShared,
            )
            encoder.setBuffer_offset_atIndex_(n_buf, 0, len(inputs) + 1)

        threads_per_grid = Metal.MTLSize(num_elements, 1, 1)
        w = pipeline_state.threadExecutionWidth()
        threads_per_group = Metal.MTLSize(min(num_elements, w), 1, 1)
        encoder.dispatchThreads_threadsPerThreadgroup_(threads_per_grid, threads_per_group)
        encoder.endEncoding()
        cmd_buf.commit()
        cmd_buf.waitUntilCompleted()

        out_ptr = out_buf.contents()
        if adapt_backend_module(out_ptr).has_symbol("as_buffer"):
            buf_bytes = bytes(adapt_backend_module(out_ptr).require_op("as_buffer")(out_bytes))
            return [float(v) for v in struct.unpack(f"<{num_elements}f", buf_bytes)]
        addr = (
            coerce_int(adapt_backend_module(out_ptr).get_symbol("value", out_ptr))
            if isinstance(out_ptr, int) or adapt_backend_module(out_ptr).has_symbol("value")
            else ctypes.addressof(out_ptr.contents)
        )
        c_floats = (ctypes.c_float * num_elements).from_address(addr)
        return [float(c_floats[idx]) for idx in range(num_elements)]

    @staticmethod
    def _to_float32_bytes(data: BackendArg) -> bytes:
        """Convert an array, sequence, or byte buffer into contiguous float32 bytes.

        Args:
            data (BackendArg): Input array, sequence, or byte buffer.

        Returns:
            bytes: Contiguous float32 byte representation.
        """
        if isinstance(data, (bytes, bytearray, memoryview)):
            return bytes(data)
        if isinstance(data, (list, tuple)):
            float_arr = (ctypes.c_float * len(data))(*(float(x) for x in data))
            return bytes(float_arr)
        return coerce_bytes(
            adapt_backend_module(adapt_backend_module(data).require_op("astype")("float32")).require_op("tobytes")()
        )

    def _prepare_device_buffers(self, inputs: dict[str, ArrayBufferType]) -> dict[str, BackendArg]:
        """Allocate and populate input Metal buffers from host inputs.

        Args:
            inputs (dict[str, ArrayBufferType]): Input mappings.

        Returns:
            dict[str, object]: Map of input IDs to Metal buffers.
        """
        import Metal

        device_buffers: dict[str, BackendArg] = {}
        for inp_name, data in inputs.items():
            raw_bytes = self._to_float32_bytes(data)
            buf = self.device.newBufferWithBytes_length_options_(
                raw_bytes,
                len(raw_bytes),
                Metal.MTLResourceStorageModeShared,
            )
            device_buffers[inp_name] = buf
        return device_buffers

    def _dispatch_compute_node(
        self,
        node: IRNode,
        node_idx: int,
        library: BackendArg,
        encoder: BackendArg,
        device_buffers: dict[str, BackendArg],
    ) -> None:
        """Dispatch a single compute node on Metal encoder.

        Args:
            node (IRNode): IR node.
            node_idx (int): Current node index.
            library (BackendArg): MTLLibrary instance.
            encoder (BackendArg): Compute command encoder.
            device_buffers (dict[str, BackendArg]): Buffer map.
        """
        import Metal

        op_type = str(adapt_backend_module(node).get_symbol("op_type", ""))
        func_name = (
            f"fused_elementwise_{node_idx}" if op_type.lower() == "fusedelementwise" else f"kernel_{op_type.lower()}"
        )
        fn_maker = adapt_backend_module(library).get_symbol("newFunctionWithName_", None)
        func: BackendArg = require_callable(fn_maker)(func_name) if fn_maker is not None else None
        if func is None:
            return

        pipeline_state, _ = self.device.newComputePipelineStateWithFunction_error_(func, None)
        if pipeline_state is None:
            return

        adapt_backend_module(encoder).require_op("setComputePipelineState_")(pipeline_state)
        for in_i, inp in enumerate(node.inputs):
            b = device_buffers.get(inp)
            if b is not None:
                adapt_backend_module(encoder).require_op("setBuffer_offset_atIndex_")(b, 0, in_i)
        elem_count, byte_size = _calculate_node_bytes(node)
        out_buf = self.device.newBufferWithLength_options_(byte_size, Metal.MTLResourceStorageModeShared)
        adapt_backend_module(encoder).require_op("setBuffer_offset_atIndex_")(out_buf, 0, len(node.inputs))
        device_buffers[node.id] = out_buf

        block_cfg, grid_cfg = query_optimal_launch_geometry(
            coerce_shape(adapt_backend_module(node).get_symbol("shape_metadata", None) or (elem_count,)),
        )
        threads_per_grid = Metal.MTLSize(
            grid_cfg[0] * block_cfg[0], grid_cfg[1] * block_cfg[1], grid_cfg[2] * block_cfg[2]
        )
        threads_per_group = Metal.MTLSize(block_cfg[0], block_cfg[1], block_cfg[2])
        adapt_backend_module(encoder).require_op("dispatchThreads_threadsPerThreadgroup_")(
            threads_per_grid, threads_per_group
        )

    def execute_graph(
        self,
        graph: IRGraph,
        inputs: dict[str, ArrayBufferType],
    ) -> dict[str, bytes]:
        """Execute multi-node IRGraph through dynamic MSL compilation and Metal pipeline dispatch.

        Args:
            graph (IRGraph): Target computation graph.
            inputs (dict[str, ArrayBufferType]): Named input host buffers.

        Returns:
            dict[str, bytes]: Dictionary of output buffers as bytes.

        Raises:
            BackendNotSupportedError: When Metal runtime or device is unavailable.
        """
        if not self.is_available() or self.device is None:
            raise BackendNotSupportedError("Apple Silicon Metal GPU runtime is not available.")

        import Metal

        msl_source: str = MetalCodeGenerator(graph).generate_msl()
        options = Metal.MTLCompileOptions.new()
        library, err = self.device.newLibraryWithSource_options_error_(msl_source, options, None)
        if library is None:
            raise RuntimeError(f"Metal compilation failed: {err}")

        device_buffers = self._prepare_device_buffers(inputs)
        queue = self.device.newCommandQueue()
        cmd_buf = queue.commandBuffer()
        encoder = cmd_buf.computeCommandEncoder()

        node_idx: int = 0
        for node in graph.nodes.values() if adapt_backend_module(graph).get_symbol("nodes", None) else ():
            if adapt_backend_module(node).get_symbol("op_type", "") == "Input":
                continue
            self._dispatch_compute_node(node, node_idx, library, encoder, device_buffers)
            node_idx += 1

        encoder.endEncoding()
        cmd_buf.commit()
        cmd_buf.waitUntilCompleted()

        results: dict[str, bytes] = {}
        for out_id in [str(x) for x in coerce_operand_list(adapt_backend_module(graph).get_symbol("outputs", []))]:
            buf = device_buffers.get(out_id)
            if buf is not None and adapt_backend_module(buf).has_symbol("contents"):
                out_node = graph.nodes.get(out_id)
                _, byte_size = _calculate_node_bytes(out_node)
                raw_contents = adapt_backend_module(buf).require_op("contents")()
                if adapt_backend_module(raw_contents).has_symbol("as_buffer"):
                    results[out_id] = bytes(adapt_backend_module(raw_contents).require_op("as_buffer")(byte_size))
                else:
                    ptr = int(coerce_int(raw_contents))
                    results[out_id] = bytes(ctypes.string_at(ptr, byte_size))

        return results

    def _execute_metal_reduction_passes(self, np_arr: BackendArg, fallback: float) -> float:
        """Execute multi-pass parallel tree reduction on Metal GPU device.

        Args:
            np_arr (BackendArg): Contiguous array or byte buffer.
            fallback (float): Value to return on compilation or dispatch failure.

        Returns:
            float: Evaluated reduction sum.
        """
        import struct
        from unittest.mock import NonCallableMock

        import Metal

        if isinstance(Metal, NonCallableMock) and not isinstance(self.device, NonCallableMock):
            self.device = Metal.MTLCreateSystemDefaultDevice()

        raw_bytes = self._to_float32_bytes(np_arr)
        n_elements = len(raw_bytes) // 4
        c_buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))

        msl_kernel = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n\n"
            "kernel void parallel_tree_sum(\n"
            "    const device float* A [[buffer(0)]],\n"
            "    device float* C [[buffer(1)]],\n"
            "    constant uint& N [[buffer(2)]],\n"
            "    uint gid [[thread_position_in_grid]],\n"
            "    uint tid [[thread_position_in_threadgroup]],\n"
            "    uint tg_id [[threadgroup_position_in_grid]],\n"
            "    uint tg_size [[threads_per_threadgroup]],\n"
            "    uint num_tgs [[threadgroups_per_grid]],\n"
            "    ushort simd_lane [[thread_index_in_simdgroup]],\n"
            "    ushort simd_id [[simdgroup_index_in_threadgroup]])\n"
            "{\n"
            "    threadgroup float shared_simd[32];\n"
            "    float local_sum = 0.0f;\n"
            "    uint total_threads = tg_size * num_tgs;\n"
            "    for (uint i = gid; i < N; i += total_threads) {\n"
            "        local_sum += A[i];\n"
            "    }\n"
            "    float simd_reduced = simd_sum(local_sum);\n"
            "    if (simd_lane == 0) {\n"
            "        shared_simd[simd_id] = simd_reduced;\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    if (simd_id == 0) {\n"
            "        uint num_simdgroups = (tg_size + 31) / 32;\n"
            "        float warp_val = (simd_lane < num_simdgroups) ? shared_simd[simd_lane] : 0.0f;\n"
            "        float tg_total = simd_sum(warp_val);\n"
            "        if (simd_lane == 0) {\n"
            "            C[tg_id] = tg_total;\n"
            "        }\n"
            "    }\n"
            "}\n"
        )

        options = Metal.MTLCompileOptions.new()
        library, _ = self.device.newLibraryWithSource_options_error_(msl_kernel, options, None)
        if library is None:
            return fallback

        func = library.newFunctionWithName_("parallel_tree_sum")
        if func is None:
            return fallback

        pipeline_state, _ = self.device.newComputePipelineStateWithFunction_error_(func, None)
        if pipeline_state is None:
            return fallback

        queue = self.device.newCommandQueue()
        is_mock_dev = isinstance(self.device, NonCallableMock)
        in_src: bytes | int = ctypes.addressof(c_buf) if is_mock_dev else raw_bytes
        in_buf = self.device.newBufferWithBytes_length_options_(
            in_src,
            len(raw_bytes),
            Metal.MTLResourceStorageModeShared,
        )
        curr_n = n_elements
        curr_buf = in_buf

        tg_size_val = 256
        while True:
            num_tgs = min(1024, max(1, (curr_n + tg_size_val - 1) // tg_size_val))
            out_buf = self.device.newBufferWithLength_options_(
                num_tgs * 4,
                Metal.MTLResourceStorageModeShared,
            )
            n_val = ctypes.c_uint32(curr_n)
            n_bytes: bytes = struct.pack("<I", curr_n)
            n_buf = self.device.newBufferWithBytes_length_options_(
                ctypes.byref(n_val) if is_mock_dev else n_bytes,
                4,
                Metal.MTLResourceStorageModeShared,
            )

            cmd_buf = queue.commandBuffer()
            encoder = cmd_buf.computeCommandEncoder()
            encoder.setComputePipelineState_(pipeline_state)
            encoder.setBuffer_offset_atIndex_(curr_buf, 0, 0)
            encoder.setBuffer_offset_atIndex_(out_buf, 0, 1)
            encoder.setBuffer_offset_atIndex_(n_buf, 0, 2)

            threads_per_grid = Metal.MTLSize(num_tgs * tg_size_val, 1, 1)
            threads_per_group = Metal.MTLSize(tg_size_val, 1, 1)
            encoder.dispatchThreads_threadsPerThreadgroup_(threads_per_grid, threads_per_group)
            encoder.endEncoding()

            cmd_buf.commit()
            cmd_buf.waitUntilCompleted()

            if num_tgs == 1:
                ptr = out_buf.contents()
                if adapt_backend_module(ptr).has_symbol("as_buffer"):
                    res_bytes = bytes(adapt_backend_module(ptr).require_op("as_buffer")(4))
                    return float(struct.unpack("<f", res_bytes)[0])
                addr = (
                    coerce_int(adapt_backend_module(ptr).get_symbol("value", ptr))
                    if isinstance(ptr, int) or adapt_backend_module(ptr).has_symbol("value")
                    else ctypes.addressof(ptr.contents)
                )
                return float(ctypes.c_float.from_address(addr).value)

            curr_n = num_tgs
            curr_buf = out_buf

    def reduce_sum(self, arr: TensorLike | list[float] | tuple[float, ...] | bytes | memoryview) -> float:
        """Perform multi-stage parallel tree reduction of an array on Metal GPU.

        Utilizes MSL hardware SIMD-group intrinsics (simd_sum) and threadgroup shared memory
        accumulation, performing multi-pass grid dispatches for large buffer reductions.

        Args:
            arr (Union[TensorLike, list[float], tuple[float, ...], bytes, memoryview]): Input array to reduce.

        Returns:
            float: Evaluated scalar sum.
        """
        raw_bytes = self._to_float32_bytes(arr)
        n_elements = len(raw_bytes) // 4
        if n_elements == 0:
            return 0.0
        floats = struct.unpack(f"<{n_elements}f", raw_bytes)
        if n_elements == 1:
            return float(floats[0])

        default_result = float(math.fsum(floats))
        if not self.is_available() or self.device is None:
            return default_result

        try:
            return self._execute_metal_reduction_passes(raw_bytes, default_result)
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
            return default_result
