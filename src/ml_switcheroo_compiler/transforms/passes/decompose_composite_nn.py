"""Capability-driven composite NN decomposition and canonical op-name normalization passes."""

from __future__ import annotations

import typing
from collections.abc import Callable

from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    AttributeValue,
    IRGraph,
    LogicalGraph,
    LogicalNode,
    Ok,
    is_non_bool_int,
    resolve_canonical_op_domain,
)

from ml_switcheroo_compiler.ir.core import clone_logical_node
from ml_switcheroo_compiler.transforms.passes._decompose_composite_nn_lowerings import (
    decompose_activation,
    decompose_attention,
    decompose_batchnorm,
    decompose_layernorm,
    decompose_onehot,
    decompose_rmsnorm,
    decompose_rope,
)
from ml_switcheroo_compiler.transforms.typeclasses import TypedCompilerPass, lift_callable_to_typed_pass


@typing.runtime_checkable
class TargetCapabilityProtocol(typing.Protocol):
    """Structural protocol matching ``BackendCapabilityBundle`` without importing ``backends``."""

    backend_name: str


_OP_NAME_CANONICAL_MAP: dict[str, str] = {
    "Matmul": "MatMul",
    "Subtract": "Sub",
    "Multiply": "Mul",
    "Divide": "Div",
    "TrueDivide": "Div",
    "Power": "Pow",
    "Negative": "Neg",
    "Concatenate": "Concat",
    "Permute": "Transpose",
    "Maximum": "Max",
    "Minimum": "Min",
    "RmsNorm": "RMSNorm",
    "Rope": "RoPE",
    "SiLU": "Silu",
    "GELU": "Gelu",
    "BatchNorm": "BatchNormalization",
    "LayerNorm": "LayerNormalization",
}

_SHADER_HARDWARE_BACKENDS: frozenset[str] = frozenset(
    {
        "cuda",
        "rocm",
        "metal",
        "llvm_cpp",
        "webgpu",
        "edge_wgsl",
        "edge_wasm",
        "edge_wasm_simd",
        "edge_webgl",
    }
)

_NCHW_ONLY_BACKENDS: frozenset[str] = frozenset(
    {
        "edge_onnx",
        "onnx",
        "pytorch",
        "cuda",
        "rocm",
        "webgpu",
        "edge_wgsl",
        "edge_wasm_simd",
        "llvm_cpp",
    }
)

_BACKEND_NATIVE_COMPOSITE_OPS: dict[str, frozenset[str]] = {
    "edge_onnx": frozenset({"Softmax", "LogSoftmax", "LayerNormalization", "BatchNormalization", "OneHot", "Gelu"}),
    "onnx": frozenset({"Softmax", "LogSoftmax", "LayerNormalization", "BatchNormalization", "OneHot", "Gelu"}),
    "pytorch": frozenset(
        {"Softmax", "LogSoftmax", "LayerNormalization", "BatchNormalization", "Gelu", "Silu", "RMSNorm", "OneHot"}
    ),
    "jax": frozenset({"Softmax", "LogSoftmax", "Gelu", "Silu", "OneHot"}),
    "mlx": frozenset({"Softmax", "LogSoftmax", "Gelu", "Silu", "RMSNorm", "RoPE", "LayerNormalization"}),
    "tensorflow": frozenset({"Softmax", "LogSoftmax", "LayerNormalization", "BatchNormalization", "Gelu", "OneHot"}),
    "keras": frozenset({"Softmax", "LogSoftmax", "LayerNormalization", "BatchNormalization", "Gelu", "OneHot"}),
    "llvm_cpp": frozenset(
        {
            "LayerNormalization",
            "LayerNorm",
            "BatchNormalization",
            "BatchNorm",
            "RMSNorm",
            "RmsNorm",
            "Softmax",
            "LogSoftmax",
            "Silu",
            "SiLU",
            "Gelu",
            "GELU",
        }
    ),
    "metal": frozenset({"LayerNormalization", "LayerNorm", "Gelu", "GELU", "Silu", "SiLU"}),
    "cuda": frozenset({"LayerNormalization", "LayerNorm", "Gelu", "GELU", "Silu", "SiLU"}),
    "rocm": frozenset({"LayerNormalization", "LayerNorm", "Gelu", "GELU", "Silu", "SiLU"}),
    "webgpu": frozenset({"LayerNormalization", "LayerNorm", "Softmax"}),
    "edge_wgsl": frozenset({"LayerNormalization", "LayerNorm", "Softmax"}),
    "edge_wasm": frozenset(
        {"LayerNormalization", "LayerNorm", "BatchNormalization", "BatchNorm", "Softmax", "Silu", "SiLU", "Gelu"}
    ),
    "edge_wasm_simd": frozenset(
        {"LayerNormalization", "LayerNorm", "BatchNormalization", "BatchNorm", "Softmax", "Silu", "SiLU", "Gelu"}
    ),
    "edge_webgl": frozenset(
        {"LayerNormalization", "LayerNorm", "BatchNormalization", "BatchNorm", "Softmax", "Silu", "SiLU", "Gelu"}
    ),
    "edge_stablehlo": frozenset({"BatchNormalization", "BatchNorm"}),
}

_COMPOSITE_LOWERERS: dict[str, Callable[[LogicalNode, dict[str, LogicalNode]], None]] = {
    "RMSNorm": decompose_rmsnorm,
    "RmsNorm": decompose_rmsnorm,
    "LayerNormalization": decompose_layernorm,
    "LayerNorm": decompose_layernorm,
    "BatchNormalization": decompose_batchnorm,
    "BatchNorm": decompose_batchnorm,
    "Gelu": decompose_activation,
    "GELU": decompose_activation,
    "Silu": decompose_activation,
    "SiLU": decompose_activation,
    "GeGLU": decompose_activation,
    "SwiGLU": decompose_activation,
    "Softmax": decompose_activation,
    "LogSoftmax": decompose_activation,
    "RoPE": decompose_rope,
    "Rope": decompose_rope,
    "ScaledDotProductAttention": decompose_attention,
    "MultiHeadAttention": decompose_attention,
    "GroupedQueryAttention": decompose_attention,
    "OneHot": decompose_onehot,
}


def _is_nhwc_conv_node(node: LogicalNode) -> bool:
    """Return ``True`` when a ``ConvGeneralDilated`` node declares ``NHWC``/``HWIO`` layout.

    Args:
        node (LogicalNode): Candidate ``ConvGeneralDilated`` node.

    Returns:
        bool: ``True`` if dimension numbers indicate channels-last ``NHWC`` activation layout.
    """
    dim_nums = node.attributes.get("dimension_numbers")
    if isinstance(dim_nums, (list, tuple)) and len(dim_nums) >= 1:
        lhs_spec = dim_nums[0]
        if isinstance(lhs_spec, str) and lhs_spec.upper() == "NHWC":
            return True
        if isinstance(lhs_spec, (list, tuple)) and list(lhs_spec) == [0, 3, 1, 2]:
            return True
    raw_cfg = str(node.attributes.get("config", ""))
    return "NHWC" in raw_cfg or "(0, 3, 1, 2)" in raw_cfg


def _is_hwio_kernel_node(node: LogicalNode) -> bool:
    """Return ``True`` when a ``ConvGeneralDilated`` node declares ``HWIO`` kernel layout.

    Args:
        node (LogicalNode): Candidate ``ConvGeneralDilated`` node.

    Returns:
        bool: ``True`` if dimension numbers indicate ``HWIO`` filter layout.
    """
    dim_nums = node.attributes.get("dimension_numbers")
    if isinstance(dim_nums, (list, tuple)) and len(dim_nums) >= 2:
        rhs_spec = dim_nums[1]
        if isinstance(rhs_spec, str) and rhs_spec.upper() == "HWIO":
            return True
        if isinstance(rhs_spec, (list, tuple)) and list(rhs_spec) == [3, 2, 0, 1]:
            return True
    raw_cfg = str(node.attributes.get("config", ""))
    return "HWIO" in raw_cfg or "(3, 2, 0, 1)" in raw_cfg


def _build_onnx_conv_attrs(node: LogicalNode) -> dict[str, AttributeValue]:
    """Extract canonical ONNX ``Conv`` attributes from a ``ConvGeneralDilated`` node.

    Args:
        node (LogicalNode): Source ``ConvGeneralDilated`` node.

    Returns:
        dict[str, AttributeValue]: ONNX-compatible ``strides``, ``dilations``, ``group``, and padding attrs.
    """
    attrs: dict[str, AttributeValue] = {}
    raw_strides = node.attributes.get("window_strides")
    if isinstance(raw_strides, (list, tuple)) and raw_strides:
        attrs["strides"] = [int(s) for s in raw_strides if isinstance(s, int)]
    raw_dil = node.attributes.get("rhs_dilation")
    if isinstance(raw_dil, (list, tuple)) and raw_dil:
        attrs["dilations"] = [int(d) for d in raw_dil if isinstance(d, int)]
    raw_grp = node.attributes.get("feature_group_count")
    if isinstance(raw_grp, int) and not isinstance(raw_grp, bool):
        attrs["group"] = raw_grp
    raw_pad = node.attributes.get("padding")
    if isinstance(raw_pad, str):
        upper = raw_pad.upper()
        attrs["auto_pad"] = "SAME_UPPER" if upper.startswith("SAME") else "VALID"
    elif isinstance(raw_pad, (list, tuple)) and raw_pad:
        begins: list[int] = []
        ends: list[int] = []
        for pair in raw_pad:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                begins.append(int(pair[0]) if isinstance(pair[0], int) else 0)
                ends.append(int(pair[1]) if isinstance(pair[1], int) else 0)
        if begins:
            attrs["pads"] = [*begins, *ends]
    return attrs


def _lower_conv_general_dilated(
    node: LogicalNode,
    new_nodes: dict[str, LogicalNode],
    *,
    force_nchw: bool,
) -> None:
    """Normalize ``ConvGeneralDilated`` to canonical ONNX ``Conv``, inserting NHWC<->NCHW transposes when needed.

    Args:
        node (LogicalNode): Source ``ConvGeneralDilated`` node.
        new_nodes (dict[str, LogicalNode]): Mutable destination graph node dictionary.
        force_nchw (bool): When ``True`` and node is ``NHWC``/``HWIO``, wrap with ``Transpose`` nodes.
    """
    conv_attrs = _build_onnx_conv_attrs(node)
    lhs_id = node.inputs[0]
    rhs_id = node.inputs[1]
    needs_nhwc = force_nchw and _is_nhwc_conv_node(node)
    needs_hwio = force_nchw and _is_hwio_kernel_node(node)

    if needs_nhwc:
        t_in_id = f"{node.id}_to_nchw"
        new_nodes[t_in_id] = LogicalNode(
            id=t_in_id,
            op_type="Transpose",
            domain="ai.onnx",
            inputs=[lhs_id],
            outputs=[t_in_id],
            attributes={"perm": [0, 3, 1, 2]},
        )
        lhs_id = t_in_id

    if needs_hwio:
        t_w_id = f"{node.id}_to_oihw"
        new_nodes[t_w_id] = LogicalNode(
            id=t_w_id,
            op_type="Transpose",
            domain="ai.onnx",
            inputs=[rhs_id],
            outputs=[t_w_id],
            attributes={"perm": [3, 2, 0, 1]},
        )
        rhs_id = t_w_id

    conv_id = f"{node.id}_nchw_conv" if needs_nhwc else node.id
    new_nodes[conv_id] = LogicalNode(
        id=conv_id,
        op_type="Conv",
        domain="ai.onnx",
        inputs=[lhs_id, rhs_id],
        outputs=[conv_id],
        attributes=conv_attrs,
        shape_metadata=None if needs_nhwc else node.shape_metadata,
    )

    if needs_nhwc:
        new_nodes[node.id] = LogicalNode(
            id=node.id,
            op_type="Transpose",
            domain="ai.onnx",
            inputs=[conv_id],
            outputs=[node.id],
            attributes={"perm": [0, 2, 3, 1]},
            shape_metadata=node.shape_metadata,
        )


def _lower_reduce_window(node: LogicalNode, new_nodes: dict[str, LogicalNode]) -> None:
    """Normalize ``ReduceWindow`` into canonical ONNX ``MaxPool`` or ``AveragePool``.

    Args:
        node (LogicalNode): Source ``ReduceWindow`` node.
        new_nodes (dict[str, LogicalNode]): Mutable destination graph node dictionary.
    """
    comp = str(node.attributes.get("computation", "max")).lower()
    target_op = "AveragePool" if comp in ("avg", "mean") else "MaxPool"
    pool_attrs: dict[str, AttributeValue] = {}
    raw_win = node.attributes.get("window_dimensions")
    if isinstance(raw_win, (list, tuple)):
        dims = [int(d) for d in raw_win if isinstance(d, int)]
        pool_attrs["kernel_shape"] = dims[2:] if len(dims) == 4 and dims[0] == 1 and dims[1] == 1 else dims
    raw_st = node.attributes.get("window_strides")
    if isinstance(raw_st, (list, tuple)):
        st_dims = [int(d) for d in raw_st if isinstance(d, int)]
        pool_attrs["strides"] = st_dims[2:] if len(st_dims) == 4 and st_dims[0] == 1 and st_dims[1] == 1 else st_dims
    new_nodes[node.id] = LogicalNode(
        id=node.id,
        op_type=target_op,
        domain="ai.onnx",
        inputs=[node.inputs[0]],
        outputs=[node.id],
        attributes=pool_attrs,
        shape_metadata=node.shape_metadata,
    )


def _elide_float32_casts(new_graph: LogicalGraph, new_nodes: dict[str, LogicalNode]) -> None:
    """Remove redundant ``float32`` ``Cast`` nodes and rewire consumers on single-dtype shader targets.

    Args:
        new_graph (LogicalGraph): Target graph whose outputs list may be rewired.
        new_nodes (dict[str, LogicalNode]): Mutable dictionary of canonicalized nodes.
    """
    cast_remap: dict[str, str] = {}
    for nid, node in list(new_nodes.items()):
        to_attr = node.attributes.get("to", node.attributes.get("dtype", "float32"))
        if node.op_type == "Cast" and len(node.inputs) == 1 and to_attr in (1, "float32", "float", "f32"):
            src = cast_remap.get(node.inputs[0], node.inputs[0])
            cast_remap[nid] = src
            for out_name in node.outputs:
                cast_remap[out_name] = src
            del new_nodes[nid]
    if cast_remap:
        for node in new_nodes.values():
            node.inputs = [cast_remap.get(inp, inp) for inp in node.inputs]
        new_graph.outputs = [cast_remap.get(out, out) for out in new_graph.outputs]


def _simplify_shader_hardware_nodes(new_graph: LogicalGraph, new_nodes: dict[str, LogicalNode]) -> None:
    """Elide float32 ``Cast`` nodes and fold ``Where(Greater(x, c), x, c) -> Max(x, c)`` on shader targets.

    Args:
        new_graph (LogicalGraph): Target graph whose outputs list may be rewired.
        new_nodes (dict[str, LogicalNode]): Mutable dictionary of canonicalized nodes.
    """
    _elide_float32_casts(new_graph, new_nodes)
    dead_greater_ids: set[str] = set()
    for node in new_nodes.values():
        if node.op_type == "Where" and len(node.inputs) == 3:
            cond_id, x_id, y_id = node.inputs
            cond_node = new_nodes.get(cond_id.split(":", 1)[0])
            if cond_node is not None and cond_node.op_type == "Greater" and cond_node.inputs == [x_id, y_id]:
                node.op_type = "Max"
                node.domain = "ai.onnx"
                node.inputs = [x_id, y_id]
                node.attributes = {}
                dead_greater_ids.add(cond_node.id)

    for gid in dead_greater_ids:
        still_used = gid in new_graph.outputs or any(
            any(inp.split(":", 1)[0] == gid for inp in other.inputs) for oid, other in new_nodes.items() if oid != gid
        )
        if not still_used:
            del new_nodes[gid]


def canonicalize_op_names_pass(
    graph: IRGraph,
    target_backend: str | TargetCapabilityProtocol | None = None,
) -> LogicalGraph:
    """Normalize operator aliases, ``ConvGeneralDilated -> Conv``, and ``ReduceWindow -> MaxPool/AveragePool``.

    Args:
        graph (IRGraph): Source computation graph.
        target_backend (str | TargetCapabilityProtocol | None): Optional target backend name or capability bundle.

    Returns:
        LogicalGraph: New graph with canonicalized operator names, domains, and layouts.
    """
    backend_name = (
        target_backend.backend_name
        if isinstance(target_backend, TargetCapabilityProtocol)
        else (str(target_backend) if target_backend is not None else "")
    ).lower()
    force_nchw = backend_name in _NCHW_ONLY_BACKENDS

    new_graph = LogicalGraph(
        name=graph.name,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        input_specs=dict(graph.input_specs),
        initializers=dict(graph.initializers),
        attributes=dict(graph.attributes),
        metadata=dict(graph.metadata),
    )
    new_nodes: dict[str, LogicalNode] = {}
    for nid, raw_node in graph.nodes.items():
        node = clone_logical_node(raw_node)
        if node.op_type == "ConvGeneralDilated" and len(node.inputs) >= 2 and backend_name != "edge_stablehlo":
            _lower_conv_general_dilated(node, new_nodes, force_nchw=force_nchw)
            continue
        if node.op_type == "ReduceWindow" and len(node.inputs) >= 1 and backend_name != "edge_stablehlo":
            _lower_reduce_window(node, new_nodes)
            continue
        if node.op_type == "Permute":
            raw_dims = node.attributes.get("dims", node.attributes.get("perm", node.attributes.get("axes", [])))
            perm_vals = [int(d) for d in raw_dims if is_non_bool_int(d)] if isinstance(raw_dims, (list, tuple)) else []
            node.attributes = {"perm": perm_vals} if perm_vals else {}

        canon_op = _OP_NAME_CANONICAL_MAP.get(node.op_type, node.op_type)
        resolved = resolve_canonical_op_domain(canon_op)
        if isinstance(resolved, Ok):
            node.domain = str(resolved.value[0])
            node.op_type = str(resolved.value[1])
        else:
            node.op_type = canon_op
        new_nodes[nid] = node

    if backend_name in _SHADER_HARDWARE_BACKENDS:
        _simplify_shader_hardware_nodes(new_graph, new_nodes)

    new_graph.nodes.update(new_nodes)
    return new_graph


def decompose_composite_nn_ops_pass(
    graph: IRGraph,
    capability_bundle: TargetCapabilityProtocol | str | None = None,
    native_ops: frozenset[str] | None = None,
) -> LogicalGraph:
    """Lower unsupported composite NN operators into canonical array primitives driven by target capabilities.

    Args:
        graph (IRGraph): Source computation graph.
        capability_bundle (TargetCapabilityProtocol | str | None): Optional target backend capability bundle or name.
        native_ops (frozenset[str] | None): Explicit override set of natively supported fused operators.

    Returns:
        LogicalGraph: Lowered graph containing only natively supported composites and canonical primitives.
    """
    if native_ops is not None:
        supported = native_ops
    elif capability_bundle is not None:
        bname = (
            capability_bundle.backend_name
            if isinstance(capability_bundle, TargetCapabilityProtocol)
            else str(capability_bundle)
        ).lower()
        supported = _BACKEND_NATIVE_COMPOSITE_OPS.get(bname, frozenset())
    else:
        supported = frozenset()

    new_graph = LogicalGraph(
        name=graph.name,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        input_specs=dict(graph.input_specs),
        initializers=dict(graph.initializers),
        attributes=dict(graph.attributes),
        metadata=dict(graph.metadata),
    )
    new_nodes: dict[str, LogicalNode] = {}
    for nid, raw_node in graph.nodes.items():
        node = clone_logical_node(raw_node)
        lowerer = _COMPOSITE_LOWERERS.get(node.op_type)
        if lowerer is not None and node.op_type not in supported and len(node.inputs) >= 1:
            before_keys = set(new_nodes.keys())
            lowerer(node, new_nodes)
            new_nodes[node.id].outputs[:] = list(node.outputs or new_nodes[node.id].outputs)
            if node.shape_metadata is not None:
                for sub_id, sub_node in new_nodes.items():
                    if sub_id not in before_keys and sub_node.op_type != "Constant" and sub_node.shape_metadata is None:
                        sub_node.shape_metadata = node.shape_metadata
        else:
            new_nodes[nid] = node

    new_graph.nodes.update(new_nodes)
    return new_graph


class CanonicalizeOpNamesPass:
    """Object-oriented pass wrapper invoking ``canonicalize_op_names_pass``."""

    def __init__(self, target_backend: str | TargetCapabilityProtocol | None = None) -> None:
        """Initialize the canonical op-name normalization pass.

        Args:
            target_backend (str | TargetCapabilityProtocol | None): Optional target backend or capability bundle.
        """
        self.target_backend = target_backend

    def run(self, graph: IRGraph) -> LogicalGraph:
        """Execute canonical op-name and layout normalization on ``graph``.

        Args:
            graph (IRGraph): Input computation graph.

        Returns:
            LogicalGraph: Canonicalized graph.
        """
        return canonicalize_op_names_pass(graph, target_backend=self.target_backend)

    def __call__(self, graph: IRGraph) -> LogicalGraph:
        """Invoke ``self.run(graph)`` directly.

        Args:
            graph (IRGraph): Input computation graph.

        Returns:
            LogicalGraph: Canonicalized graph.
        """
        return self.run(graph)


class DecomposeCompositeNNOpsPass:
    """Capability-driven composite NN decomposition pass lowering fused ops to canonical primitives."""

    def __init__(
        self,
        capability_bundle: TargetCapabilityProtocol | str | None = None,
        native_ops: frozenset[str] | None = None,
    ) -> None:
        """Initialize the composite NN decomposition pass.

        Args:
            capability_bundle (TargetCapabilityProtocol | str | None): Target capability bundle or backend name.
            native_ops (frozenset[str] | None): Optional explicit set of natively supported fused ops.
        """
        self.capability_bundle = capability_bundle
        self.native_ops = native_ops

    def run(self, graph: IRGraph) -> LogicalGraph:
        """Execute composite NN decomposition on ``graph``.

        Args:
            graph (IRGraph): Input computation graph.

        Returns:
            LogicalGraph: Lowered graph.
        """
        return decompose_composite_nn_ops_pass(
            graph,
            capability_bundle=self.capability_bundle,
            native_ops=self.native_ops,
        )

    def __call__(self, graph: IRGraph) -> LogicalGraph:
        """Invoke ``self.run(graph)`` directly.

        Args:
            graph (IRGraph): Input computation graph.

        Returns:
            LogicalGraph: Lowered graph.
        """
        return self.run(graph)


CANONICALIZE_OP_NAMES_TYPED_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase] = (
    lift_callable_to_typed_pass("canonicalize_op_names", canonicalize_op_names_pass)
)

DECOMPOSE_COMPOSITE_NN_TYPED_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase] = (
    lift_callable_to_typed_pass("decompose_composite_nn", decompose_composite_nn_ops_pass)
)

__all__ = [
    "CANONICALIZE_OP_NAMES_TYPED_PASS",
    "DECOMPOSE_COMPOSITE_NN_TYPED_PASS",
    "CanonicalizeOpNamesPass",
    "DecomposeCompositeNNOpsPass",
    "TargetCapabilityProtocol",
    "canonicalize_op_names_pass",
    "decompose_composite_nn_ops_pass",
]
