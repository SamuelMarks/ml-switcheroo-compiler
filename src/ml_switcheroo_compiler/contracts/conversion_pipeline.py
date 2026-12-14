"""Bidirectional N-to-M model and tensor conversion pipeline across `FrontendDialectContract`s."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    Eq,
    Err,
    FullyVerifiedPhase,
    Invalid,
    LogicalGraph,
    NonEmpty,
    Ok,
    ProvenGraph,
    Result,
    TensorSpec,
    Valid,
    Validation,
    prove_acyclic_sorted,
    prove_fully_verified,
)
from ml_switcheroo_ir import DType as IRDType

from ml_switcheroo_compiler.backends.typeclasses import CodeEmitterTypeclass
from ml_switcheroo_compiler.contracts.frontend_dialect import (
    FrontendDialectContract,
    SpatialLayout,
    TensorTree,
    tensor_tree_leaves,
    tensor_tree_map,
)
from ml_switcheroo_compiler.contracts.iso import compose_checked_iso, invert_checked_iso
from ml_switcheroo_compiler.core.config import EagerMode, config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    FrontendLiftFault,
    InvariantViolationFault,
    IrUpstreamFault,
    format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.shape import ShapeDim
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.dispatcher import dispatch_op
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession, _resolve_traced_output_id

SrcTensorT = typing.TypeVar("SrcTensorT")
SrcDTypeT = typing.TypeVar("SrcDTypeT")
SrcDeviceT = typing.TypeVar("SrcDeviceT")
SrcModuleT = typing.TypeVar("SrcModuleT")
SrcRNGT = typing.TypeVar("SrcRNGT")

DstTensorT = typing.TypeVar("DstTensorT")
DstDTypeT = typing.TypeVar("DstDTypeT")
DstDeviceT = typing.TypeVar("DstDeviceT")
DstModuleT = typing.TypeVar("DstModuleT")
DstRNGT = typing.TypeVar("DstRNGT")


@dataclasses.dataclass(frozen=True)
class DialectConversionOutput(typing.Generic[DstModuleT]):
    """Typed artifact bundle produced by `convert_between_dialects`."""

    source_dialect: str
    target_dialect: str
    target_module: DstModuleT
    layout_transposed: bool
    proven_graph: ProvenGraph[AcyclicSortedPhase] | None = None
    emitted_source: str | None = None


def _permute_spatial_leaf(
    leaf: Tensor,
    src_layout: SpatialLayout,
    dst_layout: SpatialLayout,
) -> Tensor:
    """Permute 4D spatial activation/feature tensors when `src_layout != dst_layout`.

    Args:
        leaf (Tensor): Compiler tensor leaf.
        src_layout (SpatialLayout): Source dialect spatial layout (`NCHW` or `NHWC`).
        dst_layout (SpatialLayout): Target dialect spatial layout (`NCHW` or `NHWC`).

    Returns:
        Tensor: Layout-adjusted tensor (unchanged when `ndim != 4` or layouts match).
    """
    if src_layout == dst_layout or len(leaf.shape) != 4:
        return leaf
    perm = (0, 2, 3, 1) if (src_layout is SpatialLayout.NCHW and dst_layout is SpatialLayout.NHWC) else (0, 3, 1, 2)
    with EagerMode():
        return dispatch_op("Transpose", leaf, axes=perm)


def convert_tensor_between_dialects(
    src_contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
    dst_contract: FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT],
    src_tensor: SrcTensorT,
    adapt_spatial_layout: bool = False,
) -> Result[CompilerDomainError, DstTensorT]:
    """Convert a single frontend tensor from `src_contract` into `dst_contract` via canonical `Tensor`.

    Args:
        src_contract (FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT]):
            Source dialect contract.
        dst_contract (FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT]):
            Target dialect contract.
        src_tensor (SrcTensorT): Input tensor in the source dialect.
        adapt_spatial_layout (bool): Whether to permute 4D tensors between `NCHW` and `NHWC`.

    Returns:
        Result[CompilerDomainError, DstTensorT]: Converted target dialect tensor or `Err(CompilerDomainError)`.
    """
    if not adapt_spatial_layout:
        bridged = compose_checked_iso(src_contract.tensor_iso, invert_checked_iso(dst_contract.tensor_iso))
        return bridged.to_target(src_tensor)
    lifted = src_contract.tensor_iso.to_target(src_tensor)
    if isinstance(lifted, Err):
        return lifted
    permuted = _permute_spatial_leaf(lifted.value, src_contract.spatial_layout, dst_contract.spatial_layout)
    return dst_contract.tensor_iso.from_target(permuted)


def convert_between_dialects(
    src_contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
    dst_contract: FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT],
    src_module: SrcModuleT,
    dst_reconstruct: Callable[[TensorTree, TensorTree], Result[CompilerDomainError, DstModuleT]],
    adapt_spatial_weights: bool = False,
    proven_graph: ProvenGraph[AcyclicSortedPhase] | None = None,
    code_emitter: CodeEmitterTypeclass | None = None,
) -> Result[CompilerDomainError, DialectConversionOutput[DstModuleT]]:
    """Convert `src_module` from `src_contract` into `DstModuleT` under `dst_contract`.

    Args:
        src_contract (FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT]):
            Source frontend dialect contract (e.g., PyTorch, JAX, MLX, Keras).
        dst_contract (FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT]):
            Target frontend dialect contract.
        src_module (SrcModuleT): Source model/module instance or parameter PyTree.
        dst_reconstruct (Callable[[TensorTree, TensorTree], Result[CompilerDomainError, DstModuleT]]):
            Target module builder accepting `(trainable_params, non_trainable_buffers)`.
        adapt_spatial_weights (bool): Permute 4D spatial tensors when `spatial_layout` differs.
        proven_graph (ProvenGraph[AcyclicSortedPhase] | None): Optional verified IR graph to attach.
        code_emitter (CodeEmitterTypeclass | None): Optional target code emitter.

    Returns:
        Result[CompilerDomainError, DialectConversionOutput[DstModuleT]]:
            Converted target module + optional emitted source, or `Err(CompilerDomainError)`.
    """
    split_res = src_contract.functionalize_module(src_module)
    if isinstance(split_res, Err):
        return split_res
    f_mod = split_res.value
    needs_perm = adapt_spatial_weights and (src_contract.spatial_layout != dst_contract.spatial_layout)
    params_tree: TensorTree = (
        tensor_tree_map(
            lambda leaf: _permute_spatial_leaf(leaf, src_contract.spatial_layout, dst_contract.spatial_layout),
            f_mod.trainable_params,
        )
        if needs_perm
        else f_mod.trainable_params
    )
    buffers_tree: TensorTree = (
        tensor_tree_map(
            lambda leaf: _permute_spatial_leaf(leaf, src_contract.spatial_layout, dst_contract.spatial_layout),
            f_mod.non_trainable_buffers,
        )
        if needs_perm
        else f_mod.non_trainable_buffers
    )
    rebuilt_dst = dst_reconstruct(params_tree, buffers_tree)
    if isinstance(rebuilt_dst, Err):
        return rebuilt_dst
    lowered_graph: ProvenGraph[AcyclicSortedPhase] | None = proven_graph
    if proven_graph is not None:
        from ml_switcheroo_compiler.transforms.passes.decompose_composite_nn import (
            canonicalize_op_names_pass,
            decompose_composite_nn_ops_pass,
        )

        canon_g = canonicalize_op_names_pass(proven_graph.graph, target_backend=dst_contract.dialect_name)
        decomp_g = decompose_composite_nn_ops_pass(canon_g, capability_bundle=dst_contract.dialect_name)
        reproven = prove_acyclic_sorted(decomp_g)
        if isinstance(reproven, Ok):
            lowered_graph = reproven.value
    emitted = code_emitter.generate() if code_emitter is not None else None
    return Ok(
        DialectConversionOutput(
            source_dialect=src_contract.dialect_name,
            target_dialect=dst_contract.dialect_name,
            target_module=rebuilt_dst.value,
            layout_transposed=needs_perm,
            proven_graph=lowered_graph,
            emitted_source=emitted,
        )
    )


def _run_module_forward(
    contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
    module: SrcModuleT,
    inputs: tuple[Tensor, ...],
) -> Result[CompilerDomainError, TensorTree]:
    """Functionalize `module` under `contract` and evaluate its `pure_forward` output `TensorTree`.

    Args:
        contract (FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT]):
            Dialect contract owning `module`.
        module (SrcModuleT): Module instance to evaluate.
        inputs (tuple[Tensor, ...]): Canonical input tensors.

    Returns:
        Result[CompilerDomainError, TensorTree]: Primary output `TensorTree` or `Err(CompilerDomainError)`.
    """
    split_res = contract.functionalize_module(module)
    if isinstance(split_res, Err):
        return split_res
    fwd_res = split_res.value.pure_forward(
        split_res.value.trainable_params,
        split_res.value.non_trainable_buffers,
        inputs,
    )
    if isinstance(fwd_res, Err):
        return fwd_res
    return Ok(fwd_res.value[0])


def verify_dialect_conversion_commutativity(
    src_contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
    dst_contract: FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT],
    src_module: SrcModuleT,
    dst_reconstruct: Callable[[TensorTree, TensorTree], Result[CompilerDomainError, DstModuleT]],
    sample_inputs: Sequence[Tensor],
    tensor_eq: Eq[Tensor],
) -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify the commutative conversion square: `dst_forward(convert(m), x) == src_forward(m, x)`.

    Args:
        src_contract (FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT]):
            Source dialect contract.
        dst_contract (FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT]):
            Target dialect contract.
        src_module (SrcModuleT): Source module instance.
        dst_reconstruct (Callable[[TensorTree, TensorTree], Result[CompilerDomainError, DstModuleT]]):
            Target module constructor.
        sample_inputs (Sequence[Tensor]): Canonical compiler input tensors.
        tensor_eq (Eq[Tensor]): Equality witness over canonical `Tensor` outputs.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]:
            `Valid(None)` when forward passes agree across dialects, else `Invalid(NonEmpty)`.
    """
    label = f"DialectCommutativity[{src_contract.dialect_name}->{dst_contract.dialect_name}]"
    in_tuple = tuple(sample_inputs)
    src_out = _run_module_forward(src_contract, src_module, in_tuple)
    if isinstance(src_out, Err):
        return Invalid(NonEmpty(head=src_out.error, tail=()))
    conv_res = convert_between_dialects(src_contract, dst_contract, src_module, dst_reconstruct)
    if isinstance(conv_res, Err):
        return Invalid(NonEmpty(head=conv_res.error, tail=()))
    dst_out = _run_module_forward(dst_contract, conv_res.value.target_module, in_tuple)
    if isinstance(dst_out, Err):
        return Invalid(NonEmpty(head=dst_out.error, tail=()))

    src_leaves = tensor_tree_leaves(src_out.value)
    dst_leaves = tensor_tree_leaves(dst_out.value)
    if len(src_leaves) != len(dst_leaves) or not all(tensor_eq.eq(a, b) for a, b in zip(src_leaves, dst_leaves)):
        err: CompilerDomainError = InvariantViolationFault(
            subsystem=label,
            invariant="conversion_forward_commutativity",
            context=f"Forward outputs diverged converting {src_contract.dialect_name} -> {dst_contract.dialect_name}",
        )
        _ = format_compiler_domain_error
        return Invalid(NonEmpty(head=err, tail=()))
    return Valid(None)


def _register_proxy_input_node(
    graph: LogicalGraph,
    node_id: str,
    shape: Sequence[ShapeDim],
    dtype: DType,
    device: str | None,
) -> Tensor:
    """Register an ``Input`` node on ``graph`` and return a ``ProxyTensor``-backed ``Tensor``.

    Args:
        graph (LogicalGraph): Active tracing logical graph.
        node_id (str): Unique input node identifier.
        shape (Sequence[ShapeDim]): Input tensor shape preserving symbolic dimensions.
        dtype (DType): Compiler data type.
        device (str | None): Optional device label.

    Returns:
        Tensor: Symbolic ``Tensor`` wrapping ``ProxyTensor(node_id, ...)``.
    """
    norm_shape: tuple[int | str, ...] = tuple(
        d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in shape
    )
    graph.inputs.append(node_id)
    ir_dtype = IRDType(dtype.value) if dtype.value in {m.value for m in IRDType} else IRDType("float32")
    graph.input_specs[node_id] = TensorSpec(shape=tuple(norm_shape), dtype=ir_dtype)
    proxy = ProxyTensor(id=node_id, shape=norm_shape, dtype=dtype.value)
    return Tensor(proxy, TensorConfig(norm_shape, dtype, device))


def _pack_tree_as_proxies(
    tree: TensorTree,
    prefix: str,
    graph: LogicalGraph,
    counter: list[int],
) -> TensorTree:
    """Replace every concrete ``Tensor`` leaf in ``tree`` with a graph-registered ``ProxyTensor`` leaf.

    Args:
        tree (TensorTree): Input parameter or buffer ``TensorTree``.
        prefix (str): Deterministic node ID prefix (e.g. ``'param'`` or ``'buffer'``).
        graph (LogicalGraph): Active tracing logical graph.
        counter (list[int]): Mutable single-element leaf index counter.

    Returns:
        TensorTree: Structurally isomorphic ``TensorTree`` populated with symbolic ``ProxyTensor`` leaves.
    """
    if isinstance(tree, Tensor):
        idx = counter[0]
        counter[0] += 1
        node_id = f"{prefix}_{idx}"
        dev_str = str(tree.device)
        return _register_proxy_input_node(graph, node_id, tree.shape, tree.dtype, dev_str)
    if isinstance(tree, Mapping):
        return {k: _pack_tree_as_proxies(tree[k], prefix, graph, counter) for k in sorted(tree.keys())}
    if isinstance(tree, tuple):
        return tuple(_pack_tree_as_proxies(item, prefix, graph, counter) for item in tree)
    return [_pack_tree_as_proxies(item, prefix, graph, counter) for item in tree]


def _collect_traced_output_ids(out_tree: TensorTree, name: str) -> Result[CompilerDomainError, list[str]]:
    """Extract ordered graph output node IDs from a traced module's output ``TensorTree``.

    Args:
        out_tree (TensorTree): Primary output ``TensorTree`` produced by ``pure_forward``.
        name (str): Module graph name for fault reporting.

    Returns:
        Result[CompilerDomainError, list[str]]: ``Ok(out_ids)`` or ``Err(CompilerDomainError)``.
    """
    out_leaves = tensor_tree_leaves(out_tree)
    if not out_leaves:
        return Err(
            FrontendLiftFault(
                source_span=None,
                node_type=name,
                reason="Functionalized module pure_forward returned no output tensor leaves.",
            )
        )
    out_ids: list[str] = []
    for leaf in out_leaves:
        id_res = _resolve_traced_output_id(leaf)
        if isinstance(id_res, Err):
            return id_res
        out_ids.append(id_res.value)
    return Ok(out_ids)


def trace_functionalized_module_to_proven_graph(
    contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
    module: SrcModuleT,
    input_specs: Sequence[TensorSpec],
    name: str = "TracedModule",
) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
    """Trace a functionalized frontend module into a ``ProvenGraph[FullyVerifiedPhase]``.

    Automatically packs ``trainable_params``, ``non_trainable_buffers``, and ``input_specs`` into
    ``ProxyTensor`` inputs, executes ``FunctionalizedModule.pure_forward`` in tracing mode, unpacks
    output leaves, and certifies the resulting graph with ``prove_fully_verified``.

    Args:
        contract (FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT]):
            Frontend dialect contract owning ``module``.
        module (SrcModuleT): Stateful or functional frontend module instance.
        input_specs (Sequence[TensorSpec]): Ordered input tensor specifications for ``pure_forward``.
        name (str): Name assigned to the traced ``LogicalGraph``.

    Returns:
        Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
            ``Ok(ProvenGraph[FullyVerifiedPhase])`` or ``Err(CompilerDomainError)``.
    """
    split_res = contract.functionalize_module(module)
    if isinstance(split_res, Err):
        return split_res
    f_mod = split_res.value

    prev_eager = config.eager_mode
    config.eager_mode = False
    try:
        with TracerSession(name=name) as session:
            proxy_params = _pack_tree_as_proxies(f_mod.trainable_params, "param", session.graph, [0])
            proxy_buffers = _pack_tree_as_proxies(f_mod.non_trainable_buffers, "buffer", session.graph, [0])
            proxy_inputs: list[Tensor] = []
            for idx, spec in enumerate(input_specs):
                dt_val = spec.dtype.value
                comp_dt = DType(dt_val) if dt_val in DType._value2member_map_ else DType.Float32
                spec_dims: list[ShapeDim] = [d if isinstance(d, (int, str)) else str(d) for d in spec.shape]
                proxy_inputs.append(_register_proxy_input_node(session.graph, f"input_{idx}", spec_dims, comp_dt, None))

            try:
                fwd_res = f_mod.pure_forward(proxy_params, proxy_buffers, tuple(proxy_inputs))
            except Exception as exc:
                return Err(FrontendLiftFault(source_span=None, node_type=name, reason=str(exc)))
            else:
                if isinstance(fwd_res, Err):
                    return fwd_res

                ids_res = _collect_traced_output_ids(fwd_res.value[0], name)
                if isinstance(ids_res, Err):
                    return ids_res
                session.graph.outputs = ids_res.value
        traced_graph = session.graph
    finally:
        config.eager_mode = prev_eager

    verified_res = prove_fully_verified(traced_graph)
    if isinstance(verified_res, Err):
        return Err(IrUpstreamFault(verified_res.error))
    return verified_res


__all__ = [
    "DialectConversionOutput",
    "convert_between_dialects",
    "convert_tensor_between_dialects",
    "trace_functionalized_module_to_proven_graph",
    "verify_dialect_conversion_commutativity",
]
