"""Bidirectional N-to-M model and tensor conversion pipeline across `FrontendDialectContract`s."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    Eq,
    Err,
    Invalid,
    NonEmpty,
    Ok,
    ProvenGraph,
    Result,
    Valid,
    Validation,
)

from ml_switcheroo_compiler.backends.typeclasses import CodeEmitterTypeclass
from ml_switcheroo_compiler.contracts.frontend_dialect import (
    FrontendDialectContract,
    SpatialLayout,
    TensorTree,
    tensor_tree_leaves,
    tensor_tree_map,
)
from ml_switcheroo_compiler.contracts.iso import compose_checked_iso, invert_checked_iso
from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
    format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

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
    emitted = code_emitter.generate() if code_emitter is not None else None
    return Ok(
        DialectConversionOutput(
            source_dialect=src_contract.dialect_name,
            target_dialect=dst_contract.dialect_name,
            target_module=rebuilt_dst.value,
            layout_transposed=needs_perm,
            proven_graph=proven_graph,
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


__all__ = [
    "DialectConversionOutput",
    "convert_between_dialects",
    "convert_tensor_between_dialects",
    "verify_dialect_conversion_commutativity",
]
