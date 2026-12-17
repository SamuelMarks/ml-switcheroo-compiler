"""Parametric `FrontendDialectContract` and law verification suite for `zero-*` frontend shells."""

from __future__ import annotations

import dataclasses
import enum
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_ir import (
    Codec,
    Eq,
    Err,
    Invalid,
    NonEmpty,
    Ok,
    Result,
    Valid,
    Validation,
)

from ml_switcheroo_compiler.contracts.iso import (
    CheckedIso,
    codec_to_checked_iso,
    verify_checked_iso_laws,
)
from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.core.device import COMPILER_DEVICE_EQ, Device
from ml_switcheroo_compiler.core.dtype import COMPILER_DTYPE_EQ, DType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
    format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.dispatcher import dispatch_op

if typing.TYPE_CHECKING:
    from typing import TypeAlias

FTensorT = typing.TypeVar("FTensorT")
FDTypeT = typing.TypeVar("FDTypeT")
FDeviceT = typing.TypeVar("FDeviceT")
FModuleT = typing.TypeVar("FModuleT")
FRNGT = typing.TypeVar("FRNGT")

TensorTree: TypeAlias = typing.Union[
    "Tensor",
    Sequence["TensorTree"],
    Mapping[str, "TensorTree"],
]

PureForwardFn = Callable[
    [TensorTree, TensorTree, tuple[Tensor, ...]],
    Result[CompilerDomainError, tuple[TensorTree, TensorTree]],
]


class SpatialLayout(str, enum.Enum):
    """Canonical spatial tensor layout convention declared by a framework dialect."""

    NCHW = "NCHW"
    NHWC = "NHWC"


class ConvKernelLayout(str, enum.Enum):
    """Canonical 2-D convolution filter weight layout convention declared by a framework dialect."""

    HWIO = "HWIO"
    OIHW = "OIHW"
    OHWI = "OHWI"


DialectRuntimeId: TypeAlias = str


def dialect_default_spatial_layout(dialect: DialectRuntimeId) -> SpatialLayout:
    """Return the canonical 4-D spatial activation layout (``NCHW`` or ``NHWC``) for ``dialect``.

    Args:
        dialect (DialectRuntimeId): Frontend dialect identifier (e.g. ``'pytorch'``, ``'jax'``, ``'mlx'``).

    Returns:
        SpatialLayout: ``SpatialLayout.NCHW`` for PyTorch/ONNX, else ``SpatialLayout.NHWC``.
    """
    norm = dialect.strip().lower().replace("-", "_")
    if norm in ("pytorch", "torch", "zero_torch", "zero_pytorch", "onnx", "edge_onnx"):
        return SpatialLayout.NCHW
    return SpatialLayout.NHWC


def dialect_default_conv_kernel_layout(dialect: DialectRuntimeId) -> ConvKernelLayout:
    """Return the canonical 4-D convolution kernel layout (``HWIO``, ``OIHW``, or ``OHWI``) for ``dialect``.

    Args:
        dialect (DialectRuntimeId): Frontend dialect identifier.

    Returns:
        ConvKernelLayout: ``OIHW`` for PyTorch/ONNX, ``OHWI`` for MLX, else ``HWIO``.
    """
    norm = dialect.strip().lower().replace("-", "_")
    if norm in ("pytorch", "torch", "zero_torch", "zero_pytorch", "onnx", "edge_onnx"):
        return ConvKernelLayout.OIHW
    if norm in ("mlx", "zero_mlx"):
        return ConvKernelLayout.OHWI
    return ConvKernelLayout.HWIO


def permute_4d_activation(tensor: Tensor, src: SpatialLayout, dst: SpatialLayout) -> Tensor:
    """Permute a 4-D activation tensor between ``SpatialLayout.NHWC`` and ``SpatialLayout.NCHW``.

    Args:
        tensor (Tensor): 4-D activation tensor (returned unchanged if ``src == dst`` or ``ndim != 4``).
        src (SpatialLayout): Source spatial layout.
        dst (SpatialLayout): Destination spatial layout.

    Returns:
        Tensor: Layout-permuted 4-D activation tensor.
    """
    if src == dst or len(tensor.shape) != 4:
        return tensor
    perm = (0, 2, 3, 1) if (src is SpatialLayout.NCHW and dst is SpatialLayout.NHWC) else (0, 3, 1, 2)
    with EagerExecutionScope(True):
        return dispatch_op("Transpose", tensor, axes=perm)


def permute_4d_conv_kernel(tensor: Tensor, src: ConvKernelLayout, dst: ConvKernelLayout) -> Tensor:
    """Permute a 4-D 2-D convolution filter tensor between ``HWIO``, ``OIHW``, and ``OHWI``.

    Args:
        tensor (Tensor): 4-D kernel tensor (returned unchanged if ``src == dst`` or ``ndim != 4``).
        src (ConvKernelLayout): Source kernel layout.
        dst (ConvKernelLayout): Destination kernel layout.

    Returns:
        Tensor: Layout-permuted 4-D convolution kernel tensor.
    """
    if src == dst or len(tensor.shape) != 4:
        return tensor
    perm = tuple(src.value.index(axis_char) for axis_char in dst.value)
    with EagerExecutionScope(True):
        return dispatch_op("Transpose", tensor, axes=perm)


def permute_flattened_spatial_linear_weight(
    tensor: Tensor,
    spatial_hwc: tuple[int, int, int],
    src: SpatialLayout,
    dst: SpatialLayout,
) -> Tensor:
    """Permute a 2-D ``Linear`` weight matrix following a flattened ``(H, W, C)`` / ``(C, H, W)`` feature map.

    Supports both ``(in_features, out_features)`` (JAX/Flax/Pax/Keras/TF) and
    ``(out_features, in_features)`` (PyTorch/MLX ``nn.Linear``) 2-D weight shapes.

    Args:
        tensor (Tensor): 2-D dense projection weight matrix.
        spatial_hwc (tuple[int, int, int]): Pre-flatten ``(height, width, channels)`` dimensions.
        src (SpatialLayout): Spatial layout that produced ``tensor``'s flattened feature axis.
        dst (SpatialLayout): Target spatial layout for the flattened feature axis.

    Returns:
        Tensor: 2-D weight matrix with its flattened spatial feature axis reordered from ``src`` to ``dst``.
    """
    if src == dst or len(tensor.shape) != 2:
        return tensor
    h_dim, w_dim, c_dim = spatial_hwc
    flat_dim = h_dim * w_dim * c_dim
    d0, d1 = tensor.shape[0], tensor.shape[1]
    if not (isinstance(d0, int) and isinstance(d1, int)) or flat_dim <= 0:
        return tensor

    with EagerExecutionScope(True):
        if d0 == flat_dim:
            unflat_shape = (h_dim, w_dim, c_dim, d1) if src is SpatialLayout.NHWC else (c_dim, h_dim, w_dim, d1)
            perm = (2, 0, 1, 3) if src is SpatialLayout.NHWC else (1, 2, 0, 3)
            reshaped = dispatch_op("Reshape", tensor, newshape=unflat_shape)
            transposed = dispatch_op("Transpose", reshaped, axes=perm)
            return dispatch_op("Reshape", transposed, newshape=(flat_dim, d1))
        if d1 == flat_dim:
            unflat_shape = (d0, h_dim, w_dim, c_dim) if src is SpatialLayout.NHWC else (d0, c_dim, h_dim, w_dim)
            perm = (0, 3, 1, 2) if src is SpatialLayout.NHWC else (0, 2, 3, 1)
            reshaped = dispatch_op("Reshape", tensor, newshape=unflat_shape)
            transposed = dispatch_op("Transpose", reshaped, axes=perm)
            return dispatch_op("Reshape", transposed, newshape=(d0, flat_dim))
    return tensor


class StateParadigm(str, enum.Enum):
    """Module parameter and mutable buffer management paradigm of a framework dialect."""

    PURE_PYTREE = "pure_pytree"
    TREE_MODULE = "tree_module"
    STATEFUL_OOP = "stateful_oop"


@dataclasses.dataclass(frozen=True)
class FunctionalizedModule(typing.Generic[FModuleT]):
    """Pure functional decomposition of a stateful OOP or PyTree frontend module."""

    trainable_params: TensorTree
    non_trainable_buffers: TensorTree
    pure_forward: PureForwardFn
    reconstruct: Callable[
        [TensorTree, TensorTree],
        Result[CompilerDomainError, FModuleT],
    ]


@dataclasses.dataclass(frozen=True)
class RNGDisciplineWitness(typing.Generic[FRNGT]):
    """Witness bridging frontend PRNG keys or stateful generators to canonical seed tensors."""

    split_key: Callable[[FRNGT, int], Result[CompilerDomainError, tuple[FRNGT, ...]]]
    to_canonical_seed: Callable[[FRNGT], Result[CompilerDomainError, Tensor]]
    from_canonical_seed: Callable[[Tensor], Result[CompilerDomainError, FRNGT]]


@dataclasses.dataclass(frozen=True)
class FrontendDialectContract(typing.Generic[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]):
    """Complete algebraic contract implemented by each `zero-*` frontend repository.

    Implementing this witness record equips `ml-switcheroo-compiler` to lift tensors,
    dtypes, devices, PRNG state, and stateful/functional modules into canonical IR and
    re-emit or execute them on any target backend (`jax`, `pytorch`, `mlx`, `keras`).
    """

    dialect_name: str
    spatial_layout: SpatialLayout
    state_paradigm: StateParadigm
    tensor_iso: CheckedIso[FTensorT, Tensor]
    dtype_codec: Codec[DType, FDTypeT]
    device_codec: Codec[Device, FDeviceT]
    functionalize_module: Callable[[FModuleT], Result[CompilerDomainError, FunctionalizedModule[FModuleT]]]
    rng_discipline: RNGDisciplineWitness[FRNGT]


@dataclasses.dataclass(frozen=True)
class DialectEqualityWitnesses(typing.Generic[FTensorT, FDTypeT, FDeviceT, FRNGT]):
    """Equality witnesses required to verify `FrontendDialectContract` algebraic laws."""

    frontend_tensor_eq: Eq[FTensorT]
    compiler_tensor_eq: Eq[Tensor]
    dtype_eq: Eq[FDTypeT]
    device_eq: Eq[FDeviceT]
    rng_eq: Eq[FRNGT]


@dataclasses.dataclass(frozen=True)
class DialectLawSamples(typing.Generic[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]):
    """Concrete sample values used to exercise `FrontendDialectContract` round-trip laws."""

    frontend_tensors: tuple[FTensorT, ...]
    compiler_tensors: tuple[Tensor, ...]
    frontend_dtypes: tuple[FDTypeT, ...]
    compiler_dtypes: tuple[DType, ...]
    frontend_devices: tuple[FDeviceT, ...]
    compiler_devices: tuple[Device, ...]
    sample_modules: tuple[FModuleT, ...]
    sample_inputs: tuple[Tensor, ...]
    sample_rngs: tuple[FRNGT, ...]


def tensor_tree_leaves(tree: TensorTree) -> tuple[Tensor, ...]:
    """Flatten a `TensorTree` into a deterministic tuple of `Tensor` leaves.

    Args:
        tree (TensorTree): Nested mapping, sequence, or single `Tensor`.

    Returns:
        tuple[Tensor, ...]: Extracted `Tensor` leaves in traversal order.
    """
    if isinstance(tree, Tensor):
        return (tree,)
    if isinstance(tree, Mapping):
        out_m: list[Tensor] = []
        for k in sorted(tree.keys()):
            out_m.extend(tensor_tree_leaves(tree[k]))
        return tuple(out_m)
    out_s: list[Tensor] = []
    for item in tree:
        out_s.extend(tensor_tree_leaves(item))
    return tuple(out_s)


def tensor_tree_map(fn: Callable[[Tensor], Tensor], tree: TensorTree) -> TensorTree:
    """Apply `fn` to every `Tensor` leaf in `tree` preserving container structure.

    Args:
        fn (Callable[[Tensor], Tensor]): Pure leaf transformation function.
        tree (TensorTree): Input `TensorTree`.

    Returns:
        TensorTree: Structurally isomorphic `TensorTree` with transformed leaves.
    """
    if isinstance(tree, Tensor):
        return fn(tree)
    if isinstance(tree, Mapping):
        return {k: tensor_tree_map(fn, v) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(tensor_tree_map(fn, item) for item in tree)
    return [tensor_tree_map(fn, item) for item in tree]


def _verify_rng_laws(
    rng_witness: RNGDisciplineWitness[FRNGT],
    rng_eq: Eq[FRNGT],
    compiler_tensor_eq: Eq[Tensor],
    samples: tuple[FRNGT, ...],
    label: str,
) -> list[CompilerDomainError]:
    """Verify PRNG canonical seed isomorphism and deterministic split arity laws.

    Args:
        rng_witness (RNGDisciplineWitness[FRNGT]): Candidate PRNG discipline witness.
        rng_eq (Eq[FRNGT]): Equality witness over frontend PRNG keys.
        compiler_tensor_eq (Eq[Tensor]): Equality witness over canonical seed tensors.
        samples (tuple[FRNGT, ...]): Sample frontend PRNG states.
        label (str): Diagnostic subsystem label.

    Returns:
        list[CompilerDomainError]: Collected RNG law violation faults.
    """
    seed_iso = CheckedIso(
        to_target=rng_witness.to_canonical_seed,
        from_target=rng_witness.from_canonical_seed,
    )
    iso_res = verify_checked_iso_laws(
        seed_iso,
        rng_eq,
        compiler_tensor_eq,
        samples,
        (),
        label=f"{label}.rng_seed_iso",
    )
    faults: list[CompilerDomainError] = list(iso_res.errors.to_tuple()) if isinstance(iso_res, Invalid) else []
    for idx, key in enumerate(samples):
        split_res = rng_witness.split_key(key, 2)
        if isinstance(split_res, Err):
            faults.append(
                InvariantViolationFault(
                    subsystem=label,
                    invariant="rng_split_ok",
                    context=f"rng[{idx}] split_key(2) failed: {format_compiler_domain_error(split_res.error)}",
                )
            )
        elif len(split_res.value) != 2:
            faults.append(
                InvariantViolationFault(
                    subsystem=label,
                    invariant="rng_split_arity",
                    context=f"rng[{idx}] expected 2 subkeys, got {len(split_res.value)}",
                )
            )
    return faults


def _pytree_tensors_equal(
    lhs: TensorTree,
    rhs: TensorTree,
    tensor_eq: Eq[Tensor],
) -> bool:
    """Compare two `TensorTree` structures leaf-by-leaf using `tensor_eq`.

    Args:
        lhs (TensorTree): First tensor tree.
        rhs (TensorTree): Second tensor tree.
        tensor_eq (Eq[Tensor]): Leaf equality witness.

    Returns:
        bool: True when leaf counts and all corresponding leaf tensors match.
    """
    leaves_l = tensor_tree_leaves(lhs)
    leaves_r = tensor_tree_leaves(rhs)
    if len(leaves_l) != len(leaves_r):
        return False
    return all(tensor_eq.eq(a, b) for a, b in zip(leaves_l, leaves_r))


def _eval_functionalized_once(
    functionalize: Callable[[FModuleT], Result[CompilerDomainError, FunctionalizedModule[FModuleT]]],
    mod: FModuleT,
    inputs: tuple[Tensor, ...],
) -> Result[CompilerDomainError, tuple[FunctionalizedModule[FModuleT], TensorTree, TensorTree]]:
    """Functionalize `mod` and execute `pure_forward` once on `inputs`.

    Args:
        functionalize (Callable[[FModuleT], Result[CompilerDomainError, FunctionalizedModule[FModuleT]]]):
            Module functionalization callback.
        mod (FModuleT): Frontend module instance.
        inputs (tuple[Tensor, ...]): Forward input tensors.

    Returns:
        Result[CompilerDomainError, tuple[FunctionalizedModule[FModuleT], TensorTree, TensorTree]]:
            `(f_mod, outputs, updated_buffers)` or first `Err`.
    """
    fn_res = functionalize(mod)
    if isinstance(fn_res, Err):
        return fn_res
    f_mod = fn_res.value
    out = f_mod.pure_forward(f_mod.trainable_params, f_mod.non_trainable_buffers, inputs)
    if isinstance(out, Err):
        return out
    return Ok((f_mod, out.value[0], out.value[1]))


def _verify_single_module_state_law(
    functionalize: Callable[[FModuleT], Result[CompilerDomainError, FunctionalizedModule[FModuleT]]],
    mod: FModuleT,
    inputs: tuple[Tensor, ...],
    tensor_eq: Eq[Tensor],
    label: str,
    idx: int,
) -> list[CompilerDomainError]:
    """Verify `reconstruct(split(mod))` preserves forward semantics for a single module.

    Args:
        functionalize (Callable[[FModuleT], Result[CompilerDomainError, FunctionalizedModule[FModuleT]]]):
            Module functionalization function.
        mod (FModuleT): Sample frontend module.
        inputs (tuple[Tensor, ...]): Sample forward inputs.
        tensor_eq (Eq[Tensor]): Equality witness on `Tensor`.
        label (str): Diagnostic subsystem label.
        idx (int): Sample index.

    Returns:
        list[CompilerDomainError]: Collected state-functionalization faults for `mod`.
    """
    pass1 = _eval_functionalized_once(functionalize, mod, inputs)
    if isinstance(pass1, Err):
        return [pass1.error]
    f_mod1, y1, buf1 = pass1.value
    rebuilt = f_mod1.reconstruct(f_mod1.trainable_params, f_mod1.non_trainable_buffers)
    if isinstance(rebuilt, Err):
        return [rebuilt.error]
    pass2 = _eval_functionalized_once(functionalize, rebuilt.value, inputs)
    if isinstance(pass2, Err):
        return [pass2.error]
    _, y2, buf2 = pass2.value
    if not (_pytree_tensors_equal(y1, y2, tensor_eq) and _pytree_tensors_equal(buf1, buf2, tensor_eq)):
        return [
            InvariantViolationFault(
                subsystem=label,
                invariant="state_functionalize_roundtrip",
                context=f"module[{idx}] forward outputs diverged after reconstruct(split(module))",
            )
        ]
    return []


def verify_frontend_dialect_laws(
    contract: FrontendDialectContract[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT],
    witnesses: DialectEqualityWitnesses[FTensorT, FDTypeT, FDeviceT, FRNGT],
    samples: DialectLawSamples[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT],
) -> Validation[NonEmpty[CompilerDomainError], None]:
    """Applicatively verify all 5 algebraic axes of a `FrontendDialectContract`.

    Args:
        contract (FrontendDialectContract[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]):
            Candidate frontend dialect contract.
        witnesses (DialectEqualityWitnesses[FTensorT, FDTypeT, FDeviceT, FRNGT]):
            Equality witnesses for frontend and compiler types.
        samples (DialectLawSamples[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]):
            Sample tensors, dtypes, devices, modules, and PRNG keys.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]:
            `Valid(None)` when all laws hold, else `Invalid(NonEmpty)` accumulating every violation.
    """
    label = f"FrontendDialect[{contract.dialect_name}]"
    faults: list[CompilerDomainError] = []

    checks = (
        verify_checked_iso_laws(
            contract.tensor_iso,
            witnesses.frontend_tensor_eq,
            witnesses.compiler_tensor_eq,
            samples.frontend_tensors,
            samples.compiler_tensors,
            label=f"{label}.tensor_iso",
        ),
        verify_checked_iso_laws(
            codec_to_checked_iso(contract.dtype_codec),
            witnesses.dtype_eq,
            COMPILER_DTYPE_EQ,
            samples.frontend_dtypes,
            samples.compiler_dtypes,
            label=f"{label}.dtype_codec",
        ),
        verify_checked_iso_laws(
            codec_to_checked_iso(contract.device_codec),
            witnesses.device_eq,
            COMPILER_DEVICE_EQ,
            samples.frontend_devices,
            samples.compiler_devices,
            label=f"{label}.device_codec",
        ),
    )
    for res in checks:
        if isinstance(res, Invalid):
            faults.extend(res.errors.to_tuple())

    faults.extend(
        _verify_rng_laws(
            contract.rng_discipline,
            witnesses.rng_eq,
            witnesses.compiler_tensor_eq,
            samples.sample_rngs,
            label,
        )
    )
    for idx, mod in enumerate(samples.sample_modules):
        faults.extend(
            _verify_single_module_state_law(
                contract.functionalize_module,
                mod,
                samples.sample_inputs,
                witnesses.compiler_tensor_eq,
                label,
                idx,
            )
        )

    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(None)


__all__ = [
    "ConvKernelLayout",
    "DialectEqualityWitnesses",
    "DialectLawSamples",
    "DialectRuntimeId",
    "FrontendDialectContract",
    "FunctionalizedModule",
    "PureForwardFn",
    "RNGDisciplineWitness",
    "SpatialLayout",
    "StateParadigm",
    "TensorTree",
    "dialect_default_conv_kernel_layout",
    "dialect_default_spatial_layout",
    "permute_4d_activation",
    "permute_4d_conv_kernel",
    "permute_flattened_spatial_linear_weight",
    "tensor_tree_leaves",
    "tensor_tree_map",
    "verify_frontend_dialect_laws",
]
