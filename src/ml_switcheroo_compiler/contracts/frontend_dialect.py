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
from ml_switcheroo_compiler.core.device import COMPILER_DEVICE_EQ, Device
from ml_switcheroo_compiler.core.dtype import COMPILER_DTYPE_EQ, DType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
    format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.tensor import Tensor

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
    "DialectEqualityWitnesses",
    "DialectLawSamples",
    "FrontendDialectContract",
    "FunctionalizedModule",
    "PureForwardFn",
    "RNGDisciplineWitness",
    "SpatialLayout",
    "StateParadigm",
    "TensorTree",
    "tensor_tree_leaves",
    "tensor_tree_map",
    "verify_frontend_dialect_laws",
]
