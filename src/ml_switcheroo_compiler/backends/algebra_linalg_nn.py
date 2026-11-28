"""Spectral linear algebra, neural network primitives (with MCDs), and distributed collective dictionaries."""

from __future__ import annotations

import dataclasses
import math
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Eq, Invalid, NonEmpty, Valid, Validation

from ml_switcheroo_compiler.backends.algebra_math import ExtendedMathDictionary
from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass
from ml_switcheroo_compiler.core.errors import CompilerDomainError, InvariantViolationFault

TensorT = typing.TypeVar("TensorT")


@dataclasses.dataclass(frozen=True)
class SpectralLinalgDictionary(typing.Generic[TensorT]):
    """Optional capability dictionary for matrix decompositions, linear solvers, and FFTs."""

    svd_fn: Callable[[TensorT, bool], tuple[TensorT, TensorT, TensorT]]
    qr_fn: Callable[[TensorT], tuple[TensorT, TensorT]]
    cholesky_fn: Callable[[TensorT], TensorT]
    eigh_fn: Callable[[TensorT], tuple[TensorT, TensorT]]
    solve_fn: Callable[[TensorT, TensorT], TensorT]
    inv_fn: Callable[[TensorT], TensorT]
    fft_fn: Callable[[TensorT, int | None, int], TensorT]
    ifft_fn: Callable[[TensorT, int | None, int], TensorT]
    rfft_fn: Callable[[TensorT, int | None, int], TensorT]
    irfft_fn: Callable[[TensorT, int | None, int], TensorT]


@dataclasses.dataclass(frozen=True)
class MinimalNNPrimitives(typing.Generic[TensorT]):
    """Minimal Complete Definition (MCD) basis for `NeuralNetKernelDictionary[TensorT]`."""

    core: CoreEagerTypeclass[TensorT]
    ext_math: ExtendedMathDictionary[TensorT]
    max_reduce_fn: Callable[[TensorT, Sequence[int] | int | None, bool], TensorT] | None = None
    relu_fn: Callable[[TensorT], TensorT] | None = None
    sigmoid_fn: Callable[[TensorT], TensorT] | None = None
    silu_fn: Callable[[TensorT], TensorT] | None = None
    gelu_fn: Callable[[TensorT], TensorT] | None = None
    softmax_fn: Callable[[TensorT, int], TensorT] | None = None
    log_softmax_fn: Callable[[TensorT, int], TensorT] | None = None


@dataclasses.dataclass(frozen=True)
class NeuralNetKernelDictionary(typing.Generic[TensorT]):
    """Activation and normalization primitive dictionary derivable from core + extended math."""

    relu_fn: Callable[[TensorT], TensorT]
    sigmoid_fn: Callable[[TensorT], TensorT]
    silu_fn: Callable[[TensorT], TensorT]
    gelu_fn: Callable[[TensorT], TensorT]
    softmax_fn: Callable[[TensorT, int], TensorT]
    log_softmax_fn: Callable[[TensorT, int], TensorT]


def derive_nn_kernel_dictionary(
    basis: MinimalNNPrimitives[TensorT],
) -> NeuralNetKernelDictionary[TensorT]:
    """Derive a complete `NeuralNetKernelDictionary[TensorT]` from `MinimalNNPrimitives`.

    Args:
        basis (MinimalNNPrimitives[TensorT]): Core + extended math basis and optional native NN kernels.

    Returns:
        NeuralNetKernelDictionary[TensorT]: Complete 6-operation neural activation dictionary.
    """
    c = basis.core
    m = basis.ext_math

    relu_impl: Callable[[TensorT], TensorT] = (
        basis.relu_fn if basis.relu_fn is not None else lambda x: m.maximum_fn(x, c.array(0.0, None))
    )
    sigmoid_impl: Callable[[TensorT], TensorT] = (
        basis.sigmoid_fn
        if basis.sigmoid_fn is not None
        else lambda x: c.divide(
            c.array(1.0, None),
            c.add(c.array(1.0, None), c.exp(c.multiply(x, c.array(-1.0, None)))),
        )
    )
    silu_impl: Callable[[TensorT], TensorT] = (
        basis.silu_fn if basis.silu_fn is not None else lambda x: c.multiply(x, sigmoid_impl(x))
    )
    gelu_impl: Callable[[TensorT], TensorT] = (
        basis.gelu_fn
        if basis.gelu_fn is not None
        else lambda x: c.multiply(
            c.multiply(c.array(0.5, None), x),
            c.add(c.array(1.0, None), m.erf_fn(c.multiply(x, c.array(1.0 / math.sqrt(2.0), None)))),
        )
    )

    def _default_softmax(x: TensorT, axis: int) -> TensorT:
        """Compute numerically shifted `softmax(x, axis)` when `max_reduce_fn` is available.

        Args:
            x (TensorT): Input logits tensor.
            axis (int): Reduction axis.

        Returns:
            TensorT: Normalized probability tensor.
        """
        shifted = c.subtract(x, basis.max_reduce_fn(x, axis, True)) if basis.max_reduce_fn is not None else x
        exps = c.exp(shifted)
        return c.divide(exps, c.sum(exps, axis, True))

    softmax_impl: Callable[[TensorT, int], TensorT] = (
        basis.softmax_fn if basis.softmax_fn is not None else _default_softmax
    )
    log_softmax_impl: Callable[[TensorT, int], TensorT] = (
        basis.log_softmax_fn if basis.log_softmax_fn is not None else lambda x, axis: c.log(softmax_impl(x, axis))
    )
    return NeuralNetKernelDictionary(
        relu_fn=relu_impl,
        sigmoid_fn=sigmoid_impl,
        silu_fn=silu_impl,
        gelu_fn=gelu_impl,
        softmax_fn=softmax_impl,
        log_softmax_fn=log_softmax_impl,
    )


@dataclasses.dataclass(frozen=True)
class CollectivesDictionary(typing.Generic[TensorT]):
    """Optional capability dictionary for SPMD distributed collective operations."""

    all_reduce_fn: Callable[[TensorT, str], TensorT]
    all_gather_fn: Callable[[TensorT, int], TensorT]
    reduce_scatter_fn: Callable[[TensorT, str, int], TensorT]
    broadcast_fn: Callable[[TensorT, int], TensorT]


def verify_nn_kernel_laws(
    core: CoreEagerTypeclass[TensorT],
    nn_dict: NeuralNetKernelDictionary[TensorT],
    approx_eq: Eq[TensorT],
    label: str = "NeuralNetKernel",
) -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify `relu` idempotence, `softmax` partition-of-unity, and `log(softmax) == log_softmax` laws.

    Args:
        core (CoreEagerTypeclass[TensorT]): Core tensor dictionary.
        nn_dict (NeuralNetKernelDictionary[TensorT]): Neural activation dictionary under test.
        approx_eq (Eq[TensorT]): Approximate numerical equality witness.
        label (str): Diagnostic subsystem identifier.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]:
            `Valid(None)` when all NN laws hold, else `Invalid(NonEmpty)` fault batch.
    """
    logits = core.array([-1.0, 0.0, 1.5, 2.5], None)
    ones_scalar = core.ones((1,), None)
    probs = nn_dict.softmax_fn(logits, 0)
    obligations: tuple[tuple[str, TensorT, TensorT], ...] = (
        ("relu_idempotence", nn_dict.relu_fn(nn_dict.relu_fn(logits)), nn_dict.relu_fn(logits)),
        ("softmax_unit_sum", core.sum(probs, 0, True), ones_scalar),
        ("log_softmax_consistency", nn_dict.log_softmax_fn(logits, 0), core.log(probs)),
    )
    faults: list[CompilerDomainError] = [
        InvariantViolationFault(
            subsystem=label,
            invariant=law_name,
            context=f"{label}: failed neural activation law '{law_name}'",
        )
        for law_name, lhs, rhs in obligations
        if not approx_eq.eq(lhs, rhs)
    ]
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(None)


__all__ = [
    "CollectivesDictionary",
    "MinimalNNPrimitives",
    "NeuralNetKernelDictionary",
    "SpectralLinalgDictionary",
    "derive_nn_kernel_dictionary",
    "verify_nn_kernel_laws",
]
