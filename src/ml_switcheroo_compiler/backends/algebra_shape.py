"""Shape manipulation, slicing, padding, gather/scatter, and sorting typeclass dictionaries."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Eq, Invalid, NonEmpty, Valid, Validation

from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass
from ml_switcheroo_compiler.core.errors import CompilerDomainError, InvariantViolationFault

TensorT = typing.TypeVar("TensorT")


@dataclasses.dataclass(frozen=True)
class ShapeAndIndexingDictionary(typing.Generic[TensorT]):
    """Explicit GHC-style method dictionary for structural tensor manipulation and indexing."""

    concat_fn: Callable[[Sequence[TensorT], int], TensorT]
    stack_fn: Callable[[Sequence[TensorT], int], TensorT]
    split_fn: Callable[[TensorT, int | Sequence[int], int], tuple[TensorT, ...]]
    squeeze_fn: Callable[[TensorT, int | Sequence[int] | None], TensorT]
    expand_dims_fn: Callable[[TensorT, int], TensorT]
    broadcast_to_fn: Callable[[TensorT, tuple[int, ...]], TensorT]
    pad_fn: Callable[[TensorT, Sequence[tuple[int, int]], float], TensorT]
    gather_fn: Callable[[TensorT, TensorT, int], TensorT]
    scatter_update_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
    scatter_add_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
    argsort_fn: Callable[[TensorT, int, bool], TensorT]
    flip_fn: Callable[[TensorT, int | Sequence[int] | None], TensorT]


def verify_shape_indexing_laws(
    core: CoreEagerTypeclass[TensorT],
    shape_dict: ShapeAndIndexingDictionary[TensorT],
    approx_eq: Eq[TensorT],
    label: str = "ShapeAndIndexing",
) -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify involution and split/concat isomorphism laws on `shape_dict`.

    Args:
        core (CoreEagerTypeclass[TensorT]): Core tensor creation and reshape dictionary.
        shape_dict (ShapeAndIndexingDictionary[TensorT]): Shape and indexing dictionary under test.
        approx_eq (Eq[TensorT]): Equality witness over `TensorT`.
        label (str): Diagnostic subsystem identifier.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]:
            `Valid(None)` when all structural laws hold, else `Invalid(NonEmpty)` fault batch.
    """
    mat = core.reshape(core.array([1.0, 2.0, 3.0, 4.0], None), (2, 2))
    halves = shape_dict.split_fn(mat, 2, 0)
    rejoined = shape_dict.concat_fn(halves, 0)
    expanded_squeezed = shape_dict.squeeze_fn(shape_dict.expand_dims_fn(mat, 0), 0)
    double_flipped = shape_dict.flip_fn(shape_dict.flip_fn(mat, 0), 0)

    obligations: tuple[tuple[str, TensorT, TensorT], ...] = (
        ("concat_split_identity", rejoined, mat),
        ("squeeze_expand_dims_inverse", expanded_squeezed, mat),
        ("flip_involution", double_flipped, mat),
    )
    faults: list[CompilerDomainError] = [
        InvariantViolationFault(
            subsystem=label,
            invariant=law_name,
            context=f"{label}: failed structural law '{law_name}'",
        )
        for law_name, lhs, rhs in obligations
        if not approx_eq.eq(lhs, rhs)
    ]
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(None)


__all__ = [
    "ShapeAndIndexingDictionary",
    "verify_shape_indexing_laws",
]
