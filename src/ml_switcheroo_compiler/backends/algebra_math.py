"""Buffer interop, DType bijection, comparison/logic, and extended math typeclass dictionaries with MCDs."""

from __future__ import annotations

import dataclasses
import math
import typing
from collections.abc import Callable

from ml_switcheroo_ir import Eq, Invalid, NonEmpty, Result, Valid, Validation

from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerDomainError, InvariantViolationFault

TensorT = typing.TypeVar("TensorT")
DTypeT = typing.TypeVar("DTypeT")
DeviceT = typing.TypeVar("DeviceT")


@dataclasses.dataclass(frozen=True)
class BufferInteropDictionary(typing.Generic[TensorT, DTypeT, DeviceT]):
    """Explicit GHC-style method dictionary for tensor metadata, host scalar, and byte-buffer interop."""

    shape_of: Callable[[TensorT], tuple[int, ...]]
    ndim_of: Callable[[TensorT], int]
    dtype_of: Callable[[TensorT], DTypeT]
    device_of: Callable[[TensorT], DeviceT]
    astype_fn: Callable[[TensorT, DTypeT], TensorT]
    to_scalar_fn: Callable[[TensorT], float | int | bool | complex]
    to_bytes_fn: Callable[[TensorT], bytes]
    from_bytes_fn: Callable[[bytes, DTypeT, tuple[int, ...]], TensorT]
    clone_fn: Callable[[TensorT], TensorT]


@dataclasses.dataclass(frozen=True)
class DTypeBijectionDictionary(typing.Generic[DTypeT]):
    """Total fallible bijection between canonical `DType` and backend-native `DTypeT`."""

    to_backend_dtype: Callable[[DType], Result[CompilerDomainError, DTypeT]]
    from_backend_dtype: Callable[[DTypeT], Result[CompilerDomainError, DType]]


@dataclasses.dataclass(frozen=True)
class MinimalComparisonPrimitives(typing.Generic[TensorT]):
    """Minimal Complete Definition (MCD) basis for `ComparisonAndLogicDictionary`."""

    equal_fn: Callable[[TensorT, TensorT], TensorT]
    less_fn: Callable[[TensorT, TensorT], TensorT]
    where_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
    logical_not_fn: Callable[[TensorT], TensorT]
    isnan_fn: Callable[[TensorT], TensorT]
    isinf_fn: Callable[[TensorT], TensorT]
    false_like_fn: Callable[[TensorT], TensorT]
    true_like_fn: Callable[[TensorT], TensorT]
    not_equal_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    less_equal_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    greater_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    greater_equal_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    logical_and_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    logical_or_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    logical_xor_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    isfinite_fn: Callable[[TensorT], TensorT] | None = None


@dataclasses.dataclass(frozen=True)
class ComparisonAndLogicDictionary(typing.Generic[TensorT]):
    """Complete elementwise comparison, ternary selection, Boolean, and IEEE-754 predicate dictionary."""

    equal_fn: Callable[[TensorT, TensorT], TensorT]
    not_equal_fn: Callable[[TensorT, TensorT], TensorT]
    less_fn: Callable[[TensorT, TensorT], TensorT]
    less_equal_fn: Callable[[TensorT, TensorT], TensorT]
    greater_fn: Callable[[TensorT, TensorT], TensorT]
    greater_equal_fn: Callable[[TensorT, TensorT], TensorT]
    where_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
    logical_not_fn: Callable[[TensorT], TensorT]
    logical_and_fn: Callable[[TensorT, TensorT], TensorT]
    logical_or_fn: Callable[[TensorT, TensorT], TensorT]
    logical_xor_fn: Callable[[TensorT, TensorT], TensorT]
    isnan_fn: Callable[[TensorT], TensorT]
    isinf_fn: Callable[[TensorT], TensorT]
    isfinite_fn: Callable[[TensorT], TensorT]


def derive_comparison_dictionary(
    basis: MinimalComparisonPrimitives[TensorT],
) -> ComparisonAndLogicDictionary[TensorT]:
    """Derive a complete `ComparisonAndLogicDictionary[TensorT]` from `MinimalComparisonPrimitives`.

    Args:
        basis (MinimalComparisonPrimitives[TensorT]): Minimal 8-primitive comparison basis plus optional overrides.

    Returns:
        ComparisonAndLogicDictionary[TensorT]: Complete 14-operation comparison and logic dictionary.
    """
    and_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.logical_and_fn
        if basis.logical_and_fn is not None
        else lambda a, b: basis.where_fn(a, b, basis.false_like_fn(a))
    )
    or_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.logical_or_fn
        if basis.logical_or_fn is not None
        else lambda a, b: basis.where_fn(a, basis.true_like_fn(a), b)
    )
    ne_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.not_equal_fn
        if basis.not_equal_fn is not None
        else lambda a, b: basis.logical_not_fn(basis.equal_fn(a, b))
    )
    le_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.less_equal_fn
        if basis.less_equal_fn is not None
        else lambda a, b: or_impl(basis.less_fn(a, b), basis.equal_fn(a, b))
    )
    gt_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.greater_fn if basis.greater_fn is not None else lambda a, b: basis.less_fn(b, a)
    )
    ge_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.greater_equal_fn if basis.greater_equal_fn is not None else lambda a, b: le_impl(b, a)
    )
    xor_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.logical_xor_fn
        if basis.logical_xor_fn is not None
        else lambda a, b: and_impl(or_impl(a, b), basis.logical_not_fn(and_impl(a, b)))
    )
    finite_impl: Callable[[TensorT], TensorT] = (
        basis.isfinite_fn
        if basis.isfinite_fn is not None
        else lambda x: basis.logical_not_fn(or_impl(basis.isnan_fn(x), basis.isinf_fn(x)))
    )
    return ComparisonAndLogicDictionary(
        equal_fn=basis.equal_fn,
        not_equal_fn=ne_impl,
        less_fn=basis.less_fn,
        less_equal_fn=le_impl,
        greater_fn=gt_impl,
        greater_equal_fn=ge_impl,
        where_fn=basis.where_fn,
        logical_not_fn=basis.logical_not_fn,
        logical_and_fn=and_impl,
        logical_or_fn=or_impl,
        logical_xor_fn=xor_impl,
        isnan_fn=basis.isnan_fn,
        isinf_fn=basis.isinf_fn,
        isfinite_fn=finite_impl,
    )


@dataclasses.dataclass(frozen=True)
class MinimalExtendedMathPrimitives(typing.Generic[TensorT]):
    """Minimal Complete Definition (MCD) basis for `ExtendedMathDictionary[TensorT]`."""

    core: CoreEagerTypeclass[TensorT]
    power_fn: Callable[[TensorT, TensorT], TensorT]
    atan2_fn: Callable[[TensorT, TensorT], TensorT]
    floor_fn: Callable[[TensorT], TensorT]
    ceil_fn: Callable[[TensorT], TensorT]
    sign_fn: Callable[[TensorT], TensorT]
    erf_fn: Callable[[TensorT], TensorT]
    where_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
    less_fn: Callable[[TensorT, TensorT], TensorT]
    cbrt_fn: Callable[[TensorT], TensorT] | None = None
    deg2rad_fn: Callable[[TensorT], TensorT] | None = None
    rad2deg_fn: Callable[[TensorT], TensorT] | None = None
    fix_fn: Callable[[TensorT], TensorT] | None = None
    hypot_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    expm1_fn: Callable[[TensorT], TensorT] | None = None
    log1p_fn: Callable[[TensorT], TensorT] | None = None
    sinh_fn: Callable[[TensorT], TensorT] | None = None
    cosh_fn: Callable[[TensorT], TensorT] | None = None
    rsqrt_fn: Callable[[TensorT], TensorT] | None = None
    maximum_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    minimum_fn: Callable[[TensorT, TensorT], TensorT] | None = None
    clip_fn: Callable[[TensorT, TensorT, TensorT], TensorT] | None = None


@dataclasses.dataclass(frozen=True)
class ExtendedMathDictionary(typing.Generic[TensorT]):
    """Complete extended transcendental, rounding, clamping, and special-function dictionary."""

    power_fn: Callable[[TensorT, TensorT], TensorT]
    atan2_fn: Callable[[TensorT, TensorT], TensorT]
    floor_fn: Callable[[TensorT], TensorT]
    ceil_fn: Callable[[TensorT], TensorT]
    sign_fn: Callable[[TensorT], TensorT]
    erf_fn: Callable[[TensorT], TensorT]
    cbrt_fn: Callable[[TensorT], TensorT]
    deg2rad_fn: Callable[[TensorT], TensorT]
    rad2deg_fn: Callable[[TensorT], TensorT]
    fix_fn: Callable[[TensorT], TensorT]
    hypot_fn: Callable[[TensorT, TensorT], TensorT]
    expm1_fn: Callable[[TensorT], TensorT]
    log1p_fn: Callable[[TensorT], TensorT]
    sinh_fn: Callable[[TensorT], TensorT]
    cosh_fn: Callable[[TensorT], TensorT]
    rsqrt_fn: Callable[[TensorT], TensorT]
    maximum_fn: Callable[[TensorT, TensorT], TensorT]
    minimum_fn: Callable[[TensorT, TensorT], TensorT]
    clip_fn: Callable[[TensorT, TensorT, TensorT], TensorT]


def derive_extended_math_dictionary(
    basis: MinimalExtendedMathPrimitives[TensorT],
) -> ExtendedMathDictionary[TensorT]:
    """Derive a complete `ExtendedMathDictionary[TensorT]` from `MinimalExtendedMathPrimitives`.

    Args:
        basis (MinimalExtendedMathPrimitives[TensorT]): Minimal math basis plus optional native fast-paths.

    Returns:
        ExtendedMathDictionary[TensorT]: Complete 19-operation extended math dictionary.
    """
    c = basis.core
    max_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.maximum_fn if basis.maximum_fn is not None else lambda a, b: basis.where_fn(basis.less_fn(a, b), b, a)
    )
    min_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.minimum_fn if basis.minimum_fn is not None else lambda a, b: basis.where_fn(basis.less_fn(a, b), a, b)
    )
    cbrt_impl: Callable[[TensorT], TensorT] = (
        basis.cbrt_fn
        if basis.cbrt_fn is not None
        else lambda x: c.multiply(basis.sign_fn(x), basis.power_fn(c.abs(x), c.array(1.0 / 3.0, None)))
    )
    d2r_impl: Callable[[TensorT], TensorT] = (
        basis.deg2rad_fn if basis.deg2rad_fn is not None else lambda x: c.multiply(x, c.array(math.pi / 180.0, None))
    )
    r2d_impl: Callable[[TensorT], TensorT] = (
        basis.rad2deg_fn if basis.rad2deg_fn is not None else lambda x: c.multiply(x, c.array(180.0 / math.pi, None))
    )
    fix_impl: Callable[[TensorT], TensorT] = (
        basis.fix_fn
        if basis.fix_fn is not None
        else lambda x: basis.where_fn(basis.less_fn(x, c.array(0.0, None)), basis.ceil_fn(x), basis.floor_fn(x))
    )
    hypot_impl: Callable[[TensorT, TensorT], TensorT] = (
        basis.hypot_fn if basis.hypot_fn is not None else lambda a, b: c.sqrt(c.add(c.multiply(a, a), c.multiply(b, b)))
    )
    expm1_impl: Callable[[TensorT], TensorT] = (
        basis.expm1_fn if basis.expm1_fn is not None else lambda x: c.subtract(c.exp(x), c.array(1.0, None))
    )
    log1p_impl: Callable[[TensorT], TensorT] = (
        basis.log1p_fn if basis.log1p_fn is not None else lambda x: c.log(c.add(x, c.array(1.0, None)))
    )
    sinh_impl: Callable[[TensorT], TensorT] = (
        basis.sinh_fn
        if basis.sinh_fn is not None
        else lambda x: c.multiply(
            c.array(0.5, None),
            c.subtract(c.exp(x), c.exp(c.multiply(x, c.array(-1.0, None)))),
        )
    )
    cosh_impl: Callable[[TensorT], TensorT] = (
        basis.cosh_fn
        if basis.cosh_fn is not None
        else lambda x: c.multiply(
            c.array(0.5, None),
            c.add(c.exp(x), c.exp(c.multiply(x, c.array(-1.0, None)))),
        )
    )
    rsqrt_impl: Callable[[TensorT], TensorT] = (
        basis.rsqrt_fn if basis.rsqrt_fn is not None else lambda x: c.divide(c.array(1.0, None), c.sqrt(x))
    )
    clip_impl: Callable[[TensorT, TensorT, TensorT], TensorT] = (
        basis.clip_fn if basis.clip_fn is not None else lambda x, lo, hi: min_impl(max_impl(x, lo), hi)
    )
    return ExtendedMathDictionary(
        power_fn=basis.power_fn,
        atan2_fn=basis.atan2_fn,
        floor_fn=basis.floor_fn,
        ceil_fn=basis.ceil_fn,
        sign_fn=basis.sign_fn,
        erf_fn=basis.erf_fn,
        cbrt_fn=cbrt_impl,
        deg2rad_fn=d2r_impl,
        rad2deg_fn=r2d_impl,
        fix_fn=fix_impl,
        hypot_fn=hypot_impl,
        expm1_fn=expm1_impl,
        log1p_fn=log1p_impl,
        sinh_fn=sinh_impl,
        cosh_fn=cosh_impl,
        rsqrt_fn=rsqrt_impl,
        maximum_fn=max_impl,
        minimum_fn=min_impl,
        clip_fn=clip_impl,
    )


def verify_extended_math_laws(
    core: CoreEagerTypeclass[TensorT],
    ext: ExtendedMathDictionary[TensorT],
    approx_eq: Eq[TensorT],
    label: str = "ExtendedMath",
) -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify hyperbolic, angular, cube-root, and clamping identities on `ext`.

    Args:
        core (CoreEagerTypeclass[TensorT]): Core ring and transcendental dictionary.
        ext (ExtendedMathDictionary[TensorT]): Extended math dictionary under test.
        approx_eq (Eq[TensorT]): Approximate numerical equality witness over `TensorT`.
        label (str): Diagnostic subsystem identifier.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]:
            `Valid(None)` when all laws hold, else `Invalid(NonEmpty)` fault batch.
    """
    x = core.array([0.5, -0.5, 1.25, 2.0], None)
    pos = core.array([0.25, 1.0, 4.0, 9.0], None)
    ones = core.ones((4,), None)
    three = core.array([3.0, 3.0, 3.0, 3.0], None)
    four = core.array([4.0, 4.0, 4.0, 4.0], None)
    five = core.array([5.0, 5.0, 5.0, 5.0], None)

    cr = ext.cbrt_fn(x)
    ch = ext.cosh_fn(x)
    sh = ext.sinh_fn(x)
    lo_bound = core.array(-0.2, None)
    clipped_once = ext.clip_fn(x, lo_bound, ones)
    obligations: tuple[tuple[str, TensorT, TensorT], ...] = (
        ("deg_rad_roundtrip", ext.rad2deg_fn(ext.deg2rad_fn(x)), x),
        ("cbrt_cube_inverse", core.multiply(cr, core.multiply(cr, cr)), x),
        ("hyperbolic_identity", core.subtract(core.multiply(ch, ch), core.multiply(sh, sh)), ones),
        ("hypot_3_4_5", ext.hypot_fn(three, four), five),
        ("log1p_expm1_inverse", ext.log1p_fn(ext.expm1_fn(x)), x),
        ("rsqrt_square_inverse", core.divide(ones, core.multiply(ext.rsqrt_fn(pos), ext.rsqrt_fn(pos))), pos),
        ("clip_idempotence", ext.clip_fn(clipped_once, lo_bound, ones), clipped_once),
    )
    faults: list[CompilerDomainError] = [
        InvariantViolationFault(
            subsystem=label,
            invariant=law_name,
            context=f"{label}: failed algebraic identity '{law_name}'",
        )
        for law_name, lhs, rhs in obligations
        if not approx_eq.eq(lhs, rhs)
    ]
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(None)


__all__ = [
    "BufferInteropDictionary",
    "ComparisonAndLogicDictionary",
    "DTypeBijectionDictionary",
    "ExtendedMathDictionary",
    "MinimalComparisonPrimitives",
    "MinimalExtendedMathPrimitives",
    "derive_comparison_dictionary",
    "derive_extended_math_dictionary",
    "verify_extended_math_laws",
]
