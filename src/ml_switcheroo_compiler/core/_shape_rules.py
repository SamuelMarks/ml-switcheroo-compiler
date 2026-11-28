"""Thin eager-runtime shape broadcasting and matmul adapters over ``ml_switcheroo_ir.shapes``."""

from __future__ import annotations

import typing

from ml_switcheroo_ir import DimensionType, Ok, is_non_bool_int
from ml_switcheroo_ir.shapes import broadcast_dimension_result, broadcast_shapes_result, matmul_shape_result

from ml_switcheroo_compiler.core._shape_protocols import ShapeDim

_DYNAMIC_SENTINELS = ("?", -1, None)


def _to_shape_dim(dim: DimensionType) -> ShapeDim:
    """Narrow a Tier-1 ``DimensionType`` into a Layer-2 ``ShapeDim`` value.

    Args:
        dim (DimensionType): Concrete or symbolic Tier-1 dimension.

    Returns:
        ShapeDim: ``int``, ``str``, ``SymNode``, or ``SymInt``.
    """
    if is_non_bool_int(dim):
        return int(dim)
    from ml_switcheroo_compiler.ir.shape_system import SymInt, SymNode

    if isinstance(dim, (SymNode, SymInt)):
        return dim
    return str(dim)


def _is_concrete_positive_tuple(shape: tuple[ShapeDim, ...]) -> typing.TypeGuard[tuple[int, ...]]:
    """Return ``True`` when every entry in ``shape`` is a positive non-bool integer.

    Args:
        shape (tuple[ShapeDim, ...]): Candidate runtime shape tuple.

    Returns:
        bool: ``True`` if all dimensions are ``>= 1`` integers.
    """
    return all(is_non_bool_int(d) and d >= 1 for d in shape)


@typing.overload
def _broadcast_dim(
    d1: int,
    d2: int,
    shape1: tuple[int, ...],
    shape2: tuple[int, ...],
) -> int: ...


@typing.overload
def _broadcast_dim(
    d1: ShapeDim,
    d2: ShapeDim,
    shape1: tuple[ShapeDim, ...],
    shape2: tuple[ShapeDim, ...],
) -> ShapeDim: ...


def _broadcast_dim(
    d1: ShapeDim,
    d2: ShapeDim,
    shape1: tuple[ShapeDim, ...],
    shape2: tuple[ShapeDim, ...],
) -> ShapeDim:
    """Broadcast a single dimension delegating concrete/symbolic algebra to ``ml_switcheroo_ir.shapes``.

    Args:
        d1 (ShapeDim): Dimension size from first shape.
        d2 (ShapeDim): Dimension size from second shape.
        shape1 (tuple[ShapeDim, ...]): First complete shape tuple.
        shape2 (tuple[ShapeDim, ...]): Second complete shape tuple.

    Returns:
        ShapeDim: Resulting broadcasted dimension.

    Raises:
        ShapeMismatchError: If the two dimensions cannot broadcast together.
    """
    if d1 is not None and d2 is not None and d1 not in ("?", -1) and d2 not in ("?", -1):
        tier1_res = broadcast_dimension_result(d1, d2)
        if isinstance(tier1_res, Ok):
            return _to_shape_dim(tier1_res.value)
    if d1 == d2:
        return d1
    if d1 in (1, *_DYNAMIC_SENTINELS):
        return d2
    if d2 in (1, *_DYNAMIC_SENTINELS):
        return d1
    from ml_switcheroo_compiler.core.errors import ShapeMismatchError

    raise ShapeMismatchError(f"Shapes {shape1} and {shape2} are incompatible at dimension {d1} vs {d2}.")


@typing.overload
def broadcast_shapes(
    shape1: tuple[int, ...],
    shape2: tuple[int, ...],
) -> tuple[int, ...]: ...


@typing.overload
def broadcast_shapes(
    shape1: tuple[ShapeDim, ...],
    shape2: tuple[ShapeDim, ...],
) -> tuple[ShapeDim, ...]: ...


def broadcast_shapes(
    shape1: tuple[ShapeDim, ...],
    shape2: tuple[ShapeDim, ...],
) -> tuple[ShapeDim, ...]:
    """Calculate the broadcasted shape of two tuples via ``ml_switcheroo_ir.shapes`` with dynamic wildcards.

    Args:
        shape1 (tuple[ShapeDim, ...]): First operand shape tuple.
        shape2 (tuple[ShapeDim, ...]): Second operand shape tuple.

    Returns:
        tuple[ShapeDim, ...]: Unified broadcasted shape tuple.
    """
    if _is_concrete_positive_tuple(shape1) and _is_concrete_positive_tuple(shape2):
        tier1 = broadcast_shapes_result(shape1, shape2)
        if isinstance(tier1, Ok):
            return tuple(_to_shape_dim(d) for d in tier1.value)
    ndim: int = max(len(shape1), len(shape2))
    shape1_pad: tuple[ShapeDim, ...] = (1,) * (ndim - len(shape1)) + tuple(shape1)
    shape2_pad: tuple[ShapeDim, ...] = (1,) * (ndim - len(shape2)) + tuple(shape2)
    return tuple(_broadcast_dim(d1, d2, shape1, shape2) for d1, d2 in zip(shape1_pad, shape2_pad))


@typing.overload
def _validate_strict_2d_matmul(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
) -> tuple[int, ...]: ...


@typing.overload
def _validate_strict_2d_matmul(
    shape_a: tuple[ShapeDim, ...],
    shape_b: tuple[ShapeDim, ...],
) -> tuple[ShapeDim, ...]: ...


def _validate_strict_2d_matmul(
    shape_a: tuple[ShapeDim, ...],
    shape_b: tuple[ShapeDim, ...],
) -> tuple[ShapeDim, ...]:
    """Validate strict 2-D matrix multiplication dimensions via ``ml_switcheroo_ir.shapes``.

    Args:
        shape_a (tuple[ShapeDim, ...]): Left-hand operand shape.
        shape_b (tuple[ShapeDim, ...]): Right-hand operand shape.

    Returns:
        tuple[ShapeDim, ...]: Resulting output 2-D shape.

    Raises:
        ShapeMismatchError: If operand ranks are not 2 or contracting dims mismatch.
    """
    from ml_switcheroo_compiler.core.errors import ShapeMismatchError

    if len(shape_a) != 2 or len(shape_b) != 2:
        raise ShapeMismatchError(f"Strict 2-D matrix multiplication requires 2-D tensors, got {shape_a} and {shape_b}.")
    if _is_concrete_positive_tuple(shape_a) and _is_concrete_positive_tuple(shape_b):
        tier1 = matmul_shape_result(shape_a, shape_b)
        if isinstance(tier1, Ok):
            return tuple(_to_shape_dim(d) for d in tier1.value)
    if shape_a[1] != shape_b[0] and shape_a[1] not in ("?", -1) and shape_b[0] not in ("?", -1):
        raise ShapeMismatchError(f"Incompatible contracting dimensions for matrix multiply: {shape_a} and {shape_b}.")
    return (shape_a[0], shape_b[1])


@typing.overload
def _validate_vector_or_batched_matmul(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
) -> tuple[int, ...]: ...


@typing.overload
def _validate_vector_or_batched_matmul(
    shape_a: tuple[ShapeDim, ...],
    shape_b: tuple[ShapeDim, ...],
) -> tuple[ShapeDim, ...]: ...


def _validate_vector_or_batched_matmul(
    shape_a: tuple[ShapeDim, ...],
    shape_b: tuple[ShapeDim, ...],
) -> tuple[ShapeDim, ...]:
    """Validate 1-D vector products and batched matrix multiplication shapes via ``ml_switcheroo_ir.shapes``.

    Args:
        shape_a (tuple[ShapeDim, ...]): Left-hand operand shape.
        shape_b (tuple[ShapeDim, ...]): Right-hand operand shape.

    Returns:
        tuple[ShapeDim, ...]: Resulting output tensor shape.

    Raises:
        ShapeMismatchError: If contracting dimensions or ranks mismatch.
    """
    from ml_switcheroo_compiler.core.errors import ShapeMismatchError

    if (
        _is_concrete_positive_tuple(shape_a)
        and _is_concrete_positive_tuple(shape_b)
        and len(shape_a) >= 2
        and len(shape_b) >= 2
    ):
        tier1 = matmul_shape_result(shape_a, shape_b)
        if isinstance(tier1, Ok):
            return tuple(_to_shape_dim(d) for d in tier1.value)

    if len(shape_a) == 1 and len(shape_b) == 1:
        if shape_a[0] != shape_b[0] and shape_a[0] not in ("?", -1) and shape_b[0] not in ("?", -1):
            raise ShapeMismatchError(f"Incompatible 1-D dot product dimensions: {shape_a[0]} and {shape_b[0]}.")
        return ()

    if len(shape_a) == 1:
        if shape_a[0] != shape_b[-2] and shape_a[0] not in ("?", -1) and shape_b[-2] not in ("?", -1):
            raise ShapeMismatchError(
                f"Incompatible contracting dimensions for vector-matrix multiply: {shape_a[0]} and {shape_b[-2]}."
            )
        return shape_b[:-2] + (shape_b[-1],)

    if len(shape_b) == 1:
        if shape_a[-1] != shape_b[0] and shape_a[-1] not in ("?", -1) and shape_b[0] not in ("?", -1):
            raise ShapeMismatchError(
                f"Incompatible contracting dimensions for matrix-vector multiply: {shape_a[-1]} and {shape_b[0]}."
            )
        return shape_a[:-1]

    k_a = shape_a[-1]
    k_b = shape_b[-2]
    if k_a != k_b and k_a not in ("?", -1) and k_b not in ("?", -1):
        raise ShapeMismatchError(f"Incompatible contracting dimensions for batched matrix multiply: {k_a} and {k_b}.")

    batch_out = broadcast_shapes(shape_a[:-2], shape_b[:-2])
    return batch_out + (shape_a[-2], shape_b[-1])


@typing.overload
def validate_matrix_multiply_shapes(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
    strict_2d: bool = False,
) -> tuple[int, ...]: ...


@typing.overload
def validate_matrix_multiply_shapes(
    shape_a: tuple[ShapeDim, ...],
    shape_b: tuple[ShapeDim, ...],
    strict_2d: bool = False,
) -> tuple[ShapeDim, ...]: ...


def validate_matrix_multiply_shapes(
    shape_a: tuple[ShapeDim, ...],
    shape_b: tuple[ShapeDim, ...],
    strict_2d: bool = False,
) -> tuple[ShapeDim, ...]:
    """Validate matrix multiplication dimensions and compute the resulting output shape.

    Args:
        shape_a (tuple[ShapeDim, ...]): Left-hand operand shape.
        shape_b (tuple[ShapeDim, ...]): Right-hand operand shape.
        strict_2d (bool): If True, require strictly 2-D matrix operands. Defaults to False.

    Returns:
        tuple[ShapeDim, ...]: Resulting output tensor shape after matrix multiplication.

    Raises:
        ShapeMismatchError: If contracting dimensions do not match or operands violate rank rules.
    """
    from ml_switcheroo_compiler.core.errors import ShapeMismatchError

    if len(shape_a) == 0 or len(shape_b) == 0:
        raise ShapeMismatchError("Matrix multiplication requires at least 1-D tensors.")
    if strict_2d:
        return _validate_strict_2d_matmul(shape_a, shape_b)
    return _validate_vector_or_batched_matmul(shape_a, shape_b)
