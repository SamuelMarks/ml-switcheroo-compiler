"""Operations and utilities for `ml_switcheroo_compiler.ops.linalg.decompositions.lu`."""

from __future__ import annotations

import typing

from ml_switcheroo_compiler.backends.registry import (
    unpack_pair,
    unpack_triple,
)
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.shape import OpValue, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.linalg.utils import _emit_linalg_node, _extract_linalg_shape

if typing.TYPE_CHECKING:
    pass


@register_op("Lu")
class Lu(OpDef):
    """Full PLU matrix decomposition operator definition."""

    def infer_shape(
        self,
        *args: OpValue,
        **kwargs: OpValue,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | tuple[int, ...]:
        """Infer `(P_shape, L_shape, U_shape)` factor shapes for PLU decomposition.

        Args:
            *args (OpValue): Input matrix `A` argument.
            **kwargs (OpValue): Optional keyword arguments (`a`, `input`).

        Returns:
            tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | tuple[int, ...]: Factor shape triple or `()`.
        """
        inp = args[0] if args else kwargs.get("a", kwargs.get("input"))
        if inp is None:
            return ()
        shape = _extract_linalg_shape(inp)
        if len(shape) < 2:
            return (shape, shape, shape)
        m, n = shape[-2], shape[-1]
        k = min(m, n)
        p_shape = shape[:-2] + (m, m)
        l_shape = shape[:-2] + (m, k)
        u_shape = shape[:-2] + (k, n)
        return (p_shape, l_shape, u_shape)


def lu(a: Tensor) -> OpValue:
    """Compute the PLU decomposition of matrix `a`.

    Args:
        a (Tensor): Input matrix tensor.

    Returns:
        OpValue: Tuple of `(P, L, U)` factor tensors.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        p, l_mat, u = unpack_triple(execute_eager_backend_op(backend, "Lu", a.data))
        return (
            Tensor(p, TensorConfig(extract_shape(p), a.dtype, a.device)),
            Tensor(l_mat, TensorConfig(extract_shape(l_mat), a.dtype, a.device)),
            Tensor(u, TensorConfig(extract_shape(u), a.dtype, a.device)),
        )
    return _emit_linalg_node("Lu", [a], {}, [a.shape, a.shape, a.shape], [a.dtype] * 3)


@register_op("LuFactor")
class LuFactor(OpDef):
    """LuFactor Operation Definition."""

    def infer_shape(
        self,
        *args: Tensor | tuple[int, ...] | list[int] | None,
        **kwargs: Tensor | tuple[int, ...] | list[int] | str | int | float | None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]] | tuple[int, ...]:
        """Infer LU factorization output shapes (LU, pivots).

        Args:
            *args (Tensor | tuple[int, ...] | list[int] | None): Positional args representing input tensor.
            **kwargs (Tensor | tuple[int, ...] | list[int] | str | int | float | None): Keyword args representing
                input tensor.

        Returns:
            tuple[tuple[int, ...], tuple[int, ...]] | tuple[int, ...]: Tuple of (lu_shape (..., M, N), pivots_shape
                (..., min(M, N))).
        """
        inp = args[0] if args else kwargs.get("a", kwargs.get("input"))
        if inp is None:
            return ()
        shape = _extract_linalg_shape(inp)
        if len(shape) < 2:
            return (shape, shape)
        m, n = shape[-2], shape[-1]
        piv_shape = shape[:-2] + (min(m, n),)
        return (shape, piv_shape)


@register_op("LuPivotsToPermutation")
class LuPivotsToPermutation(OpDef):
    """LuPivotsToPermutation Operation Definition."""

    def infer_shape(
        self,
        *args: Tensor | tuple[int, ...] | list[int] | None,
        **kwargs: int,
    ) -> tuple[int, ...]:
        """Infer shape.

        Args:
            *args (Tensor | tuple[int, ...] | list[int] | None): Positional args representing input pivots.
            **kwargs (int): Keyword args including permutation_size.

        Returns:
            tuple[int, ...]: Inferred output permutation shape.
        """
        if not args or args[0] is None:
            return ()
        shape = _extract_linalg_shape(args[0])
        return shape[:-1] + (kwargs.get("permutation_size", 0),)


def lu_factor(a: Tensor) -> tuple[Tensor, Tensor]:
    """Compute pivoted LU decomposition of a matrix for use in `lu_solve`.

    Args:
        a (Tensor): Input tensor matrix.

    Returns:
        tuple[Tensor, Tensor]: Tuple containing LU factored tensor and pivot indices tensor.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        lu, piv = unpack_pair(execute_eager_backend_op(backend, "LuFactor", a.data))
        piv_dtype = a.dtype
        return (
            Tensor(lu, TensorConfig(extract_shape(lu), a.dtype, a.device)),
            Tensor(piv, TensorConfig(extract_shape(piv), piv_dtype, a.device)),
        )

    piv_shape = a.shape[:-1]
    res = _emit_linalg_node("LuFactor", [a], {}, [a.shape, piv_shape], [a.dtype, a.dtype])
    if isinstance(res, tuple):
        return (res[0], res[1])
    return (res, res)


def lu_pivots_to_permutation(pivots: Tensor, permutation_size: int) -> Tensor:
    """Convert LU pivots to a permutation matrix or array.

    Args:
        pivots (Tensor): The pivots tensor.
        permutation_size (int): Size of the resulting permutation dimension.

    Returns:
        Tensor: Transformed permutation tensor.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "LuPivotsToPermutation", pivots.data, permutation_size)
        return Tensor(data, TensorConfig(extract_shape(data), pivots.dtype, pivots.device))
    out_shape = pivots.shape[:-1] + (permutation_size,)
    res = _emit_linalg_node(
        "LuPivotsToPermutation",
        [pivots],
        {"permutation_size": permutation_size},
        [out_shape],
        [pivots.dtype],
    )
    if isinstance(res, tuple):
        return res[0]
    return res
