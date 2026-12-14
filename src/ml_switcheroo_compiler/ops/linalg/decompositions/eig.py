"""Operations and utilities for `ml_switcheroo_compiler.ops.linalg.decompositions.eig`."""

from __future__ import annotations

import typing

from ml_switcheroo_compiler.backends.registry import unpack_pair
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import OpValue, extract_device, extract_shape
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op
from ml_switcheroo_compiler.ops.linalg.utils import (
    _emit_linalg_node,
    _extract_linalg_dtype,
    _extract_linalg_shape,
)

if typing.TYPE_CHECKING:
    pass


@register_op("Eig")
class Eig(OpDef):
    """Eig Operation Definition."""

    def infer_shape(
        self, *args: OpValue, **kwargs: OpValue
    ) -> tuple[tuple[int, ...], tuple[int, ...]] | tuple[int, ...]:
        """Infer eigenvalues and eigenvectors output shapes.

        Args:
            *args (OpValue): Input tensor or shape arguments.
            **kwargs (OpValue): Optional keyword arguments.

        Returns:
            tuple: Tuple of (eigenvalues_shape (..., N), eigenvectors_shape (..., N, N)).
        """
        inp = args[0] if args else kwargs.get("input")
        if inp is None:
            return ()
        shape = _extract_linalg_shape(inp)
        val_shape = shape[:-1] if len(shape) >= 1 else ()
        return (val_shape, shape)


@register_op("Eigh")
class Eigh(OpDef):
    """Eigh Operation Definition."""

    def infer_shape(
        self, *args: OpValue, **kwargs: OpValue
    ) -> tuple[tuple[int, ...], tuple[int, ...]] | tuple[int, ...]:
        """Infer Hermitian/symmetric eigenvalues and eigenvectors output shapes.

        Args:
            *args (OpValue): Input tensor or shape arguments.
            **kwargs (OpValue): Optional keyword arguments.

        Returns:
            tuple: Tuple of (eigenvalues_shape (..., N), eigenvectors_shape (..., N, N)).
        """
        inp = args[0] if args else kwargs.get("input")
        if inp is None:
            return ()
        shape = _extract_linalg_shape(inp)
        val_shape = shape[:-1] if len(shape) >= 1 else ()
        return (val_shape, shape)


@register_op("Eigvalsh")
class Eigvalsh(OpDef):
    """Eigvalsh Operation Definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> tuple[int, ...]:
        """Infer Hermitian/symmetric eigenvalues output shape (..., N).

        Args:
            *args (OpValue): Input tensor or shape arguments.
            **kwargs (OpValue): Optional keyword arguments.

        Returns:
            tuple[int, ...]: Eigenvalues output shape (..., N).
        """
        inp = args[0] if args else kwargs.get("input")
        if inp is None:
            return ()
        shape = _extract_linalg_shape(inp)
        return shape[:-1] if len(shape) >= 1 else ()


def eigh(input: Tensor, UPLO: str = "L") -> OpValue:
    """Compute the eigenvalues and eigenvectors of a complex Hermitian or real symmetric.

    Args:
        input (Tensor): Input `input` argument (input).
        UPLO (str): Input `UPLO` argument (UPLO).

    Returns:
        tuple: Computed `tuple` output.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        w, v = unpack_pair(
            execute_eager_backend_op(
                backend, "Eigh", (input.data if describe_type_name(input) == "Tensor" else input), UPLO=UPLO
            )
        )
        return (
            Tensor(w, TensorConfig(extract_shape(w), _extract_linalg_dtype(input, None), extract_device(input, None))),
            Tensor(v, TensorConfig(extract_shape(v), _extract_linalg_dtype(input, None), extract_device(input, None))),
        )
    return _emit_linalg_node(
        "Eigh", [input], {"UPLO": UPLO}, [input.shape[:-1], input.shape], [_extract_linalg_dtype(input, None)] * 2
    )


def eigvalsh(input: Tensor, UPLO: str = "L") -> OpValue:
    """Compute the eigenvalues of a complex Hermitian or real symmetric matrix.

    Args:
        input (Tensor): Input `input` argument (input).
        UPLO (str): Input `UPLO` argument (UPLO).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "Eigvalsh", (input.data if describe_type_name(input) == "Tensor" else input), UPLO=UPLO
        )
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), _extract_linalg_dtype(input, None), extract_device(input, None)),
        )
    return _emit_linalg_node(
        "Eigvalsh", [input], {"UPLO": UPLO}, [input.shape[:-1]], [_extract_linalg_dtype(input, None)]
    )


@register_op("Eigvals")
class Eigvals(OpDef):
    """Eigvals Operation Definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> tuple[int, ...]:
        """Infer eigenvalues output shape (..., N).

        Args:
            *args (OpValue): Input tensor or shape arguments.
            **kwargs (OpValue): Optional keyword arguments.

        Returns:
            tuple[int, ...]: Eigenvalues output shape (..., N).
        """
        inp = args[0] if args else kwargs.get("input")
        if inp is None:
            return ()
        shape = _extract_linalg_shape(inp)
        return shape[:-1] if len(shape) >= 1 else ()


def eigvals(input: Tensor) -> OpValue:
    """Compute the eigenvalues of a general matrix.

    Args:
        input (Tensor): Input `input` argument (input).

    Returns:
        Tensor: Computed `Tensor` output.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        data = execute_eager_backend_op(
            backend, "Eigvals", (input.data if describe_type_name(input) == "Tensor" else input)
        )
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), _extract_linalg_dtype(input, None), extract_device(input, None)),
        )
    return _emit_linalg_node("Eigvals", [input], {}, [input.shape[:-1]], [_extract_linalg_dtype(input, None)])


def eig(input: Tensor) -> OpValue:
    """Compute the eigenvalues and eigenvectors of a square matrix.

    Args:
        input (Tensor): Input `input` argument (input).

    Returns:
        tuple: Computed `tuple` output.
    """
    if config.eager_mode:
        from ml_switcheroo_compiler.backends.registry import get_active_backend

        backend = get_active_backend()
        w, v = unpack_pair(
            execute_eager_backend_op(backend, "Eig", (input.data if describe_type_name(input) == "Tensor" else input))
        )
        return (
            Tensor(w, TensorConfig(extract_shape(w), _extract_linalg_dtype(input, None), extract_device(input, None))),
            Tensor(v, TensorConfig(extract_shape(v), _extract_linalg_dtype(input, None), extract_device(input, None))),
        )
    return _emit_linalg_node(
        "Eig", [input], {}, [input.shape[:-1], input.shape], [_extract_linalg_dtype(input, None)] * 2
    )
