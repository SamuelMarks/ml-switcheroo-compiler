"""Zero-NumPy Tensor element extraction, finiteness checks, and quantitative equivalence witnesses."""

from __future__ import annotations

import math
import typing
from collections.abc import Sequence

from ml_switcheroo_ir import AttributeValue, Err, Ok, Result, is_non_bool_int

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.contracts._verification_fixtures import _nest_flat_floats
from ml_switcheroo_compiler.contracts._verification_models import EquivalenceVerdict
from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    VerificationError,
    VerificationFailureKind,
    describe_type_name,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue


@typing.runtime_checkable
class _FlatListReaderProto(typing.Protocol):
    """Structural protocol for pure-Python tensor buffers exposing ``.to_flat_list()``."""

    def to_flat_list(self) -> list[int | float]:
        """Return flattened numeric values.

        Returns:
            list[int | float]: Flattened numeric values.
        """
        ...


@typing.runtime_checkable
class _ToListReaderProto(typing.Protocol):
    """Structural protocol for dense array buffers exposing ``.tolist()``."""

    def tolist(self) -> AttributeValue:
        """Return nested Python numeric lists or a scalar.

        Returns:
            AttributeValue: Nested numeric sequence or scalar.
        """
        ...


@typing.runtime_checkable
class _ScalarItemReaderProto(typing.Protocol):
    """Structural protocol for scalar buffers exposing ``.item()``."""

    def item(self) -> int | float | bool | complex | str | bytes:
        """Return scalar value.

        Returns:
            int | float | bool | complex | str | bytes: Scalar value.
        """
        ...


@typing.runtime_checkable
class _ShapeReaderProto(typing.Protocol):
    """Structural protocol for buffers exposing ``.shape``."""

    @property
    def shape(self) -> Sequence[int]:
        """Return concrete shape sequence.

        Returns:
            Sequence[int]: Shape sequence.
        """
        ...


_EquivProbeT = typing.TypeVar("_EquivProbeT")


def _flatten_sequence_or_item(raw: _EquivProbeT) -> list[float]:
    """Flatten a nested sequence or zero-rank ``.item()`` reader into ``float`` values.

    Args:
        raw (_EquivProbeT): Candidate nested sequence or scalar-item reader.

    Returns:
        list[float]: Flattened floating-point elements.
    """
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        acc: list[float] = []
        for elem in raw:
            acc.extend(_flatten_nested_scalars(elem))
        return acc
    if isinstance(raw, _ScalarItemReaderProto):
        item_v = raw.item()
        if isinstance(item_v, (int, float, bool)):
            return [float(item_v)]
    return []


def _flatten_nested_scalars(raw: _EquivProbeT) -> list[float]:
    """Flatten a scalar, array buffer, or nested sequence into row-major ``float`` values.

    Args:
        raw (_EquivProbeT): Candidate tensor payload or nested sequence.

    Returns:
        list[float]: Row-major floating-point elements.
    """
    if isinstance(raw, Tensor):
        return _flatten_nested_scalars(raw.data)
    if isinstance(raw, _FlatListReaderProto):
        return [float(v) for v in raw.to_flat_list()]
    if isinstance(raw, _ToListReaderProto):
        return _flatten_nested_scalars(raw.tolist())
    if isinstance(raw, (int, float, bool)):
        return [float(raw)]
    return _flatten_sequence_or_item(raw)


def _probe_concrete_shape(raw: _EquivProbeT) -> tuple[int, ...] | None:
    """Probe concrete integer ``.shape`` on ``raw`` when structurally available.

    Args:
        raw (_EquivProbeT): Candidate array buffer.

    Returns:
        tuple[int, ...] | None: Concrete integer shape tuple or ``None``.
    """
    if isinstance(raw, _ShapeReaderProto):
        raw_sh = raw.shape
        if isinstance(raw_sh, (list, tuple)) and all(is_non_bool_int(d) for d in raw_sh):
            return tuple(int(d) for d in raw_sh if is_non_bool_int(d))
    return None


def extract_tensor_concrete_shape(tensor: Tensor) -> tuple[int, ...]:
    """Extract the concrete integer shape tuple from ``tensor``.

    Args:
        tensor (Tensor): Compiler ``Tensor`` instance.

    Returns:
        tuple[int, ...]: Concrete integer dimensions tuple.
    """
    dims = [int(d) for d in tensor.shape if is_non_bool_int(d)]
    if len(dims) == len(tensor.shape):
        return tuple(dims)
    probed = _probe_concrete_shape(tensor.data)
    return probed if probed is not None else ()


def extract_tensor_floats(tensor: Tensor) -> tuple[float, ...]:
    """Extract row-major ``float`` elements from ``tensor`` without NumPy dependencies.

    Args:
        tensor (Tensor): Compiler ``Tensor`` instance.

    Returns:
        tuple[float, ...]: Flattened row-major floating-point values.
    """
    return tuple(_flatten_nested_scalars(tensor.data))


def are_tensor_values_finite(tensor: Tensor) -> bool:
    """Return ``True`` iff ``tensor`` has at least one element (unless 0-sized) and all values are finite.

    Args:
        tensor (Tensor): Compiler ``Tensor`` instance.

    Returns:
        bool: ``True`` when no ``NaN`` or ``Inf`` values exist in ``tensor``.
    """
    vals = extract_tensor_floats(tensor)
    return all(math.isfinite(v) for v in vals)


def build_float_tensor(
    flat_vals: Sequence[float],
    shape: Sequence[int],
    *,
    dtype: str = "float32",
) -> Tensor:
    """Construct a shaped compiler ``Tensor`` from row-major ``flat_vals`` and concrete ``shape``.

    Args:
        flat_vals (Sequence[float]): Row-major floating-point elements.
        shape (Sequence[int]): Concrete non-negative integer dimensions.
        dtype (str): Target floating-point dtype string (defaults to ``'float32'``).

    Returns:
        Tensor: Materialized compiler ``Tensor``.
    """
    norm_shape = tuple(int(d) for d in shape)
    nested = _nest_flat_floats(flat_vals, norm_shape)
    with EagerExecutionScope(True):
        active_gen = get_active_backend()
        buf = active_gen.array(nested, dtype)
        return Tensor(buf, TensorConfig(shape=norm_shape, dtype=dtype, device="cpu"))


def coerce_interpreter_value_to_tensor(
    raw_val: InterpreterValue,
    expected_shape: tuple[int, ...] | None = None,
    *,
    workload: str = "interpreter",
    target: str = "evaluate_graph",
) -> Result[CompilerDomainError, Tensor]:
    """Convert an ``evaluate_graph`` output value into a shaped compiler ``Tensor``.

    Args:
        raw_val (InterpreterValue): Raw value produced by ``evaluate_graph``.
        expected_shape (tuple[int, ...] | None): Optional expected concrete shape tuple.
        workload (str): Workload identifier for fault reporting.
        target (str): Dialect or backend label for fault reporting.

    Returns:
        Result[CompilerDomainError, Tensor]: ``Ok(Tensor)`` or ``Err(VerificationError)``.
    """
    if isinstance(raw_val, Tensor):
        return Ok(raw_val)
    inferred_shape: tuple[int, ...] | None = expected_shape
    if inferred_shape is None:
        inferred_shape = _probe_concrete_shape(raw_val)
    if inferred_shape is None and isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        inferred_shape = ()

    flat = _flatten_nested_scalars(raw_val)
    if not flat and not (inferred_shape is not None and 0 in inferred_shape):
        return Err(
            VerificationError(
                kind=VerificationFailureKind.INTERPRETER_MISMATCH,
                workload=workload,
                dialect_or_backend=target,
                reason=f"Cannot coerce empty/unsupported interpreter value of type {describe_type_name(raw_val)}.",
            )
        )
    final_shape = inferred_shape if inferred_shape is not None else (len(flat),)
    expected_count = 1
    for dim in final_shape:
        expected_count *= dim
    if len(flat) != expected_count:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SHAPE_RANK_MISMATCH,
                workload=workload,
                dialect_or_backend=target,
                reason=f"Element count {len(flat)} incompatible with expected shape {final_shape}.",
            )
        )
    return Ok(build_float_tensor(flat, final_shape))


def check_tensor_equivalence(
    lhs: Tensor,
    rhs: Tensor,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    failure_kind: VerificationFailureKind = VerificationFailureKind.INTERPRETER_MISMATCH,
    workload: str = "equivalence",
    target: str = "tensor",
) -> Result[CompilerDomainError, EquivalenceVerdict]:
    """Compare ``lhs`` and ``rhs`` elementwise within ``atol + rtol * abs(rhs)`` without NumPy.

    Args:
        lhs (Tensor): Candidate ``Tensor`` under verification.
        rhs (Tensor): Reference ``Tensor``.
        rtol (float): Relative tolerance threshold.
        atol (float): Absolute tolerance threshold.
        failure_kind (VerificationFailureKind): ``VerificationFailureKind`` tag emitted on mismatch.
        workload (str): Workload identifier for fault reporting.
        target (str): Dialect or backend label for fault reporting.

    Returns:
        Result[CompilerDomainError, EquivalenceVerdict]: ``Ok(EquivalenceVerdict)`` or ``Err(VerificationError)``.
    """
    lhs_shape = extract_tensor_concrete_shape(lhs)
    rhs_shape = extract_tensor_concrete_shape(rhs)
    if lhs_shape != rhs_shape:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SHAPE_RANK_MISMATCH,
                workload=workload,
                dialect_or_backend=target,
                reason=f"Shape mismatch: lhs={lhs_shape} vs rhs={rhs_shape}.",
            )
        )

    lhs_vals = extract_tensor_floats(lhs)
    rhs_vals = extract_tensor_floats(rhs)
    if len(lhs_vals) != len(rhs_vals):
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SHAPE_RANK_MISMATCH,
                workload=workload,
                dialect_or_backend=target,
                reason=f"Element count mismatch: lhs={len(lhs_vals)} vs rhs={len(rhs_vals)}.",
            )
        )

    max_abs = 0.0
    max_rel = 0.0
    for idx, (a_val, b_val) in enumerate(zip(lhs_vals, rhs_vals)):
        if not (math.isfinite(a_val) and math.isfinite(b_val)):
            return Err(
                VerificationError(
                    kind=failure_kind,
                    workload=workload,
                    dialect_or_backend=target,
                    reason=f"Non-finite element at flat index {idx}: lhs={a_val}, rhs={b_val}.",
                )
            )
        abs_diff = abs(a_val - b_val)
        rel_diff = abs_diff / max(abs(b_val), 1e-12)
        max_abs = max(max_abs, abs_diff)
        max_rel = max(max_rel, rel_diff)
        if abs_diff > atol + rtol * abs(b_val):
            return Err(
                VerificationError(
                    kind=failure_kind,
                    workload=workload,
                    dialect_or_backend=target,
                    reason=(
                        f"Element {idx} diverged: lhs={a_val:.7g}, rhs={b_val:.7g}, "
                        f"abs_diff={abs_diff:.4g} > tol={atol + rtol * abs(b_val):.4g}."
                    ),
                )
            )

    return Ok(
        EquivalenceVerdict(
            matched=True,
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            rtol=rtol,
            atol=atol,
            compared_elements=len(lhs_vals),
        )
    )


__all__ = [
    "are_tensor_values_finite",
    "build_float_tensor",
    "check_tensor_equivalence",
    "coerce_interpreter_value_to_tensor",
    "extract_tensor_concrete_shape",
    "extract_tensor_floats",
]
