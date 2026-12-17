"""Pure zero-NumPy SplitMix64 / Box-Muller deterministic Tensor and FrozenTensorArchive builders."""

from __future__ import annotations

import math
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.serialization.codecs import FrozenTensorArchive

NestedNumericList = typing.Union["float", int, list["NestedNumericList"]]

_MASK64: int = 0xFFFFFFFFFFFFFFFF


def _splitmix64_step(state: int) -> tuple[int, int]:
    """Advance a 64-bit SplitMix64 PRNG state by one step.

    Args:
        state (int): Current 64-bit unsigned integer state.

    Returns:
        tuple[int, int]: ``(next_state, mixed_u64)`` pair.
    """
    nxt = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = nxt
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    return (nxt, z)


def _u64_to_open_unit_float(u64: int) -> float:
    """Project a 64-bit unsigned integer uniformly onto the open interval ``(0.0, 1.0)``.

    Args:
        u64 (int): 64-bit unsigned integer sample.

    Returns:
        float: Floating-point sample strictly inside ``(0.0, 1.0)``.
    """
    mantissa = (u64 >> 11) + 1
    return float(mantissa) / float((1 << 53) + 2)


def _derive_named_subseed(seed: int, key: str) -> int:
    """Derive a deterministic 64-bit sub-seed from ``(seed, key)`` via FNV-1a + SplitMix64.

    Args:
        seed (int): Base integer random seed.
        key (str): Parameter or fixture tensor identifier.

    Returns:
        int: Deterministic 64-bit unsigned integer sub-seed.
    """
    acc = (0xCBF29CE484222325 ^ (seed & _MASK64)) & _MASK64
    for byte_val in key.encode("utf-8"):
        acc = ((acc ^ byte_val) * 0x100000001B3) & _MASK64
    _, mixed = _splitmix64_step(acc)
    return mixed


def _shape_element_count(shape: Sequence[int]) -> int:
    """Compute the non-negative integer element count of ``shape``.

    Args:
        shape (Sequence[int]): Concrete non-negative integer dimensions.

    Returns:
        int: Product of dimensions (``1`` for scalar ``()``).
    """
    count = 1
    for dim in shape:
        count *= int(dim)
    return count


def _nest_flat_floats(flat: Sequence[float], shape: Sequence[int]) -> NestedNumericList:
    """Reshape a row-major flat ``float`` sequence into a scalar or nested list matching ``shape``.

    Args:
        flat (Sequence[float]): Row-major flat float values.
        shape (Sequence[int]): Target concrete integer dimensions.

    Returns:
        NestedNumericList: Scalar ``float`` for ``()`` or nested ``list``.
    """
    if len(shape) == 0:
        return float(flat[0]) if flat else 0.0
    if len(shape) == 1:
        return [float(v) for v in flat[: shape[0]]]
    head = int(shape[0])
    tail = shape[1:]
    stride = _shape_element_count(tail)
    return [_nest_flat_floats(flat[i * stride : (i + 1) * stride], tail) for i in range(head)]


def _nest_flat_ints(flat: Sequence[int], shape: Sequence[int]) -> NestedNumericList:
    """Reshape a row-major flat ``int`` sequence into a scalar or nested list matching ``shape``.

    Args:
        flat (Sequence[int]): Row-major flat integer values.
        shape (Sequence[int]): Target concrete integer dimensions.

    Returns:
        NestedNumericList: Scalar ``int`` for ``()`` or nested ``list``.
    """
    if len(shape) == 0:
        return int(flat[0]) if flat else 0
    if len(shape) == 1:
        return [int(v) for v in flat[: shape[0]]]
    head = int(shape[0])
    tail = shape[1:]
    stride = _shape_element_count(tail)
    return [_nest_flat_ints(flat[i * stride : (i + 1) * stride], tail) for i in range(head)]


def generate_seeded_floats(count: int, *, seed: int, scale: float = 0.2) -> tuple[float, ...]:
    """Generate ``count`` deterministic Gaussian floats via pure-Python SplitMix64 + Box-Muller.

    Args:
        count (int): Number of floating-point elements to sample.
        seed (int): Deterministic integer PRNG seed.
        scale (float): Standard deviation multiplier applied to each standard-normal sample.

    Returns:
        tuple[float, ...]: Tuple of ``count`` deterministic finite floats.
    """
    state = seed & _MASK64
    out: list[float] = []
    while len(out) < count:
        state, u1_raw = _splitmix64_step(state)
        state, u2_raw = _splitmix64_step(state)
        u1 = _u64_to_open_unit_float(u1_raw)
        u2 = _u64_to_open_unit_float(u2_raw)
        radius = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        out.append(round(radius * math.cos(theta) * scale, 7))
        if len(out) < count:
            out.append(round(radius * math.sin(theta) * scale, 7))
    return tuple(out[:count])


def generate_seeded_tensor(
    shape: Sequence[int],
    *,
    seed: int,
    scale: float = 0.2,
    dtype: str = "float32",
) -> Tensor:
    """Build a deterministic Gaussian-initialized compiler ``Tensor`` without NumPy or framework RNGs.

    Args:
        shape (Sequence[int]): Concrete non-negative integer tensor dimensions.
        seed (int): Deterministic integer PRNG seed.
        scale (float): Gaussian standard deviation scale factor.
        dtype (str): Target floating-point dtype name (defaults to ``'float32'``).

    Returns:
        Tensor: Materialized compiler ``Tensor`` on CPU.
    """
    norm_shape = tuple(int(d) for d in shape)
    count = _shape_element_count(norm_shape)
    flat = generate_seeded_floats(count, seed=seed, scale=scale)
    nested = _nest_flat_floats(flat, norm_shape)
    with EagerExecutionScope(True):
        active_gen = get_active_backend()
        buf = active_gen.array(nested, dtype)
        return Tensor(buf, TensorConfig(shape=norm_shape, dtype=dtype, device="cpu"))


def generate_seeded_int_tensor(
    shape: Sequence[int],
    *,
    seed: int,
    low: int = 0,
    high: int = 10,
    dtype: str = "int32",
) -> Tensor:
    """Build a deterministic integer compiler ``Tensor`` sampled uniformly from ``[low, high)``.

    Args:
        shape (Sequence[int]): Concrete non-negative integer tensor dimensions.
        seed (int): Deterministic integer PRNG seed.
        low (int): Inclusive lower integer bound.
        high (int): Exclusive upper integer bound (must satisfy ``high > low``).
        dtype (str): Target integer dtype name (defaults to ``'int32'``).

    Returns:
        Tensor: Materialized integer compiler ``Tensor`` on CPU.

    Raises:
        ValueError: If ``high <= low``.
    """
    if high <= low:
        raise ValueError(f"Expected high > low for generate_seeded_int_tensor, got [{low}, {high}).")
    norm_shape = tuple(int(d) for d in shape)
    count = _shape_element_count(norm_shape)
    span = high - low
    state = seed & _MASK64
    flat_ints: list[int] = []
    for _ in range(count):
        state, sample = _splitmix64_step(state)
        flat_ints.append(low + int(sample % span))
    nested = _nest_flat_ints(flat_ints, norm_shape)
    with EagerExecutionScope(True):
        active_gen = get_active_backend()
        buf = active_gen.array(nested, dtype)
        return Tensor(buf, TensorConfig(shape=norm_shape, dtype=dtype, device="cpu"))


def build_seeded_tensor_archive(
    specs: Mapping[str, Sequence[int]],
    *,
    seed: int = 42,
    scale: float = 0.2,
) -> FrozenTensorArchive:
    """Build a deterministic ``FrozenTensorArchive`` keyed by parameter name from ``specs``.

    Args:
        specs (Mapping[str, Sequence[int]]): Mapping from tensor key to concrete integer shape.
        seed (int): Master integer PRNG seed.
        scale (float): Gaussian standard deviation scale factor.

    Returns:
        FrozenTensorArchive: Canonical sorted ``FrozenTensorArchive`` holding flattened float tuples.
    """
    entries: dict[str, tuple[float, ...]] = {}
    for key in sorted(specs.keys()):
        sub_seed = _derive_named_subseed(seed, key)
        count = _shape_element_count(specs[key])
        entries[key] = generate_seeded_floats(count, seed=sub_seed, scale=scale)
    return FrozenTensorArchive.from_dict(entries)


def materialize_archive_tensors(
    archive: FrozenTensorArchive,
    specs: Mapping[str, Sequence[int]],
    *,
    dtype: str = "float32",
) -> dict[str, Tensor]:
    """Rehydrate every entry in ``specs`` from ``archive`` into shaped compiler ``Tensor`` instances.

    Args:
        archive (FrozenTensorArchive): Source frozen float archive.
        specs (Mapping[str, Sequence[int]]): Mapping from tensor key to concrete integer shape.
        dtype (str): Target floating-point dtype name (defaults to ``'float32'``).

    Returns:
        dict[str, Tensor]: Dictionary mapping each key in ``specs`` to a shaped ``Tensor``.
    """
    raw_map = archive.to_dict()
    built: dict[str, Tensor] = {}
    with EagerExecutionScope(True):
        active_gen = get_active_backend()
        for key, shape_seq in specs.items():
            norm_shape = tuple(int(d) for d in shape_seq)
            flat = raw_map.get(key, ())
            nested = _nest_flat_floats(flat, norm_shape)
            buf = active_gen.array(nested, dtype)
            built[key] = Tensor(buf, TensorConfig(shape=norm_shape, dtype=dtype, device="cpu"))
    return built


__all__ = [
    "NestedNumericList",
    "build_seeded_tensor_archive",
    "generate_seeded_floats",
    "generate_seeded_int_tensor",
    "generate_seeded_tensor",
    "materialize_archive_tensors",
]
