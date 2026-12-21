"""Auto-generated high-fidelity type stubs for pyarrow_compute from ml-ecosystem-snapshots."""

from __future__ import annotations

import builtins
from collections.abc import Sequence

StubIntOrFloat = builtins.int | builtins.float | builtins.bool
StubScalar = StubIntOrFloat | builtins.str | builtins.bytes | builtins.complex | None
StubSlice = builtins.slice[builtins.int | None, builtins.int | None, builtins.int | None]

class Tensor:
    shape: builtins.tuple[builtins.int, ...]
    dtype: builtins.str
    device: builtins.str
    ndim: builtins.int
    size: builtins.int
    def __init__(
        self,
        data: StubScalar | Sequence[StubScalar] | Sequence[Sequence[StubScalar]] | Tensor = ...,
        shape: Sequence[builtins.int] | None = ...,
        dtype: builtins.str | None = ...,
    ) -> None: ...
    def __len__(self) -> builtins.int: ...
    def __getitem__(
        self,
        item: builtins.int | StubSlice | Tensor | None | builtins.tuple[builtins.int | StubSlice | Tensor | None, ...],
    ) -> Tensor: ...
    def __add__(self, other: Tensor | builtins.float | builtins.int) -> Tensor: ...
    def __sub__(self, other: Tensor | builtins.float | builtins.int) -> Tensor: ...
    def __mul__(self, other: Tensor | builtins.float | builtins.int) -> Tensor: ...
    def __truediv__(self, other: Tensor | builtins.float | builtins.int) -> Tensor: ...
    def __neg__(self) -> Tensor: ...
    def numpy(self) -> Tensor: ...
    def to(self, device: builtins.str) -> Tensor: ...
    def reshape(self, shape: Sequence[builtins.int]) -> Tensor: ...
    def transpose(self, axes: Sequence[builtins.int] | None = ...) -> Tensor: ...

StubInitData = StubScalar | Sequence[StubScalar] | Sequence[Sequence[StubScalar]] | Tensor
StubSliceElem = builtins.int | StubSlice | Tensor | None
StubSliceKey = StubSliceElem | builtins.tuple[StubSliceElem, ...]

def abs(x: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def add(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def cast(
    arr: Tensor,
    target_type: Tensor = ...,
    safe: Tensor = ...,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
def cos(x: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def divide(dividend: Tensor, divisor: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def equal(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def exp(exponent: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def filter(
    input: Tensor,
    selection_filter: Tensor,
    null_selection_behavior: Tensor = ...,
    *,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
def greater(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def greater_equal(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def less(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def less_equal(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def ln(x: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def log10(x: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def log2(x: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def max(
    array: Tensor,
    *,
    skip_nulls: Tensor = ...,
    min_count: int = ...,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
def mean(
    array: Tensor,
    *,
    skip_nulls: Tensor = ...,
    min_count: int = ...,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
def min(
    array: Tensor,
    *,
    skip_nulls: Tensor = ...,
    min_count: int = ...,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
def multiply(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def not_equal(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def sin(x: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def sort_indices(
    input: Tensor,
    sort_keys: str = ...,
    *,
    null_placement: Tensor = ...,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
def sqrt(x: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def stddev(
    array: Tensor,
    *,
    ddof: Tensor = ...,
    skip_nulls: Tensor = ...,
    min_count: int = ...,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
def subtract(x: Tensor, y: Tensor, *, memory_pool: Tensor = ...) -> Tensor: ...
def sum(
    array: Tensor,
    *,
    skip_nulls: Tensor = ...,
    min_count: int = ...,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
def take(data: Tensor, indices: Tensor, *, boundscheck: bool = ..., memory_pool: Tensor = ...) -> Tensor: ...
def variance(
    array: Tensor,
    *,
    ddof: Tensor = ...,
    skip_nulls: Tensor = ...,
    min_count: int = ...,
    options: Tensor = ...,
    memory_pool: Tensor = ...,
) -> Tensor: ...
