"""Auto-generated high-fidelity type stubs for sparse from ml-ecosystem-snapshots."""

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

def as_coo(x: Tensor, shape: Tensor = ..., fill_value: Tensor = ..., idx_dtype: Tensor = ...) -> Tensor: ...
def asnumpy(a: Tensor, dtype: Tensor = ..., order: Tensor = ...) -> Tensor: ...
def concatenate(arrays: Tensor, axis: int = ..., compressed_axes: Tensor = ...) -> Tensor: ...
def diagonal(a: Tensor, offset: int = ..., axis1: int = ..., axis2: int = ...) -> Tensor: ...
def dot(a: Tensor, b: Tensor) -> Tensor: ...
def einsum(*operands: Tensor, subscripts: Tensor, dtype: Tensor, **kwargs: Tensor) -> Tensor: ...
def elemwise(func: Tensor, *args: Tensor, **kwargs: Tensor) -> Tensor: ...
def eye(
    N: int,
    M: Tensor = ...,
    k: int = ...,
    dtype: Tensor = ...,
    format: str = ...,
    *,
    device: Tensor = ...,
    **kwargs: Tensor,
) -> Tensor: ...
def full(
    shape: Tensor,
    fill_value: Tensor,
    dtype: Tensor = ...,
    format: str = ...,
    order: str = ...,
    *,
    device: Tensor = ...,
    compressed_axes: Tensor,
    **kwargs: Tensor,
) -> Tensor: ...
def matmul(a: Tensor, b: Tensor) -> Tensor: ...
def ones(
    shape: Tensor,
    dtype: Tensor = ...,
    format: str = ...,
    *,
    device: Tensor = ...,
    compressed_axes: Tensor,
    **kwargs: Tensor,
) -> Tensor: ...
def stack(arrays: Tensor, axis: int = ..., compressed_axes: Tensor = ...) -> Tensor: ...
def tensordot(a: Tensor, b: Tensor, axes: int = ..., *, return_type: Tensor = ...) -> Tensor: ...
def zeros(
    shape: Tensor,
    dtype: Tensor = ...,
    format: str = ...,
    *,
    device: Tensor = ...,
    compressed_axes: Tensor,
    **kwargs: Tensor,
) -> Tensor: ...
