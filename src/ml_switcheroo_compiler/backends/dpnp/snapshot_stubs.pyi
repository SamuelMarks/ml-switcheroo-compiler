"""Auto-generated high-fidelity type stubs for dpnp from ml-ecosystem-snapshots."""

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

def array(
    a: Tensor,
    dtype: Tensor = ...,
    *,
    copy: bool = ...,
    order: str = ...,
    subok: bool = ...,
    ndmin: int = ...,
    ndmax: int = ...,
    like: Tensor = ...,
    device: str = ...,
    usm_type: Tensor = ...,
    sycl_queue: Tensor = ...,
) -> Tensor: ...
def asnumpy(a: Tensor, order: str = ...) -> Tensor: ...
def dot(a: Tensor, b: Tensor, out: Tensor = ...) -> Tensor: ...
def empty(
    shape: Tensor,
    *,
    dtype: float = ...,
    order: str = ...,
    like: Tensor = ...,
    device: str = ...,
    usm_type: str = ...,
    sycl_queue: Tensor = ...,
) -> Tensor: ...
def matmul(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    casting: str = ...,
    order: str = ...,
    dtype: Tensor = ...,
    subok: bool = ...,
    signature: Tensor = ...,
    axes: Tensor = ...,
    axis: Tensor = ...,
) -> Tensor: ...
def mean(
    a: Tensor,
    axis: Tensor = ...,
    dtype: bool = ...,
    out: Tensor = ...,
    keepdims: bool = ...,
    *,
    where: bool = ...,
) -> Tensor: ...
def ones(
    shape: Tensor,
    *,
    dtype: float = ...,
    order: str = ...,
    like: Tensor = ...,
    device: str = ...,
    usm_type: str = ...,
    sycl_queue: Tensor = ...,
) -> Tensor: ...
def reshape(shape: Tensor, a: Tensor, order: str = ..., *, copy: Tensor = ...) -> Tensor: ...
def std(
    a: Tensor,
    axis: Tensor = ...,
    dtype: bool = ...,
    out: Tensor = ...,
    ddof: int = ...,
    keepdims: bool = ...,
    *,
    where: bool = ...,
    mean: Tensor = ...,
    correction: Tensor = ...,
) -> Tensor: ...
def sum(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    keepdims: bool = ...,
    initial: Tensor = ...,
    where: bool = ...,
) -> Tensor: ...
def zeros(
    shape: Tensor,
    *,
    dtype: float = ...,
    order: str = ...,
    like: Tensor = ...,
    device: str = ...,
    usm_type: str = ...,
    sycl_queue: Tensor = ...,
) -> Tensor: ...
