"""Auto-generated high-fidelity type stubs for awkward from ml-ecosystem-snapshots."""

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

def broadcast_arrays(
    *arrays: Tensor,
    depth_limit: Tensor = ...,
    broadcast_parameters_rule: Tensor = ...,
    left_broadcast: bool = ...,
    right_broadcast: bool = ...,
    highlevel: Tensor = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def cartesian(
    arrays: Tensor,
    axis: str = ...,
    *,
    nested: str = ...,
    parameters: Tensor = ...,
    with_name: Tensor = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def combinations(
    array: Tensor,
    n: int,
    *,
    replacement: bool = ...,
    axis: str = ...,
    fields: int = ...,
    parameters: Tensor = ...,
    with_name: Tensor = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def concatenate(
    arrays: Tensor,
    axis: str = ...,
    *,
    mergebool: bool = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def fill_none(
    array: Tensor,
    value: Tensor,
    axis: str = ...,
    *,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def flatten(
    array: Tensor,
    axis: Tensor = ...,
    *,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def from_arrow(
    array: Tensor,
    *,
    generate_bitmasks: bool = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def from_numpy(
    array: Tensor,
    *,
    regulararray: bool = ...,
    recordarray: bool = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
    primitive_policy: str = ...,
) -> Tensor: ...
def is_none(
    array: Tensor,
    axis: str = ...,
    *,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def mean(
    x: Tensor,
    weight: Tensor = ...,
    axis: str = ...,
    *,
    keepdims: int = ...,
    mask_identity: bool = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def pad_none(
    array: Tensor,
    target: int,
    axis: str = ...,
    *,
    clip: bool = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def std(
    x: Tensor,
    weight: Tensor = ...,
    ddof: int = ...,
    axis: str = ...,
    *,
    keepdims: int = ...,
    mask_identity: bool = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def sum(
    array: Tensor,
    axis: str = ...,
    *,
    keepdims: int = ...,
    mask_identity: bool = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def to_arrow(
    array: Tensor,
    *,
    list_to32: bool = ...,
    string_to32: bool = ...,
    bytestring_to32: bool = ...,
    emptyarray_to: Tensor = ...,
    categorical_as_dictionary: bool = ...,
    extensionarray: bool = ...,
    count_nulls: int = ...,
) -> Tensor: ...
def to_numpy(array: Tensor, *, allow_missing: bool = ...) -> Tensor: ...
def unflatten(
    array: Tensor,
    counts: int,
    axis: str = ...,
    *,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def unzip(
    array: Tensor,
    *,
    how: Tensor = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def where(
    condition: Tensor,
    x: Tensor,
    y: Tensor,
    *args: Tensor,
    mergebool: bool = ...,
    highlevel: Tensor = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
def zip(
    arrays: Tensor,
    depth_limit: Tensor = ...,
    *,
    parameters: Tensor = ...,
    with_name: Tensor = ...,
    right_broadcast: bool = ...,
    optiontype_outside_record: bool = ...,
    highlevel: bool = ...,
    behavior: Tensor = ...,
    attrs: Tensor = ...,
) -> Tensor: ...
