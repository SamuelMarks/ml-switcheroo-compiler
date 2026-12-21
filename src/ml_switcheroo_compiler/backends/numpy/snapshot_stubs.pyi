"""Auto-generated high-fidelity type stubs for numpy from ml-ecosystem-snapshots."""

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

def exp(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def maximum(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def minimum(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def tanh(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def absolute(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def add(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def all(a: Tensor, axis: Tensor = ..., out: float = ..., keepdims: Tensor = ..., *, where: Tensor = ...) -> Tensor: ...
def allclose(a: Tensor, b: Tensor, rtol: float = ..., atol: float = ..., equal_nan: bool = ...) -> Tensor: ...
def amax(
    a: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def amin(
    a: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def angle(z: Tensor, deg: bool = ...) -> Tensor: ...
def any(a: Tensor, axis: Tensor = ..., out: float = ..., keepdims: Tensor = ..., *, where: Tensor = ...) -> Tensor: ...
def append(arr: Tensor, values: Tensor, axis: Tensor = ...) -> Tensor: ...
def apply_along_axis(func1d: Tensor, axis: Tensor, arr: Tensor, *args: Tensor, **kwargs: Tensor) -> Tensor: ...
def apply_over_axes(func: Tensor, a: Tensor, axes: Tensor) -> Tensor: ...
def arange(
    start_or_stop: Tensor,
    stop: Tensor = ...,
    step: Tensor = ...,
    *,
    dtype: Tensor = ...,
    device: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def arccos(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def arccosh(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def arcsin(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def arcsinh(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def arctan(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def arctan2(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def arctanh(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def argmax(a: Tensor, axis: Tensor = ..., out: Tensor = ..., *, keepdims: Tensor = ...) -> Tensor: ...
def argmin(a: Tensor, axis: Tensor = ..., out: Tensor = ..., *, keepdims: Tensor = ...) -> Tensor: ...
def argpartition(a: Tensor, kth: Tensor, axis: int = ..., kind: str = ..., order: str = ...) -> Tensor: ...
def argsort(
    a: Tensor,
    axis: int = ...,
    kind: Tensor = ...,
    order: str = ...,
    *,
    stable: Tensor = ...,
    descending: Tensor = ...,
) -> Tensor: ...
def argwhere(a: Tensor) -> Tensor: ...
def around(a: Tensor, decimals: int = ..., out: Tensor = ...) -> Tensor: ...
def array(
    object: Tensor,
    dtype: Tensor = ...,
    *,
    copy: Tensor = ...,
    order: Tensor = ...,
    subok: Tensor = ...,
    ndmin: Tensor = ...,
    ndmax: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def array2string(
    a: Tensor,
    max_line_width: Tensor = ...,
    precision: Tensor = ...,
    suppress_small: Tensor = ...,
    separator: str = ...,
    prefix: str = ...,
    *,
    formatter: Tensor = ...,
    threshold: Tensor = ...,
    edgeitems: Tensor = ...,
    sign: Tensor = ...,
    floatmode: Tensor = ...,
    suffix: str = ...,
    legacy: Tensor = ...,
) -> Tensor: ...
def array_equal(a1: Tensor, a2: Tensor, equal_nan: bool = ...) -> Tensor: ...
def array_equiv(a1: Tensor, a2: Tensor) -> Tensor: ...
def array_repr(
    arr: Tensor,
    max_line_width: Tensor = ...,
    precision: Tensor = ...,
    suppress_small: Tensor = ...,
) -> Tensor: ...
def array_split(ary: Tensor, indices_or_sections: Tensor, axis: int = ...) -> Tensor: ...
def array_str(
    a: Tensor,
    max_line_width: Tensor = ...,
    precision: Tensor = ...,
    suppress_small: Tensor = ...,
) -> Tensor: ...
def asanyarray(
    a: Tensor,
    dtype: Tensor = ...,
    order: Tensor = ...,
    *,
    device: Tensor = ...,
    copy: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def asarray(
    a: Tensor,
    dtype: Tensor = ...,
    order: Tensor = ...,
    *,
    device: Tensor = ...,
    copy: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def asarray_chkfinite(a: Tensor, dtype: Tensor = ..., order: Tensor = ...) -> Tensor: ...
def ascontiguousarray(a: Tensor, dtype: Tensor = ..., *, like: Tensor = ...) -> Tensor: ...
def asfortranarray(a: Tensor, dtype: Tensor = ..., *, like: Tensor = ...) -> Tensor: ...
def asmatrix(data: Tensor, dtype: Tensor = ...) -> Tensor: ...
def astype(x: Tensor, dtype: Tensor, *, copy: bool = ..., device: Tensor = ...) -> Tensor: ...
def atleast_1d(*arys: Tensor) -> Tensor: ...
def atleast_2d(*arys: Tensor) -> Tensor: ...
def atleast_3d(*arys: Tensor) -> Tensor: ...
def average(
    a: Tensor,
    axis: Tensor = ...,
    weights: Tensor = ...,
    returned: bool = ...,
    *,
    keepdims: Tensor = ...,
) -> Tensor: ...
def bartlett(M: int) -> Tensor: ...
def base_repr(number: int, base: int = ..., padding: int = ...) -> Tensor: ...
def binary_repr(num: int, width: str = ...) -> Tensor: ...
def bincount(x: Tensor, weights: Tensor = ..., minlength: Tensor = ...) -> Tensor: ...
def bitwise_and(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def bitwise_count(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def bitwise_or(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def bitwise_xor(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def blackman(M: int) -> Tensor: ...
def block(arrays: Tensor) -> Tensor: ...
def bmat(obj: str, ldict: Tensor = ..., gdict: Tensor = ...) -> Tensor: ...
def broadcast_arrays(*args: Tensor, subok: bool = ...) -> Tensor: ...
def broadcast_shapes(*args: Tensor) -> Tensor: ...
def broadcast_to(array: Tensor, shape: Tensor, subok: bool = ...) -> Tensor: ...
def busday_count(
    begindates: Tensor,
    enddates: Tensor,
    weekmask: Tensor = ...,
    holidays: Tensor = ...,
    busdaycal: Tensor = ...,
    out: Tensor = ...,
) -> Tensor: ...
def busday_offset(
    dates: Tensor,
    offsets: Tensor,
    roll: Tensor = ...,
    weekmask: Tensor = ...,
    holidays: Tensor = ...,
    busdaycal: Tensor = ...,
    out: Tensor = ...,
) -> Tensor: ...
def can_cast(from_: Tensor, to: Tensor, casting: Tensor = ...) -> Tensor: ...
def cbrt(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def ceil(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def cholesky(a: Tensor, *, upper: bool = ...) -> Tensor: ...
def choose(a: int, choices: Tensor, out: Tensor = ..., mode: str = ...) -> Tensor: ...
def clip(
    a: Tensor,
    a_min: Tensor = ...,
    a_max: Tensor = ...,
    out: Tensor = ...,
    *,
    min: Tensor = ...,
    max: Tensor = ...,
    **kwargs: Tensor,
) -> Tensor: ...
def column_stack(tup: Tensor) -> Tensor: ...
def common_type(*arrays: Tensor) -> Tensor: ...
def compress(condition: Tensor, a: Tensor, axis: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def concatenate(
    arrays: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    *,
    dtype: Tensor = ...,
    casting: Tensor = ...,
) -> Tensor: ...
def cond(x: int, p: int = ...) -> Tensor: ...
def conjugate(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def convolve(a: Tensor, v: Tensor, mode: str = ...) -> Tensor: ...
def copy(a: Tensor, order: str = ..., subok: bool = ...) -> Tensor: ...
def copysign(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def copyto(dst: Tensor, src: Tensor, casting: Tensor = ..., where: bool = ...) -> Tensor: ...
def corrcoef(x: Tensor, y: Tensor = ..., rowvar: bool = ..., *, dtype: Tensor = ...) -> Tensor: ...
def correlate(a: Tensor, v: Tensor, mode: str = ...) -> Tensor: ...
def cos(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def cosh(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def count_nonzero(a: Tensor, axis: Tensor = ..., *, keepdims: bool = ...) -> Tensor: ...
def cov(
    m: Tensor,
    y: Tensor = ...,
    rowvar: bool = ...,
    bias: bool = ...,
    ddof: Tensor = ...,
    fweights: Tensor = ...,
    aweights: Tensor = ...,
    *,
    dtype: Tensor = ...,
) -> Tensor: ...
def cross(a: Tensor, b: Tensor, axisa: int = ..., axisb: int = ..., axisc: int = ..., axis: Tensor = ...) -> Tensor: ...
def cumprod(a: Tensor, axis: Tensor = ..., dtype: int = ..., out: Tensor = ...) -> Tensor: ...
def cumsum(a: Tensor, axis: Tensor = ..., dtype: int = ..., out: Tensor = ...) -> Tensor: ...
def cumulative_prod(
    x: Tensor,
    *,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    include_initial: bool = ...,
) -> Tensor: ...
def cumulative_sum(
    x: Tensor,
    *,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    include_initial: bool = ...,
) -> Tensor: ...
def datetime_as_string(arr: Tensor, unit: Tensor = ..., timezone: Tensor = ..., casting: Tensor = ...) -> Tensor: ...
def datetime_data(dtype: Tensor) -> Tensor: ...
def deg2rad(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def degrees(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def delete(arr: Tensor, obj: Tensor, axis: Tensor = ...) -> Tensor: ...
def det(a: Tensor) -> Tensor: ...
def diag(v: Tensor, k: int = ...) -> Tensor: ...
def diag_indices(n: int, ndim: int = ...) -> Tensor: ...
def diag_indices_from(arr: Tensor) -> Tensor: ...
def diagflat(v: Tensor, k: int = ...) -> Tensor: ...
def diagonal(a: Tensor, offset: int = ..., axis1: int = ..., axis2: int = ...) -> Tensor: ...
def diff(a: Tensor, n: int = ..., axis: int = ..., prepend: Tensor = ..., append: Tensor = ...) -> Tensor: ...
def digitize(x: Tensor, bins: Tensor, right: bool = ...) -> Tensor: ...
def divide(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def divmod(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def dot(a: Tensor, b: Tensor, out: Tensor = ...) -> Tensor: ...
def dsplit(ary: Tensor, indices_or_sections: Tensor) -> Tensor: ...
def dstack(tup: Tensor) -> Tensor: ...
def ediff1d(ary: Tensor, to_end: Tensor = ..., to_begin: Tensor = ...) -> Tensor: ...
def eig(a: Tensor) -> Tensor: ...
def eigh(a: Tensor, UPLO: str = ...) -> Tensor: ...
def eigvals(a: Tensor) -> Tensor: ...
def eigvalsh(a: Tensor, UPLO: str = ...) -> Tensor: ...
def einsum(
    *operands: Tensor,
    out: Tensor = ...,
    optimize: bool = ...,
    subscripts: Tensor,
    dtype: Tensor,
    order: Tensor,
    casting: Tensor,
    **kwargs: Tensor,
) -> Tensor: ...
def einsum_path(*operands: Tensor, optimize: str = ..., einsum_call: bool = ...) -> Tensor: ...
def empty(
    shape: Tensor,
    dtype: Tensor = ...,
    order: Tensor = ...,
    *,
    device: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def empty_like(
    prototype: Tensor,
    dtype: Tensor = ...,
    order: Tensor = ...,
    subok: bool = ...,
    shape: Tensor = ...,
    *,
    device: Tensor = ...,
) -> Tensor: ...
def equal(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def exp2(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def expand_dims(a: Tensor, axis: Tensor) -> Tensor: ...
def expm1(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def extract(condition: Tensor, arr: Tensor) -> Tensor: ...
def eye(
    N: int,
    M: Tensor = ...,
    k: int = ...,
    dtype: Tensor = ...,
    order: str = ...,
    *,
    device: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def fabs(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def fft(a: Tensor, n: Tensor = ..., axis: int = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def fft2(a: Tensor, s: Tensor = ..., axes: Tensor = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def fftfreq(n: int, d: float = ..., device: Tensor = ...) -> Tensor: ...
def fftn(a: Tensor, s: Tensor = ..., axes: Tensor = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def fftshift(x: Tensor, axes: Tensor = ...) -> Tensor: ...
def fill_diagonal(a: Tensor, val: Tensor, wrap: bool = ...) -> Tensor: ...
def fix(x: Tensor, out: Tensor = ...) -> Tensor: ...
def flatnonzero(a: Tensor) -> Tensor: ...
def flip(m: Tensor, axis: Tensor = ...) -> Tensor: ...
def fliplr(m: Tensor) -> Tensor: ...
def flipud(m: Tensor) -> Tensor: ...
def float_power(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def floor(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def floor_divide(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def fmax(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def fmin(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def fmod(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def format_float_positional(
    x: Tensor,
    precision: Tensor = ...,
    unique: bool = ...,
    fractional: bool = ...,
    trim: str = ...,
    sign: bool = ...,
    pad_left: str = ...,
    pad_right: str = ...,
    min_digits: Tensor = ...,
) -> Tensor: ...
def format_float_scientific(
    x: Tensor,
    precision: Tensor = ...,
    unique: bool = ...,
    trim: str = ...,
    sign: bool = ...,
    pad_left: str = ...,
    exp_digits: Tensor = ...,
    min_digits: Tensor = ...,
) -> Tensor: ...
def frexp(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def from_dlpack(x: Tensor, *, device: Tensor = ..., copy: Tensor = ...) -> Tensor: ...
def frombuffer(
    buffer: Tensor,
    dtype: Tensor = ...,
    count: Tensor = ...,
    offset: Tensor = ...,
    *,
    like: Tensor = ...,
) -> Tensor: ...
def fromfile(
    file: Tensor,
    dtype: Tensor = ...,
    count: Tensor = ...,
    sep: Tensor = ...,
    offset: Tensor = ...,
    *,
    like: Tensor = ...,
) -> Tensor: ...
def fromfunction(
    function: Tensor,
    shape: Tensor,
    *,
    dtype: Tensor = ...,
    like: Tensor = ...,
    **kwargs: Tensor,
) -> Tensor: ...
def fromiter(iter: Tensor, dtype: Tensor, count: int = ..., *, like: Tensor = ...) -> Tensor: ...
def frompyfunc(func: Tensor, nin: int, nout: int, *, identity: Tensor, **kwargs: Tensor) -> Tensor: ...
def fromregex(file: Tensor, regexp: Tensor, dtype: Tensor, encoding: Tensor = ...) -> Tensor: ...
def fromstring(string: str, dtype: Tensor = ..., count: Tensor = ..., *, sep: Tensor, like: Tensor = ...) -> Tensor: ...
def full(
    shape: Tensor,
    fill_value: Tensor,
    dtype: Tensor = ...,
    order: str = ...,
    *,
    device: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def full_like(
    a: Tensor,
    fill_value: Tensor,
    dtype: Tensor = ...,
    order: str = ...,
    subok: bool = ...,
    shape: Tensor = ...,
    *,
    device: Tensor = ...,
) -> Tensor: ...
def gcd(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def genfromtxt(
    fname: Tensor,
    dtype: Tensor = ...,
    comments: str = ...,
    delimiter: str = ...,
    skip_header: int = ...,
    skip_footer: int = ...,
    converters: Tensor = ...,
    missing_values: Tensor = ...,
    filling_values: Tensor = ...,
    usecols: Tensor = ...,
    names: str = ...,
    excludelist: Tensor = ...,
    deletechars: str = ...,
    replace_space: str = ...,
    autostrip: bool = ...,
    case_sensitive: bool = ...,
    defaultfmt: str = ...,
    unpack: Tensor = ...,
    usemask: bool = ...,
    loose: bool = ...,
    invalid_raise: bool = ...,
    max_rows: Tensor = ...,
    encoding: Tensor = ...,
    *,
    ndmin: int = ...,
    like: Tensor = ...,
) -> Tensor: ...
def geomspace(
    start: Tensor,
    stop: Tensor,
    num: int = ...,
    endpoint: bool = ...,
    dtype: Tensor = ...,
    axis: int = ...,
) -> Tensor: ...
def get_include(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def get_printoptions(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def getbufsize(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def geterr(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def geterrcall(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def gradient(f: Tensor, *varargs: Tensor, axis: Tensor = ..., edge_order: int = ...) -> Tensor: ...
def greater(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def greater_equal(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def hamming(M: int) -> Tensor: ...
def hanning(M: int) -> Tensor: ...
def heaviside(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def hfft(a: Tensor, n: Tensor = ..., axis: int = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def histogram(
    a: Tensor,
    bins: int = ...,
    range: Tensor = ...,
    density: bool = ...,
    weights: Tensor = ...,
) -> Tensor: ...
def histogram2d(
    x: Tensor,
    y: Tensor,
    bins: int = ...,
    range: Tensor = ...,
    density: int = ...,
    weights: Tensor = ...,
) -> Tensor: ...
def histogram_bin_edges(a: Tensor, bins: int = ..., range: Tensor = ..., weights: Tensor = ...) -> Tensor: ...
def histogramdd(
    sample: Tensor,
    bins: int = ...,
    range: Tensor = ...,
    density: int = ...,
    weights: Tensor = ...,
) -> Tensor: ...
def hsplit(ary: Tensor, indices_or_sections: Tensor) -> Tensor: ...
def hstack(tup: Tensor, *, dtype: Tensor = ..., casting: str = ...) -> Tensor: ...
def hypot(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def i0(x: Tensor) -> Tensor: ...
def identity(n: int, dtype: Tensor = ..., *, like: Tensor = ...) -> Tensor: ...
def ifft(a: Tensor, n: Tensor = ..., axis: int = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def ifft2(a: Tensor, s: Tensor = ..., axes: Tensor = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def ifftn(a: Tensor, s: Tensor = ..., axes: Tensor = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def ifftshift(x: Tensor, axes: Tensor = ...) -> Tensor: ...
def ihfft(a: Tensor, n: int = ..., axis: int = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def imag(val: Tensor) -> Tensor: ...
def indices(dimensions: Tensor, dtype: Tensor = ..., sparse: bool = ...) -> Tensor: ...
def info(object: Tensor = ..., maxwidth: int = ..., output: Tensor = ..., toplevel: str = ...) -> Tensor: ...
def inner(a: Tensor, b: Tensor) -> Tensor: ...
def insert(arr: Tensor, obj: Tensor, values: Tensor, axis: Tensor = ...) -> Tensor: ...
def interp(
    x: Tensor,
    xp: Tensor,
    fp: Tensor,
    left: Tensor = ...,
    right: Tensor = ...,
    period: Tensor = ...,
) -> Tensor: ...
def intersect1d(ar1: Tensor, ar2: Tensor, assume_unique: bool = ..., return_indices: bool = ...) -> Tensor: ...
def inv(a: Tensor) -> Tensor: ...
def invert(
    x: int,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def irfft(a: Tensor, n: Tensor = ..., axis: int = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def irfft2(a: Tensor, s: Tensor = ..., axes: Tensor = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def irfftn(a: Tensor, s: int = ..., axes: Tensor = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def is_busday(
    dates: Tensor,
    weekmask: Tensor = ...,
    holidays: Tensor = ...,
    busdaycal: Tensor = ...,
    out: Tensor = ...,
) -> Tensor: ...
def isclose(a: Tensor, b: Tensor, rtol: float = ..., atol: float = ..., equal_nan: bool = ...) -> Tensor: ...
def iscomplex(x: Tensor) -> Tensor: ...
def iscomplexobj(x: Tensor) -> Tensor: ...
def isdtype(dtype: Tensor, kind: Tensor) -> Tensor: ...
def isfinite(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def isfortran(a: Tensor) -> Tensor: ...
def isin(
    element: Tensor,
    test_elements: Tensor,
    assume_unique: bool = ...,
    invert: bool = ...,
    *,
    kind: Tensor = ...,
) -> Tensor: ...
def isinf(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def isnan(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def isnat(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def isneginf(x: Tensor, out: bool = ...) -> Tensor: ...
def isposinf(x: Tensor, out: bool = ...) -> Tensor: ...
def isreal(x: Tensor) -> Tensor: ...
def isrealobj(x: Tensor) -> Tensor: ...
def isscalar(element: Tensor) -> Tensor: ...
def issubdtype(arg1: Tensor, arg2: Tensor) -> Tensor: ...
def iterable(y: Tensor) -> Tensor: ...
def ix_(*args: Tensor) -> Tensor: ...
def kaiser(M: int, beta: float) -> Tensor: ...
def kron(a: Tensor, b: Tensor) -> Tensor: ...
def lcm(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def ldexp(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def left_shift(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def less(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def less_equal(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def lexsort(keys: Tensor, axis: Tensor = ...) -> Tensor: ...
def linspace(
    start: Tensor,
    stop: Tensor,
    num: int = ...,
    endpoint: bool = ...,
    retstep: bool = ...,
    dtype: Tensor = ...,
    axis: int = ...,
    *,
    device: Tensor = ...,
) -> Tensor: ...
def load(
    file: Tensor,
    mmap_mode: Tensor = ...,
    allow_pickle: bool = ...,
    fix_imports: bool = ...,
    encoding: str = ...,
    *,
    max_header_size: Tensor = ...,
) -> Tensor: ...
def loadtxt(
    fname: Tensor,
    dtype: Tensor = ...,
    comments: str = ...,
    delimiter: Tensor = ...,
    converters: Tensor = ...,
    skiprows: int = ...,
    usecols: Tensor = ...,
    unpack: bool = ...,
    ndmin: int = ...,
    encoding: Tensor = ...,
    max_rows: Tensor = ...,
    *,
    quotechar: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def log(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def log10(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def log1p(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def log2(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def logaddexp(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def logaddexp2(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def logical_and(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def logical_not(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def logical_or(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def logical_xor(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def logspace(
    start: Tensor,
    stop: Tensor,
    num: int = ...,
    endpoint: bool = ...,
    base: float = ...,
    dtype: Tensor = ...,
    axis: int = ...,
) -> Tensor: ...
def lstsq(a: Tensor, b: Tensor, rcond: Tensor = ...) -> Tensor: ...
def mask_indices(n: int, mask_func: Tensor, k: int = ...) -> Tensor: ...
def matmul(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    axes: Tensor = ...,
    axis: Tensor = ...,
    keepdims: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def matrix_norm(x: Tensor, *, keepdims: bool = ..., ord: str = ...) -> Tensor: ...
def matrix_power(a: Tensor, n: int) -> Tensor: ...
def matrix_rank(A: Tensor, tol: Tensor = ..., hermitian: bool = ..., *, rtol: Tensor = ...) -> Tensor: ...
def matrix_transpose(x: Tensor) -> Tensor: ...
def matvec(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    axes: Tensor = ...,
    axis: Tensor = ...,
    keepdims: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def max(
    a: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def may_share_memory(a: Tensor, b: Tensor, max_work: Tensor = ...) -> Tensor: ...
def mean(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    *,
    where: Tensor = ...,
) -> Tensor: ...
def median(
    a: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    overwrite_input: bool = ...,
    keepdims: bool = ...,
) -> Tensor: ...
def meshgrid(*xi: Tensor, copy: bool = ..., sparse: bool = ..., indexing: str = ...) -> Tensor: ...
def min(
    a: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def min_scalar_type(a: Tensor) -> Tensor: ...
def mintypecode(typechars: Tensor, typeset: str = ..., default: str = ...) -> Tensor: ...
def modf(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def moveaxis(a: Tensor, source: Tensor, destination: Tensor) -> Tensor: ...
def multi_dot(arrays: Tensor, *, out: Tensor = ...) -> Tensor: ...
def multiply(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def nan_to_num(x: Tensor, copy: bool = ..., nan: float = ..., posinf: int = ..., neginf: int = ...) -> Tensor: ...
def nanargmax(a: Tensor, axis: Tensor = ..., out: Tensor = ..., *, keepdims: Tensor = ...) -> Tensor: ...
def nanargmin(a: Tensor, axis: Tensor = ..., out: Tensor = ..., *, keepdims: Tensor = ...) -> Tensor: ...
def nancumprod(a: Tensor, axis: Tensor = ..., dtype: int = ..., out: Tensor = ...) -> Tensor: ...
def nancumsum(a: Tensor, axis: Tensor = ..., dtype: int = ..., out: Tensor = ...) -> Tensor: ...
def nanmax(
    a: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def nanmean(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    *,
    where: Tensor = ...,
) -> Tensor: ...
def nanmedian(
    a: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    overwrite_input: bool = ...,
    keepdims: Tensor = ...,
) -> Tensor: ...
def nanmin(
    a: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def nanpercentile(
    a: Tensor,
    q: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    overwrite_input: bool = ...,
    method: str = ...,
    keepdims: Tensor = ...,
    *,
    weights: Tensor = ...,
) -> Tensor: ...
def nanprod(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: int = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def nanquantile(
    a: Tensor,
    q: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    overwrite_input: bool = ...,
    method: str = ...,
    keepdims: Tensor = ...,
    *,
    weights: Tensor = ...,
) -> Tensor: ...
def nanstd(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    ddof: int = ...,
    keepdims: Tensor = ...,
    *,
    where: Tensor = ...,
    mean: Tensor = ...,
    correction: Tensor = ...,
) -> Tensor: ...
def nansum(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: int = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def nanvar(
    a: Tensor,
    axis: Tensor = ...,
    dtype: Tensor = ...,
    out: Tensor = ...,
    ddof: int = ...,
    keepdims: Tensor = ...,
    *,
    where: Tensor = ...,
    mean: Tensor = ...,
    correction: Tensor = ...,
) -> Tensor: ...
def ndim(a: Tensor) -> Tensor: ...
def negative(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def nested_iters(
    op: Tensor,
    axes: Tensor,
    flags: Tensor = ...,
    op_flags: Tensor = ...,
    op_dtypes: Tensor = ...,
    order: Tensor = ...,
    casting: Tensor = ...,
    buffersize: Tensor = ...,
) -> Tensor: ...
def nextafter(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def nonzero(a: Tensor) -> Tensor: ...
def norm(x: Tensor, ord: Tensor = ..., axis: int = ..., keepdims: bool = ...) -> Tensor: ...
def not_equal(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def ones(
    shape: Tensor,
    dtype: Tensor = ...,
    order: str = ...,
    *,
    device: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def ones_like(
    a: Tensor,
    dtype: Tensor = ...,
    order: str = ...,
    subok: bool = ...,
    shape: Tensor = ...,
    *,
    device: Tensor = ...,
) -> Tensor: ...
def outer(a: Tensor, b: Tensor, out: Tensor = ...) -> Tensor: ...
def packbits(a: Tensor, axis: Tensor = ..., bitorder: Tensor = ...) -> Tensor: ...
def pad(
    array: Tensor,
    pad_width: Tensor,
    mode: str = ...,
    *,
    stat_length: Tensor,
    constant_values: Tensor,
    end_values: Tensor,
    reflect_type: Tensor,
    **kwargs: Tensor,
) -> Tensor: ...
def partition(a: Tensor, kth: Tensor, axis: int = ..., kind: str = ..., order: str = ...) -> Tensor: ...
def percentile(
    a: Tensor,
    q: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    overwrite_input: bool = ...,
    method: str = ...,
    keepdims: bool = ...,
    *,
    weights: Tensor = ...,
) -> Tensor: ...
def piecewise(x: Tensor, condlist: bool, funclist: Tensor, *args: Tensor, **kw: Tensor) -> Tensor: ...
def pinv(a: Tensor, rcond: Tensor = ..., hermitian: bool = ..., *, rtol: Tensor = ...) -> Tensor: ...
def place(arr: Tensor, mask: Tensor, vals: Tensor) -> Tensor: ...
def poly(seq_of_zeros: Tensor) -> Tensor: ...
def polyadd(a1: Tensor, a2: Tensor) -> Tensor: ...
def polyder(p: Tensor, m: int = ...) -> Tensor: ...
def polydiv(u: Tensor, v: Tensor) -> Tensor: ...
def polyfit(
    x: Tensor,
    y: Tensor,
    deg: int,
    rcond: Tensor = ...,
    full: bool = ...,
    w: Tensor = ...,
    cov: bool = ...,
) -> Tensor: ...
def polyint(p: Tensor, m: int = ..., k: Tensor = ...) -> Tensor: ...
def polymul(a1: Tensor, a2: Tensor) -> Tensor: ...
def polysub(a1: Tensor, a2: Tensor) -> Tensor: ...
def polyval(p: Tensor, x: Tensor) -> Tensor: ...
def positive(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def power(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def printoptions(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def prod(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def promote_types(__type1: Tensor, __type2: Tensor) -> Tensor: ...
def ptp(a: Tensor, axis: Tensor = ..., out: Tensor = ..., keepdims: Tensor = ...) -> Tensor: ...
def put(a: Tensor, ind: Tensor, v: Tensor, mode: str = ...) -> Tensor: ...
def put_along_axis(arr: Tensor, indices: Tensor, values: Tensor, axis: int) -> Tensor: ...
def putmask(a: Tensor, mask: Tensor, values: Tensor) -> Tensor: ...
def qr(a: Tensor, mode: str = ...) -> Tensor: ...
def quantile(
    a: Tensor,
    q: Tensor,
    axis: Tensor = ...,
    out: Tensor = ...,
    overwrite_input: bool = ...,
    method: str = ...,
    keepdims: bool = ...,
    *,
    weights: Tensor = ...,
) -> Tensor: ...
def rad2deg(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def radians(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def ravel(a: Tensor, order: str = ...) -> Tensor: ...
def ravel_multi_index(multi_index: Tensor, dims: Tensor, mode: Tensor = ..., order: Tensor = ...) -> Tensor: ...
def real(val: Tensor) -> Tensor: ...
def real_if_close(a: Tensor, tol: int = ...) -> Tensor: ...
def reciprocal(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def remainder(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def repeat(a: Tensor, repeats: int, axis: Tensor = ...) -> Tensor: ...
def require(a: Tensor, dtype: Tensor = ..., requirements: Tensor = ..., *, like: Tensor = ...) -> Tensor: ...
def reshape(shape: Tensor, a: Tensor, order: str = ..., *, copy: Tensor = ...) -> Tensor: ...
def resize(a: Tensor, new_shape: Tensor) -> Tensor: ...
def result_type(*arrays_and_dtypes: Tensor) -> Tensor: ...
def rfft(a: Tensor, n: Tensor = ..., axis: int = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def rfft2(a: Tensor, s: Tensor = ..., axes: Tensor = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def rfftfreq(n: int, d: float = ..., device: Tensor = ...) -> Tensor: ...
def rfftn(a: Tensor, s: Tensor = ..., axes: Tensor = ..., norm: Tensor = ..., out: Tensor = ...) -> Tensor: ...
def right_shift(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def rint(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def roll(a: Tensor, shift: Tensor, axis: Tensor = ...) -> Tensor: ...
def rollaxis(a: Tensor, axis: int, start: int = ...) -> Tensor: ...
def roots(p: Tensor) -> Tensor: ...
def rot90(m: Tensor, k: int = ..., axes: Tensor = ...) -> Tensor: ...
def round(a: Tensor, decimals: int = ..., out: Tensor = ...) -> Tensor: ...
def save(file: Tensor, arr: Tensor, allow_pickle: bool = ...) -> Tensor: ...
def savetxt(
    fname: Tensor,
    X: Tensor,
    fmt: str = ...,
    delimiter: str = ...,
    newline: str = ...,
    header: str = ...,
    footer: str = ...,
    comments: str = ...,
    encoding: Tensor = ...,
) -> Tensor: ...
def savez(file: Tensor, *args: Tensor, allow_pickle: bool = ..., **kwds: Tensor) -> Tensor: ...
def savez_compressed(file: Tensor, *args: Tensor, allow_pickle: bool = ..., **kwds: Tensor) -> Tensor: ...
def searchsorted(a: Tensor, v: Tensor, side: str = ..., sorter: Tensor = ...) -> Tensor: ...
def select(condlist: Tensor, choicelist: Tensor, default: int = ...) -> Tensor: ...
def set_printoptions(
    precision: float = ...,
    threshold: int = ...,
    edgeitems: Tensor = ...,
    linewidth: int = ...,
    suppress: int = ...,
    nanstr: float = ...,
    infstr: float = ...,
    formatter: str = ...,
    sign: Tensor = ...,
    floatmode: Tensor = ...,
    *,
    legacy: str = ...,
    override_repr: Tensor = ...,
) -> Tensor: ...
def setbufsize(size: int) -> Tensor: ...
def setdiff1d(ar1: Tensor, ar2: Tensor, assume_unique: bool = ...) -> Tensor: ...
def seterr(
    all: Tensor = ...,
    divide: Tensor = ...,
    over: Tensor = ...,
    under: Tensor = ...,
    invalid: Tensor = ...,
) -> Tensor: ...
def seterrcall(func: Tensor) -> Tensor: ...
def setxor1d(ar1: Tensor, ar2: Tensor, assume_unique: bool = ...) -> Tensor: ...
def shape(a: Tensor) -> Tensor: ...
def shares_memory(a: Tensor, b: Tensor, max_work: Tensor = ...) -> Tensor: ...
def show_config(mode: Tensor = ...) -> Tensor: ...
def show_runtime(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def sign(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def signbit(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def sin(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def sinc(x: Tensor) -> Tensor: ...
def sinh(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def size(a: Tensor, axis: Tensor = ...) -> Tensor: ...
def slogdet(a: Tensor) -> Tensor: ...
def solve(a: Tensor, b: Tensor) -> Tensor: ...
def sort(
    a: Tensor,
    axis: int = ...,
    kind: Tensor = ...,
    order: str = ...,
    *,
    stable: Tensor = ...,
    descending: Tensor = ...,
) -> Tensor: ...
def sort_complex(a: Tensor) -> Tensor: ...
def spacing(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def split(ary: Tensor, indices_or_sections: int, axis: int = ...) -> Tensor: ...
def sqrt(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def square(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def squeeze(a: Tensor, axis: Tensor = ...) -> Tensor: ...
def stack(arrays: Tensor, axis: int = ..., out: Tensor = ..., *, dtype: Tensor = ..., casting: str = ...) -> Tensor: ...
def std(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    ddof: int = ...,
    keepdims: Tensor = ...,
    *,
    where: Tensor = ...,
    mean: Tensor = ...,
    correction: Tensor = ...,
) -> Tensor: ...
def subtract(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def sum(
    a: Tensor,
    axis: Tensor = ...,
    dtype: int = ...,
    out: Tensor = ...,
    keepdims: Tensor = ...,
    initial: Tensor = ...,
    where: Tensor = ...,
) -> Tensor: ...
def svd(a: Tensor, full_matrices: bool = ..., compute_uv: bool = ..., hermitian: bool = ...) -> Tensor: ...
def svdvals(x: Tensor) -> Tensor: ...
def swapaxes(a: Tensor, axis1: int, axis2: int) -> Tensor: ...
def take(a: Tensor, indices: Tensor, axis: Tensor = ..., out: Tensor = ..., mode: str = ...) -> Tensor: ...
def take_along_axis(arr: Tensor, indices: Tensor, axis: int = ...) -> Tensor: ...
def tan(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def tensordot(a: Tensor, b: Tensor, axes: int = ...) -> Tensor: ...
def tensorinv(a: Tensor, ind: int = ...) -> Tensor: ...
def tensorsolve(a: Tensor, b: Tensor, axes: Tensor = ...) -> Tensor: ...
def test(
    label: Tensor = ...,
    verbose: Tensor = ...,
    extra_argv: Tensor = ...,
    doctests: Tensor = ...,
    coverage: Tensor = ...,
    durations: Tensor = ...,
    tests: Tensor = ...,
) -> Tensor: ...
def tile(A: Tensor, reps: Tensor) -> Tensor: ...
def trace(
    a: Tensor,
    offset: int = ...,
    axis1: int = ...,
    axis2: int = ...,
    dtype: Tensor = ...,
    out: Tensor = ...,
) -> Tensor: ...
def transpose(a: Tensor, axes: Tensor = ...) -> Tensor: ...
def trapezoid(y: Tensor, x: Tensor = ..., dx: float = ..., axis: int = ...) -> Tensor: ...
def tri(N: int, M: Tensor = ..., k: int = ..., dtype: Tensor = ..., *, like: Tensor = ...) -> Tensor: ...
def tril(m: Tensor, k: int = ...) -> Tensor: ...
def tril_indices(n: int, k: int = ..., m: Tensor = ...) -> Tensor: ...
def tril_indices_from(arr: Tensor, k: int = ...) -> Tensor: ...
def trim_zeros(filt: Tensor, trim: str = ..., axis: Tensor = ...) -> Tensor: ...
def triu(m: Tensor, k: int = ...) -> Tensor: ...
def triu_indices(n: int, k: int = ..., m: Tensor = ...) -> Tensor: ...
def triu_indices_from(arr: Tensor, k: int = ...) -> Tensor: ...
def trunc(
    x: Tensor,
    out: Tensor = ...,
    *,
    where: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def typename(char: str) -> Tensor: ...
def union1d(ar1: Tensor, ar2: Tensor) -> Tensor: ...
def unique(
    ar: Tensor,
    return_index: bool = ...,
    return_inverse: bool = ...,
    return_counts: bool = ...,
    axis: int = ...,
    *,
    equal_nan: bool = ...,
    sorted: bool = ...,
) -> Tensor: ...
def unique_all(x: Tensor) -> Tensor: ...
def unique_counts(x: Tensor) -> Tensor: ...
def unique_inverse(x: Tensor) -> Tensor: ...
def unique_values(x: Tensor) -> Tensor: ...
def unpackbits(a: Tensor, axis: Tensor = ..., count: Tensor = ..., bitorder: Tensor = ...) -> Tensor: ...
def unravel_index(indices: Tensor, shape: Tensor, order: Tensor = ...) -> Tensor: ...
def unstack(x: Tensor, *, axis: int = ...) -> Tensor: ...
def unwrap(p: Tensor, discont: Tensor = ..., axis: int = ..., *, period: Tensor = ...) -> Tensor: ...
def vander(x: Tensor, N: Tensor = ..., increasing: bool = ...) -> Tensor: ...
def var(
    a: Tensor,
    axis: Tensor = ...,
    dtype: Tensor = ...,
    out: Tensor = ...,
    ddof: int = ...,
    keepdims: Tensor = ...,
    *,
    where: Tensor = ...,
    mean: Tensor = ...,
    correction: Tensor = ...,
) -> Tensor: ...
def vdot(a: Tensor, b: Tensor) -> Tensor: ...
def vecdot(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    axes: Tensor = ...,
    axis: Tensor = ...,
    keepdims: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def vecmat(
    x1: Tensor,
    x2: Tensor,
    out: Tensor = ...,
    *,
    axes: Tensor = ...,
    axis: Tensor = ...,
    keepdims: Tensor = ...,
    casting: Tensor = ...,
    order: Tensor = ...,
    dtype: Tensor = ...,
    subok: Tensor = ...,
    signature: Tensor = ...,
) -> Tensor: ...
def vector_norm(x: Tensor, *, axis: Tensor = ..., keepdims: bool = ..., ord: int = ...) -> Tensor: ...
def vsplit(ary: Tensor, indices_or_sections: Tensor) -> Tensor: ...
def vstack(tup: Tensor, *, dtype: Tensor = ..., casting: str = ...) -> Tensor: ...
def where(condition: Tensor, x: Tensor = ..., y: Tensor = ...) -> Tensor: ...
def zeros(
    shape: Tensor,
    dtype: Tensor = ...,
    order: Tensor = ...,
    *,
    device: Tensor = ...,
    like: Tensor = ...,
) -> Tensor: ...
def zeros_like(
    a: Tensor,
    dtype: Tensor = ...,
    order: str = ...,
    subok: bool = ...,
    shape: Tensor = ...,
    *,
    device: Tensor = ...,
) -> Tensor: ...
