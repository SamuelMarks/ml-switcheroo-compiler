"""Cohesive domain-factored Array API module and sub-namespace protocols (each <= 23 members)."""

from __future__ import annotations

import types
import typing

from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    BackendOperand,
    EagerCallableProtocol,
    EagerOpCallable,
    EagerTensorProtocol,
)


def _passthrough_module_val(
    val: BackendModuleProtocol | types.ModuleType | BackendArg,
) -> BackendModuleProtocol | types.ModuleType | BackendArg:
    """Return `val` unchanged for Pydantic plain-validator core schema serialization.

    Args:
        val (BackendModuleProtocol | types.ModuleType | BackendArg): Candidate backend module or adapter.

    Returns:
        BackendModuleProtocol | types.ModuleType | BackendArg: Unmodified runtime backend module.
    """
    return val


class UfuncNamespaceProtocol(EagerOpCallable, typing.Protocol):
    """Protocol for universal-function objects exposing `.at`, `.reduce`, `.reduceat`, `.accumulate`, `.outer`."""

    at: EagerCallableProtocol
    reduce: EagerCallableProtocol
    reduceat: EagerCallableProtocol
    accumulate: EagerCallableProtocol
    outer: EagerCallableProtocol


class BackendLinalgNamespaceProtocol(typing.Protocol):
    """Protocol for `linalg` sub-namespaces on Array API backend modules."""

    cholesky: EagerCallableProtocol
    cho_solve: EagerCallableProtocol
    det: EagerCallableProtocol
    eig: EagerCallableProtocol
    eigh: EagerCallableProtocol
    eigvals: EagerCallableProtocol
    eigvalsh: EagerCallableProtocol
    householder_product: EagerCallableProtocol
    inv: EagerCallableProtocol
    matrix_power: EagerCallableProtocol
    matrix_rank: EagerCallableProtocol
    norm: EagerCallableProtocol
    pinv: EagerCallableProtocol
    qr: EagerCallableProtocol
    slogdet: EagerCallableProtocol
    solve: EagerCallableProtocol
    solve_banded: EagerCallableProtocol
    svd: EagerCallableProtocol
    tensorinv: EagerCallableProtocol
    tensorsolve: EagerCallableProtocol


class BackendFFTNamespaceProtocol(typing.Protocol):
    """Protocol for `fft` sub-namespaces on Array API backend modules."""

    fft: EagerCallableProtocol
    fft2: EagerCallableProtocol
    fftfreq: EagerCallableProtocol
    fftn: EagerCallableProtocol
    fftshift: EagerCallableProtocol
    hfft: EagerCallableProtocol
    ifft: EagerCallableProtocol
    ifft2: EagerCallableProtocol
    ifftn: EagerCallableProtocol
    ifftshift: EagerCallableProtocol
    ihfft: EagerCallableProtocol
    irfft: EagerCallableProtocol
    irfft2: EagerCallableProtocol
    irfftn: EagerCallableProtocol
    rfft: EagerCallableProtocol
    rfft2: EagerCallableProtocol
    rfftfreq: EagerCallableProtocol
    rfftn: EagerCallableProtocol


class BackendRNGNamespaceProtocol(EagerOpCallable, typing.Protocol):
    """Protocol for `random` sub-namespaces on Array API backend modules."""

    beta: EagerCallableProtocol
    binomial: EagerCallableProtocol
    choice: EagerCallableProtocol
    default_rng: EagerCallableProtocol
    gamma: EagerCallableProtocol
    geometric: EagerCallableProtocol
    gumbel: EagerCallableProtocol
    normal: EagerCallableProtocol
    permutation: EagerCallableProtocol
    poisson: EagerCallableProtocol
    rand: EagerCallableProtocol
    randint: EagerCallableProtocol
    randn: EagerCallableProtocol
    seed: EagerCallableProtocol
    shuffle: EagerCallableProtocol
    standard_normal: EagerCallableProtocol
    triangular: EagerCallableProtocol
    uniform: EagerCallableProtocol
    wald: EagerCallableProtocol
    weibull: EagerCallableProtocol


class BackendStrideTricksNamespaceProtocol(typing.Protocol):
    """Protocol for `lib.stride_tricks` sub-namespaces."""

    as_strided: EagerCallableProtocol
    sliding_window_view: EagerCallableProtocol


class BackendLibNamespaceProtocol(typing.Protocol):
    """Protocol for `lib` sub-namespaces exposing `stride_tricks`."""

    stride_tricks: BackendStrideTricksNamespaceProtocol


class BackendCharNamespaceProtocol(typing.Protocol):
    """Protocol for string/character sub-namespaces (`char`)."""

    add: EagerCallableProtocol
    equal: EagerCallableProtocol
    upper: EagerCallableProtocol
    lower: EagerCallableProtocol
    strip: EagerCallableProtocol
    replace: EagerCallableProtocol
    split: EagerCallableProtocol
    str_len: EagerCallableProtocol


class _ArrayApiCreationModuleProto(typing.Protocol):
    """Array API creation operations on a backend module namespace."""

    arange: EagerCallableProtocol
    array: EagerCallableProtocol
    asarray: EagerCallableProtocol
    atleast_1d: EagerCallableProtocol
    atleast_2d: EagerCallableProtocol
    empty: EagerCallableProtocol
    empty_like: EagerCallableProtocol
    eye: EagerCallableProtocol
    fromfile: EagerCallableProtocol
    fromfunction: EagerCallableProtocol
    fromiter: EagerCallableProtocol
    frompyfunc: EagerCallableProtocol
    fromstring: EagerCallableProtocol
    full: EagerCallableProtocol
    full_like: EagerCallableProtocol
    linspace: EagerCallableProtocol
    meshgrid: EagerCallableProtocol
    ones: EagerCallableProtocol
    ones_like: EagerCallableProtocol
    vander: EagerCallableProtocol
    zeros: EagerCallableProtocol
    zeros_like: EagerCallableProtocol


class _ArrayApiDTypeModuleProto(typing.Protocol):
    """Array API dtype descriptors, constants, and type-inspection functions on a backend module."""

    complex64: BackendArg
    dtype: EagerCallableProtocol
    float16: BackendArg
    float32: BackendArg
    float64: BackendArg
    inf: float
    int32: BackendArg
    int64: BackendArg
    integer: BackendArg
    intp: BackendArg
    iscomplex: EagerCallableProtocol
    iscomplexobj: EagerCallableProtocol
    isinf: EagerCallableProtocol
    isposinf: EagerCallableProtocol
    isreal: EagerCallableProtocol
    isrealobj: EagerCallableProtocol
    isscalar: EagerCallableProtocol
    issubdtype: EagerCallableProtocol
    nan_to_num: EagerCallableProtocol
    ndarray: type
    number: BackendArg
    pi: float
    promote_types: EagerCallableProtocol


class _ArrayApiDTypeUintModuleProto(typing.Protocol):
    """Unsigned integer dtype descriptors, shape queries, and precision utilities on a backend module."""

    uint8: BackendArg
    uint32: BackendArg
    real: EagerCallableProtocol
    shape: EagerCallableProtocol
    size: EagerCallableProtocol
    spacing: EagerCallableProtocol
    nextafter: EagerCallableProtocol


class _ArrayApiUnaryMathModuleProto(typing.Protocol):
    """Array API unary mathematical functions on a backend module."""

    abs: UfuncNamespaceProtocol
    arccos: EagerCallableProtocol
    arcsin: EagerCallableProtocol
    arctan: EagerCallableProtocol
    ceil: EagerCallableProtocol
    conj: EagerCallableProtocol
    cos: EagerCallableProtocol
    exp: EagerCallableProtocol
    floor: EagerCallableProtocol
    log: EagerCallableProtocol
    log10: EagerCallableProtocol
    log1p: EagerCallableProtocol
    rint: EagerCallableProtocol
    round: EagerCallableProtocol
    sinc: EagerCallableProtocol
    softmax: EagerCallableProtocol
    sqrt: EagerCallableProtocol
    square: EagerCallableProtocol
    trunc: EagerCallableProtocol
    unwrap: EagerCallableProtocol


class _ArrayApiBinaryMathModuleProto(typing.Protocol):
    """Array API binary, bitwise, and polynomial math functions on a backend module."""

    add: UfuncNamespaceProtocol
    arctan2: EagerCallableProtocol
    bitwise_and: UfuncNamespaceProtocol
    clip: EagerCallableProtocol
    divide: UfuncNamespaceProtocol
    equal: UfuncNamespaceProtocol
    fmax: UfuncNamespaceProtocol
    gcd: UfuncNamespaceProtocol
    greater_equal: UfuncNamespaceProtocol
    lcm: UfuncNamespaceProtocol
    logaddexp: UfuncNamespaceProtocol
    maximum: UfuncNamespaceProtocol
    minimum: UfuncNamespaceProtocol
    mod: UfuncNamespaceProtocol
    multiply: UfuncNamespaceProtocol
    not_equal: UfuncNamespaceProtocol
    packbits: EagerCallableProtocol
    polyint: EagerCallableProtocol
    power: UfuncNamespaceProtocol
    subtract: UfuncNamespaceProtocol
    unpackbits: EagerCallableProtocol
    vectorize: EagerCallableProtocol


class _ArrayApiShapeManipModuleProto(typing.Protocol):
    """Array API shape manipulation, windowing, and concatenation functions on a backend module."""

    broadcast_to: EagerCallableProtocol
    concatenate: EagerCallableProtocol
    copy: EagerCallableProtocol
    correlate: EagerCallableProtocol
    diag: EagerCallableProtocol
    diff: EagerCallableProtocol
    expand_dims: EagerCallableProtocol
    extract: EagerCallableProtocol
    fill_diagonal: EagerCallableProtocol
    hamming: EagerCallableProtocol
    hanning: EagerCallableProtocol
    hsplit: EagerCallableProtocol
    hstack: EagerCallableProtocol
    kaiser: EagerCallableProtocol
    moveaxis: EagerCallableProtocol
    repeat: EagerCallableProtocol
    reshape: EagerCallableProtocol
    roll: EagerCallableProtocol
    split: EagerCallableProtocol
    squeeze: EagerCallableProtocol
    stack: EagerCallableProtocol
    swapaxes: EagerCallableProtocol


class _ArrayApiIndexReduceModuleProto(typing.Protocol):
    """Array API indexing, sorting, set, and reduction functions on a backend module."""

    all: EagerCallableProtocol
    allclose: EagerCallableProtocol
    any: EagerCallableProtocol
    argsort: EagerCallableProtocol
    bincount: EagerCallableProtocol
    cumsum: EagerCallableProtocol
    histogram: EagerCallableProtocol
    intersect1d: EagerCallableProtocol
    lexsort: EagerCallableProtocol
    max: EagerCallableProtocol
    mean: EagerCallableProtocol
    min: EagerCallableProtocol
    nonzero: EagerCallableProtocol
    partition: EagerCallableProtocol
    prod: EagerCallableProtocol
    r_: EagerCallableProtocol
    ravel_multi_index: EagerCallableProtocol
    std: EagerCallableProtocol
    sum: EagerCallableProtocol
    take_along_axis: EagerCallableProtocol
    union1d: EagerCallableProtocol
    unique: EagerCallableProtocol


class _ArrayApiMatrixTriModuleProto(typing.Protocol):
    """Array API matrix products, triangular helpers, and set/index finishers on a backend module."""

    dot: EagerCallableProtocol
    einsum: EagerCallableProtocol
    inner: EagerCallableProtocol
    matmul: EagerCallableProtocol
    outer: EagerCallableProtocol
    transpose: EagerCallableProtocol
    tril: EagerCallableProtocol
    tril_indices: EagerCallableProtocol
    tril_indices_from: EagerCallableProtocol
    trim_zeros: EagerCallableProtocol
    triu: EagerCallableProtocol
    triu_indices: EagerCallableProtocol
    triu_indices_from: EagerCallableProtocol
    unravel_index: EagerCallableProtocol
    var: EagerCallableProtocol
    vdot: EagerCallableProtocol
    vecdot: EagerCallableProtocol
    vsplit: EagerCallableProtocol
    vstack: EagerCallableProtocol
    where: EagerCallableProtocol


class _ArrayApiSubmodulesProto(typing.Protocol):
    """Standard sub-namespaces and collective primitives exposed on backend modules."""

    linalg: BackendLinalgNamespaceProtocol
    fft: BackendFFTNamespaceProtocol
    fftn: EagerCallableProtocol
    ifftn: EagerCallableProtocol
    rfftn: EagerCallableProtocol
    irfftn: EagerCallableProtocol
    random: BackendRNGNamespaceProtocol
    char: BackendCharNamespaceProtocol
    lib: BackendLibNamespaceProtocol
    outfeed: EagerCallableProtocol
    ppermute: EagerCallableProtocol
    pshuffle: EagerCallableProtocol
    psum_scatter: EagerCallableProtocol
    pswapaxes: EagerCallableProtocol


class BackendNamespaceProtocol(
    BackendLinalgNamespaceProtocol,
    BackendFFTNamespaceProtocol,
    BackendRNGNamespaceProtocol,
    typing.Protocol,
):
    """Protocol for sub-namespaces on a backend module (e.g., `linalg`, `fft`, `random`, `special`)."""

    abs: EagerCallableProtocol

    def __call__(self, *args: BackendOperand, **kwargs: BackendOperand) -> EagerTensorProtocol:
        """Invoke when namespace attribute is itself a callable.

        Args:
            *args (BackendOperand): Positional arguments.
            **kwargs (BackendOperand): Keyword arguments.

        Returns:
            EagerTensorProtocol: Computed tensor result.
        """
        ...


class BackendModuleProtocol(
    _ArrayApiCreationModuleProto,
    _ArrayApiDTypeModuleProto,
    _ArrayApiDTypeUintModuleProto,
    _ArrayApiUnaryMathModuleProto,
    _ArrayApiBinaryMathModuleProto,
    _ArrayApiShapeManipModuleProto,
    _ArrayApiIndexReduceModuleProto,
    _ArrayApiMatrixTriModuleProto,
    _ArrayApiSubmodulesProto,
    typing.Protocol,
):
    """Composite Array API backend module protocol composed from cohesive <=23-member domain protocols."""

    __name__: str

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: BackendArg,
        handler: EagerTensorProtocol,
    ) -> BackendArg:
        """Build Pydantic plain-validator schema preserving runtime backend module objects.

        Args:
            source_type (BackendArg): Annotated field source type.
            handler (EagerTensorProtocol): Pydantic core schema generation callback.

        Returns:
            BackendArg: Plain-validator core schema dictionary.
        """
        del source_type, handler
        fn_dict: dict[str, BackendArg] = {"type": "no-info", "function": _passthrough_module_val}
        schema_dict: dict[str, BackendArg] = {"type": "function-plain", "function": fn_dict}
        return schema_dict


__all__ = [
    "BackendCharNamespaceProtocol",
    "BackendFFTNamespaceProtocol",
    "BackendLibNamespaceProtocol",
    "BackendLinalgNamespaceProtocol",
    "BackendModuleProtocol",
    "BackendNamespaceProtocol",
    "BackendRNGNamespaceProtocol",
    "BackendStrideTricksNamespaceProtocol",
    "UfuncNamespaceProtocol",
]
