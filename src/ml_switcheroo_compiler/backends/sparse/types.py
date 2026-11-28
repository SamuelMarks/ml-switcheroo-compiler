"""Sparse COO backend type definitions and array creation utilities."""

from __future__ import annotations

import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    BackendArrayProtocol,
    EagerTensorProtocol,
    coerce_float,
)
from ml_switcheroo_compiler.backends.protocols import EagerBackendAdapter, adapt_backend_module
from ml_switcheroo_compiler.core.errors import describe_callable_name


def _active_dense_adapter() -> EagerBackendAdapter:
    """Resolve the active dense reference backend adapter for sparse buffer storage.

    Returns:
        EagerBackendAdapter: Bound eager backend adapter for dense array operations.
    """
    from ml_switcheroo_compiler.backends.registry import BackendRegistry, get_active_backend

    active = get_active_backend()
    target = (
        BackendRegistry.get("pure_python")
        if describe_callable_name(active) in ("SparseCodeGenerator", "SparseGenerator")
        else active
    )
    return target.get_eager_adapter()


class _SparseAddUfuncBridge:
    """Strongly-typed bridge for dense `add` universal-function operations (`reduceat`, `at`)."""

    def reduceat(self, array: BackendArg, indices: BackendArg) -> EagerTensorProtocol:
        """Perform local segmented sum reduction along axis 0 at `indices`.

        Args:
            array (BackendArg): Input dense value array.
            indices (BackendArg): Segment split indices.

        Returns:
            EagerTensorProtocol: Reduced segment sums.
        """
        return _active_dense_adapter().require_op("add.reduceat")(array, indices)

    def at(self, a: BackendArg, indices: BackendArg, b: BackendArg) -> None:
        """Perform unbuffered in-place addition on `a` at `indices`.

        Args:
            a (BackendArg): Target accumulator array mutated in place.
            indices (BackendArg): Destination index array.
            b (BackendArg): Values added at `indices`.
        """
        _active_dense_adapter().require_op("add.at")(a, indices, b)


class _SparseRandomGenerator:
    """Strongly-typed wrapper around a dense backend pseudo-random number generator."""

    def __init__(self, generator: EagerTensorProtocol) -> None:
        """Initialize the random generator wrapper.

        Args:
            generator (EagerTensorProtocol): Underlying backend RNG stream object.
        """
        self._generator: EagerTensorProtocol = generator

    def uniform(self, low: float = 0.0, high: float = 1.0, size: BackendArg = None) -> EagerTensorProtocol:
        """Draw samples from a continuous uniform distribution over `[low, high)`.

        Args:
            low (float): Lower boundary of the output interval.
            high (float): Upper boundary of the output interval.
            size (BackendArg): Output shape specification.

        Returns:
            EagerTensorProtocol: Drawn uniform random samples.
        """
        return adapt_backend_module(self._generator).require_op("uniform")(low, high, size=size)


class _SparseRandomBridge:
    """Strongly-typed bridge for the dense backend `random` sub-namespace."""

    def default_rng(self, seed: int | None = None) -> _SparseRandomGenerator:
        """Construct a new pseudo-random number generator with optional `seed`.

        Args:
            seed (int | None): Optional integer seed for reproducible sampling.

        Returns:
            _SparseRandomGenerator: Wrapped random number generator instance.
        """
        return _SparseRandomGenerator(_active_dense_adapter().require_op("random.default_rng")(seed))


class _SparseDenseBackendBridge:
    """Explicit strongly-typed bridge delegating dense array operations to `_active_dense_adapter()`."""

    __name__: str = "sparse_dense_bridge"

    def __init__(self) -> None:
        """Initialize sub-namespace bridges for `add` ufunc helpers and `random` sampling."""
        self._add: _SparseAddUfuncBridge = _SparseAddUfuncBridge()
        self._random: _SparseRandomBridge = _SparseRandomBridge()

    @property
    def add(self) -> _SparseAddUfuncBridge:
        """Return the `add` universal-function helper bridge.

        Returns:
            _SparseAddUfuncBridge: Bridge exposing `reduceat` and `at`.
        """
        return self._add

    @property
    def random(self) -> _SparseRandomBridge:
        """Return the `random` sub-namespace helper bridge.

        Returns:
            _SparseRandomBridge: Bridge exposing `default_rng`.
        """
        return self._random

    @property
    def int64(self) -> BackendArg:
        """Return the 64-bit signed integer dtype of the active dense backend.

        Returns:
            BackendArg: Backend `int64` dtype descriptor.
        """
        return _active_dense_adapter().require_symbol("int64")

    @property
    def float32(self) -> BackendArg:
        """Return the 32-bit floating-point dtype of the active dense backend.

        Returns:
            BackendArg: Backend `float32` dtype descriptor.
        """
        return _active_dense_adapter().require_symbol("float32")

    @property
    def float64(self) -> BackendArg:
        """Return the 64-bit floating-point dtype of the active dense backend.

        Returns:
            BackendArg: Backend `float64` dtype descriptor.
        """
        return _active_dense_adapter().require_symbol("float64")

    @property
    def integer(self) -> BackendArg:
        """Return the abstract integer dtype category of the active dense backend.

        Returns:
            BackendArg: Backend `integer` dtype category.
        """
        return _active_dense_adapter().require_symbol("integer")

    @property
    def number(self) -> type:
        """Return the numeric scalar base type of the active dense backend.

        Returns:
            type: Backend scalar numeric class.
        """
        sym: EagerTensorProtocol | type = _active_dense_adapter().require_symbol("number")
        return sym if isinstance(sym, type) else float

    @property
    def ndarray(self) -> type:
        """Return the concrete dense multidimensional array class of the active backend.

        Returns:
            type: Concrete dense array type.
        """
        sym: EagerTensorProtocol | type = _active_dense_adapter().require_symbol("ndarray")
        return sym if isinstance(sym, type) else BackendArrayProtocol

    @property
    def inf(self) -> float:
        """Return positive IEEE 754 floating-point infinity from the active backend.

        Returns:
            float: Positive infinity constant.
        """
        return coerce_float(_active_dense_adapter().require_symbol("inf"))

    def abs(self, x: BackendArg) -> EagerTensorProtocol:
        """Compute element-wise absolute value.

        Args:
            x (BackendArg): Input dense array.

        Returns:
            EagerTensorProtocol: Element-wise magnitude array.
        """
        return _active_dense_adapter().require_op("abs")(x)

    def any(self, a: BackendArg) -> bool:
        """Test whether any array element evaluates to True.

        Args:
            a (BackendArg): Input boolean or numeric array.

        Returns:
            bool: True if at least one element is non-zero.
        """
        return bool(_active_dense_adapter().require_op("any")(a))

    def arange(self, stop: int, dtype: BackendArg = None) -> EagerTensorProtocol:
        """Return evenly spaced values within `[0, stop)`.

        Args:
            stop (int): End of interval (exclusive).
            dtype (BackendArg): Optional output data type.

        Returns:
            EagerTensorProtocol: 1-D range array.
        """
        fn = _active_dense_adapter().require_op("arange")
        return fn(stop) if dtype is None else fn(stop, dtype=dtype)

    def argsort(self, a: BackendArg) -> EagerTensorProtocol:
        """Return indices that would sort `a`.

        Args:
            a (BackendArg): Input 1-D array.

        Returns:
            EagerTensorProtocol: Array of sort-order indices.
        """
        return _active_dense_adapter().require_op("argsort")(a)

    def array(self, data: BackendArg, dtype: BackendArg = None) -> EagerTensorProtocol:
        """Construct a dense array from `data`.

        Args:
            data (BackendArg): Input array or sequence.
            dtype (BackendArg): Optional target data type.

        Returns:
            EagerTensorProtocol: Constructed dense array.
        """
        fn = _active_dense_adapter().require_op("array")
        return fn(data) if dtype is None else fn(data, dtype=dtype)

    def asarray(self, data: BackendArg, dtype: BackendArg = None) -> EagerTensorProtocol:
        """Convert `data` into a dense backend array.

        Args:
            data (BackendArg): Input array, sequence, or scalar.
            dtype (BackendArg): Optional target data type.

        Returns:
            EagerTensorProtocol: Dense backend array view or copy.
        """
        return _active_dense_adapter().asarray(data, dtype=dtype)

    def atleast_1d(self, ary: BackendArg) -> EagerTensorProtocol:
        """View input as an array with at least one dimension.

        Args:
            ary (BackendArg): Input scalar or array.

        Returns:
            EagerTensorProtocol: At-least-1D array.
        """
        return _active_dense_adapter().require_op("atleast_1d")(ary)

    def atleast_2d(self, ary: BackendArg) -> EagerTensorProtocol:
        """View input as an array with at least two dimensions.

        Args:
            ary (BackendArg): Input scalar, 1-D, or N-D array.

        Returns:
            EagerTensorProtocol: At-least-2D array.
        """
        return _active_dense_adapter().require_op("atleast_2d")(ary)

    def bincount(self, x: BackendArg, minlength: int = 0) -> EagerTensorProtocol:
        """Count number of occurrences of each non-negative integer value in `x`.

        Args:
            x (BackendArg): 1-D non-negative integer array.
            minlength (int): Minimum number of bins in the output array.

        Returns:
            EagerTensorProtocol: Bin count array.
        """
        return _active_dense_adapter().require_op("bincount")(x, minlength=minlength)

    def broadcast_to(self, array: BackendArg, shape: tuple[int, ...]) -> EagerTensorProtocol:
        """Broadcast `array` to a new `shape`.

        Args:
            array (BackendArg): Array to broadcast.
            shape (tuple[int, ...]): Target broadcast shape.

        Returns:
            EagerTensorProtocol: Broadcasted array view.
        """
        return _active_dense_adapter().require_op("broadcast_to")(array, shape)

    def concatenate(self, arrays: Sequence[BackendArg]) -> EagerTensorProtocol:
        """Join a sequence of arrays along axis 0.

        Args:
            arrays (Sequence[BackendArg]): Sequence of arrays to concatenate.

        Returns:
            EagerTensorProtocol: Concatenated array.
        """
        return _active_dense_adapter().require_op("concatenate")(arrays)

    def cumsum(self, a: BackendArg) -> EagerTensorProtocol:
        """Return the cumulative sum of elements in `a`.

        Args:
            a (BackendArg): Input array.

        Returns:
            EagerTensorProtocol: Cumulative sum array.
        """
        return _active_dense_adapter().require_op("cumsum")(a)

    def diff(self, a: BackendArg) -> EagerTensorProtocol:
        """Calculate the first discrete difference along the last axis.

        Args:
            a (BackendArg): Input array.

        Returns:
            EagerTensorProtocol: Discrete differences array.
        """
        return _active_dense_adapter().require_op("diff")(a)

    def empty(self, shape: tuple[int, ...], dtype: BackendArg = None) -> EagerTensorProtocol:
        """Allocate an uninitialized array of given `shape` and `dtype`.

        Args:
            shape (tuple[int, ...]): Dimensions of the empty array.
            dtype (BackendArg): Optional desired output data-type.

        Returns:
            EagerTensorProtocol: Uninitialized dense array.
        """
        fn = _active_dense_adapter().require_op("empty")
        return fn(shape) if dtype is None else fn(shape, dtype=dtype)

    def exp(self, x: BackendArg) -> EagerTensorProtocol:
        """Calculate the exponential of all elements in `x`.

        Args:
            x (BackendArg): Input array or scalar.

        Returns:
            EagerTensorProtocol: Element-wise exponential result.
        """
        return _active_dense_adapter().require_op("exp")(x)

    def full(
        self,
        shape: tuple[int, ...] | int,
        fill_value: BackendArg,
        dtype: BackendArg = None,
    ) -> EagerTensorProtocol:
        """Return a new array of `shape` filled with `fill_value`.

        Args:
            shape (tuple[int, ...] | int): Shape of the new array.
            fill_value (BackendArg): Fill scalar value.
            dtype (BackendArg): Optional desired data-type.

        Returns:
            EagerTensorProtocol: Constant-filled dense array.
        """
        fn = _active_dense_adapter().require_op("full")
        return fn(shape, fill_value) if dtype is None else fn(shape, fill_value, dtype=dtype)

    def hstack(self, tup: Sequence[BackendArg]) -> EagerTensorProtocol:
        """Stack arrays in sequence horizontally (column wise).

        Args:
            tup (Sequence[BackendArg]): Sequence of arrays to stack.

        Returns:
            EagerTensorProtocol: Horizontally stacked array.
        """
        return _active_dense_adapter().require_op("hstack")(tup)

    def intersect1d(
        self,
        ar1: BackendArg,
        ar2: BackendArg,
        return_indices: bool = False,
    ) -> EagerTensorProtocol:
        """Find the sorted intersection of two 1-D arrays.

        Args:
            ar1 (BackendArg): First input array.
            ar2 (BackendArg): Second input array.
            return_indices (bool): Whether to also return first-occurrence indices.

        Returns:
            EagerTensorProtocol: Intersection array or `(common, idx1, idx2)` tuple.
        """
        return _active_dense_adapter().require_op("intersect1d")(ar1, ar2, return_indices=return_indices)

    def issubdtype(self, arg1: BackendArg, arg2: BackendArg) -> bool:
        """Return True if `arg1` is lower/equal in the dtype hierarchy to `arg2`.

        Args:
            arg1 (BackendArg): Candidate dtype or scalar type.
            arg2 (BackendArg): Upper-bound dtype category.

        Returns:
            bool: True when `arg1` is a sub-dtype of `arg2`.
        """
        return bool(_active_dense_adapter().require_op("issubdtype")(arg1, arg2))

    def lexsort(self, keys: Sequence[BackendArg]) -> EagerTensorProtocol:
        """Perform an indirect stable sort using a sequence of sort keys.

        Args:
            keys (Sequence[BackendArg]): Sequence of 1-D key arrays (primary key last).

        Returns:
            EagerTensorProtocol: Integer index array sorting `keys` lexicographically.
        """
        return _active_dense_adapter().require_op("lexsort")(keys)

    def matmul(self, x1: BackendArg, x2: BackendArg) -> EagerTensorProtocol:
        """Compute the matrix product of two dense arrays.

        Args:
            x1 (BackendArg): Left matrix operand.
            x2 (BackendArg): Right matrix operand.

        Returns:
            EagerTensorProtocol: Matrix product array.
        """
        return _active_dense_adapter().require_op("matmul")(x1, x2)

    def nonzero(self, a: BackendArg) -> EagerTensorProtocol:
        """Return the indices of the elements that are non-zero.

        Args:
            a (BackendArg): Input array or boolean mask.

        Returns:
            EagerTensorProtocol: Tuple of index arrays per dimension.
        """
        return _active_dense_adapter().require_op("nonzero")(a)

    def not_equal(self, x1: BackendArg, x2: BackendArg) -> EagerTensorProtocol:
        """Return `(x1 != x2)` element-wise as a dense boolean array.

        Args:
            x1 (BackendArg): Left comparison operand.
            x2 (BackendArg): Right comparison operand.

        Returns:
            EagerTensorProtocol: Element-wise inequality mask.
        """
        return _active_dense_adapter().require_op("not_equal")(x1, x2)

    def ones(self, shape: tuple[int, ...] | int, dtype: BackendArg = None) -> EagerTensorProtocol:
        """Return a new array of `shape` filled with ones.

        Args:
            shape (tuple[int, ...] | int): Shape of the new array.
            dtype (BackendArg): Optional desired data-type.

        Returns:
            EagerTensorProtocol: One-filled dense array.
        """
        fn = _active_dense_adapter().require_op("ones")
        return fn(shape) if dtype is None else fn(shape, dtype=dtype)

    def promote_types(self, type1: BackendArg, type2: BackendArg) -> BackendArg:
        """Return the smallest data type to which both `type1` and `type2` may be safely cast.

        Args:
            type1 (BackendArg): First data type.
            type2 (BackendArg): Second data type.

        Returns:
            BackendArg: Promoted data type descriptor.
        """
        return _active_dense_adapter().require_op("promote_types")(type1, type2)

    def ravel_multi_index(self, multi_index: Sequence[BackendArg], dims: tuple[int, ...]) -> EagerTensorProtocol:
        """Convert a tuple of coordinate arrays into an array of flat indices.

        Args:
            multi_index (Sequence[BackendArg]): Per-axis integer coordinate arrays.
            dims (tuple[int, ...]): Shape of array into which indices from `multi_index` apply.

        Returns:
            EagerTensorProtocol: 1-D flat index array.
        """
        return _active_dense_adapter().require_op("ravel_multi_index")(multi_index, dims)

    def repeat(self, a: BackendArg, repeats: BackendArg) -> EagerTensorProtocol:
        """Repeat each element of `a` according to `repeats`.

        Args:
            a (BackendArg): Input array.
            repeats (BackendArg): Repetition counts for each element.

        Returns:
            EagerTensorProtocol: Repeated output array.
        """
        return _active_dense_adapter().require_op("repeat")(a, repeats)

    def sqrt(self, x: BackendArg) -> EagerTensorProtocol:
        """Return the non-negative square-root of an array, element-wise.

        Args:
            x (BackendArg): Input array.

        Returns:
            EagerTensorProtocol: Element-wise square-root array.
        """
        return _active_dense_adapter().require_op("sqrt")(x)

    def stack(self, arrays: Sequence[BackendArg], axis: int = 0) -> EagerTensorProtocol:
        """Join a sequence of arrays along a new axis.

        Args:
            arrays (Sequence[BackendArg]): Sequence of arrays of identical shape.
            axis (int): Axis in the result array along which inputs are stacked.

        Returns:
            EagerTensorProtocol: Stacked dense array.
        """
        return _active_dense_adapter().require_op("stack")(arrays, axis=axis)

    def sum(self, a: BackendArg) -> EagerTensorProtocol:
        """Sum array elements over all axes.

        Args:
            a (BackendArg): Elements to sum.

        Returns:
            EagerTensorProtocol: Scalar sum result.
        """
        return _active_dense_adapter().require_op("sum")(a)

    def unique(self, ar: BackendArg, return_index: bool = False) -> EagerTensorProtocol:
        """Find the sorted unique elements of an array.

        Args:
            ar (BackendArg): Input array.
            return_index (bool): If True, also return the indices of `ar` yielding the unique array.

        Returns:
            EagerTensorProtocol: Sorted unique elements (or `(unique, indices)` when `return_index=True`).
        """
        fn = _active_dense_adapter().require_op("unique")
        return fn(ar, return_index=True) if return_index else fn(ar)

    def unravel_index(self, indices: BackendArg, shape: tuple[int, ...]) -> EagerTensorProtocol:
        """Convert a flat index array into a tuple of coordinate arrays.

        Args:
            indices (BackendArg): Integer array of flat indices.
            shape (tuple[int, ...]): Shape of the target multidimensional array.

        Returns:
            EagerTensorProtocol: Tuple of coordinate arrays per dimension.
        """
        return _active_dense_adapter().require_op("unravel_index")(indices, shape)

    def vstack(self, tup: BackendArg | Sequence[BackendArg]) -> EagerTensorProtocol:
        """Stack arrays in sequence vertically (row wise).

        Args:
            tup (BackendArg | Sequence[BackendArg]): Sequence or tuple of arrays to stack.

        Returns:
            EagerTensorProtocol: Vertically stacked 2-D array.
        """
        return _active_dense_adapter().require_op("vstack")(tup)

    def where(self, condition: BackendArg, x: BackendArg, y: BackendArg) -> EagerTensorProtocol:
        """Select elements from `x` or `y` depending on `condition`.

        Args:
            condition (BackendArg): Boolean condition array.
            x (BackendArg): Values selected where `condition` is True.
            y (BackendArg): Values selected where `condition` is False.

        Returns:
            EagerTensorProtocol: Selected output array.
        """
        return _active_dense_adapter().require_op("where")(condition, x, y)

    def zeros(self, shape: tuple[int, ...] | int, dtype: BackendArg = None) -> EagerTensorProtocol:
        """Return a new array of `shape` filled with zeros.

        Args:
            shape (tuple[int, ...] | int): Shape of the new array.
            dtype (BackendArg): Optional desired data-type.

        Returns:
            EagerTensorProtocol: Zero-filled dense array.
        """
        fn = _active_dense_adapter().require_op("zeros")
        return fn(shape) if dtype is None else fn(shape, dtype=dtype)

    def zeros_like(self, a: BackendArg, dtype: BackendArg = None) -> EagerTensorProtocol:
        """Return an array of zeros with the same shape and type as `a`.

        Args:
            a (BackendArg): Reference array defining shape and default data-type.
            dtype (BackendArg): Optional override for result data-type.

        Returns:
            EagerTensorProtocol: Zero-filled dense array matching `a`.
        """
        fn = _active_dense_adapter().require_op("zeros_like")
        return fn(a) if dtype is None else fn(a, dtype=dtype)


_SP_BACKEND: _SparseDenseBackendBridge = _SparseDenseBackendBridge()


class COOTensor:
    """Dedicated multidimensional Sparse Coordinate (COO) Tensor implementation."""

    def __init__(
        self,
        indices: BackendArg,
        values: BackendArg,
        shape: tuple[int, ...],
    ) -> None:
        """Initialize a Sparse COO Tensor.

        Args:
            indices (BackendArg): Integer coordinate array of shape (ndim, nnz).
            values (BackendArg): Data array of shape (nnz,).
            shape (tuple[int, ...]): Shape of the full dense tensor.
        """
        self.shape: tuple[int, ...] = tuple(int(s) for s in shape)
        self.ndim: int = len(self.shape)

        indices_arr: EagerTensorProtocol = _SP_BACKEND.asarray(indices)
        if not _SP_BACKEND.issubdtype(indices_arr.dtype, _SP_BACKEND.integer):
            indices_arr = indices_arr.astype(_SP_BACKEND.int64)
        if indices_arr.ndim == 1:
            if self.ndim == 1:
                indices_arr = indices_arr.reshape(1, -1)
            else:
                indices_arr = indices_arr.reshape(self.ndim, -1)

        self.indices: EagerTensorProtocol = indices_arr
        self.values: EagerTensorProtocol = _SP_BACKEND.asarray(values)
        self.coords: EagerTensorProtocol = self.indices
        self.data: EagerTensorProtocol = self.values
        self.nnz: int = int(self.values.shape[0])

    @property
    def dtype(self) -> BackendArg:
        """Get the data type of the sparse tensor values.

        Returns:
            _SP_BACKEND.dtype: The underlying value dtype.
        """
        return self.values.dtype

    @property
    def size(self) -> int:
        """Get the total number of elements in the dense representation.

        Returns:
            int: The product of the dimension sizes.
        """
        prod: int = 1
        for s in self.shape:
            prod *= s
        return prod

    @classmethod
    def from_dense(cls, arr: BackendArg) -> COOTensor:
        """Construct a COOTensor from a dense NumPy array.

        Args:
            arr (BackendArg): Input dense array.

        Returns:
            COOTensor: Sparse COO representation of non-zero elements.
        """
        arr_np: EagerTensorProtocol = _SP_BACKEND.asarray(arr)
        if arr_np.ndim == 0:
            arr_np_1d: EagerTensorProtocol = _SP_BACKEND.atleast_1d(arr_np)
            nonzero_mask_0d = arr_np_1d != 0
            indices_0d: EagerTensorProtocol = _SP_BACKEND.empty(
                (0, int(_SP_BACKEND.sum(nonzero_mask_0d))), dtype=_SP_BACKEND.int64
            )
            values_0d: EagerTensorProtocol = arr_np_1d[nonzero_mask_0d]
            return cls(indices=indices_0d, values=values_0d, shape=())

        nonzero_mask = arr_np != 0
        indices: EagerTensorProtocol = _SP_BACKEND.vstack(_SP_BACKEND.nonzero(nonzero_mask))
        values: EagerTensorProtocol = arr_np[nonzero_mask]
        return cls(indices=indices, values=values, shape=arr_np.shape)

    def to_dense(self) -> EagerTensorProtocol:
        """Convert this sparse COO tensor into a dense NumPy array.

        Returns:
            _SP_BACKEND.ndarray: The dense tensor array.
        """
        if self.ndim == 0:
            val = self.values[0] if self.nnz > 0 else 0
            return _SP_BACKEND.array(val, dtype=self.dtype)

        dense: EagerTensorProtocol = _SP_BACKEND.zeros(self.shape, dtype=self.dtype)
        if self.nnz > 0:
            coords_tuple: tuple[BackendArg, ...] = tuple(self.indices[i] for i in range(self.ndim))
            dense[coords_tuple] = self.values
        return dense

    def astype(self, dtype: BackendArg | str) -> COOTensor:
        """Cast tensor values to a new data type.

        Args:
            dtype (BackendArg | str): Target data type.

        Returns:
            COOTensor: A new COOTensor with converted values.
        """
        return COOTensor(
            indices=self.indices.copy(),
            values=self.values.astype(dtype),
            shape=self.shape,
        )

    def to_csr(self) -> CSRTensor:
        """Convert this COOTensor directly to a CSRTensor without dense materialization.

        Returns:
            CSRTensor: Equivalent CSR representation.
        """
        return coo_to_csr(self)

    def to_csc(self) -> CSCTensor:
        """Convert this COOTensor directly to a CSCTensor without dense materialization.

        Returns:
            CSCTensor: Equivalent CSC representation.
        """
        return coo_to_csc(self)

    def __repr__(self) -> str:
        """Get string representation of the COOTensor.

        Returns:
            str: Representation string.
        """
        return f"<COOTensor shape={self.shape} nnz={self.nnz} dtype={self.dtype}>"


class CSRTensor:
    """Compressed Sparse Row (CSR) 2D matrix implementation."""

    def __init__(
        self,
        data: BackendArg,
        indices: BackendArg,
        indptr: BackendArg,
        shape: tuple[int, int],
    ) -> None:
        """Initialize a CSRTensor.

        Args:
            data (BackendArg): Non-zero element values of shape (nnz,).
            indices (BackendArg): Column indices of shape (nnz,).
            indptr (BackendArg): Row index pointers of shape (nrows + 1,).
            shape (tuple[int, int]): Matrix dimensions (nrows, ncols).
        """
        self.data: EagerTensorProtocol = _SP_BACKEND.asarray(data)
        self.indices: EagerTensorProtocol = _SP_BACKEND.asarray(indices, dtype=_SP_BACKEND.int64)
        self.indptr: EagerTensorProtocol = _SP_BACKEND.asarray(indptr, dtype=_SP_BACKEND.int64)
        self.shape: tuple[int, int] = (int(shape[0]), int(shape[1]))
        self.ndim: int = 2
        self.nnz: int = int(self.data.shape[0])

    @property
    def dtype(self) -> BackendArg:
        """Get the data type of the sparse tensor values.

        Returns:
            _SP_BACKEND.dtype: The underlying value dtype.
        """
        return self.data.dtype

    @classmethod
    def from_dense(cls, arr: BackendArg) -> CSRTensor:
        """Construct a CSRTensor from a dense 2D NumPy array.

        Args:
            arr (BackendArg): Dense 2D array.

        Returns:
            CSRTensor: Compressed Sparse Row representation.
        """
        arr_2d = _SP_BACKEND.atleast_2d(arr)
        nrows, ncols = arr_2d.shape
        indptr: list[int] = [0]
        indices: list[int] = []
        data: list[BackendArg] = []
        for r in range(nrows):
            for c in range(ncols):
                val: BackendArg = arr_2d[r, c]
                if val != 0:
                    indices.append(c)
                    data.append(val)
            indptr.append(len(data))
        return cls(
            data=_SP_BACKEND.array(data, dtype=arr_2d.dtype),
            indices=_SP_BACKEND.array(indices, dtype=_SP_BACKEND.int64),
            indptr=_SP_BACKEND.array(indptr, dtype=_SP_BACKEND.int64),
            shape=(nrows, ncols),
        )

    @classmethod
    def from_coo(cls, coo: COOTensor) -> CSRTensor:
        """Construct a CSRTensor directly from a COOTensor without dense materialization.

        Args:
            coo (COOTensor): Source COO tensor.

        Returns:
            CSRTensor: Equivalent CSR representation.
        """
        return coo_to_csr(coo)

    def to_dense(self) -> EagerTensorProtocol:
        """Convert this CSRTensor into a dense 2D NumPy array.

        Returns:
            _SP_BACKEND.ndarray: The dense matrix array.
        """
        nrows, ncols = self.shape
        dense = _SP_BACKEND.zeros((nrows, ncols), dtype=self.dtype)
        for r in range(nrows):
            start = int(self.indptr[r])
            end = int(self.indptr[r + 1])
            for idx in range(start, end):
                dense[r, self.indices[idx]] = self.data[idx]
        return dense

    def to_coo(self) -> COOTensor:
        """Convert this CSRTensor directly to a COOTensor without dense materialization.

        Returns:
            COOTensor: Equivalent COO representation.
        """
        return csr_to_coo(self)

    def to_csc(self) -> CSCTensor:
        """Convert this CSRTensor directly to a CSCTensor without dense materialization.

        Returns:
            CSCTensor: Equivalent CSC representation.
        """
        return csr_to_csc(self)

    def __repr__(self) -> str:
        """Get string representation of the CSRTensor.

        Returns:
            str: Representation string.
        """
        return f"<CSRTensor shape={self.shape} nnz={self.nnz} dtype={self.dtype}>"


class CSCTensor:
    """Compressed Sparse Column (CSC) 2D matrix implementation."""

    def __init__(
        self,
        data: BackendArg,
        indices: BackendArg,
        indptr: BackendArg,
        shape: tuple[int, int],
    ) -> None:
        """Initialize a CSCTensor.

        Args:
            data (BackendArg): Non-zero element values of shape (nnz,).
            indices (BackendArg): Row indices of shape (nnz,).
            indptr (BackendArg): Column index pointers of shape (ncols + 1,).
            shape (tuple[int, int]): Matrix dimensions (nrows, ncols).
        """
        self.data: EagerTensorProtocol = _SP_BACKEND.asarray(data)
        self.indices: EagerTensorProtocol = _SP_BACKEND.asarray(indices, dtype=_SP_BACKEND.int64)
        self.indptr: EagerTensorProtocol = _SP_BACKEND.asarray(indptr, dtype=_SP_BACKEND.int64)
        self.shape: tuple[int, int] = (int(shape[0]), int(shape[1]))
        self.ndim: int = 2
        self.nnz: int = int(self.data.shape[0])

    @property
    def dtype(self) -> BackendArg:
        """Get the data type of the sparse tensor values.

        Returns:
            _SP_BACKEND.dtype: The underlying value dtype.
        """
        return self.data.dtype

    @classmethod
    def from_dense(cls, arr: BackendArg) -> CSCTensor:
        """Construct a CSCTensor from a dense 2D NumPy array.

        Args:
            arr (BackendArg): Dense 2D array.

        Returns:
            CSCTensor: Compressed Sparse Column representation.
        """
        arr_2d = _SP_BACKEND.atleast_2d(arr)
        nrows, ncols = arr_2d.shape
        indptr: list[int] = [0]
        indices: list[int] = []
        data: list[BackendArg] = []
        for c in range(ncols):
            for r in range(nrows):
                val: BackendArg = arr_2d[r, c]
                if val != 0:
                    indices.append(r)
                    data.append(val)
            indptr.append(len(data))
        return cls(
            data=_SP_BACKEND.array(data, dtype=arr_2d.dtype),
            indices=_SP_BACKEND.array(indices, dtype=_SP_BACKEND.int64),
            indptr=_SP_BACKEND.array(indptr, dtype=_SP_BACKEND.int64),
            shape=(nrows, ncols),
        )

    @classmethod
    def from_coo(cls, coo: COOTensor) -> CSCTensor:
        """Construct a CSCTensor directly from a COOTensor without dense materialization.

        Args:
            coo (COOTensor): Source COO tensor.

        Returns:
            CSCTensor: Equivalent CSC representation.
        """
        return coo_to_csc(coo)

    def to_dense(self) -> EagerTensorProtocol:
        """Convert this CSCTensor into a dense 2D NumPy array.

        Returns:
            _SP_BACKEND.ndarray: The dense matrix array.
        """
        nrows, ncols = self.shape
        dense = _SP_BACKEND.zeros((nrows, ncols), dtype=self.dtype)
        for c in range(ncols):
            start = int(self.indptr[c])
            end = int(self.indptr[c + 1])
            for idx in range(start, end):
                dense[self.indices[idx], c] = self.data[idx]
        return dense

    def to_coo(self) -> COOTensor:
        """Convert this CSCTensor directly to a COOTensor without dense materialization.

        Returns:
            COOTensor: Equivalent COO representation.
        """
        return csc_to_coo(self)

    def to_csr(self) -> CSRTensor:
        """Convert this CSCTensor directly to a CSRTensor without dense materialization.

        Returns:
            CSRTensor: Equivalent CSR representation.
        """
        return csc_to_csr(self)

    def __repr__(self) -> str:
        """Get string representation of the CSCTensor.

        Returns:
            str: Representation string.
        """
        return f"<CSCTensor shape={self.shape} nnz={self.nnz} dtype={self.dtype}>"


def coo_to_csr(coo: COOTensor) -> CSRTensor:
    """Convert a 2D COOTensor directly to a CSRTensor without dense materialization.

    Args:
        coo (COOTensor): Source sparse COO tensor.

    Returns:
        CSRTensor: Equivalent CSR representation.

    Raises:
        ValueError: If coo is not a 2D tensor.
    """
    if coo.ndim != 2:
        msg = f"CSR conversion requires 2D tensor, got shape {coo.shape}"
        raise ValueError(msg)
    nrows, ncols = coo.shape
    if coo.nnz == 0:
        return CSRTensor(
            data=_SP_BACKEND.empty((0,), dtype=coo.dtype),
            indices=_SP_BACKEND.empty((0,), dtype=_SP_BACKEND.int64),
            indptr=_SP_BACKEND.zeros(nrows + 1, dtype=_SP_BACKEND.int64),
            shape=(nrows, ncols),
        )
    rows = coo.indices[0]
    cols = coo.indices[1]
    order = _SP_BACKEND.lexsort((cols, rows))
    sorted_rows = rows[order]
    sorted_cols = cols[order]
    sorted_data = coo.values[order]

    counts = _SP_BACKEND.bincount(sorted_rows, minlength=nrows)
    indptr = _SP_BACKEND.zeros(nrows + 1, dtype=_SP_BACKEND.int64)
    indptr[1:] = _SP_BACKEND.cumsum(counts)

    return CSRTensor(
        data=sorted_data,
        indices=sorted_cols,
        indptr=indptr,
        shape=(nrows, ncols),
    )


def coo_to_csc(coo: COOTensor) -> CSCTensor:
    """Convert a 2D COOTensor directly to a CSCTensor without dense materialization.

    Args:
        coo (COOTensor): Source sparse COO tensor.

    Returns:
        CSCTensor: Equivalent CSC representation.

    Raises:
        ValueError: If coo is not a 2D tensor.
    """
    if coo.ndim != 2:
        msg = f"CSC conversion requires 2D tensor, got shape {coo.shape}"
        raise ValueError(msg)
    nrows, ncols = coo.shape
    if coo.nnz == 0:
        return CSCTensor(
            data=_SP_BACKEND.empty((0,), dtype=coo.dtype),
            indices=_SP_BACKEND.empty((0,), dtype=_SP_BACKEND.int64),
            indptr=_SP_BACKEND.zeros(ncols + 1, dtype=_SP_BACKEND.int64),
            shape=(nrows, ncols),
        )
    rows = coo.indices[0]
    cols = coo.indices[1]
    order = _SP_BACKEND.lexsort((rows, cols))
    sorted_rows = rows[order]
    sorted_cols = cols[order]
    sorted_data = coo.values[order]

    counts = _SP_BACKEND.bincount(sorted_cols, minlength=ncols)
    indptr = _SP_BACKEND.zeros(ncols + 1, dtype=_SP_BACKEND.int64)
    indptr[1:] = _SP_BACKEND.cumsum(counts)

    return CSCTensor(
        data=sorted_data,
        indices=sorted_rows,
        indptr=indptr,
        shape=(nrows, ncols),
    )


def csr_to_coo(csr: CSRTensor) -> COOTensor:
    """Convert a CSRTensor directly to a COOTensor without dense materialization.

    Args:
        csr (CSRTensor): Source sparse CSR tensor.

    Returns:
        COOTensor: Equivalent COO representation.
    """
    nrows, _ = csr.shape
    diffs = _SP_BACKEND.diff(csr.indptr)
    row_indices = (
        _SP_BACKEND.repeat(_SP_BACKEND.arange(nrows, dtype=_SP_BACKEND.int64), diffs)
        if csr.nnz > 0
        else _SP_BACKEND.empty((0,), dtype=_SP_BACKEND.int64)
    )
    coords = (
        _SP_BACKEND.vstack([row_indices, csr.indices])
        if csr.nnz > 0
        else _SP_BACKEND.empty((2, 0), dtype=_SP_BACKEND.int64)
    )
    return COOTensor(indices=coords, values=csr.data.copy(), shape=csr.shape)


def csr_to_csc(csr: CSRTensor) -> CSCTensor:
    """Convert a CSRTensor directly to a CSCTensor without dense materialization.

    Args:
        csr (CSRTensor): Source sparse CSR tensor.

    Returns:
        CSCTensor: Equivalent CSC representation.
    """
    return coo_to_csc(csr_to_coo(csr))


def csc_to_coo(csc: CSCTensor) -> COOTensor:
    """Convert a CSCTensor directly to a COOTensor without dense materialization.

    Args:
        csc (CSCTensor): Source sparse CSC tensor.

    Returns:
        COOTensor: Equivalent COO representation.
    """
    _, ncols = csc.shape
    diffs = _SP_BACKEND.diff(csc.indptr)
    col_indices = (
        _SP_BACKEND.repeat(_SP_BACKEND.arange(ncols, dtype=_SP_BACKEND.int64), diffs)
        if csc.nnz > 0
        else _SP_BACKEND.empty((0,), dtype=_SP_BACKEND.int64)
    )
    coords = (
        _SP_BACKEND.vstack([csc.indices, col_indices])
        if csc.nnz > 0
        else _SP_BACKEND.empty((2, 0), dtype=_SP_BACKEND.int64)
    )
    return COOTensor(indices=coords, values=csc.data.copy(), shape=csc.shape)


def csc_to_csr(csc: CSCTensor) -> CSRTensor:
    """Convert a CSCTensor directly to a CSRTensor without dense materialization.

    Args:
        csc (CSCTensor): Source sparse CSC tensor.

    Returns:
        CSRTensor: Equivalent CSR representation.
    """
    return coo_to_csr(csc_to_coo(csc))


_T = typing.TypeVar("_T")


def zeros(cls: type[_T] | None, /, shape: tuple[int, ...]) -> COOTensor:
    """Create a Sparse COO tensor of all zeros.

    Args:
        cls (type | None): The backend class context.
        shape (tuple[int, ...]): The shape of the tensor.

    Returns:
        COOTensor: An empty sparse tensor with zero non-zero elements.
    """
    del cls
    ndim: int = len(shape)
    indices: EagerTensorProtocol = _SP_BACKEND.empty((ndim, 0), dtype=_SP_BACKEND.int64)
    values: EagerTensorProtocol = _SP_BACKEND.empty((0,), dtype=_SP_BACKEND.float32)
    return COOTensor(indices=indices, values=values, shape=shape)


def array(
    cls: type[_T] | None,
    /,
    data: Sequence[float] | BackendArg | COOTensor,
    dtype: BackendArg | str | None = None,
) -> COOTensor:
    """Create a Sparse COO tensor from input data.

    Args:
        cls (type | None): The backend class context.
        data (Sequence[float] | BackendArg | COOTensor): The input tensor data.
        dtype (BackendArg | str | None): Target data type.

    Returns:
        COOTensor: The constructed Sparse COO tensor.
    """
    del cls
    if isinstance(data, COOTensor):
        if dtype is not None:
            return data.astype(dtype)
        return data

    dense: EagerTensorProtocol = _SP_BACKEND.asarray(data)
    if dtype is not None:
        dense = dense.astype(dtype)
    return COOTensor.from_dense(dense)


def asarray(cls: type[_T] | None, /, data: Sequence[float] | BackendArg | COOTensor) -> COOTensor:
    """Convert input data to a Sparse COO tensor.

    Args:
        cls (type | None): The backend class context.
        data (Sequence[float] | BackendArg | COOTensor): The input data.

    Returns:
        COOTensor: The Sparse COO tensor representation.
    """
    del cls
    if isinstance(data, COOTensor):
        return data
    return COOTensor.from_dense(_SP_BACKEND.asarray(data))


def item(cls: type[_T] | None, /, data: COOTensor | BackendArg) -> float:
    """Extract a scalar item value from a single-element tensor.

    Args:
        cls (type | None): The backend class context.
        data (COOTensor | BackendArg): The input tensor.

    Returns:
        float: The extracted scalar float value.
    """
    del cls
    if isinstance(data, COOTensor):
        dense = data.to_dense()
        return float(coerce_float(dense.item()))
    return float(coerce_float(_SP_BACKEND.asarray(data).item()))
