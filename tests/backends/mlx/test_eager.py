"""Tests for test_eager."""

from __future__ import annotations

import sys
import types
import typing
from unittest.mock import MagicMock, patch

import pytest

import ml_switcheroo_compiler.backends.mlx.eager as eager
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from tests.testing_utils import MockTestStub, adapt_backend_module, make_package_stub

real_mx: types.ModuleType | None = None
try:
    import mlx.core as _real_mx

    real_mx = _real_mx
    _has_real_mlx = True
except ImportError:
    _has_real_mlx = False

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

mock_mx = MagicMock()
mock_pkg = make_package_stub("mlx", is_package=True)


class _MutableArrayStub:
    """Typed subscriptable array test double recording ``__getitem__`` and ``__setitem__`` calls."""

    def __init__(
        self,
        shape: tuple[int, ...] = (2, 2),
        ndim: int = 2,
        getitem_value: BackendArg = 1,
    ) -> None:
        """Initialize stub array state.

        Args:
            shape (tuple[int, ...]): Array shape tuple.
            ndim (int): Number of dimensions.
            getitem_value (BackendArg): Value returned by ``__getitem__``.
        """
        self.shape = shape
        self.ndim = ndim
        self.dtype = "float32"
        self.getitem_value = getitem_value
        self.getitem_calls: list[BackendArg] = []
        self.setitem_calls: list[tuple[BackendArg, BackendArg]] = []

    def __getitem__(self, key: BackendArg) -> BackendArg:
        """Record index lookup and return ``self.getitem_value``.

        Args:
            key (BackendArg): Subscript index key.

        Returns:
            BackendArg: Configured ``getitem_value``.
        """
        self.getitem_calls.append(key)
        return self.getitem_value

    def __setitem__(self, key: BackendArg, val: BackendArg) -> None:
        """Record subscript assignment ``(key, val)``.

        Args:
            key (BackendArg): Subscript index key.
            val (BackendArg): Assigned value.
        """
        self.setitem_calls.append((key, val))


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mlx_modules() -> Iterator[None]:
    """Setup and restore eager.mx and sys.modules for test module execution.

    Yields:
        None: Yielded test context or value from `_cleanup_mlx_modules`.
    """
    orig_eager_mx = eager.mx
    eager.mx = mock_mx
    mp = pytest.MonkeyPatch()
    if not _has_real_mlx:
        mock_dist = MagicMock()
        mp.setattr(mock_pkg, "core", mock_mx, raising=False)
        mp.setattr(mock_mx, "distributed", mock_dist, raising=False)
        sys.modules["mlx"] = mock_pkg
        sys.modules["mlx.core"] = mock_mx
        sys.modules["mlx.core.distributed"] = mock_dist
    yield
    eager.mx = orig_eager_mx
    if not _has_real_mlx:
        sys.modules.pop("mlx", None)
        sys.modules.pop("mlx.core", None)
        sys.modules.pop("mlx.core.distributed", None)
        mp.undo()


def test_get_mlx_func() -> None:
    """Test function test_get_mlx_func."""
    assert eager._get_mlx_func("Mul") == mock_mx.multiply
    assert eager._get_mlx_func("Sub") == mock_mx.subtract
    assert eager._get_mlx_func("Div") == mock_mx.divide

    # mock getattr to simulate missing attributes for NotFound
    del mock_mx.not_found
    del mock_mx.linalg.not_found
    del mock_mx.fft.not_found
    assert eager._get_mlx_func("NotFound") is None


def test_execute_op() -> None:
    """Test function test_execute_op."""
    mock_mx.zeros = MagicMock(return_value="zeros")
    assert eager.execute_op(None, "Zeros", shape=(1,)) == "zeros"

    from ml_switcheroo_compiler.backends.eager_registry import global_eager_registry

    global_eager_registry.register("TestOp")(lambda m, *args, **kwargs: "global")
    assert eager.execute_op(None, "TestOp") == "global"

    mock_mx.add = MagicMock(return_value="add")
    assert eager.execute_op(None, "Add") == "add"

    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    with patch("ml_switcheroo_compiler.backends.mlx.eager._get_mlx_func", return_value=None):
        with pytest.raises(BackendNotSupportedError):
            eager.execute_op(None, "NotFoundOpXYZ")


def test_mlx_cast() -> None:
    """Test function test_mlx_cast."""
    t = MagicMock()
    t.astype.return_value = "casted"
    assert eager._mlx_cast(mock_mx, t, dtype="float32") == "casted"
    assert eager._mlx_cast(mock_mx, t, "float32") == "casted"
    assert eager._mlx_cast(mock_mx, t, dtype=None) == t


def test_ragged_tensor_to_dense() -> None:
    """Test function test_ragged_tensor_to_dense."""
    assert eager._mlx_ragged_tensor_to_dense(mock_mx, "tensor") == "tensor"


def test_take_along_axis() -> None:
    """Test function test_take_along_axis."""
    mock_mx.take_along_axis = MagicMock(return_value="take_res")
    assert eager._mlx_take_along_axis(mock_mx, "a", "i") == "take_res"


def test_take() -> None:
    """Test function test_take."""
    mock_mx.take = MagicMock(return_value="take_res")
    assert eager._mlx_take(mock_mx, "a", "i") == "take_res"


def test_tensor_scatter_update() -> None:
    """Test function test_tensor_scatter_update."""
    res = _MutableArrayStub()
    mock_mx.array = MagicMock(return_value=res)
    indices = MagicMock()
    indices.shape = (2, 2, 2)
    updates = MagicMock()
    eager._mlx_tensor_scatter_update(mock_mx, "tensor", indices, updates)
    assert len(res.setitem_calls) == 1


def test_tensor_scatter_add() -> None:
    """Test function test_tensor_scatter_add."""
    res = _MutableArrayStub(getitem_value=1)
    mock_mx.array = MagicMock(return_value=res)
    indices = MagicMock()
    indices.shape = (2, 2)
    eager._mlx_tensor_scatter_add(mock_mx, "tensor", indices, 2)
    assert res.setitem_calls == [(tuple([indices[..., 0], indices[..., 1]]), 3)]


def test_tensor_scatter_max() -> None:
    """Test function test_tensor_scatter_max."""
    res = _MutableArrayStub()
    mock_mx.array.return_value = res
    mock_mx.maximum = MagicMock(return_value="max")
    indices = MagicMock()
    indices.shape = (1,)
    with patch("mlx.core.maximum", return_value="max"):
        eager._mlx_tensor_scatter_max(mock_mx, "tensor", indices, 5)
    assert res.setitem_calls == [(tuple([indices[..., 0]]), mock_mx.maximum())]


def test_tensor_scatter_min() -> None:
    """Test function test_tensor_scatter_min."""
    res = _MutableArrayStub()
    mock_mx.array.return_value = res
    mock_mx.minimum = MagicMock(return_value="min")
    indices = MagicMock()
    indices.shape = (1,)
    with patch("mlx.core.minimum", return_value="min"):
        eager._mlx_tensor_scatter_min(mock_mx, "tensor", indices, 5)
    assert res.setitem_calls == [(tuple([indices[..., 0]]), mock_mx.minimum())]


def test_scatter_nd() -> None:
    """Test function test_scatter_nd."""
    mock_mx.zeros = MagicMock()
    res = MagicMock()
    mock_mx.zeros.return_value = res
    updates = MagicMock()
    indices = MagicMock()
    indices.shape = (1,)
    out1 = eager._mlx_scatter_nd(mock_mx, indices, updates, (2, 2))
    out2 = eager._mlx_scatter_nd(mock_mx, indices, updates, shape=(2, 2))
    shape_mock = MagicMock()
    shape_mock.data.tolist.return_value = [2, 2]
    out3 = eager._mlx_scatter_nd(mock_mx, indices, updates, shape=shape_mock)
    assert out1 is res and out2 is res and out3 is res
    assert mock_mx.zeros.call_count == 3


def test_reshape() -> None:
    """Test function test_reshape."""
    mock_mx.reshape = MagicMock(return_value="reshape")
    eager._mlx_reshape(mock_mx, "input", (2, 2))
    eager._mlx_reshape(mock_mx, "input", shape=(2, 2))
    eager._mlx_reshape(mock_mx, input="input", newshape=(2, 2))
    shape_mock = MagicMock()
    shape_mock.data.tolist.return_value = [2, 2]
    assert eager._mlx_reshape(mock_mx, "input", shape=shape_mock) == "reshape"


def test_resolve_dtype() -> None:
    """Test function test_resolve_dtype."""
    mock_mx.float32 = "real_float32"

    assert eager._resolve_dtype(mock_mx, None) is None
    assert eager._resolve_dtype(mock_mx, "float32") == "real_float32"
    # test fallback
    del mock_mx.bfloat16
    mock_mx.float32 = "real_float32"
    assert eager._resolve_dtype(mock_mx, "bfloat16") == "real_float32"
    del mock_mx.unsupported
    assert eager._resolve_dtype(mock_mx, "unsupported") == "unsupported"


def test_zeros() -> None:
    """Test function test_zeros."""
    mock_mx.zeros = MagicMock(return_value="zeros")
    eager._mlx_zeros(mock_mx, (1,), dtype=None)
    with patch("ml_switcheroo_compiler.backends.mlx.eager._resolve_dtype", return_value="float32"):
        eager._mlx_zeros(mock_mx, (1,), dtype="float32")
    with patch("ml_switcheroo_compiler.backends.mlx.eager._resolve_dtype", return_value="float32"):
        # We need it to raise TypeError then return "zeros2"
        mock_mx.zeros.side_effect = [TypeError(), "zeros2"]
        eager._mlx_zeros(mock_mx, (1,), dtype="float32")
    shape_mock = MagicMock()
    shape_mock.data = (1,)
    # reset side effect
    mock_mx.zeros.side_effect = None
    eager._mlx_zeros(mock_mx, shape=shape_mock)
    eager._mlx_zeros(mock_mx, 5.0)
    eager._mlx_zeros(mock_mx, [1, 2])

    # cover line 312: hasattr(shape, "data") where shape is not 1D (already handled basically but maybe shape has
    # .data but isinstance doesn't change it to float)
    class TupleShape(MockTestStub):
        """Test class TupleShape."""

        data = (1, 2)

    assert eager._mlx_zeros(mock_mx, TupleShape()) == "zeros"


def test_ones() -> None:
    """Test function test_ones."""
    mock_mx.ones = MagicMock(return_value="ones")
    eager._mlx_zeros(mock_mx, (1,), dtype=None)
    eager._mlx_ones(mock_mx, (1,), dtype=None)
    with patch("ml_switcheroo_compiler.backends.mlx.eager._resolve_dtype", return_value="float32"):
        eager._mlx_ones(mock_mx, (1,), dtype="float32")
    with patch("ml_switcheroo_compiler.backends.mlx.eager._resolve_dtype", return_value="float32"):
        mock_mx.ones.side_effect = [TypeError(), "ones2"]
        eager._mlx_ones(mock_mx, (1,), dtype="float32")
    shape_mock = MagicMock()
    shape_mock.data = (1,)
    mock_mx.ones.side_effect = None
    eager._mlx_ones(mock_mx, shape=shape_mock)
    assert eager._mlx_ones(mock_mx, 5) == "ones"


def test_full() -> None:
    """Test function test_full."""
    mock_mx.full = MagicMock(return_value="full")
    eager._mlx_full(mock_mx, (1,), 5, dtype=None)
    with patch("ml_switcheroo_compiler.backends.mlx.eager._resolve_dtype", return_value="float32"):
        eager._mlx_full(mock_mx, (1,), 5, dtype="float32")
    with patch("ml_switcheroo_compiler.backends.mlx.eager._resolve_dtype", return_value="float32"):
        mock_mx.full.side_effect = [TypeError(), "full2"]
        eager._mlx_full(mock_mx, (1,), 5, dtype="float32")
    shape_mock = MagicMock()
    shape_mock.data = (1,)
    mock_mx.full.side_effect = None
    eager._mlx_full(mock_mx, shape=shape_mock, fill_value=5)
    assert eager._mlx_full(mock_mx, 5, 5) == "full"


def test_parse_partition_k() -> None:
    """Test function test_parse_partition_k."""
    assert eager._parse_partition_k(5) == 5
    m = MagicMock()
    m.item.return_value = 5
    assert eager._parse_partition_k(m) == 5
    m2 = MagicMock()
    del m2.item
    m2.data.item.return_value = 5
    assert eager._parse_partition_k(m2) == 5


def test_partition() -> None:
    """Test function test_partition."""
    mock_mx.topk = MagicMock(return_value="topk")
    mock_mx.argpartition = MagicMock()
    mock_mx.argpartition.return_value = MagicMock()
    mock_mx.take_along_axis = MagicMock(return_value="values")
    a = MagicMock()
    a.shape = (10,)
    assert eager._mlx_partition(mock_mx, a, 2, return_indices=False) == "topk"

    del mock_mx.topk
    mock_mx.partition = MagicMock(return_value=MagicMock())
    eager._mlx_partition(mock_mx, a, 2, return_indices=False)
    eager._mlx_partition(mock_mx, a, 2, return_indices=True)
    eager._mlx_partition(mock_mx, a, 2, return_indices=None)


def test_nan_to_num() -> None:
    """Test function test_nan_to_num."""
    mock_mx.nan_to_num = MagicMock(return_value="res")
    val = MagicMock()
    val.item.return_value = 1.0
    val2 = MagicMock()
    del val2.item
    val2.data.item.return_value = 2.0
    assert eager._mlx_nan_to_num(mock_mx, "tensor", nan=val, posinf=val2, neginf=3.0) == "res"
    assert eager._mlx_nan_to_num(mock_mx, "tensor", posinf=None) == "res"


def test_cum_ops() -> None:
    """Test function test_cum_ops."""
    mock_mx.cummax = MagicMock()
    mock_mx.cummax().astype.return_value = "res"
    mock_mx.cummin = MagicMock()
    mock_mx.cummin().astype.return_value = "res"
    mock_mx.cumprod = MagicMock()
    mock_mx.cumprod().astype.return_value = "res"
    dtype = MagicMock()
    dtype.value = "float32"
    assert eager._mlx_cummax(mock_mx, "tensor", dtype=dtype) == "res"
    assert eager._mlx_cummin(mock_mx, "tensor", dtype="float32") == "res"
    assert eager._mlx_cummax(mock_mx, "tensor", dtype="float32") == "res"
    assert eager._mlx_cumprod(mock_mx, "tensor", dtype="float32") == "res"
    # branches where dtype loop continues without match
    assert eager._mlx_cummax(mock_mx, "tensor", dtype="float32") == "res"
    assert eager._mlx_cumprod(mock_mx, "tensor", dtype=dtype) == "res"

    mock_mx.cummax = MagicMock(return_value="res")
    assert eager._mlx_cummax(mock_mx, "tensor", dtype=None) == "res"
    mock_mx.cummin = MagicMock(return_value="res")
    assert eager._mlx_cummin(mock_mx, "tensor", dtype=None) == "res"
    mock_mx.cumprod = MagicMock(return_value="res")
    assert eager._mlx_cumprod(mock_mx, "tensor", dtype=None) == "res"


def test_slice() -> None:
    """Test function test_slice."""
    a = _MutableArrayStub(shape=(2, 2))
    eager._mlx_slice(mock_mx, a, dim=1, start=0, end=1)
    assert len(a.getitem_calls) == 1


def test_eye() -> None:
    """Test function test_eye."""
    mock_mx.eye = MagicMock(return_value="eye")
    mock_mx.float32 = "float32"
    n = MagicMock()
    n.data = 2
    m = MagicMock()
    m.data = 3
    assert eager._mlx_eye(mock_mx, n, m, k=1) == "eye"
    assert eager._mlx_eye(mock_mx, 2) == "eye"


def test_rope() -> None:
    """Test function test_rope."""
    mock_mx.fast = MagicMock()
    mock_mx.fast.rope.return_value = "rope"
    assert eager._mlx_rope(mock_mx, "x", dim=2) == "rope"


def test_variance() -> None:
    """Test function test_variance."""
    mock_mx.var = MagicMock(return_value="var")
    assert eager._mlx_variance(mock_mx, "tensor") == "var"


def test_distributed_ops() -> None:
    """Test function test_distributed_ops."""
    mock_mx.distributed = MagicMock()
    mock_mx.distributed.all_sum.return_value = "all_sum"
    mock_mx.distributed.all_gather.return_value = "all_gather"
    mock_mx.distributed.all_to_all.return_value = "all_to_all"
    mock_mx.distributed.recv.return_value = "recv"
    with patch("mlx.core.distributed.all_sum", return_value="all_sum"):
        assert eager._mlx_all_reduce(mock_mx, "tensor") == "all_sum"
    with patch("mlx.core.distributed.all_gather", return_value="all_gather"):
        assert eager._mlx_all_gather(mock_mx, "tensor") == "all_gather"
    with patch("mlx.core.distributed.all_to_all", return_value="all_to_all"):
        assert eager._mlx_all_to_all(mock_mx, "tensor") == "all_to_all"

    mock_reduced = _MutableArrayStub(shape=(4, 4), ndim=2, getitem_value="sliced_tensor")
    mock_mx.distributed.all_sum.return_value = mock_reduced
    with patch("mlx.core.distributed.all_sum", return_value=mock_reduced):
        assert eager._mlx_reduce_scatter(mock_mx, "tensor") == "sliced_tensor"

    mock_mx.distributed = None
    assert eager._mlx_all_reduce(mock_mx, "tensor") == "tensor"

    mock_mx.expand_dims = MagicMock(return_value="expand")
    assert eager._mlx_all_gather(mock_mx, "tensor") == "expand"
    assert eager._mlx_all_to_all(mock_mx, "tensor") == "tensor"

    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    with pytest.raises(BackendNotSupportedError):
        eager._mlx_reduce_scatter(mock_mx, "tensor")


def test_mlx_execute_op_attribute_error_raise() -> None:
    """Test function test_mlx_execute_op_attribute_error_raise."""
    from ml_switcheroo_compiler.backends.mlx.eager import execute_op
    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    def mock_get_func(op: BackendArg) -> None:
        """Test function mock_get_func.

        Args:
            op: Test parameter `op`.

        Raises:
            AttributeError: When raised during `mock_get_func` (mock missing).
        """
        raise AttributeError("mock missing")

    with patch("ml_switcheroo_compiler.backends.mlx.eager._get_mlx_func", side_effect=mock_get_func):
        with patch("ml_switcheroo_compiler.backends.eager_registry.global_eager_registry.get", return_value=None):
            with patch("ml_switcheroo_compiler.backends.eager_registry.mlx_eager_registry.get", return_value=None):
                with pytest.raises(BackendNotSupportedError):
                    execute_op(None, "OpThatThrowsAttr", 5)


def test_mlx_execute_op_attribute_error_none() -> None:
    """Test function test_mlx_execute_op_attribute_error_none."""
    from ml_switcheroo_compiler.backends.mlx.eager import execute_op
    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    with patch("ml_switcheroo_compiler.backends.mlx.eager._get_mlx_func", return_value=None):
        with patch("ml_switcheroo_compiler.backends.eager_registry.global_eager_registry.get", return_value=None):
            with patch("ml_switcheroo_compiler.backends.eager_registry.mlx_eager_registry.get", return_value=None):
                with pytest.raises(BackendNotSupportedError):
                    execute_op(None, "OpWithoutFunc", 5)


def test_mlx_cum_ops_dtype_fallbacks() -> None:
    """Test function test_mlx_cum_ops_dtype_fallbacks."""
    import sys

    from ml_switcheroo_compiler.backends.mlx.eager import _mlx_cummax, _mlx_cummin, _mlx_cumprod

    mx = sys.modules["mlx.core"]
    pytest.MonkeyPatch().setattr(mx, "cummax", MagicMock(), raising=False)
    mx.cummax().astype.return_value = "res"
    pytest.MonkeyPatch().setattr(mx, "cummin", MagicMock(), raising=False)
    mx.cummin().astype.return_value = "res"
    pytest.MonkeyPatch().setattr(mx, "cumprod", MagicMock(), raising=False)
    mx.cumprod().astype.return_value = "res"

    class MockDtype(MockTestStub):
        """Test class MockDtype."""

        value = "float16"

        def __str__(self) -> str:
            """Test function __str__.

            Returns:
                str: Computed output value from `__str__`.
            """
            return "float16"

    with patch("ml_switcheroo_compiler.backends.mlx.eager._resolve_dtype", return_value="real_dtype"):
        assert _mlx_cummax(mx, "t", dtype=MockDtype()) == "res"
        assert _mlx_cummin(mx, "t", dtype="float16") == "res"
        assert _mlx_cumprod(mx, "t", dtype=MockDtype()) == "res"


def test_mlx_relu_and_zeros_and_reduce_scatter_coverage() -> None:
    """Test _mlx_relu fallback, scalar shape in _mlx_zeros, and _mlx_reduce_scatter exception fallback."""
    # 1. _mlx_relu with mlx.nn present
    mock_nn = MagicMock()
    mock_nn.relu.return_value = "relu_out"
    mock_mlx_pkg = MagicMock()
    mock_mlx_pkg.nn = mock_nn
    with patch.dict(sys.modules, {"mlx": mock_mlx_pkg, "mlx.nn": mock_nn}):
        assert eager._mlx_relu(mock_mx, "x") == "relu_out"

    # 2. _mlx_relu fallback to maximum
    with patch.dict(sys.modules, {"mlx.nn": None}):
        if "mlx" in sys.modules and adapt_backend_module(sys.modules["mlx"]).has_symbol("nn"):
            with patch.object(sys.modules["mlx"], "nn", None):
                mock_mx.maximum.return_value = "max_relu"
                assert eager._mlx_relu(mock_mx, "x") == "max_relu"
        else:
            mock_mx.maximum.return_value = "max_relu"
            assert eager._mlx_relu(mock_mx, "x") == "max_relu"

    # 3. int shape in _mlx_zeros with resolved dtype (line 333)
    with patch("ml_switcheroo_compiler.backends.mlx.eager._resolve_dtype", return_value="float32"):
        mock_mx.zeros.return_value = "zeros_scalar"
        res = eager._mlx_zeros(mock_mx, shape=5, dtype="float32")
        assert res == "zeros_scalar"

    # 4. _mlx_reduce_scatter exception fallback (lines 681-683)
    class FailingGroup(MockTestStub):
        """Test class FailingGroup."""

        def rank(self) -> None:
            """Test function rank.

            Raises:
                RuntimeError: When raised during `rank` (rank error).
            """
            raise RuntimeError("rank error")

    mock_tensor = _MutableArrayStub(shape=(4, 4), ndim=2, getitem_value="sliced")
    mock_dist = MagicMock()
    mock_dist.all_sum.return_value = mock_tensor
    mock_mx.distributed = mock_dist
    out = eager._mlx_reduce_scatter(mock_mx, mock_tensor, group=FailingGroup(), op="sum")
    assert out == "sliced"
