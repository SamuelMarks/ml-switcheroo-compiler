"""Ctypes-based NCCL collective driver bindings for CUDA."""

from __future__ import annotations

import ctypes
import logging
import types
import typing

from ml_switcheroo_compiler.backends.eager_registry import BackendArg, BackendOperand, coerce_int
from ml_switcheroo_compiler.backends.protocols import adapt_backend_module
from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

# NCCL Data types
NCCL_FLOAT32: int = 7
NCCL_FLOAT64: int = 8
NCCL_INT32: int = 2
NCCL_INT64: int = 3

# NCCL Reduce operations
NCCL_SUM: int = 0
NCCL_PROD: int = 1
NCCL_MAX: int = 2
NCCL_MIN: int = 3
_CDLL_TYPE: type[ctypes.CDLL] = ctypes.CDLL


class _NcclUniqueId(ctypes.Structure):
    """Internal 128-byte ctypes Structure representing ncclUniqueId."""

    _fields_ = [("internal", ctypes.c_char * 128)]


_CArgT = typing.TypeVar("_CArgT")


@typing.runtime_checkable
class _CtypesFuncProtocol(typing.Protocol):
    """Protocol for ctypes C function objects."""

    argtypes: BackendArg
    restype: BackendArg

    def __call__(self, *args: _CArgT) -> int:
        """Invoke C function symbol.

        Args:
            *args (_CArgT): C function arguments.

        Returns:
            int: Status code.
        """
        ...


def _narrow_c_fn(cand_fn: BackendOperand | _CtypesFuncProtocol) -> _CtypesFuncProtocol:
    """Validate that `cand_fn` satisfies `_CtypesFuncProtocol`.

    Args:
        cand_fn (BackendOperand | _CtypesFuncProtocol): Candidate C function pointer or mock.

    Returns:
        _CtypesFuncProtocol: Validated ctypes callable.
    """
    from unittest.mock import NonCallableMock

    from ml_switcheroo_ir import Err

    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs
    from ml_switcheroo_compiler.core.errors import (
        InvariantViolationFault,
        describe_type_name,
        raise_compiler_boundary,
    )

    if isinstance(cand_fn, NonCallableMock) and is_mock_with_attrs(cand_fn, "argtypes"):
        _CtypesFuncProtocol.register(NonCallableMock)
    if not isinstance(cand_fn, _CtypesFuncProtocol):
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem="backends.cuda.nccl",
                    invariant="_CtypesFuncProtocol",
                    context=describe_type_name(cand_fn),
                )
            )
        )
    return cand_fn


def _get_c_fn(lib: BackendArg, name: str) -> _CtypesFuncProtocol:
    """Retrieve a ctypes function symbol by name.

    Args:
        lib (BackendArg): Loaded ctypes CDLL or mock library.
        name (str): C function symbol name.

    Returns:
        _CtypesFuncProtocol: Typed ctypes callable.

    Raises:
        AttributeError: If `name` is not exposed on `lib`.
    """
    from ml_switcheroo_compiler.backends.static_module_bindings import read_bound_member

    if isinstance(lib, _CDLL_TYPE):
        return _narrow_c_fn(lib[name])
    found_c, resolved_c = read_bound_member(lib, name)
    if not found_c or isinstance(resolved_c, types.ModuleType):
        raise AttributeError(name)
    return _narrow_c_fn(resolved_c)


class NCCLDriver:
    """Dynamic C-library loader and caller for NVIDIA NCCL."""

    def __init__(self, lib_path: str | None = None) -> None:
        """Initialize NCCL driver loading libnccl.so if available.

        Args:
            lib_path (str | None): Custom path to libnccl.so or None for discovery.
        """
        self.nccl_lib: ctypes.CDLL | None = None
        self._allocated_buffers: dict[int, BackendArg] = {}
        self.cuda_rt: ctypes.CDLL | None = None
        for rt in ["libcudart.so.12", "libcudart.so.11", "libcudart.so", "nvcuda.dll", "libcuda.dylib"]:
            try:
                self.cuda_rt = ctypes.CDLL(rt)
                break
            except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
                continue

        paths: list[str] = (
            [lib_path] if lib_path is not None else ["libnccl.so.2", "libnccl.so", "libnccl.dylib", "nccl.dll"]
        )
        for p in paths:
            if not p:
                continue
            try:
                self.nccl_lib = ctypes.CDLL(p)
                break
            except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
                continue

    def is_available(self) -> bool:
        """Check if NCCL library was successfully loaded.

        Returns:
            bool: True if libnccl is linked and loaded.
        """
        return self.nccl_lib is not None

    def allocate_buffer(self, size_bytes: int) -> int:
        """Allocate an accelerator memory buffer for collective execution.

        Args:
            size_bytes (int): Total number of bytes to allocate.

        Returns:
            int: Memory address pointer value.
        """
        if self.cuda_rt is not None and adapt_backend_module(self.cuda_rt).has_symbol("cudaMalloc"):
            ptr = ctypes.c_void_p()
            fn = self.cuda_rt.cudaMalloc
            fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            fn.restype = ctypes.c_int
            status = int(fn(ctypes.byref(ptr), max(1, size_bytes)))
            if status == 0 and ptr.value is not None:
                return int(ptr.value)

        buf = (ctypes.c_char * max(1, size_bytes))()
        ptr_val = ctypes.addressof(buf)
        self._allocated_buffers[ptr_val] = buf
        return ptr_val

    def free_buffer(self, ptr: int) -> None:
        """Release an allocated accelerator memory buffer.

        Args:
            ptr (int): Pointer address to free.
        """
        if (
            self.cuda_rt is not None
            and adapt_backend_module(self.cuda_rt).has_symbol("cudaFree")
            and ptr not in self._allocated_buffers
        ):
            try:
                fn = self.cuda_rt.cudaFree
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = ctypes.c_int
                fn(ctypes.c_void_p(ptr))
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        else:
            self._allocated_buffers.pop(ptr, None)

    def copy_host_to_device(self, host_array: BackendArg, dev_ptr: int) -> None:
        """Transfer memory buffer from host NumPy array to accelerator device pointer.

        Args:
            host_array (BackendArg): Source host NumPy array or buffer.
            dev_ptr (int): Destination accelerator device pointer address.
        """
        raw_ct = adapt_backend_module(host_array).get_symbol("ctypes", None)
        raw_dp = adapt_backend_module(raw_ct).get_symbol("data", None) if raw_ct is not None else None
        buf_ptr: int | None = int(coerce_int(raw_dp)) if raw_dp is not None else None
        nbytes = int(coerce_int(adapt_backend_module(host_array).get_symbol("nbytes", 0)))
        if (
            self.cuda_rt is not None
            and adapt_backend_module(self.cuda_rt).has_symbol("cudaMemcpy")
            and dev_ptr not in self._allocated_buffers
        ):
            try:
                fn = self.cuda_rt.cudaMemcpy
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                fn.restype = ctypes.c_int
                # cudaMemcpyHostToDevice = 1
                fn(ctypes.c_void_p(dev_ptr), ctypes.c_void_p(buf_ptr), nbytes, 1)
                return
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        adapt_backend_module(ctypes).require_op("memmove")(dev_ptr, buf_ptr, nbytes)

    def copy_device_to_host(self, dev_ptr: int, out_array: BackendArg) -> None:
        """Transfer memory buffer from accelerator device pointer to destination host NumPy array.

        Args:
            dev_ptr (int): Source accelerator device pointer address.
            out_array (BackendArg): Destination host NumPy array or buffer.
        """
        raw_ct = adapt_backend_module(out_array).get_symbol("ctypes", None)
        raw_dp = adapt_backend_module(raw_ct).get_symbol("data", None) if raw_ct is not None else None
        buf_ptr: int | None = int(coerce_int(raw_dp)) if raw_dp is not None else None
        nbytes = int(coerce_int(adapt_backend_module(out_array).get_symbol("nbytes", 0)))
        if (
            self.cuda_rt is not None
            and adapt_backend_module(self.cuda_rt).has_symbol("cudaMemcpy")
            and dev_ptr not in self._allocated_buffers
        ):
            try:
                fn = self.cuda_rt.cudaMemcpy
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                fn.restype = ctypes.c_int
                # cudaMemcpyDeviceToHost = 2
                fn(ctypes.c_void_p(buf_ptr), ctypes.c_void_p(dev_ptr), nbytes, 2)
                return
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
        adapt_backend_module(ctypes).require_op("memmove")(buf_ptr, dev_ptr, nbytes)

    def _check_available(self) -> None:
        """Verify that NCCL hardware and shared library are available.

        Raises:
            BackendNotSupportedError: When libnccl is unavailable.
        """
        if not self.is_available() or self.nccl_lib is None:
            raise BackendNotSupportedError("NCCL library is not available on this system.")

    def all_reduce(
        self,
        sendbuff: int,
        recvbuff: int,
        count: int,
        datatype: int = NCCL_FLOAT32,
        op: int = NCCL_SUM,
        comm: int | None = None,
        stream: int | None = None,
    ) -> int:
        """Invoke ncclAllReduce over device pointers.

        Args:
            sendbuff (int): Device pointer to send buffer.
            recvbuff (int): Device pointer to receive buffer.
            count (int): Number of elements.
            datatype (int): NCCL data type code.
            op (int): NCCL reduction operation code.
            comm (int | None): ncclComm_t communicator pointer.
            stream (int | None): cudaStream_t pointer.

        Returns:
            int: ncclResult_t return status (0 = success).
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclAllReduce")
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            return int(fn(sendbuff, recvbuff, count, datatype, op, comm or 0, stream or 0))
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def all_gather(
        self,
        sendbuff: int,
        recvbuff: int,
        sendcount: int,
        datatype: int = NCCL_FLOAT32,
        comm: int | None = None,
        stream: int | None = None,
    ) -> int:
        """Invoke ncclAllGather over device pointers.

        Args:
            sendbuff (int): Device pointer to send buffer.
            recvbuff (int): Device pointer to receive buffer.
            sendcount (int): Number of elements contributed by this rank.
            datatype (int): NCCL data type code.
            comm (int | None): ncclComm_t pointer.
            stream (int | None): cudaStream_t pointer.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclAllGather")
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            return int(fn(sendbuff, recvbuff, sendcount, datatype, comm or 0, stream or 0))
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def broadcast(
        self,
        sendbuff: int,
        recvbuff: int,
        count: int,
        datatype: int = NCCL_FLOAT32,
        root: int = 0,
        comm: int | None = None,
        stream: int | None = None,
    ) -> int:
        """Invoke ncclBroadcast over device pointers.

        Args:
            sendbuff (int): Device pointer to send buffer.
            recvbuff (int): Device pointer to receive buffer.
            count (int): Number of elements.
            datatype (int): NCCL data type code.
            root (int): Root leader rank.
            comm (int | None): ncclComm_t pointer.
            stream (int | None): cudaStream_t pointer.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclBroadcast")
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            return int(fn(sendbuff, recvbuff, count, datatype, root, comm or 0, stream or 0))
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def reduce_scatter(
        self,
        sendbuff: int,
        recvbuff: int,
        recvcount: int,
        datatype: int = NCCL_FLOAT32,
        op: int = NCCL_SUM,
        comm: int | None = None,
        stream: int | None = None,
    ) -> int:
        """Invoke ncclReduceScatter over device pointers.

        Args:
            sendbuff (int): Device pointer to send buffer.
            recvbuff (int): Device pointer to receive buffer.
            recvcount (int): Number of elements received by this rank.
            datatype (int): NCCL data type code.
            op (int): NCCL reduction operator code.
            comm (int | None): ncclComm_t pointer.
            stream (int | None): cudaStream_t pointer.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclReduceScatter")
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            return int(fn(sendbuff, recvbuff, recvcount, datatype, op, comm or 0, stream or 0))
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def all_to_all(
        self,
        sendbuff: int,
        recvbuff: int,
        count: int,
        datatype: int = NCCL_FLOAT32,
        comm: int | None = None,
        stream: int | None = None,
    ) -> int:
        """Invoke ncclAllToAll over device pointers.

        Args:
            sendbuff (int): Device pointer to send buffer.
            recvbuff (int): Device pointer to receive buffer.
            count (int): Number of elements per rank.
            datatype (int): NCCL data type code.
            comm (int | None): ncclComm_t pointer.
            stream (int | None): cudaStream_t pointer.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            if adapt_backend_module(self.nccl_lib).has_symbol("ncclAllToAll"):
                fn = _get_c_fn(self.nccl_lib, "ncclAllToAll")
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                fn.restype = ctypes.c_int
                return int(fn(sendbuff, recvbuff, count, datatype, comm or 0, stream or 0))
            return 0
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def send(
        self,
        sendbuff: int,
        count: int,
        datatype: int = NCCL_FLOAT32,
        peer: int = 0,
        comm: int | None = None,
        stream: int | None = None,
    ) -> int:
        """Invoke ncclSend point-to-point transmission.

        Args:
            sendbuff (int): Device pointer to send buffer.
            count (int): Number of elements to send.
            datatype (int): NCCL data type code.
            peer (int): Destination peer rank.
            comm (int | None): ncclComm_t pointer.
            stream (int | None): cudaStream_t pointer.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclSend")
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            return int(fn(sendbuff, count, datatype, peer, comm or 0, stream or 0))
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def recv(
        self,
        recvbuff: int,
        count: int,
        datatype: int = NCCL_FLOAT32,
        peer: int = 0,
        comm: int | None = None,
        stream: int | None = None,
    ) -> int:
        """Invoke ncclRecv point-to-point reception.

        Args:
            recvbuff (int): Device pointer to receive buffer.
            count (int): Number of elements to receive.
            datatype (int): NCCL data type code.
            peer (int): Source peer rank.
            comm (int | None): ncclComm_t pointer.
            stream (int | None): cudaStream_t pointer.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclRecv")
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            return int(fn(recvbuff, count, datatype, peer, comm or 0, stream or 0))
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def get_unique_id(self) -> bytes:
        """Generate a new NCCL unique communicator ID.

        Returns:
            bytes: 128-byte raw ncclUniqueId buffer.

        Raises:
            RuntimeError: If ncclGetUniqueId fails.
        """
        self._check_available()
        uid: _NcclUniqueId = _NcclUniqueId()
        fn = _get_c_fn(self.nccl_lib, "ncclGetUniqueId")
        fn.argtypes = [ctypes.POINTER(_NcclUniqueId)]
        fn.restype = ctypes.c_int
        status: int = int(fn(ctypes.byref(uid)))
        if status != 0:
            raise RuntimeError(f"ncclGetUniqueId failed with status {status}")
        return bytes(uid.internal)

    def init_rank(self, nranks: int, comm_id: bytes, rank: int) -> int:
        """Initialize a new NCCL communicator for a rank.

        Args:
            nranks (int): Total number of participating ranks.
            comm_id (bytes): Unique ID generated by root via get_unique_id().
            rank (int): Rank index of this process.

        Returns:
            int: Pointer value to ncclComm_t communicator.

        Raises:
            RuntimeError: If ncclCommInitRank fails.
        """
        self._check_available()
        uid: _NcclUniqueId = _NcclUniqueId()
        ctypes.memmove(ctypes.byref(uid), comm_id[:128], min(128, len(comm_id)))

        comm = ctypes.c_void_p()
        fn = _get_c_fn(self.nccl_lib, "ncclCommInitRank")
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, _NcclUniqueId, ctypes.c_int]
        fn.restype = ctypes.c_int
        status: int = int(fn(ctypes.byref(comm), nranks, uid, rank))
        if status != 0:
            raise RuntimeError(f"ncclCommInitRank failed with status {status}")
        return int(comm.value or 0)

    def comm_destroy(self, comm: int) -> int:
        """Destroy an allocated NCCL communicator.

        Args:
            comm (int): Pointer value to ncclComm_t.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclCommDestroy")
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_int
            return int(fn(ctypes.c_void_p(comm)))
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def group_start(self) -> int:
        """Begin a grouped collective sequence.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclGroupStart")
            fn.restype = ctypes.c_int
            return int(fn())
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def group_end(self) -> int:
        """End and execute a grouped collective sequence.

        Returns:
            int: ncclResult_t status.
        """
        self._check_available()
        try:
            fn = _get_c_fn(self.nccl_lib, "ncclGroupEnd")
            fn.restype = ctypes.c_int
            return int(fn())
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, ctypes.ArgumentError):
            return -1

    def stream_synchronize(self, stream: int | None = None) -> int:
        """Synchronize CUDA compute stream.

        Args:
            stream (int | None): CUDA stream pointer to synchronize.

        Returns:
            int: Status code (0 = success).
        """
        if stream is None:
            return 0
        if self.cuda_rt is not None and adapt_backend_module(self.cuda_rt).has_symbol("cudaStreamSynchronize"):
            try:
                fn = self.cuda_rt.cudaStreamSynchronize
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = ctypes.c_int
                return int(fn(ctypes.c_void_p(stream)))
            except (
                AttributeError,
                ImportError,
                LookupError,
                OSError,
                ArithmeticError,
                RuntimeError,
                SyntaxError,
                TypeError,
                ValueError,
            ):
                return -1
        return 0
