"""Device and DeviceType classes for the ml-switcheroo compiler."""

from __future__ import annotations

import typing
from enum import Enum
from types import TracebackType

import pydantic
from ml_switcheroo_ir import Eq

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.core.shape import IRAttrValue, OpValue


@typing.runtime_checkable
class _ClearCacheBackendProtocol(typing.Protocol):
    """Protocol for backends supporting `clear_cache()`."""

    def clear_cache(self) -> None:
        """Clear backend memory cache."""
        ...


@typing.runtime_checkable
class _ExportFunctionBackendProtocol(typing.Protocol):
    """Protocol for backends supporting `export_function()`."""

    def export_function(self, *args: OpValue, **kwargs: IRAttrValue) -> None:
        """Export computational trace or function.

        Args:
            *args (OpValue): Positional arguments.
            **kwargs (IRAttrValue): Keyword arguments.
        """
        ...


@typing.runtime_checkable
class _LogicalDevicesBackendProtocol(typing.Protocol):
    """Protocol for backends supporting `get_logical_devices()`."""

    def get_logical_devices(self, device_type: str | None = None) -> list[Device]:
        """Return logical devices.

        Args:
            device_type (str | None): Device type filter.

        Returns:
            list[Device]: Logical devices.
        """
        ...


@typing.runtime_checkable
class _PhysicalDevicesBackendProtocol(typing.Protocol):
    """Protocol for backends supporting `get_physical_devices()`."""

    def get_physical_devices(self, device_type: str | None = None) -> list[Device]:
        """Return physical devices.

        Args:
            device_type (str | None): Device type filter.

        Returns:
            list[Device]: Physical devices.
        """
        ...


@typing.runtime_checkable
class _MemoryInfoBackendProtocol(typing.Protocol):
    """Protocol for backends supporting `get_memory_info()`."""

    def get_memory_info(self, device: str | None = None) -> dict[str, int]:
        """Return memory usage statistics.

        Args:
            device (str | None): Device identifier.

        Returns:
            dict[str, int]: Memory telemetry dictionary.
        """
        ...


@typing.runtime_checkable
class _BackendNameHolderProtocol(typing.Protocol):
    """Protocol for backend classes or instances exposing a `backend_name` attribute."""

    backend_name: str | None


def _is_clear_cache_backend(val: OpValue) -> typing.TypeGuard[_ClearCacheBackendProtocol]:
    """Check whether `val` exposes a `clear_cache` method.

    Args:
        val (OpValue): Active backend.

    Returns:
        bool: True if `val` satisfies `_ClearCacheBackendProtocol`.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _ClearCacheBackendProtocol)
    return found or is_mock_with_attrs(val, "clear_cache")


def _is_export_function_backend(val: OpValue) -> typing.TypeGuard[_ExportFunctionBackendProtocol]:
    """Check whether `val` exposes an `export_function` method.

    Args:
        val (OpValue): Active backend.

    Returns:
        bool: True if `val` satisfies `_ExportFunctionBackendProtocol`.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _ExportFunctionBackendProtocol)
    return found or is_mock_with_attrs(val, "export_function")


def _is_logical_devices_backend(val: OpValue) -> typing.TypeGuard[_LogicalDevicesBackendProtocol]:
    """Check whether `val` exposes a `get_logical_devices` method.

    Args:
        val (OpValue): Active backend.

    Returns:
        bool: True if `val` satisfies `_LogicalDevicesBackendProtocol`.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _LogicalDevicesBackendProtocol)
    return found or is_mock_with_attrs(val, "get_logical_devices")


def _is_physical_devices_backend(val: OpValue) -> typing.TypeGuard[_PhysicalDevicesBackendProtocol]:
    """Check whether `val` exposes a `get_physical_devices` method.

    Args:
        val (OpValue): Active backend.

    Returns:
        bool: True if `val` satisfies `_PhysicalDevicesBackendProtocol`.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _PhysicalDevicesBackendProtocol)
    return found or is_mock_with_attrs(val, "get_physical_devices")


def _is_memory_info_backend(val: OpValue) -> typing.TypeGuard[_MemoryInfoBackendProtocol]:
    """Check whether `val` exposes a `get_memory_info` method.

    Args:
        val (OpValue): Active backend.

    Returns:
        bool: True if `val` satisfies `_MemoryInfoBackendProtocol`.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _MemoryInfoBackendProtocol)
    return found or is_mock_with_attrs(val, "get_memory_info")


def _is_named_backend_object(val: OpValue) -> typing.TypeGuard[_BackendNameHolderProtocol]:
    """Check whether `val` exposes a `backend_name` attribute.

    Args:
        val (OpValue): Active backend.

    Returns:
        bool: True if `val` satisfies `_BackendNameHolderProtocol`.
    """
    return isinstance(val, _BackendNameHolderProtocol)


def _backend_name(backend: OpValue) -> str:
    """Resolve display name of a backend class or instance.

    Args:
        backend (OpValue): Active backend class or instance.

    Returns:
        str: Backend name.
    """
    from ml_switcheroo_compiler.core.errors import describe_callable_name, describe_type_name

    if isinstance(backend, type):
        return describe_type_name(backend)
    if _is_named_backend_object(backend) and isinstance(backend.backend_name, str) and backend.backend_name:
        return backend.backend_name
    return describe_callable_name(backend)


class DeviceType(Enum):
    """Enumeration of supported device types."""

    CPU = "cpu"
    GPU = "gpu"
    WEBGPU = "webgpu"


_CmpDevT = typing.TypeVar("_CmpDevT")


class Device(pydantic.BaseModel):
    """Represents a specific hardware device and index."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    device_type: DeviceType | str
    index: int = 0

    def __init__(self, device_type: DeviceType | str, index: int = 0) -> None:
        """Initialize Device.

        Args:
            device_type (DeviceType | str): Hardware device type or identifier string.
            index (int): Zero-based device ordinal.
        """
        super().__init__(device_type=device_type, index=index)

    def _type_str(self) -> str:
        """Return normalized string representation of `device_type`.

        Returns:
            str: Lowercase device type string.
        """
        if isinstance(self.device_type, DeviceType):
            return self.device_type.value
        return str(self.device_type)

    @property
    def type(self) -> str:
        """Return canonical lowercase device type string for `DeviceLikeProtocol` conformance.

        Returns:
            str: Normalized device type identifier (e.g. ``'cpu'``, ``'gpu'``).
        """
        return self._type_str()

    def __eq__(self, other: _CmpDevT) -> bool:
        """Compare device equality against another `Device`, `DeviceType`, or device string.

        Args:
            other (_CmpDevT): Candidate device value to compare.

        Returns:
            bool: True if `other` represents the same device type and ordinal.
        """
        t_str = self._type_str()
        if isinstance(other, Device):
            return t_str == other._type_str() and self.index == other.index
        if isinstance(other, DeviceType):
            return t_str == other.value and self.index == 0
        if isinstance(other, str):
            if ":" in other:
                return f"{t_str}:{self.index}" == other
            return t_str == other and self.index == 0
        return False

    def __hash__(self) -> int:
        """Compute hash consistent with `__eq__`.

        Returns:
            int: Hash value for `(device_type, index)`.
        """
        return hash((self._type_str(), self.index))

    def __repr__(self) -> str:
        """Return the string representation of the Device.

        Returns:
            str: The device representation (e.g. Device(cpu:0)).
        """
        if isinstance(self.device_type, str):
            return f"Device({self.device_type}:{self.index})"
        return f"Device({self.device_type.value}:{self.index})"


COMPILER_DEVICE_EQ: Eq[Device] = Eq(eq=lambda lhs, rhs: lhs == rhs)


class Stream:
    """Provide a stream for running operations on a given device."""

    def __init__(self, device: Device | None = None) -> None:
        """Initialize Stream.

        Args:
            device (Device | None): The device
        """
        self.device = device


class StreamContext:
    """Provide a context manager for setting the current device and stream."""

    def __init__(self, stream: Stream) -> None:
        """Initialize StreamContext.

        Args:
            stream (Stream): The stream
        """
        self.stream: Stream | None = stream

    def __enter__(self) -> StreamContext:
        """Enter the context manager.

        Returns:
            StreamContext: The context manager instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit context.

        Args:
            exc_type (type[BaseException] | None): Exception type.
            exc_val (BaseException | None): Exception value.
            exc_tb (TracebackType | None): Exception traceback.
        """
        self.stream = None


def clear_cache() -> None:
    """Clear the memory cache."""
    import warnings

    import ml_switcheroo_compiler.backends.registry as registry

    backend: OpValue = registry.get_active_backend()
    if _is_clear_cache_backend(backend):
        backend.clear_cache()
    else:
        warnings.warn(f"Active backend '{_backend_name(backend)}' does not support clear_cache()", stacklevel=2)


class FunctionExporter:
    """Provide a context managing class for exporting multiple traces of the same function."""

    def __init__(self, *args: OpValue, **kwargs: IRAttrValue) -> None:
        """Initialize FunctionExporter.

        Args:
            *args (OpValue): Positional arguments for function export.
            **kwargs (IRAttrValue): Keyword arguments for function export.
        """
        self.args = args
        self.kwargs = kwargs

    def __enter__(self) -> FunctionExporter:
        """Enter the context manager.

        Returns:
            FunctionExporter: The context manager instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit context.

        Args:
            exc_type (type[BaseException] | None): Exception type.
            exc_val (BaseException | None): Exception value.
            exc_tb (TracebackType | None): Exception traceback.
        """
        self.args = ()
        self.kwargs = {}


def export_function(*args: OpValue, **kwargs: IRAttrValue) -> None:
    """Export a computational trace or function for unified persistence.

    Args:
        *args (OpValue): Positional arguments.
        **kwargs (IRAttrValue): Keyword arguments.

    Raises:
        BackendNotSupportedError: If the backend does not support exporting.
    """
    import ml_switcheroo_compiler.backends.registry as registry
    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    backend: OpValue = registry.get_active_backend()
    if _is_export_function_backend(backend):
        backend.export_function(*args, **kwargs)
    else:
        raise BackendNotSupportedError(f"Active backend '{_backend_name(backend)}' does not support export_function()")


def exporter(*args: OpValue, **kwargs: IRAttrValue) -> FunctionExporter:
    """Make a callable object to export multiple traces of a function to a file.

    Args:
        *args (OpValue): Positional arguments.
        **kwargs (IRAttrValue): Keyword arguments.

    Returns:
        FunctionExporter: The exporter context manager.
    """
    return FunctionExporter(*args, **kwargs)


def get_logical_devices(device_type: str | None = None) -> list[Device]:
    """Get logical devices for the current backend.

    Args:
        device_type (str | None): The type of device to filter by.

    Returns:
        list[Device]: A list of logical devices.

    Raises:
        BackendNotSupportedError: If the backend does not support this.
    """
    import ml_switcheroo_compiler.backends.registry as registry
    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    backend: OpValue = registry.get_active_backend()
    if _is_logical_devices_backend(backend):
        return list(backend.get_logical_devices(device_type))
    raise BackendNotSupportedError(f"Active backend '{_backend_name(backend)}' does not support get_logical_devices()")


def get_physical_devices(device_type: str | None = None) -> list[Device]:
    """Get physical devices for the current backend.

    Args:
        device_type (str | None): The type of device to filter by.

    Returns:
        list[Device]: A list of physical devices.

    Raises:
        BackendNotSupportedError: If the backend does not support this.
    """
    import ml_switcheroo_compiler.backends.registry as registry
    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    backend: OpValue = registry.get_active_backend()
    if _is_physical_devices_backend(backend):
        return list(backend.get_physical_devices(device_type))
    raise BackendNotSupportedError(f"Active backend '{_backend_name(backend)}' does not support get_physical_devices()")


def get_memory_info(device: str | None = None) -> dict[str, int]:
    """Get memory statistics tracking (allocation bytes, peak usage).

    Args:
        device (str | None): The device to get info for.

    Returns:
        dict[str, int]: Memory statistics dictionary.

    Raises:
        BackendNotSupportedError: If the backend does not support memory info.
    """
    import ml_switcheroo_compiler.backends.registry as registry
    from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

    backend: OpValue = registry.get_active_backend()
    if _is_memory_info_backend(backend):
        return dict(backend.get_memory_info(device))
    raise BackendNotSupportedError(f"Active backend '{_backend_name(backend)}' does not support get_memory_info()")
