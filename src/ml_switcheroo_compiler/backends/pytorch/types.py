"""Operations and utilities for `ml_switcheroo_compiler.backends.pytorch.types`."""

from __future__ import annotations

import importlib
import types
import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.backends.eager_registry import BackendArg, BackendOperand, coerce_float
from ml_switcheroo_compiler.backends.protocols import BackendModuleProtocol, adapt_backend_module

try:
    torch: types.ModuleType | BackendModuleProtocol | None = importlib.import_module("torch")
except ImportError:
    torch = None


@typing.runtime_checkable
class TorchExportedProgramProtocol(typing.Protocol):
    """Structural protocol for a ``torch.export.ExportedProgram`` container."""

    def module(self) -> BackendArg:
        """Materialize an executable FX ``GraphModule`` callable from the exported program.

        Returns:
            BackendArg: Executable FX ``GraphModule`` callable.
        """
        ...


@typing.runtime_checkable
class TorchExportNamespaceProtocol(typing.Protocol):
    """Structural protocol for the ``torch.export`` namespace (PyTorch 2.1+)."""

    def export(
        self,
        mod: BackendOperand,
        args: tuple[BackendArg, ...],
    ) -> TorchExportedProgramProtocol:
        """Trace ``mod`` ahead-of-time with ``args`` into an ``ExportedProgram``.

        Args:
            mod (BackendOperand): ``torch.nn.Module`` instance to export.
            args (tuple[BackendArg, ...]): Example positional tensor inputs.

        Returns:
            TorchExportedProgramProtocol: Exported program container.
        """
        ...


@typing.runtime_checkable
class TorchJitTraceNamespaceProtocol(typing.Protocol):
    """Structural protocol for legacy ``torch.jit`` namespaces exposing ``trace`` (PyTorch <= 2.15)."""

    def trace(
        self,
        func: BackendOperand,
        example_inputs: Sequence[BackendArg],
    ) -> BackendArg:
        """Trace ``func`` with ``example_inputs`` via legacy TorchScript.

        Args:
            func (BackendOperand): Module or callable to trace.
            example_inputs (Sequence[BackendArg]): Example positional tensor inputs.

        Returns:
            BackendArg: Traced callable module.
        """
        ...


def zeros(cls: type | None, shape: tuple[int, ...]) -> BackendArg:
    """Execute zeros for compiler processing.

    Args:
        cls (type | None): Class.
        shape (tuple[int, ...]): Shape.

    Args:
        cls (type | None): Class.
        shape (tuple[int, ...]): Shape.

    Args:
        cls (type | None): The class.
    shape (tuple[int, ...]): Input `shape` argument (shape).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    return adapt_backend_module(torch).zeros(shape)


def array(cls: type | None, data: BackendArg, dtype: BackendArg = None) -> BackendArg:
    """Execute array for compiler processing.

    Args:
        cls (type | None): Class.
        data (BackendArg): Data.
        dtype (BackendArg): Dtype.

    Args:
        cls (type | None): Class.
        data (BackendArg): Data.
        dtype (BackendArg): Dtype.

    Args:
        cls (type | None): The class.
    data (BackendArg): Input `data` argument (data).
        dtype (BackendArg): Input `dtype` argument (dtype).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    tensor_fn = adapt_backend_module(torch).require_op("tensor")
    if dtype is not None:
        dtype_str = str(adapt_backend_module(dtype).get_symbol("value", dtype)).split(".")[-1]
        dt = adapt_backend_module(torch).get_symbol(dtype_str, None)
        return tensor_fn(data, dtype=dt)
    return tensor_fn(data)


def asarray(cls: type | None, data: BackendArg) -> BackendArg:
    """Execute asarray for compiler processing.

    Args:
        cls (type | None): Class.
        data (BackendArg): Data.

    Args:
        cls (type | None): Class.
        data (BackendArg): Data.

    Args:
        cls (type | None): The class.
    data (BackendArg): Input `data` argument (data).

    Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
    """
    return adapt_backend_module(torch).require_op("as_tensor")(data)


def item(cls: type | None, data: BackendArg) -> float:
    """Execute item for compiler processing.

    Args:
        cls (type | None): Class.
        data (BackendArg): Data.

    Args:
        cls (type | None): Class.
        data (BackendArg): Data.

    Args:
        cls (type | None): The class.
    data (BackendArg): Input `data` argument (data).

    Returns:
        float: Computed `float` output.
    """
    return coerce_float(adapt_backend_module(torch).require_op("as_tensor")(data).item())
