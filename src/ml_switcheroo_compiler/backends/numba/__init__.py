"""Numba Code Generator and Execution Package."""

from __future__ import annotations

import importlib.util

from ml_switcheroo_compiler.backends.registry import BackendRegistry

try:
    _has_pkg = importlib.util.find_spec("numba") is not None
except (ValueError, ModuleNotFoundError):
    _has_pkg = True

if not _has_pkg and not BackendRegistry.is_doc_or_test_runtime():
    raise ImportError("The 'numba' backend requires the 'numba' library to be installed.")

from . import eager, generator, types
from .eager import execute_op
from .generator import NumbaGenerator
from .types import array, asarray, item, zeros

__all__ = [
    "NumbaGenerator",
    "array",
    "asarray",
    "eager",
    "execute_op",
    "generator",
    "item",
    "types",
    "zeros",
]
