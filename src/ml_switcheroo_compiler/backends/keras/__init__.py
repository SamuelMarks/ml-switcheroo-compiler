"""Keras Code Generator Package."""

from __future__ import annotations

import importlib.util

from ml_switcheroo_compiler.backends.registry import BackendRegistry

try:
    _has_pkg = importlib.util.find_spec("keras") is not None
except ValueError:
    _has_pkg = True

if not _has_pkg and not BackendRegistry.is_doc_or_test_runtime():
    raise ImportError("The 'keras' backend requires the 'keras' library to be installed.")

from .eager import execute_op
from .generator import KerasCodeGenerator

__all__ = ["KerasCodeGenerator", "execute_op"]
