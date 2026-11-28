"""Tests for test_ast_validation."""

from __future__ import annotations

import typing

import pytest
from ml_switcheroo_ir import IRGraph

from ml_switcheroo_compiler.backends.pytorch.generator import PyTorchCodeGenerator

if typing.TYPE_CHECKING:
    pass


def test_pytorch_generator_no_numpy_crashes() -> None:
    """Dynamically execute the PyTorchCodeGenerator AST to ensure no NameErrors."""
    graph = IRGraph()
    # Mocking some basic nodes
    # Normally we would build a full graph, but just initializing the generator
    # and testing if the prefix string executes without numpy is sufficient for the hotfix test
    gen = PyTorchCodeGenerator(graph)
    prefix_lines = gen._get_prefix_code()
    prefix_str = "\n".join(prefix_lines)

    # We will execute the prefix in a dictionary
    import importlib.util
    import sys
    from unittest.mock import MagicMock, patch

    mock_torch = MagicMock()
    ctx = (
        patch.dict(
            sys.modules,
            {
                "torch": mock_torch,
                "torch.nn": mock_torch.nn,
                "torch.nn.functional": mock_torch.nn.functional,
                "torch.fft": mock_torch.fft,
                "torch.linalg": mock_torch.linalg,
                "torch.special": mock_torch.special,
            },
        )
        if importlib.util.find_spec("torch") is None
        else MagicMock()
    )
    import os
    import tempfile

    from tests.testing_utils import get_public_symbols

    loaded_symbols: set[str] = set()
    with ctx:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                fpath = os.path.join(tmpdir, "pt_prefix_gen.py")
                with open(fpath, "w", encoding="utf-8") as fh:
                    fh.write(prefix_str + "\n")
                spec = importlib.util.spec_from_file_location("pt_prefix_gen", fpath)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                loaded_symbols = get_public_symbols(mod)
        except NameError as e:
            pytest.fail(f"NameError during PyTorch AST prefix execution: {e}")
        except ImportError as e:
            pytest.fail(f"ImportError during PyTorch AST prefix execution: {e}")
        except Exception as e:
            pytest.fail(f"Unexpected error during PyTorch AST prefix execution: {e}")

    assert "np" not in loaded_symbols and "numpy" not in loaded_symbols, (
        "Numpy import should not be in prefix to prevent leaks."
    )
