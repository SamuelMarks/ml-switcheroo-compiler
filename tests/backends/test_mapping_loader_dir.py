"""Tests for test_mapping_loader_dir."""

from __future__ import annotations

import contextlib
import typing

import pytest

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg


def test_mapping_loader_dir_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test loading mappings from a directory of yaml files.

    Args:
        monkeypatch: Test parameter `monkeypatch`.
    """
    import os
    from unittest.mock import MagicMock, patch

    from ml_switcheroo_compiler.backends.mapping_loader import load_backend_mappings

    def mock_isdir(path: BackendArg) -> BackendArg:
        """Test function mock_isdir.

        Args:
            path: Test parameter `path`.

        Returns:
            BackendArg: Computed output value from `mock_isdir`.
        """
        return True

    def mock_listdir(path: BackendArg) -> BackendArg:
        """Test function mock_listdir.

        Args:
            path: Test parameter `path`.

        Returns:
            BackendArg: Computed output value from `mock_listdir`.
        """
        return ["test.yaml"]

    mock_data = {"TestOp": {"target_api": "test_api"}}

    with patch("builtins.open", new_callable=MagicMock) as mock_open_func:
        mock_open_func.return_value = contextlib.nullcontext("mock_file")
        with patch("ml_switcheroo_compiler._manifests.parse_structured_text", return_value=mock_data):
            monkeypatch.setattr(os.path, "isdir", mock_isdir)
            monkeypatch.setattr(os, "listdir", mock_listdir)

            schema = load_backend_mappings("mock_backend")
            assert schema.operations["TestOp"].target_api == "test_api"
