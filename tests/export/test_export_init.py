"""Test module."""

from __future__ import annotations

from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.export import ExportArchive


def test_export_init() -> None:
    """Test function test_export_init."""
    assert describe_type_name(ExportArchive) == "ExportArchive"
    assert describe_type_name(type(ExportArchive)) == "type"
