"""Tests for the generate_stubs script."""

from __future__ import annotations

import inspect
import json
import runpy
import sys
import types
import typing
from pathlib import Path
from unittest.mock import patch

import pytest
from pytest import CaptureFixture

import scripts.generate_stubs as gs
from ml_switcheroo_compiler.core.shape import TypedVariadicCallable

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg


def test_clean_type_annotation() -> None:
    """Verify _clean_type_annotation across safe types, None, arrays, and syntax errors."""
    assert gs._clean_type_annotation(None) == "Tensor"
    assert gs._clean_type_annotation("") == "Tensor"
    assert gs._clean_type_annotation("None") == "Tensor"
    assert gs._clean_type_annotation("array_like") == "Tensor"
    assert gs._clean_type_annotation("`np._NoValue`") == "None"
    assert gs._clean_type_annotation("int | float") == "Tensor"
    assert gs._clean_type_annotation("{a, b}") == "Tensor"
    assert gs._clean_type_annotation("invalid-syntax") == "Tensor"
    assert gs._clean_type_annotation("UnknownType") == "Tensor"
    assert gs._clean_type_annotation("int") == "int"
    assert gs._clean_type_annotation("float") == "float"
    assert gs._clean_type_annotation("bool") == "bool"
    assert gs._clean_type_annotation("str") == "str"
    assert gs._clean_type_annotation("Optional[int]") == "Optional[int]"
    assert gs._clean_type_annotation("123 syntax error !@#") == "Tensor"


def test_format_param_stub() -> None:
    """Verify _format_param_stub for positional, var-positional, var-keyword, and invalid names."""
    assert gs._format_param_stub({}) is None
    assert gs._format_param_stub({"name": ""}) is None
    assert gs._format_param_stub({"name": "**kwargs"}) is None
    assert gs._format_param_stub({"name": "a, b"}) is None
    assert gs._format_param_stub({"name": "a b"}) is None
    assert gs._format_param_stub({"name": "123invalid"}) is None
    assert gs._format_param_stub({"name": "x", "kind": "VAR_POSITIONAL"}) == "*x: Tensor"
    assert gs._format_param_stub({"name": "kw", "kind": "VAR_KEYWORD"}) == "**kw: Tensor"
    assert gs._format_param_stub({"name": "x", "default": 0}) == "x: Tensor = ..."
    assert gs._format_param_stub({"name": "x"}) == "x: Tensor"


def test_generate_stubs_from_snapshot_exhaustive(tmp_path: Path) -> None:
    """Verify _generate_stubs_from_snapshot with complex parameters, returns, and fallbacks.

    Args:
        tmp_path (Path): Pytest temporary path fixture.
    """
    from ml_switcheroo_compiler.core.shape import IRAttrValue

    out_file = tmp_path / "snapshot_stubs.pyi"
    snap_data: dict[str, IRAttrValue] = {
        "categories": {
            "math": [
                {
                    "name": "f_full",
                    "kind": "function",
                    "params": [
                        {"name": "x", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "y", "kind": "POSITIONAL_OR_KEYWORD", "default": 0},
                        {"name": "args", "kind": "VAR_POSITIONAL"},
                        {"name": "kw1", "kind": "KEYWORD_ONLY"},
                        {"name": "kwargs", "kind": "VAR_KEYWORD"},
                        "not_dict_param",
                        {"name": "invalid,name"},
                    ],
                    "returns": "int",
                },
                {
                    "name": "f_kw_only_star",
                    "kind": "function",
                    "params": [{"name": "kw1", "kind": "KEYWORD_ONLY"}],
                    "returns": "UnknownReturn",
                },
                {
                    "name": "f_empty",
                    "kind": "function",
                    "params": [],
                },
                {
                    "name": "f_non_list_params",
                    "kind": "function",
                    "params": "not_a_list",
                },
                {"name": "Tensor", "kind": "function"},
                {"name": "_private", "kind": "function"},
                {"name": "123invalid", "kind": "function"},
                {"name": "f_class", "kind": "class"},
                "not_dict_item",
            ],
            "invalid_category": "not_a_list",
        }
    }
    count = gs._generate_stubs_from_snapshot(snap_data, "numpy", str(out_file))
    assert count >= 3
    content = out_file.read_text(encoding="utf-8")
    assert "def f_full(x: Tensor, y: Tensor = ..., *args: Tensor, kw1: Tensor, **kwargs: Tensor) -> int: ..." in content
    assert "def f_kw_only_star(*, kw1: Tensor) -> Tensor: ..." in content
    assert "def f_empty(*args: Tensor, **kwargs: Tensor) -> Tensor: ..." in content
    assert "def f_non_list_params(*args: Tensor, **kwargs: Tensor) -> Tensor: ..." in content


def test_generate_stubs_from_live_module_exhaustive(tmp_path: Path) -> None:
    """Verify _generate_stubs_from_live_module with imports, signatures, and fallback handlers.

    Args:
        tmp_path (Path): Pytest temporary path fixture.
    """
    out_file = tmp_path / "live_stubs.pyi"

    # 1. Unimportable module branch
    count_unimportable = gs._generate_stubs_from_live_module("nonexistent_module_xyz", "dummy", str(out_file))
    assert count_unimportable == 0
    assert "class Tensor:" in out_file.read_text(encoding="utf-8")

    # 2. Fake module with inspectable functions and signature failure
    fake_mod = types.ModuleType("fake_fw")
    pytest.MonkeyPatch().setattr(fake_mod, "_priv", 1, raising=False)
    pytest.MonkeyPatch().setattr(fake_mod, "Tensor", 2, raising=False)
    pytest.MonkeyPatch().setattr(fake_mod, "non_callable", 42, raising=False)

    def f_normal(x: BackendArg, y: BackendArg = 10) -> None:
        """Test function f_normal.

        Args:
            x: Test parameter `x`.
            y: Test parameter `y`.
        """
        pass

    def f_varargs(*args: BackendArg, **kwargs: BackendArg) -> None:
        """Test function f_varargs.

        Args:
            args: Test parameter `args`.
            kwargs: Test parameter `kwargs`.
        """
        pass

    def f_kwonly(*, k1: BackendArg, k2: BackendArg = 20) -> None:
        """Test function f_kwonly.

        Args:
            k1: Test parameter `k1`.
            k2: Test parameter `k2`.
        """
        pass

    def f_varpos_kw(*args: BackendArg, k1: BackendArg) -> None:
        """Test function f_varpos_kw.

        Args:
            k1: Test parameter `k1`.
            args: Test parameter `args`.
        """
        pass

    class BadSig:
        """Callable that throws TypeError when inspected."""

        fail_sig = True

        def __call__(self) -> None:
            """Test function __call__."""
            pass

    bad_obj = BadSig()
    pytest.MonkeyPatch().setattr(
        fake_mod,
        "stub_exports",
        {
            "_priv": 1,
            "Tensor": 2,
            "non_callable": 42,
            "f_normal": f_normal,
            "f_varargs": f_varargs,
            "f_kwonly": f_kwonly,
            "f_varpos_kw": f_varpos_kw,
            "bad_sig": bad_obj,
        },
        raising=False,
    )

    real_sig = inspect.signature

    def smart_sig(obj: TypedVariadicCallable[BackendArg] | BadSig) -> inspect.Signature:
        """Test function smart_sig.

        Args:
            obj (TypedVariadicCallable[BackendArg] | BadSig): Test parameter `obj`.

        Returns:
            inspect.Signature: Computed output value from `smart_sig`.

        Raises:
            ValueError: When raised during `smart_sig` (Signature failed).
        """
        if isinstance(obj, BadSig):
            raise ValueError("Signature failed")
        return real_sig(obj)

    import importlib
    import importlib.util

    real_import = importlib.import_module

    def mock_import(name: str, *args: BackendArg, **kwargs: BackendArg) -> types.ModuleType:
        """Test function mock_import.

        Args:
            name: Test parameter `name`.
            args: Test parameter `args`.
            kwargs: Test parameter `kwargs`.

        Returns:
            types.ModuleType: Computed output value from `mock_import`.
        """
        if name == "fake_fw":
            return fake_mod
        return real_import(name)

    with patch("inspect.signature", side_effect=smart_sig):
        with patch("importlib.import_module", side_effect=mock_import):
            count_live = gs._generate_stubs_from_live_module("fake_fw", "dummy", str(out_file))
            assert count_live >= 5

    content = out_file.read_text(encoding="utf-8")
    assert "def f_normal(x: Tensor, y: Tensor = ...) -> Tensor: ..." in content
    assert "def f_varargs(*args: Tensor, **kwargs: Tensor) -> Tensor: ..." in content
    assert "def f_kwonly(*, k1: Tensor, k2: Tensor = ...) -> Tensor: ..." in content
    assert "def f_varpos_kw(*args: Tensor, k1: Tensor) -> Tensor: ..." in content
    assert "def bad_sig(*args: Tensor, **kwargs: Tensor) -> Tensor: ..." in content


def test_generate_stubs_from_disk_module_ast(tmp_path: Path) -> None:
    """Verify `_generate_stubs_from_live_module` AST extraction on an on-disk Python module.

    Args:
        tmp_path (Path): Pytest temporary path fixture.
    """
    import importlib.util

    disk_py = tmp_path / "disk_fw.py"
    disk_py.write_text(
        "CONST_X = 1\n"
        "def disk_add(a, b=1):\n    return a + b\n"
        "def disk_kw(*, flag=True):\n    return flag\n"
        "def disk_var(*xs, **kws):\n    return xs\n"
        "def _hidden():\n    return 0\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("disk_fw", str(disk_py))
    assert spec is not None and spec.loader is not None
    disk_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(disk_mod)
    out_disk = tmp_path / "disk_stubs.pyi"
    with (
        patch("inspect.getsourcefile", return_value=str(disk_py)),
        patch("importlib.import_module", return_value=disk_mod),
    ):
        disk_count = gs._generate_stubs_from_live_module(("disk_fw", "disk_fw"), "dummy", str(out_disk))
        assert disk_count == 3
    disk_content = out_disk.read_text(encoding="utf-8")
    assert "def disk_add(a: Tensor, b: Tensor = ...) -> Tensor: ..." in disk_content
    assert "def disk_kw(*, flag: Tensor = ...) -> Tensor: ..." in disk_content
    assert "def disk_var(*xs: Tensor, **kws: Tensor) -> Tensor: ..." in disk_content
    with patch("inspect.getsourcefile", side_effect=TypeError("built-in")):
        assert gs._collect_live_module_stub_lines(disk_mod, set()) == []
    with patch("inspect.getsourcefile", return_value=str(tmp_path / "missing_src.py")):
        assert gs._collect_live_module_stub_lines(disk_mod, set()) == []
    assert gs._collect_live_module_stub_lines(42, set()) == []


def test_generate_stubs_corrupt_json_fallback(tmp_path: Path) -> None:
    """Verify fallback from corrupt JSON to live module inspection.

    Args:
        tmp_path (Path): Pytest temporary path fixture.
    """
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    # Write invalid JSON
    (snap_dir / "numpy_v1.json").write_text("corrupted json {", encoding="utf-8")

    out_base = tmp_path / "backends"
    numpy_dir = out_base / "numpy"
    numpy_dir.mkdir(parents=True)

    with patch("scripts.generate_stubs._generate_stubs_from_live_module", return_value=10) as mock_live:
        gs.generate_stubs(snapshot_dir=str(snap_dir), out_base_dir=str(out_base))
        mock_live.assert_called()


def test_generate_stubs_no_snapshot_dir(capsys: CaptureFixture[str]) -> None:
    """Test generate_stubs when snapshot directory does not exist.

    Args:
        capsys (CaptureFixture[str]): Pytest fixture for capturing stdout/stderr.
    """
    with patch("os.path.exists", return_value=False):
        gs.generate_stubs()

    captured = capsys.readouterr()
    assert "Snapshot directory not found" in captured.out


def test_generate_stubs_success(capsys: CaptureFixture[str], tmp_path: Path) -> None:
    """Test generate_stubs successfully.

    Args:
        capsys (CaptureFixture[str]): Pytest fixture for capturing stdout/stderr.
        tmp_path (Path): Pytest fixture for temp path.
    """
    mock_data = {
        "categories": {
            "math": [
                {"name": "add", "kind": "function"},
                {"name": "sub", "kind": "function"},
                {"name": "invalid-name", "kind": "function"},
                {"name": "__private", "kind": "function"},
                {"name": "Constant", "kind": "class"},
                "not a dict",
            ],
            "not a list": "string value",
        }
    }

    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    (snap_dir / "numpy_v1.json").write_text(json.dumps(mock_data), encoding="utf-8")

    out_base = tmp_path / "backends"
    numpy_dir = out_base / "numpy"
    numpy_dir.mkdir(parents=True)

    gs.generate_stubs(snapshot_dir=str(snap_dir), out_base_dir=str(out_base))

    captured = capsys.readouterr()
    assert "Generated" in captured.out

    stub_path = numpy_dir / "snapshot_stubs.pyi"
    assert stub_path.exists()
    written = stub_path.read_text(encoding="utf-8")

    assert "def add(*args: Tensor, **kwargs: Tensor) -> Tensor: ..." in written
    assert "def sub(*args: Tensor, **kwargs: Tensor) -> Tensor: ..." in written
    assert "invalid" not in written
    assert "__private" not in written
    assert "Constant" not in written


def test_generate_stubs_malformed_categories(tmp_path: Path) -> None:
    """Test when categories is not a dict.

    Args:
        tmp_path (Path): Pytest fixture for temp path.
    """
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    (snap_dir / "numpy_v1.json").write_text(json.dumps({"categories": ["not", "a", "dict"]}), encoding="utf-8")

    out_base = tmp_path / "backends"
    numpy_dir = out_base / "numpy"
    numpy_dir.mkdir(parents=True)

    gs.generate_stubs(snapshot_dir=str(snap_dir), out_base_dir=str(out_base))
    assert (numpy_dir / "snapshot_stubs.pyi").exists()


def test_generate_stubs_no_files(tmp_path: Path) -> None:
    """Test generate_stubs when there are no snapshot files for a framework.

    Args:
        tmp_path (Path): Pytest fixture for temp path.
    """
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()

    out_base = tmp_path / "backends"
    numpy_dir = out_base / "numpy"
    numpy_dir.mkdir(parents=True)

    with patch("scripts.generate_stubs._generate_stubs_from_live_module", return_value=5) as mock_live:
        gs.generate_stubs(snapshot_dir=str(snap_dir), out_base_dir=str(out_base))
        mock_live.assert_called_once()


def test_generate_stubs_file_not_dir(tmp_path: Path) -> None:
    """Test generate_stubs when snapshot_dir is a file rather than a directory.

    Args:
        tmp_path (Path): Pytest fixture for temp path.
    """
    snap_file = tmp_path / "snapshot_file"
    snap_file.write_text("not a directory", encoding="utf-8")

    out_base = tmp_path / "backends"
    numpy_dir = out_base / "numpy"
    numpy_dir.mkdir(parents=True)

    with patch("scripts.generate_stubs._generate_stubs_from_live_module", return_value=1) as mock_live:
        gs.generate_stubs(snapshot_dir=str(snap_file), out_base_dir=str(out_base))
        mock_live.assert_called_once()


def test_generate_stubs_missing_backend_dir(tmp_path: Path) -> None:
    """Test generate_stubs when backend dir does not exist.

    Args:
        tmp_path (Path): Pytest fixture for temp path.
    """
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    (snap_dir / "numpy_v1.json").write_text(json.dumps({}), encoding="utf-8")

    out_base = tmp_path / "backends"

    gs.generate_stubs(snapshot_dir=str(snap_dir), out_base_dir=str(out_base))
    assert not (out_base / "numpy" / "snapshot_stubs.pyi").exists()


def test_main_and_runpy(capsys: CaptureFixture[str]) -> None:
    """Test main entry point and __main__ block.

    Args:
        capsys (CaptureFixture[str]): Pytest fixture for capturing stdout/stderr.
    """
    with patch("scripts.generate_stubs.generate_stubs") as mock_gen:
        gs.main()
        mock_gen.assert_called_once()

    with pytest.MonkeyPatch().context() as mp:
        mp.delitem(sys.modules, "scripts.generate_stubs", raising=False)
        with patch.object(sys, "argv", ["generate_stubs.py"]):
            with patch("os.path.exists", return_value=False):
                runpy.run_module("scripts.generate_stubs", run_name="__main__")

    captured = capsys.readouterr()
    assert "Snapshot directory not found" in captured.out


def test_format_params_via_ecosystem() -> None:
    """Verify format_params_via_ecosystem formatting with defaults and types."""
    from ml_switcheroo_compiler.core.shape import IRAttrValue

    params: list[dict[str, IRAttrValue] | IRAttrValue] = [
        {"name": "x", "kind": "POSITIONAL_OR_KEYWORD", "annotation": "Tensor"},
        {"name": "dim", "kind": "KEYWORD_ONLY", "annotation": "int", "default": 0},
        "invalid",
        {"name": ""},
    ]
    res = gs.format_params_via_ecosystem(params, has_varargs=True)
    assert "x: Tensor" in res
    assert "dim: int = 0" in res


def test_clean_type_annotation_additional_branches() -> None:
    """Verify clean_type_annotation branches for constants and expressions."""
    assert gs._clean_type_annotation('Sequence["int"]') == "int"
    assert gs._clean_type_annotation('Sequence["bar"]') == "Tensor"
    assert gs._clean_type_annotation("1 + 2") == "Tensor"


def test_generate_stubs_with_gzipped_snapshots(tmp_path: Path) -> None:
    """Verify stub generation reading from compressed .json.gz snapshot files.

    Args:
        tmp_path (Path): Pytest temporary path fixture.
    """
    import gzip

    mock_data = {
        "categories": {
            "math": [
                {"name": "gz_add", "kind": "function"},
            ]
        }
    }
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    gz_file = snap_dir / "numpy_v1.json.gz"
    with gzip.open(gz_file, "wt", encoding="utf-8") as f:
        f.write(json.dumps(mock_data))

    out_base = tmp_path / "backends"
    numpy_dir = out_base / "numpy"
    numpy_dir.mkdir(parents=True)

    gs.generate_stubs(snapshot_dir=str(snap_dir), out_base_dir=str(out_base))
    stub_file = numpy_dir / "snapshot_stubs.pyi"
    assert stub_file.exists()
    content = stub_file.read_text(encoding="utf-8")
    assert "def gz_add" in content


def test_generate_fallback_backend_stubs(tmp_path: Path) -> None:
    """Verify _generate_fallback_backend_stubs generates valid AST stubs for edge backends.

    Args:
        tmp_path (Path): Pytest temporary path fixture.
    """
    out_file = tmp_path / "fallback.pyi"
    count = gs._generate_fallback_backend_stubs("edge_mlir", str(out_file))
    assert count > 0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "def add(x1: Tensor, x2: Tensor | float | int) -> Tensor: ..." in content
    assert "def zeros(shape: Sequence[int], dtype: str | None = ...) -> Tensor: ..." in content


def test_generate_stubs_fallback_generation(tmp_path: Path) -> None:
    """Verify fallback stub generation path when snapshot and live introspection return zero.

    Args:
        tmp_path (Path): Pytest temporary path fixture.
    """
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()

    out_base = tmp_path / "backends"
    edge_dir = out_base / "edge"
    edge_dir.mkdir(parents=True)

    with patch("scripts.generate_stubs._generate_stubs_from_live_module", return_value=0):
        gs.generate_stubs(snapshot_dir=str(snap_dir), out_base_dir=str(out_base))

    with patch("scripts.generate_stubs._generate_stubs_from_live_module", return_value=5):
        gs.generate_stubs(snapshot_dir=str(snap_dir), out_base_dir=str(out_base))

    stub_file = edge_dir / "snapshot_stubs.pyi"
    assert stub_file.exists()
    content = stub_file.read_text(encoding="utf-8")
    assert "def add" in content


def test_sanitize_default_and_format_param_list_coverage() -> None:
    """Verify _sanitize_default, _format_param_list, and validate_pyi_stub branches."""
    import pytest

    assert gs._sanitize_default("<unrepresentable>") == "..."
    assert gs._sanitize_default("42") == "42"
    assert gs._sanitize_default("[1, 2]") == "[1, 2]"
    assert gs._sanitize_default("lambda x: x") == "..."
    assert gs._sanitize_default("invalid syntax :::") == "..."

    sig = gs._format_param_list(
        [
            {"name": "x", "annotation": "int", "default": "1", "kind": "POSITIONAL_OR_KEYWORD"},
            {"name": "y", "annotation": "", "default": None, "kind": "POSITIONAL_OR_KEYWORD"},
            {"name": "args", "kind": "VAR_POSITIONAL"},
            {"name": "kwargs", "kind": "VAR_KEYWORD"},
        ],
        has_varargs=True,
    )
    assert sig == "x: int = 1, y: Tensor, *args, **kwargs"

    sig_varargs = gs._format_param_list(
        [{"name": "self", "kind": "POSITIONAL_OR_KEYWORD"}],
        has_varargs=True,
    )
    assert "*args: Tensor" in sig_varargs

    with pytest.raises(SyntaxError):
        gs.validate_pyi_stub("def broken(:\n")

    assert gs._clean_type_annotation("Union['int', 'UnknownType']") == "Tensor"
    assert gs._clean_type_annotation("Union['int']") == "int"
    assert gs._clean_type_annotation("x[1:]") == "Tensor"
    assert gs._clean_type_annotation("x[") == "Tensor"
    long_def = gs._format_def_stub("very_long_op", [f"param_{idx}: Tensor = ..." for idx in range(8)])
    assert "\n    param_0: Tensor = ...," in long_def
    fake_live = types.ModuleType("fake_kw_mod")
    pytest.MonkeyPatch().setattr(fake_live, "stub_exports", {"for": len, "valid_fn": len}, raising=False)
    seen_kw: set[str] = {"valid_fn"}
    assert gs._collect_live_module_stub_lines(fake_live, seen_kw) == []
