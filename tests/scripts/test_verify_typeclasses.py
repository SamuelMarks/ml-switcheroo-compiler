"""Unit tests for `scripts/verify_typeclasses.py` CLI and algebraic law failure paths."""

from __future__ import annotations

import pathlib

import pytest
from ml_switcheroo_ir import Invalid, NonEmpty

import scripts.verify_typeclasses as vt_mod
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from scripts.verify_typeclasses import (
    _ref_array,
    _verify_reference_core_eager_laws,
    main,
    verify_compiler_algebraic_laws,
)


def test_verify_typeclasses_cli_pass_and_fail(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify exit code 0 on real repository backends and exit code 1 on invalid fixture dir.

    Args:
        tmp_path (pathlib.Path): Temporary pytest fixture directory.
        capsys (pytest.CaptureFixture[str]): Standard output/error capture fixture.
    """
    rc_ok = main(["--backends-dir", "src/ml_switcheroo_compiler/backends"])
    captured_ok = capsys.readouterr()
    assert rc_ok == 0
    assert "Haskell-style backend typeclass and YAML verification passed." in captured_ok.out

    rc_fail = main(["--backends-dir", str(tmp_path / "missing_backends")])
    captured_fail = capsys.readouterr()
    assert rc_fail == 1
    assert "backends directory does not exist" in captured_fail.err


def test_verify_typeclasses_reference_laws_error_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover Invalid propagation branches in `_verify_reference_core_eager_laws` and `verify_compiler_algebraic_laws`.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    assert _ref_array(3.5, None) == ((1,), (3.5,))
    assert _ref_array([1, 2], "float32") == ((2,), (1.0, 2.0))

    fault = InvariantViolationFault(subsystem="test", invariant="law", context="forced")

    monkeypatch.setattr(
        vt_mod,
        "verify_core_eager_algebraic_laws",
        lambda *_a, **_kw: Invalid(NonEmpty(head=fault, tail=())),
    )
    res_core = _verify_reference_core_eager_laws()
    assert isinstance(res_core, Invalid)
    assert len(res_core.errors) == 1
    monkeypatch.undo()

    with monkeypatch.context() as mp_bundle:
        mp_bundle.setattr(
            vt_mod,
            "verify_backend_algebra_bundle",
            lambda *_a, **_kw: Invalid(NonEmpty(head=fault, tail=())),
        )
        res_bundle = _verify_reference_core_eager_laws()
        assert isinstance(res_bundle, Invalid)
        assert len(res_bundle.errors) == 1

    with monkeypatch.context() as mp_iso:
        mp_iso.setattr(
            vt_mod,
            "verify_checked_iso_laws",
            lambda *_a, **_kw: Invalid(NonEmpty(head=fault, tail=())),
        )
        res_iso = _verify_reference_core_eager_laws()
        assert isinstance(res_iso, Invalid)
        assert len(res_iso.errors) == 1
        errs = verify_compiler_algebraic_laws()
        assert len(errs) >= 1


def test_verify_typeclasses_main_entrypoint(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify executing `scripts.verify_typeclasses` as `__main__`.

    Args:
        tmp_path (pathlib.Path): Temporary pytest fixture directory.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    import runpy
    import sys

    with monkeypatch.context() as mp:
        mp.delitem(sys.modules, "scripts.verify_typeclasses", raising=False)
        mp.setattr(sys, "argv", ["scripts/verify_typeclasses.py", "--backends-dir", str(tmp_path / "missing_backends")])
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_module("scripts.verify_typeclasses", run_name="__main__")
        assert exc_info.value.code == 1
