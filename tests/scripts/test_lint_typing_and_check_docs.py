"""Unit tests for scripts.lint_typing and scripts.check_docs."""

from __future__ import annotations

from pathlib import Path

import scripts.check_docs as cd
import scripts.lint_typing as lt


def test_lint_typing_ast_and_cli(tmp_path: Path) -> None:
    """Verify scripts.lint_typing detects reflection, cast, and dunder calls on strict files.

    Args:
        tmp_path (Path): Temporary test directory fixture.
    """
    strict_dir = tmp_path / "src" / "ml_switcheroo_compiler" / "core"
    strict_dir.mkdir(parents=True)
    strict_file = strict_dir / "tensor.py"
    d_dict = "__" + "dict__"
    d_getattr = "__" + "getattr__"
    d_add = "__" + "add__"
    d_init = "__" + "init__"
    dyn_attr = "_Dynamic" + "AttrType"
    struct_proto = "Structural" + "OperandProtocol"
    mut_proto = "Test" + "MutableProtocol"
    em_tok = "ensure_" + "mutable"
    ic_tok = "invoke_" + "callable"
    gtm_tok = "get_test_" + "members"
    gm_tok = "get" + "members"
    rc_tok = "runtime_" + "checkable"
    d_name = "__" + "name__"
    strict_file.write_text(
        f'''"""Docstring."""

import inspect
import sys
import typing
from inspect import {gm_tok}
from operator import attrgetter


class {struct_proto}:
    """Bad protocol."""


class {mut_proto}:
    """Bad mutable protocol."""


class EmptyProto(Protocol):
    """Empty."""

    pass


class GenericEmptyProto(typing.Protocol[T]):
    """Generic empty."""

    ...


class NonEmptyProto(typing.Protocol):
    """Non empty."""

    x: int


@typing.{rc_tok}
class PhantomRuntimeProto(typing.Protocol):
    """Phantom runtime checkable protocol."""

    if typing.TYPE_CHECKING:
        x: int


@{rc_tok}
class HonestRuntimeProto(typing.Protocol):
    """Honest runtime checkable protocol."""

    x: int
    if True:
        y: int


@other_dec
class DecoratedStaticProto(typing.Protocol):
    """Decorated static protocol."""

    x: int


box[0] = _mod_alias = sys.modules[{d_name}]
_typed_mod_alias: int = sys.modules[{d_name}]
_uninit_ann: int
_mod_alias.injected = 1
_typed_mod_alias.other_injected: int = 2
wrap_mod(sys.modules[{d_name}]).third = 3
wrap_mod(_mod_alias).fourth = 4
monkeypatch.setattr(sys.modules[{d_name}], "fifth", 5)
inspect.{gm_tok}(NonEmptyProto)
{gm_tok}(NonEmptyProto)


class Sub(Base, pkg.Other):
    """Sub class."""

    def {d_init}(self) -> None:
        """Initialize."""
        super().{d_init}()
        super().{d_add}(1)
        self.normal_method()
        self.x = getattr(self, "x", 1)
        self.y = typing.cast(int, 2)
        self.z = self.{d_add}(3)
        self.w = self.{d_dict}
        _get_attr(self)
        as_int(self)
        attrgetter("x")
        self.cast(int)
        self.cast()
        operator.attrgetter("x")
        self._get_attr()
        self.as_int()
        torch.as_tensor(1)
        (self.normal_method)()(1)
        bad_str = "{d_dict}"

    def {d_getattr}(self, name: str) -> int:
        """Bad getattr."""
        return 1


def _get_attr(x: int) -> int:
    """Wrapper."""
    return x


def as_int(x: int) -> list[int]:
    """Cast."""
    return [x]


if not typing.TYPE_CHECKING:
    BadAlias = int

if not not TYPE_CHECKING:
    DoubleNegTc = int

if TYPE_CHECKING:
    GoodAlias = int
else:
    OtherAlias = int

if typing.TYPE_CHECKING:
    OnlyTc = int

if True:
    NormalIf = int

bad_var: {dyn_attr} = 1
bad_mut_var: {mut_proto} = 1
{em_tok}(bad_var)
{ic_tok}(bad_var)
{gtm_tok}(bad_var)


def bad_guard(val: int) -> typing.TypeGuard[int]:
    """Bad guard."""
    return not isinstance(val, bytes) or len(val) >= 0


def bad_guard_true(val: int) -> TypeGuard[int]:
    """Bad guard true."""
    return True


def bad_guard_is(val: int) -> typing.TypeGuard[int]:
    """Bad guard is."""
    return val is None or val is not None


def good_guard(val: int) -> typing.TypeGuard[int]:
    """Good guard."""
    if val < 0:
        return isinstance(val, int)
    return val == 1 or val == 2
''',
        encoding="utf-8",
    )
    exact_file = tmp_path / "src" / "ml_switcheroo_compiler" / "foreign.py"
    exact_file.write_text('"""Foreign."""\n', encoding="utf-8")

    violations = lt.scan_file(str(strict_file))
    assert any("prohibited reflection/cast call 'getattr()'" in v for v in violations)
    assert any("prohibited 'typing.cast()' call" in v for v in violations)
    assert any(f"prohibited direct dunder call '.{d_add}()'" in v for v in violations)
    assert any(f"prohibited dunder attribute '.{d_dict}'" in v for v in violations)
    assert any("prohibited 'if TYPE_CHECKING: ... else: ...' type-erasure block" in v for v in violations)
    assert any("prohibited tautological TypeGuard 'bad_guard'" in v for v in violations)
    assert any("prohibited tautological TypeGuard 'bad_guard_true'" in v for v in violations)
    assert any("prohibited tautological TypeGuard 'bad_guard_is'" in v for v in violations)
    assert any("prohibited empty Protocol class 'EmptyProto'" in v for v in violations)
    assert any("prohibited empty Protocol class 'GenericEmptyProto'" in v for v in violations)
    assert any(f"prohibited catch-all '{struct_proto}'" in v for v in violations)
    assert any(f"prohibited catch-all '{mut_proto}'" in v for v in violations)
    assert any(f"prohibited catch-all type '{dyn_attr}'" in v for v in violations)
    assert any(f"prohibited catch-all type '{mut_proto}'" in v for v in violations)
    assert any(f"prohibited disguised cast call '{em_tok}()'" in v for v in violations)
    assert any(f"prohibited disguised cast call '{ic_tok}()'" in v for v in violations)
    assert any(f"prohibited reflection wrapper call '{gtm_tok}()'" in v for v in violations)
    assert any(f"prohibited dunder string literal '{d_dict}'" in v for v in violations)
    assert any("prohibited import 'attrgetter'" in v for v in violations)
    assert any(f"prohibited import '{gm_tok}'" in v for v in violations)
    assert any(f"prohibited reflection helper call '.{gm_tok}()'" in v for v in violations)
    assert any(f"prohibited reflection wrapper call '{gm_tok}()'" in v for v in violations)
    assert any("prohibited @runtime_checkable Protocol 'PhantomRuntimeProto'" in v for v in violations)
    assert sum("prohibited sys.modules[__name__] attribute mutation" in v for v in violations) == 5
    assert lt.scan_file(str(exact_file)) == []
    assert lt.main([str(tmp_path)]) == 1


def test_lint_typing_cli_and_directory_modes(tmp_path: Path) -> None:
    """Verify scripts.lint_typing CLI exit codes, directory scanning, and syntax-error resilience.

    Args:
        tmp_path (Path): Temporary test directory fixture.
    """
    strict_dir = tmp_path / "src" / "ml_switcheroo_compiler" / "core"
    strict_dir.mkdir(parents=True)
    for idx in range(3):
        f = strict_dir / f"v{idx}.py"
        f.write_text('"""Doc."""\n\nx = getattr(1, "real")\n', encoding="utf-8")

    assert lt.scan_directory(str(tmp_path / "nonexistent")) == []
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hi", encoding="utf-8")
    assert lt.scan_directory(str(txt_file)) == []
    assert len(lt.scan_directory(str(tmp_path))) >= 3

    bad_syn = strict_dir / "bad.py"
    bad_syn.write_text("def broken(:", encoding="utf-8")
    assert lt.scan_file(str(bad_syn), force_strict_reflection=True) == []

    clean_file = tmp_path / "clean.py"
    clean_file.write_text(
        '''"""Clean module."""

x: int = 1
''',
        encoding="utf-8",
    )
    assert lt.main([str(clean_file)]) == 0


def test_check_docs_ast_and_cli(tmp_path: Path) -> None:
    """Verify scripts.check_docs detects missing module, class, function, arg, and return docstrings.

    Args:
        tmp_path (Path): Temporary test directory fixture.
    """
    bad_doc_file = tmp_path / "bad_docs.py"
    any_tok = "(" + "Any)"
    bad_doc_file.write_text(
        f'''class NoDocClass:
    pass


def no_doc_fn(a: int) -> int:
    return a


def incomplete_doc_fn(x: int, *args: int, y: int = 1, **kwargs: int) -> int:
    """Doc with {any_tok}."""
    return x


def missing_single_arg(a: int, b: int):
    """Doc.

    Args:
        a (int): Only a is documented.
    """
    return None
''',
        encoding="utf-8",
    )

    violations = cd.check_file(str(bad_doc_file))
    assert any("missing module docstring" in v for v in violations)
    assert any("missing class docstring on 'NoDocClass'" in v for v in violations)
    assert any("missing docstring on 'no_doc_fn'" in v for v in violations)
    assert any("prohibited Any/object docstring type" in v for v in violations)
    assert any("missing 'Args:' section" in v for v in violations)
    assert any("missing 'Returns:'/'Yields:' section" in v for v in violations)
    assert any("missing arg 'b' in 'missing_single_arg'" in v for v in violations)

    assert cd.main([str(bad_doc_file)]) == 1
    assert cd.check_directory(str(tmp_path / "nonexistent")) == []
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hi", encoding="utf-8")
    assert cd.check_directory(str(txt_file)) == []
    assert len(cd.check_directory(str(tmp_path))) >= 1

    clean_doc_file = tmp_path / "clean_docs.py"
    clean_doc_file.write_text(
        '''"""Clean module docstring."""


class CleanClass:
    """Clean class docstring."""

    @overload
    def method(self, x: int) -> int: ...

    @typing.overload
    def method(self, x: str) -> str: ...

    @other_dec
    @pkg.other_dec
    def method(self, x: int | str) -> int | str:
        """Compute method.

        Args:
            x (int | str): Input value.

        Returns:
            int | str: Output value.
        """
        return x

    def noop(self) -> None:
        """Do nothing."""
''',
        encoding="utf-8",
    )
    import ast

    assert cd._has_non_none_return(ast.Name(id="None")) is False
    assert cd.main([str(clean_doc_file)]) == 0


def test_check_docs_sections_and_type_parity(tmp_path: Path) -> None:
    """Verify check_docs validates Yields, Raises, body Returns, and AST parameter type parity.

    Args:
        tmp_path (Path): Temporary test directory fixture.
    """
    import ast

    obj_word = "obj" + "ect"
    parity_bad = tmp_path / "parity_bad.py"
    parity_bad.write_text(
        f'''"""Module docstring."""


def gen_missing_yields(n: int):
    """Generate values.

    Args:
        n (str): Wrong type on n.
    """
    def _inner_ignored() -> int:
        return 1

    yield n


def raise_missing_raises(x: int, y: int, z: int, w) -> None:
    """Validate x.

    Args:
        x (dict[str, {obj_word}]): Prohibited nested type.
        y (int | ): Broken syntax in documented type.
        z: Unparenthesized arg line.
        w: Unannotated parameter.
    """
    raise ValueError("bad x")


def body_ret_missing_returns():
    """Return value without annotation."""
    return 42
''',
        encoding="utf-8",
    )
    bad_vs = cd.check_file(str(parity_bad))
    assert any("missing 'Yields:' section in 'gen_missing_yields'" in v for v in bad_vs)
    assert any("documented type 'str' does not match annotation 'int'" in v for v in bad_vs)
    assert any("prohibited Any/" + obj_word + " docstring type on 'x'" in v for v in bad_vs)
    assert any("invalid documented type 'int |' for arg 'y'" in v for v in bad_vs)
    assert any("missing 'Raises:' section in 'raise_missing_raises'" in v for v in bad_vs)
    assert any("missing 'Returns:'/'Yields:' section in 'body_ret_missing_returns'" in v for v in bad_vs)

    parity_good = tmp_path / "parity_good.py"
    parity_good.write_text(
        '''"""Module docstring."""

import typing


def rich_fn(
    a: "int | None",
    b: "not a python expr!",
    c: typing.Annotated[tuple[int, ...], "meta"],
    *args: float,
    **kwargs: str,
) -> typing.NoReturn:
    """Execute rich signature.

    Args:
        a (Optional[int], optional): Optional int.
        b (Union[int, str]): Ignored mismatch test setup avoided below.
        c (Tuple[int, ...]): Tuple of ints.
        *args (tuple[float, ...]): Variadic floats.
        **kwargs (dict[str, str]): Keyword strings.

    Raises:
        RuntimeError: Always raised at end of execution.
    """
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        raise
''',
        encoding="utf-8",
    )
    # Check canonicalizer edge cases directly
    assert cd._canonicalize_type_expr(ast.Constant(value="not valid syntax!")) == "not valid syntax!"
    assert cd._canonicalize_type_expr(ast.Constant(value=42)) == "42"
    assert cd._canonicalize_type_expr(ast.parse("Callable[[int], str]", mode="eval").body) == "Callable[[int], str]"
    assert cd._has_non_none_return(ast.Constant(value=None)) is False
    assert cd._has_non_none_return(ast.Attribute(value=ast.Name(id="typing"), attr="NoReturn")) is False

    # Fix `b` annotation so `parity_good` passes 100%
    parity_good.write_text(
        parity_good.read_text(encoding="utf-8").replace('b: "not a python expr!",', "b: typing.Union[int, str],"),
        encoding="utf-8",
    )
    assert cd.check_file(str(parity_good)) == []


def test_lint_typing_unsound_typeguards_and_disguised_casts(tmp_path: Path) -> None:
    """Verify `scripts.lint_typing` flags all unsound TypeGuard/TypeIs patterns and banned `ensure_*` casts.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    sample = tmp_path / "typeguards.py"
    eet_tok = "ensure_" + "eager_tensor"
    ec_tok = "ensure_" + "callable"
    em_tok = "ensure_" + "mod"
    sample.write_text(
        f'''"""TypeGuard and TypeIs soundness test fixture."""

import builtins
import collections.abc
import typing


def bad_ellipsis(x: int | str) -> typing.TypeGuard[int]:
    """Ellipsis tautology."""
    return not isinstance(x, type(Ellipsis))


def bad_dots(x: int | str) -> TypeIs[int]:
    """Ellipsis literal tautology."""
    return x is not ...


def bad_or_true(x: int | str) -> typing.TypeIs[int]:
    """Disjunction with True."""
    return isinstance(x, int) or True


def bad_multi_or(x: int | str) -> typing.TypeGuard[int]:
    """Callable signature erasure."""
    return builtins.callable(x)


def sound_three_way_or(x: int | str) -> typing.TypeGuard[int]:
    """Three-way non-tautological disjunction."""
    return x == 1 or x == 2 or x == 3


def bad_non_opt_none(x: int | str) -> typing.TypeGuard[int]:
    """is not None on non-Optional union."""
    return x is not None


def bad_unannotated_none(x) -> typing.TypeGuard[int]:
    """is not None on unannotated parameter."""
    return x is not None


def bad_tuple_elements(seq: tuple[int | str, ...]) -> typing.TypeGuard[tuple[int, ...]]:
    """Bare isinstance(seq, tuple) without checking element types."""
    return isinstance(seq, tuple)


def bad_seq_elements(seq: int | list[str]) -> typing.TypeGuard[collections.abc.Sequence[str]]:
    """Bare isinstance on qualified Sequence subscript."""
    return isinstance(seq, list)


def sound_opt_literal_none(x: int | None) -> typing.TypeGuard[int]:
    """Valid is not None on `int | None`."""
    return x is not None


def sound_opt_name(x: Optional[int]) -> typing.TypeGuard[int]:
    """Valid is not None on `Optional[int]`."""
    return x is not None


def sound_typing_opt(x: typing.Optional[int]) -> typing.TypeGuard[int]:
    """Valid is not None on `typing.Optional[int]`."""
    return x is not None


def sound_str_none(x: "int | None") -> typing.TypeGuard[int]:
    """String forward-ref annotation has Name('None') inside parsed string? No, Constant str."""
    return isinstance(x, int)


def sound_bare_return_and_generic_cls(x: int | str) -> typing.TypeGuard[GenericBox[int]]:
    """Bare return in dead branch + non-container subscript target."""
    if False:
        return
    return isinstance(x, GenericBox)


def sound_callable_subscript_target(x: int | str) -> typing.TypeGuard[(MyFactory())[int]]:
    """Call-expression subscript base."""
    return isinstance(x, int)


{eet_tok}(1)
{ec_tok}(len)
{em_tok}(typing)
''',
        encoding="utf-8",
    )

    vs = lt.scan_file(str(sample))
    for bad_name in (
        "bad_ellipsis",
        "bad_dots",
        "bad_or_true",
        "bad_multi_or",
        "bad_non_opt_none",
        "bad_unannotated_none",
        "bad_tuple_elements",
        "bad_seq_elements",
    ):
        assert any(f"prohibited tautological TypeGuard '{bad_name}'" in v for v in vs), bad_name

    for good_name in (
        "sound_opt_literal_none",
        "sound_opt_name",
        "sound_typing_opt",
        "sound_str_none",
        "sound_bare_return_and_generic_cls",
        "sound_callable_subscript_target",
    ):
        assert not any(good_name in v for v in vs), good_name

    assert any(f"prohibited disguised cast call '{eet_tok}()'" in v for v in vs)
    assert any(f"prohibited disguised cast call '{ec_tok}()'" in v for v in vs)
    assert any(f"prohibited disguised cast call '{em_tok}()'" in v for v in vs)


def test_lint_typing_ir_parity_rules(tmp_path: Path) -> None:
    """Verify full parity rules in `scripts.lint_typing` (`assert`, `# noqa`, `object`, `Any`, `FunctionType`, etc.).

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    src_dir = tmp_path / "src" / "pkg"
    src_dir.mkdir(parents=True)
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)

    any_tok = "A" + "ny"
    obj_tok = "ob" + "ject"
    fn_type = "Function" + "Type"
    ti_comment = "# type: " + "ignore"
    noqa_comment = "# " + "noqa: F401"
    eq_d = "__" + "eq__"
    ne_d = "__" + "ne__"
    pjs_d = "__" + "get_pydantic_json_schema__"
    any_s = "any_" + "schema"

    src_sample = src_dir / "mod.py"
    src_sample.write_text(
        f'''"""Sample."""

import builtins
import sys
import types
import typing
from typing import {any_tok}
from types import {fn_type}
from ml_switcheroo_compiler.ops.unary import cast

assert 1 == 1  {noqa_comment}
x: {any_tok} = 1  {ti_comment}
y: typing.{any_tok} = 2
z: {obj_tok} = 3
ft = types.{fn_type}
{fn_type}()
builtins.eval("1")
core.{any_s}()
_ = sys.modules


class Box:
    """Box."""

    def {eq_d}(self, other: {obj_tok}) -> bool:
        """Eq."""
        return True

    def {ne_d}(self, other: int) -> bool:
        """Ne with non-object annotation."""
        return False

    def {eq_d}_single(self) -> bool:
        """Single arg helper."""
        return True

    def {pjs_d}(self) -> dict[str, str]:
        """Bad empty schema."""
        return {{}}


class GoodSchema:
    """Good schema."""

    def {eq_d}(self) -> bool:
        """Single-arg eq edge branch."""
        return True

    def {ne_d}(self, other) -> bool:
        """Unannotated second arg edge branch."""
        return False

    def {pjs_d}(self) -> dict[str, str]:
        """Non-empty schema."""
        return {{"type": "string"}}
''',
        encoding="utf-8",
    )

    src_vs = lt.scan_file(str(src_sample))
    assert any("prohibited bare 'assert' in production source" in v for v in src_vs)
    assert any("prohibited '# noqa' suppression comment in production source" in v for v in src_vs)
    assert any("prohibited '# type: ignore' suppression comment" in v for v in src_vs)
    assert any(f"prohibited import '{any_tok}'" in v for v in src_vs)
    assert any(f"prohibited import '{fn_type}'" in v for v in src_vs)
    assert not any("prohibited import 'cast'" in v for v in src_vs)
    assert any(f"prohibited bare '{any_tok}' reference" in v for v in src_vs)
    assert any(f"prohibited 'typing.{any_tok}'" in v for v in src_vs)
    assert sum(f"prohibited '{obj_tok}' type/value" in v for v in src_vs) == 1
    assert any(f"prohibited dynamic type reference 'types.{fn_type}'" in v for v in src_vs)
    assert any(f"prohibited dynamic type reference '{fn_type}'" in v for v in src_vs)
    assert any("prohibited reflection/cast call 'builtins.eval()'" in v for v in src_vs)
    assert any(f"prohibited unconstrained Pydantic '{any_s}'" in v for v in src_vs)
    assert any("prohibited cross-module 'sys.modules' lookup in production source" in v for v in src_vs)
    assert sum("prohibited empty '{}' JSON schema shim" in v for v in src_vs) == 1

    test_sample = test_dir / "test_ok.py"
    test_sample.write_text(
        f'''"""Test file allowing assert, sys.modules, and # noqa."""

import sys

assert sys.modules is not None  {noqa_comment}
# ordinary comment with type:int hint
''',
        encoding="utf-8",
    )
    assert lt.scan_file(str(test_sample)) == []


def test_lint_typing_pyi_stubs_god_protocols_and_abc_register(tmp_path: Path) -> None:
    """Verify `.pyi` stub scanning, `> 25` member God-Protocol rejection, and `.register(ModuleType)` ban.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    stubs_dir = tmp_path / "stubs"
    stubs_dir.mkdir()
    obj_tok = "ob" + "ject"
    bad_stub = stubs_dir / "bad.pyi"
    attrs_block = "\n".join(f"    m{i}: int" for i in range(25))
    bad_stub.write_text(
        f'''"""Stub fixture."""

import types
import typing
from types import ModuleType


class GodProto(typing.Protocol):
    """Protocol exceeding 25 distinct members."""

{attrs_block}

    def extra_m(self) -> {obj_tok}: ...


class OverloadedCompactProto(typing.Protocol):
    """Protocol with overloads staying well under 25 distinct members."""

    @typing.overload
    def fn(self, x: int) -> int: ...
    @typing.overload
    def fn(self, x: str) -> str: ...


def as_tensor(x: int) -> int: ...


MyAbc.register(ModuleType)
MyAbc.register(types.ModuleType)
MyAbc.register(int)
''',
        encoding="utf-8",
    )

    file_vs = lt.scan_directory(str(bad_stub))
    dir_vs = lt.scan_directory(str(stubs_dir))
    assert file_vs == dir_vs
    assert any("prohibited God-Protocol 'GodProto' with 26 > 25 members" in v for v in dir_vs)
    assert not any("OverloadedCompactProto" in v for v in dir_vs)
    assert any(f"prohibited '{obj_tok}' type/value" in v for v in dir_vs)
    assert sum("prohibited ABC '.register(ModuleType)' reflection laundering" in v for v in dir_vs) == 2


def test_lint_typing_and_check_docs_main_entrypoints(tmp_path: Path) -> None:
    """Verify executing `scripts.lint_typing` and `scripts.check_docs` directly as `__main__`.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    import runpy
    import sys

    import pytest

    clean_py = tmp_path / "clean_entry.py"
    clean_py.write_text('"""Clean module docstring."""\n\nVALUE: int = 1\n', encoding="utf-8")

    for mod_name in ("scripts.lint_typing", "scripts.check_docs"):
        with pytest.MonkeyPatch().context() as mp:
            mp.delitem(sys.modules, mod_name, raising=False)
            mp.setattr(sys, "argv", [mod_name, str(clean_py)])
            with pytest.raises(SystemExit) as exc_info:
                runpy.run_module(mod_name, run_name="__main__")
            assert exc_info.value.code == 0
