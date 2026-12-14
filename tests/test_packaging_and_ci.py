"""Tests verifying package versioning, hatch-requirements externalization, and singular CI release workflow."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ml_switcheroo_compiler import __version__

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent


class _WorkflowPushTrigger(BaseModel):
    """Typed schema for GitHub Actions push trigger."""

    model_config = ConfigDict(extra="ignore")

    branches: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class _WorkflowOnTrigger(BaseModel):
    """Typed schema for GitHub Actions top-level `on` trigger mapping."""

    model_config = ConfigDict(extra="ignore")

    push: _WorkflowPushTrigger = Field(default_factory=_WorkflowPushTrigger)


class _WorkflowStep(BaseModel):
    """Typed schema for a single GitHub Actions job step."""

    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    uses: str | None = None
    run: str | None = None
    if_expr: str | None = Field(default=None, alias="if")


class _WorkflowJob(BaseModel):
    """Typed schema for a single GitHub Actions job."""

    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    needs: str | list[str] | None = None
    steps: list[_WorkflowStep] = Field(default_factory=list)
    if_expr: str | None = Field(default=None, alias="if")


class _WorkflowFile(BaseModel):
    """Typed schema for `.github/workflows/ci.yml`."""

    model_config = ConfigDict(extra="ignore")

    name: str
    on: _WorkflowOnTrigger = Field(default_factory=_WorkflowOnTrigger)
    permissions: dict[str, str] = Field(default_factory=dict)
    jobs: dict[str, _WorkflowJob] = Field(default_factory=dict)


def _parse_toml_scalar(raw_val: str) -> str | bool | list[str] | None:
    """Parse a single-line TOML string, boolean, or string-list value.

    Args:
        raw_val (str): Trimmed right-hand side TOML value expression.

    Returns:
        str | bool | list[str] | None: Parsed scalar or list value, or ``None`` if not a simple supported literal.
    """
    if raw_val in ("true", "false"):
        return raw_val == "true"
    if raw_val.startswith("'''") and raw_val.endswith("'''") and len(raw_val) >= 6:
        return raw_val[3:-3]
    if raw_val.startswith('"') and raw_val.endswith('"'):
        return _eval_str_literal(raw_val)
    if raw_val.startswith("'") and raw_val.endswith("'"):
        return raw_val[1:-1]
    if raw_val.startswith("[") and raw_val.endswith("]"):
        return _eval_str_list(raw_val)
    return None


def _eval_str_literal(expr: str) -> str | None:
    """Safely evaluate a Python/TOML string literal expression.

    Args:
        expr (str): Quoted string literal.

    Returns:
        str | None: Decoded string, or ``None`` on parse failure.
    """
    try:
        parsed = ast.literal_eval(expr)
    except (SyntaxError, ValueError):
        return None
    return parsed if isinstance(parsed, str) else None


def _eval_str_list(expr: str) -> list[str] | None:
    """Safely evaluate a TOML string array literal expression.

    Args:
        expr (str): Bracketed TOML string list literal.

    Returns:
        list[str] | None: List of strings, or ``None`` if not a homogeneous string list.
    """
    try:
        parsed = ast.literal_eval(expr)
    except (SyntaxError, ValueError):
        return None
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return list(parsed)
    return None


def _read_pyproject_tables(pyproject_path: Path) -> dict[str, dict[str, str | bool | list[str]]]:
    """Parse simple table sections and key/value pairs from ``pyproject.toml``.

    Args:
        pyproject_path (Path): Path to ``pyproject.toml``.

    Returns:
        dict[str, dict[str, str | bool | list[str]]]: Mapping of section name to parsed string/bool/string-list values.
    """
    tables: dict[str, dict[str, str | bool | list[str]]] = {}
    current_section = ""
    lines = pyproject_path.read_text(encoding="utf-8").splitlines()
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        idx += 1
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]") and not stripped.startswith("[["):
            current_section = stripped[1:-1].strip()
            tables.setdefault(current_section, {})
            continue
        if "=" not in stripped or not current_section:
            continue
        key, rhs = (part.strip() for part in stripped.split("=", 1))
        if rhs.startswith("[") and not rhs.endswith("]"):
            rhs, idx = _collect_multiline_list(rhs, lines, idx)
        parsed = _parse_toml_scalar(rhs)
        if parsed is not None:
            tables[current_section][key] = parsed
    return tables


def _collect_multiline_list(initial: str, lines: list[str], start_idx: int) -> tuple[str, int]:
    """Collect a multi-line bracketed TOML array starting at ``start_idx``.

    Args:
        initial (str): Initial array fragment from the assignment line.
        lines (list[str]): All lines of the TOML file.
        start_idx (int): Line index immediately following the assignment line.

    Returns:
        tuple[str, int]: Combined array literal string and next line index.
    """
    parts: list[str] = [initial]
    idx = start_idx
    while idx < len(lines):
        segment = lines[idx].strip()
        idx += 1
        if segment.startswith("#"):
            continue
        parts.append(segment)
        if segment.endswith("]"):
            break
    return " ".join(parts), idx


def _load_workflow_raw(ci_path: Path) -> _WorkflowFile:
    """Load and validate `.github/workflows/ci.yml` into a typed Pydantic model.

    Args:
        ci_path (Path): Path to `.github/workflows/ci.yml`.

    Returns:
        _WorkflowFile: Validated workflow schema.
    """
    with open(ci_path, encoding="utf-8") as handle:
        raw_doc = yaml.safe_load(handle)
    assert isinstance(raw_doc, dict)
    normalized = {("on" if key is True else str(key)): val for key, val in raw_doc.items()}
    return _WorkflowFile.model_validate(normalized)


def test_init_version_is_explicitly_annotated_and_exported() -> None:
    """Verify ``src/ml_switcheroo_compiler/__init__.py`` declares typed ``__version__`` and exports it."""
    init_path = _REPO_ROOT / "src" / "ml_switcheroo_compiler" / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"))

    version_ann_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__version__"
    ]
    assert len(version_ann_nodes) == 1
    assert isinstance(version_ann_nodes[0].value, ast.Constant)
    assert version_ann_nodes[0].value.value == __version__
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[a-zA-Z0-9.\-+]+)?", __version__) is not None

    all_assigns = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
    ]
    assert len(all_assigns) == 1
    exported = ast.literal_eval(all_assigns[0].value)
    assert isinstance(exported, list)
    assert "__version__" in exported


def test_pyproject_computes_version_from_init_without_duplication() -> None:
    """Verify ``pyproject.toml`` dynamically computes version from ``src/ml_switcheroo_compiler/__init__.py``."""
    tables = _read_pyproject_tables(_REPO_ROOT / "pyproject.toml")
    project = tables["project"]
    dynamic = project.get("dynamic")

    assert "version" not in project
    assert isinstance(dynamic, list)
    assert "version" in dynamic

    hatch_version = tables["tool.hatch.version"]
    version_rel_path = hatch_version.get("path")
    pattern = hatch_version.get("pattern")
    assert isinstance(version_rel_path, str)
    assert version_rel_path == "src/ml_switcheroo_compiler/__init__.py"
    assert isinstance(pattern, str)

    init_text = (_REPO_ROOT / version_rel_path).read_text(encoding="utf-8")
    match = re.search(pattern, init_text, flags=re.MULTILINE)
    assert match is not None
    assert match.group("version") == __version__


def test_dependencies_externalized_via_hatch_requirements_txt() -> None:
    """Verify all dependencies are externalized in ``requirements*.txt`` via ``hatch-requirements-txt``."""
    tables = _read_pyproject_tables(_REPO_ROOT / "pyproject.toml")
    build_sys = tables["build-system"]
    project = tables["project"]

    build_requires = build_sys.get("requires")
    assert build_sys.get("build-backend") == "hatchling.build"
    assert isinstance(build_requires, list)
    assert "hatchling" in build_requires
    assert "hatch-requirements-txt" in build_requires

    dynamic = project.get("dynamic")
    assert isinstance(dynamic, list)
    assert "dependencies" in dynamic
    assert "optional-dependencies" in dynamic
    assert "dependencies" not in project
    assert "project.optional-dependencies" not in tables

    req_hook = tables["tool.hatch.metadata.hooks.requirements_txt"]
    assert req_hook.get("files") == ["requirements.txt"]

    opt_table = tables["tool.hatch.metadata.hooks.requirements_txt.optional-dependencies"]
    declared_files: set[str] = {"requirements.txt"}
    for extra_name, file_list in opt_table.items():
        assert isinstance(file_list, list), f"Extra {extra_name} must map to a list of requirements files"
        assert len(file_list) >= 1
        declared_files.update(file_list)

    for required_extra in ("dev", "docs", "build", "binary"):
        assert required_extra in opt_table

    disk_req_files = {p.name for p in _REPO_ROOT.glob("requirements*.txt")}
    assert disk_req_files == declared_files

    for req_name in sorted(declared_files):
        lines = (_REPO_ROOT / req_name).read_text(encoding="utf-8").splitlines()
        non_empty = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
        assert len(non_empty) >= 1, f"{req_name} must declare at least one dependency"
        assert all(line == line.strip() for line in lines if line), f"{req_name} must not have stray whitespace"

    dev_lines = {
        line.strip() for line in (_REPO_ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
    }
    for tool_dep in ("pytest", "mypy", "ruff", "pylint", "interrogate", "build", "coverage[toml]"):
        assert tool_dep in dev_lines


def test_singular_ci_workflow_publishes_universal_wheel_on_v_tags() -> None:
    """Verify `.github/workflows/` has only `ci.yml` publishing a universal `.whl` on `v*` git tags."""
    workflows_dir = _REPO_ROOT / ".github" / "workflows"
    workflow_files = sorted(p.name for p in workflows_dir.iterdir() if p.is_file())
    assert workflow_files == ["ci.yml"]

    workflow = _load_workflow_raw(workflows_dir / "ci.yml")
    assert "v*" in workflow.on.push.tags
    assert workflow.permissions.get("contents") == "write"

    build_job = workflow.jobs["build-wheels"]
    build_runs = "\n".join(step.run for step in build_job.steps if step.run is not None)
    assert "requirements-build.txt" in build_runs
    assert "python -m build" in build_runs
    assert "py3-none-any.whl" in build_runs
    assert "Root-Is-Purelib: true" in build_runs

    test_job = workflow.jobs["test"]
    assert test_job.if_expr == "!(github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v'))"
    badges_job = workflow.jobs["update-badges"]
    assert badges_job.if_expr == "!(github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v'))"

    js_test_steps = [step for step in workflow.jobs["lint"].steps if step.name == "Run JavaScript Runtime Tests"]
    assert len(js_test_steps) == 1
    assert js_test_steps[0].if_expr == "!(github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v'))"

    release_job = workflow.jobs["publish-release"]
    assert release_job.if_expr is not None
    assert "always()" in release_job.if_expr
    assert "refs/tags/v" in release_job.if_expr
    assert "needs.test.result == 'skipped'" in release_job.if_expr
    assert isinstance(release_job.needs, list)
    assert "build-wheels" in release_job.needs
    assert "lint" in release_job.needs
    assert "test" in release_job.needs
    assert any(step.uses is not None and "softprops/action-gh-release" in step.uses for step in release_job.steps)

    lint_runs = "\n".join(step.run for step in workflow.jobs["lint"].steps if step.run is not None)
    assert "requirements.txt" in lint_runs
    assert "requirements-dev.txt" in lint_runs
    assert "pip install ruff" not in lint_runs
