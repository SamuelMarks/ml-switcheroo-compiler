"""Tests verifying package versioning, hatch-requirements externalization, and singular CI release workflow."""

from __future__ import annotations

import ast
import re
from pathlib import Path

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


def _unquote_yaml_scalar(raw: str) -> str:
    """Strip surrounding single or double quotes from a single-line YAML scalar.

    Args:
        raw (str): Trimmed single-line YAML scalar text.

    Returns:
        str: Unquoted string value.
    """
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def _collect_yaml_block(lines: list[str], start_idx: int, min_indent: int) -> tuple[str, int]:
    """Collect a multi-line `|` or `>-` YAML scalar block at indentation `>= min_indent`.

    Args:
        lines (list[str]): All lines of the workflow file.
        start_idx (int): Line index immediately following the block indicator line.
        min_indent (int): Minimum indentation required for lines belonging to the block.

    Returns:
        tuple[str, int]: Joined block text and next line index.
    """
    collected: list[str] = []
    idx = start_idx
    while idx < len(lines):
        raw_line = lines[idx]
        stripped = raw_line.strip()
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if stripped and indent < min_indent:
            break
        if stripped:
            collected.append(stripped)
        idx += 1
    return "\n".join(collected), idx


def _parse_job_step(lines: list[str], start_idx: int) -> tuple[_WorkflowStep, int]:
    """Parse a single `steps:` list item (`indent == 6`) from `.github/workflows/ci.yml`.

    Args:
        lines (list[str]): All workflow lines.
        start_idx (int): Index of the `      - ...` line.

    Returns:
        tuple[_WorkflowStep, int]: Parsed `_WorkflowStep` and next line index.
    """
    fields: dict[str, str] = {}
    first = lines[start_idx].strip()[2:].strip()
    idx = start_idx + 1
    if ":" in first:
        k0, v0 = (p.strip() for p in first.split(":", 1))
        fields[k0] = _unquote_yaml_scalar(v0)
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent < 8:
            break
        if indent == 8 and ":" in stripped:
            key, rhs = (p.strip() for p in stripped.split(":", 1))
            if rhs in ("|", ">-", ">"):
                block_text, idx = _collect_yaml_block(lines, idx + 1, 10)
                fields[key] = block_text
                continue
            fields[key] = _unquote_yaml_scalar(rhs)
        idx += 1
    return _WorkflowStep.model_validate(fields), idx


def _parse_job_field(
    lines: list[str],
    idx: int,
    stripped: str,
    state: dict[str, str | bool | list[str] | None],
) -> int:
    """Parse a single `indent == 4` key/value line inside a job section of `.github/workflows/ci.yml`.

    Args:
        lines (list[str]): All workflow lines.
        idx (int): Index of the current `indent == 4` line.
        stripped (str): Trimmed text of `lines[idx]`.
        state (dict[str, str | bool | list[str] | None]): Mutable job parse accumulator.

    Returns:
        int: Next line index to scan.
    """
    state["in_needs"] = False
    key, rhs = (p.strip() for p in stripped.split(":", 1))
    if key == "name":
        state["name"] = _unquote_yaml_scalar(rhs)
    elif key == "if":
        if rhs in ("|", ">-", ">"):
            block_val, next_idx = _collect_yaml_block(lines, idx + 1, 6)
            state["if"] = block_val
            return next_idx
        state["if"] = _unquote_yaml_scalar(rhs)
    elif key == "needs":
        if rhs.startswith("[") and rhs.endswith("]"):
            state["needs"] = [_unquote_yaml_scalar(x) for x in rhs[1:-1].split(",") if x.strip()]
        else:
            state["in_needs"] = True
    return idx + 1


def _parse_job_section(lines: list[str], start_idx: int) -> tuple[_WorkflowJob, int]:
    """Parse a single job block under `jobs:` (`indent == 2`) from `.github/workflows/ci.yml`.

    Args:
        lines (list[str]): All workflow lines.
        start_idx (int): Line index immediately following `  <job_id>:`.

    Returns:
        tuple[_WorkflowJob, int]: Parsed `_WorkflowJob` and next line index.
    """
    state: dict[str, str | bool | list[str] | None] = {
        "name": None,
        "if": None,
        "needs": [],
        "in_needs": False,
    }
    steps: list[_WorkflowStep] = []
    idx = start_idx
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))
        if stripped and not stripped.startswith("#") and indent <= 2:
            break
        if not stripped or stripped.startswith("#"):
            idx += 1
        elif indent == 6 and stripped.startswith("- "):
            if state["in_needs"] is True and isinstance(state["needs"], list):
                state["needs"].append(_unquote_yaml_scalar(stripped[2:]))
                idx += 1
            else:
                step, idx = _parse_job_step(lines, idx)
                steps.append(step)
        elif indent == 4 and ":" in stripped:
            idx = _parse_job_field(lines, idx, stripped, state)
        else:
            idx += 1
    name_val = state["name"] if isinstance(state["name"], str) else None
    if_val = state["if"] if isinstance(state["if"], str) else None
    needs_raw = state["needs"]
    needs_out: str | list[str] | None = needs_raw if isinstance(needs_raw, list) and needs_raw else None
    return _WorkflowJob(name=name_val, needs=needs_out, steps=steps, **({"if": if_val} if if_val else {})), idx


def _parse_on_push_tags_line(indent: int, stripped: str, in_tags: bool, push_tags: list[str]) -> bool:
    """Update `in_tags` state and append `push.tags` entries under top-level `on:`.

    Args:
        indent (int): Leading space count of the current line.
        stripped (str): Trimmed text of the current line.
        in_tags (bool): Whether the cursor is currently inside `push.tags:`.
        push_tags (list[str]): Mutable list of collected tag glob patterns.

    Returns:
        bool: Updated `in_tags` flag.
    """
    if indent == 4 and stripped == "tags:":
        return True
    if indent <= 4:
        return False
    if indent == 6 and in_tags and stripped.startswith("- "):
        push_tags.append(_unquote_yaml_scalar(stripped[2:]))
    return in_tags


def _load_workflow_raw(ci_path: Path) -> _WorkflowFile:
    """Load and validate `.github/workflows/ci.yml` into a typed Pydantic model without PyYAML.

    Args:
        ci_path (Path): Path to `.github/workflows/ci.yml`.

    Returns:
        _WorkflowFile: Validated workflow schema.
    """
    lines = ci_path.read_text(encoding="utf-8").splitlines()
    wf_name = ""
    push_tags: list[str] = []
    permissions: dict[str, str] = {}
    jobs: dict[str, _WorkflowJob] = {}
    top_section = ""
    in_push_tags = False
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))
        if not stripped or stripped.startswith("#"):
            idx += 1
        elif indent == 0 and ":" in stripped:
            in_push_tags = False
            top_section, rhs = (p.strip() for p in stripped.split(":", 1))
            if top_section == "name":
                wf_name = _unquote_yaml_scalar(rhs)
            idx += 1
        elif top_section == "on":
            in_push_tags = _parse_on_push_tags_line(indent, stripped, in_push_tags, push_tags)
            idx += 1
        elif top_section == "permissions" and indent == 2 and ":" in stripped:
            pk, pv = (p.strip() for p in stripped.split(":", 1))
            permissions[pk] = _unquote_yaml_scalar(pv)
            idx += 1
        elif top_section == "jobs" and indent == 2 and stripped.endswith(":"):
            jobs[stripped[:-1].strip()], idx = _parse_job_section(lines, idx + 1)
        else:
            idx += 1
    return _WorkflowFile(
        name=wf_name,
        on=_WorkflowOnTrigger(push=_WorkflowPushTrigger(tags=push_tags)),
        permissions=permissions,
        jobs=jobs,
    )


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

    binary_runs = "\n".join(step.run for step in workflow.jobs["build-binaries"].steps if step.run is not None)
    for collected_pkg in (
        "ml_switcheroo_compiler",
        "ml_switcheroo_ir",
        "ml_switcheroo_types",
        "ml_ecosystem_snapshots",
    ):
        assert f"--collect-all {collected_pkg}" in binary_runs
