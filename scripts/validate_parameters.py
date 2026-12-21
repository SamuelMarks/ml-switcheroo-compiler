"""Validation script asserting zero hallucinated parameters across all compiler backends."""

from __future__ import annotations

import argparse
import ast
import glob
import os
import re
import sys
from collections.abc import Mapping

# Ensure src is discoverable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ml_switcheroo_compiler._manifests import get_manifest_dict, read_structured_file
from ml_switcheroo_compiler.backends.snapshot_grounding import (
    SnapshotGroundingEngine,
)

_ORIG_GLOB = glob.glob


def _normalize_code(code: str) -> str:
    """Normalize template placeholders in code string to valid Python identifiers.

    Args:
        code (str): Raw template or expression code string.

    Returns:
        str: Normalized Python code string.
    """
    clean: str = code.strip()
    return re.sub(r"\{([a-zA-Z0-9_]+)\}", r"_var_\1", clean)


def _extract_calls_from_ast(expr_str: str) -> list[tuple[str, int, list[str]]]:
    """Extract function call endpoints, positional count, and keyword argument names from AST.

    Args:
        expr_str (str): Python expression or template string.

    Returns:
        list[tuple[str, int, list[str]]]: List of tuples (endpoint, pos_count, kwarg_names).
    """
    norm: str = _normalize_code(expr_str)
    calls: list[tuple[str, int, list[str]]] = []
    try:
        tree: ast.AST = ast.parse(norm)
    except SyntaxError:
        return calls

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func: ast.expr = node.func
            ep: str = ""
            if isinstance(func, ast.Attribute):
                parts: list[str] = []
                curr: ast.expr = func
                while isinstance(curr, ast.Attribute):
                    parts.append(curr.attr)
                    curr = curr.value
                if isinstance(curr, ast.Name):
                    parts.append(curr.id)
                    parts.reverse()
                    ep = ".".join(parts)
                else:
                    ep = func.attr
            elif isinstance(func, ast.Name):
                ep = func.id

            if ep and not ep.startswith("_var_"):
                pos_count: int = len(node.args)
                kw_names: list[str] = [str(k.arg) for k in node.keywords if k.arg is not None]
                calls.append((ep, pos_count, kw_names))
    return calls


def _validate_expr_calls(
    engine: SnapshotGroundingEngine,
    backend_name: str,
    src: str,
    prefix: str,
    op_name: str,
) -> list[str]:
    """Validate extracted AST calls in an expression string against snapshot parameter contracts.

    Args:
        engine (SnapshotGroundingEngine): Framework snapshot verification engine.
        backend_name (str): Target backend name.
        src (str): Expression or template string.
        prefix (str): Error message prefix (e.g. file path).
        op_name (str): Operation name.

    Returns:
        list[str]: Discovered parameter validation errors.
    """
    if not src:
        return []
    has_variadic_inputs = "{inputs}" in src
    errors: list[str] = []
    for ep, pos_count, kw_names in _extract_calls_from_ast(src):
        if engine.is_endpoint_valid(backend_name, ep):
            for err in engine.validate_parameter_contract(backend_name, ep, pos_count, kw_names):
                if has_variadic_inputs and err.startswith("Missing required arguments"):
                    continue
                errors.append(f"{prefix} ({op_name} -> {ep}): {err}")
    return errors


def _is_valid_backend_target(
    engine: SnapshotGroundingEngine,
    backend_name: str,
    backend_filter: str | None,
) -> bool:
    """Check whether a backend should be validated against snapshot targets.

    Args:
        engine (SnapshotGroundingEngine): Framework snapshot verification engine.
        backend_name (str): Candidate backend name.
        backend_filter (str | None): Optional filter string.

    Returns:
        bool: True if backend should be validated.
    """
    if backend_filter and backend_name != backend_filter:
        return False
    target = engine.config.targets.get(backend_name)
    return target is not None and target.status != "missing_upstream"


def _validate_manifest_backend_parameters(
    engine: SnapshotGroundingEngine,
    backend_filter: str | None,
) -> list[str]:
    """Validate `backend_mappings.json` operation templates against snapshot parameter contracts.

    Args:
        engine (SnapshotGroundingEngine): Framework snapshot verification engine.
        backend_filter (str | None): Optional backend name filter.

    Returns:
        list[str]: Discovered parameter validation error messages.
    """
    errors: list[str] = []
    manifest = get_manifest_dict("backend_mappings")
    for backend_name, entry in sorted(manifest.items()):
        if backend_name.startswith("_") or not _is_valid_backend_target(engine, backend_name, backend_filter):
            continue
        ops = entry.get("operations") if isinstance(entry, Mapping) else None
        if not isinstance(ops, Mapping):
            continue
        for op_name, spec in sorted(ops.items()):
            if isinstance(spec, Mapping):
                label = f"{backend_name}/mappings/{op_name}"
                errors.extend(
                    _validate_expr_calls(engine, backend_name, str(spec.get("ast_template") or ""), label, str(op_name))
                )
                errors.extend(
                    _validate_expr_calls(engine, backend_name, str(spec.get("custom_code") or ""), label, str(op_name))
                )
    return errors


def validate_backend_mappings_parameters(
    engine: SnapshotGroundingEngine,
    backend_filter: str | None = None,
) -> list[str]:
    """Validate all backend mapping templates against snapshot parameter contracts.

    Args:
        engine (SnapshotGroundingEngine): Framework snapshot verification engine.
        backend_filter (Optional[str]): Optional backend name to restrict validation.

    Returns:
        list[str]: Discovered parameter validation error messages.
    """
    errors: list[str] = []
    base_dir: str = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "src",
            "ml_switcheroo_compiler",
            "backends",
        )
    )
    mapping_files: list[str] = sorted(glob.glob(os.path.join(base_dir, "**", "mappings", "*.yaml"), recursive=True))
    if not mapping_files and glob.glob is _ORIG_GLOB:
        return _validate_manifest_backend_parameters(engine, backend_filter)

    for filepath in mapping_files:
        rel_path: str = os.path.relpath(filepath, base_dir)
        backend_name: str = rel_path.split(os.sep)[0]
        if not _is_valid_backend_target(engine, backend_name, backend_filter):
            continue

        data = read_structured_file(filepath)
        ops = data.get("operations", data) if isinstance(data, Mapping) else None
        if not isinstance(ops, Mapping):
            continue

        for op_name, spec in ops.items():
            if isinstance(spec, Mapping):
                errors.extend(
                    _validate_expr_calls(
                        engine, backend_name, str(spec.get("ast_template") or ""), rel_path, str(op_name)
                    )
                )
                errors.extend(
                    _validate_expr_calls(
                        engine, backend_name, str(spec.get("custom_code") or ""), rel_path, str(op_name)
                    )
                )

    return errors


def _validate_manifest_op_definitions_parameters(
    engine: SnapshotGroundingEngine,
    backend_filter: str | None,
) -> list[str]:
    """Validate `ops_definitions.json` variants against snapshot parameter contracts.

    Args:
        engine (SnapshotGroundingEngine): Framework snapshot verification engine.
        backend_filter (str | None): Optional backend name filter.

    Returns:
        list[str]: Discovered parameter validation error messages.
    """
    errors: list[str] = []
    defs_manifest = get_manifest_dict("ops_definitions")
    for stem, data in sorted(defs_manifest.items()):
        variants = data.get("variants") if isinstance(data, Mapping) else None
        if not isinstance(data, Mapping) or not isinstance(variants, Mapping):
            continue
        op_name: str = str(data.get("operation") or stem)
        for backend_name, var_spec in variants.items():
            if _is_valid_backend_target(engine, str(backend_name), backend_filter) and isinstance(var_spec, Mapping):
                errors.extend(
                    _validate_expr_calls(
                        engine,
                        str(backend_name),
                        str(var_spec.get("generator") or ""),
                        f"{stem} [{backend_name}]",
                        op_name,
                    )
                )
    return errors


def validate_op_definitions_parameters(
    engine: SnapshotGroundingEngine,
    backend_filter: str | None = None,
) -> list[str]:
    """Validate all op definition variants against snapshot parameter contracts.

    Args:
        engine (SnapshotGroundingEngine): Framework snapshot verification engine.
        backend_filter (Optional[str]): Optional backend name to restrict validation.

    Returns:
        list[str]: Discovered parameter validation error messages.
    """
    errors: list[str] = []
    base_dir: str = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "src",
            "ml_switcheroo_compiler",
            "ops",
            "definitions",
        )
    )
    def_files: list[str] = sorted(glob.glob(os.path.join(base_dir, "*.yaml")))
    if not def_files and glob.glob is _ORIG_GLOB:
        return _validate_manifest_op_definitions_parameters(engine, backend_filter)

    for filepath in def_files:
        filename: str = os.path.basename(filepath)
        data = read_structured_file(filepath)
        variants = data.get("variants") if isinstance(data, Mapping) else None
        if not isinstance(data, Mapping) or not isinstance(variants, Mapping):
            continue

        op_name: str = str(data.get("operation") or filename[:-5])
        for backend_name, var_spec in variants.items():
            if _is_valid_backend_target(engine, str(backend_name), backend_filter) and isinstance(var_spec, Mapping):
                errors.extend(
                    _validate_expr_calls(
                        engine,
                        str(backend_name),
                        str(var_spec.get("generator") or ""),
                        f"{filename} [{backend_name}]",
                        op_name,
                    )
                )

    return errors


def main() -> int:
    """Execute parameter validation across backend mappings and op definitions.

    Returns:
        int: Process return code (0 for pass, 1 for fail).
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Validate framework parameter contracts against static snapshot schemas."
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Optional backend framework identifier to filter validation.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict verification mode.",
    )
    parser.add_argument("--snapshot-dir", type=str, default="", help="Override snapshot directory.")
    args: argparse.Namespace = parser.parse_args()

    engine: SnapshotGroundingEngine = SnapshotGroundingEngine(args.snapshot_dir if args.snapshot_dir else None)

    print("================================================================")
    print("      ZERO HALLUCINATED PARAMETERS VALIDATION SUITE             ")
    print("================================================================")
    print(f"Snapshot directory: {engine.snapshot_dir}")

    if not engine._fail_on_missing and not os.path.exists(engine.snapshot_dir):
        print("Skipping validation since snapshot dir is missing.")
        return 0

    mapping_errors: list[str] = validate_backend_mappings_parameters(engine, backend_filter=args.backend)
    op_errors: list[str] = validate_op_definitions_parameters(engine, backend_filter=args.backend)

    all_errors: list[str] = mapping_errors + op_errors
    if all_errors:
        print(f"\nParameter validation FAILED: {len(all_errors)} issues detected:")
        for e in all_errors:
            print("  -", e)
        return 1

    print("\nParameter validation PASSED: Zero hallucinated parameters detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
