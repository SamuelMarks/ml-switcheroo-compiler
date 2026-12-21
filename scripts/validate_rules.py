"""Validation script for Rules 4 and 5."""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections.abc import Mapping

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_compiler._manifests import get_manifest_dict, read_structured_file

_ORIG_GLOB = glob.glob


def _record_op_backend(op_counts: dict[str, list[str]], op: str, be: str) -> None:
    """Record a backend supporting an operation if not already recorded.

    Args:
        op_counts (dict[str, list[str]]): Mapping of operation names to supporting backend names.
        op (str): Operation name.
        be (str): Backend identifier.
    """
    if op not in op_counts:
        op_counts[op] = []
    if be not in op_counts[op]:
        op_counts[op].append(be)


def _is_generator_only_spec(spec: Mapping[str, JsonValue]) -> bool:
    """Return `True` when `spec` originated solely from `generator_ops` / `tensorflow_mixins_ops`.

    Args:
        spec (Mapping[str, JsonValue]): Operation specification dictionary.

    Returns:
        bool: `True` when `spec` is a pure generator/mixin template rather than a mapping file entry.
    """
    return (
        ("generator_template" in spec or "mixin_template" in spec)
        and "ast_template" not in spec
        and "custom_code" not in spec
        and (
            spec.get("target_api") == spec.get("generator_template")
            or spec.get("target_api") == spec.get("mixin_template")
        )
    )


def _ingest_mapping_payload(data: JsonValue, fallback_be: str, op_counts: dict[str, list[str]]) -> None:
    """Record supported operations from a single backend mapping payload into `op_counts`.

    Args:
        data (JsonValue): Parsed mapping dictionary.
        fallback_be (str): Fallback backend name inferred from path or manifest key.
        op_counts (dict[str, list[str]]): Mutable mapping of operation names to backend lists.
    """
    if not isinstance(data, Mapping):
        return
    if "operation" in data and isinstance(data["operation"], str):
        op = data["operation"]
        be = str(data.get("backend") or fallback_be)
        if data.get("target_api") or data.get("ast_template") or data.get("custom_code"):
            _record_op_backend(op_counts, op, be)
        return
    be = str(data.get("backend_name") or fallback_be)
    ops_dict = data.get("operations", {})
    if isinstance(ops_dict, Mapping):
        for op, spec in ops_dict.items():
            if (
                isinstance(spec, Mapping)
                and not _is_generator_only_spec(spec)
                and (spec.get("target_api") or spec.get("ast_template") or spec.get("custom_code"))
            ):
                _record_op_backend(op_counts, str(op), be)


def _populate_counts_from_manifest(op_counts: dict[str, list[str]]) -> None:
    """Populate `op_counts` from consolidated `backend_mappings.json`.

    Args:
        op_counts (dict[str, list[str]]): Mutable mapping of operation names to backend lists.
    """
    manifest = get_manifest_dict("backend_mappings")
    for backend_name, entry in sorted(manifest.items()):
        if backend_name.startswith("_") or not isinstance(entry, Mapping):
            continue
        _ingest_mapping_payload(dict(entry), backend_name, op_counts)
    aux = manifest.get("_auxiliary")
    if isinstance(aux, Mapping):
        for backend_name, aux_entry in sorted(aux.items()):
            if isinstance(aux_entry, Mapping):
                eager_raw = aux_entry.get("eager_mappings")
                if isinstance(eager_raw, Mapping):
                    _ingest_mapping_payload(dict(eager_raw), backend_name, op_counts)


def validate_n_to_m(snapshot_dir: str | None = None) -> list[str]:
    """Validate Rule 4 (N-to-M utility rule).

    Args:
        snapshot_dir (str | None): Optional path to snapshot directory.

    Returns:
        list[str]: A list of error messages describing operations that violate Rule 4.
    """
    del snapshot_dir
    op_counts: dict[str, list[str]] = {}
    backend_maps: list[str] = (
        glob.glob("src/ml_switcheroo_compiler/backends/**/mappings.yaml", recursive=True)
        + glob.glob("src/ml_switcheroo_compiler/backends/**/eager_mappings.yaml", recursive=True)
        + glob.glob("src/ml_switcheroo_compiler/backends/**/mappings/*.yaml", recursive=True)
    )
    if not backend_maps and glob.glob is _ORIG_GLOB:
        _populate_counts_from_manifest(op_counts)
    else:
        for bp in sorted(backend_maps):
            data = read_structured_file(bp)
            parts = os.path.normpath(bp).split(os.sep)
            fallback_be = parts[3] if len(parts) > 3 else ""
            _ingest_mapping_payload(data, fallback_be, op_counts)

    errors: list[str] = []
    for op, backends in op_counts.items():
        if len(backends) < 2:
            errors.append(
                f"Operation '{op}' violates Rule 4 (N-to-M). It is only supported by 1 backend ({backends[0]})."
            )

    return errors


def main() -> int:
    """Run rule validation.

    Returns:
        int: Exit code (0 for success, 1 for failure).
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="Validate N-to-M universal utility rule.")
    parser.add_argument("--snapshot-dir", type=str, default=None, help="Path to snapshot directory.")
    args, _ = parser.parse_known_args()

    errors: list[str] = validate_n_to_m(snapshot_dir=args.snapshot_dir)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"Found {len(errors)} operations violating Rule 4.", file=sys.stderr)
        return 1

    print("Found 0 operations violating Rule 4.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
