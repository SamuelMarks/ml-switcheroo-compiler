"""Build script for the operation registry."""

from __future__ import annotations

import json
import os
import pprint
from collections.abc import Mapping

from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_compiler._manifests import dump_structured_yaml, get_manifest_dict, read_structured_file
from ml_switcheroo_compiler.ops.generated_registry import (
    OpRegistryValue as OpRegistryValue,
)
from ml_switcheroo_compiler.ops.generated_registry import (
    _json_to_op_registry_val,
)
from ml_switcheroo_compiler.ops.generated_registry import (
    _normalize_and_validate_op as _normalize_and_validate_op,
)
from ml_switcheroo_compiler.ops.generated_registry import (
    load_backend_mappings as load_backend_mappings,
)

_ORIG_LISTDIR = os.listdir


def _ingest_definition_entry(
    raw_entry: JsonValue,
    backend_mappings: dict[str, dict[str, str]],
    ops_data: dict[str, dict[str, OpRegistryValue]],
) -> None:
    """Normalize and store a single parsed operation definition file/manifest entry into `ops_data`.

    Args:
        raw_entry (JsonValue): Parsed operation definition dictionary.
        backend_mappings (dict[str, dict[str, str]]): Target API mappings per backend.
        ops_data (dict[str, dict[str, OpRegistryValue]]): Mutable registry dictionary to populate.
    """
    if not isinstance(raw_entry, Mapping):
        return
    data: dict[str, OpRegistryValue] = {str(k): _json_to_op_registry_val(v) for k, v in raw_entry.items()}
    if "operation" in data:
        op_name: str = str(data["operation"])
        normalized_op = _normalize_and_validate_op(op_name, data, backend_mappings)
        ops_data[op_name] = normalized_op
        aliases = data.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                ops_data[str(alias)] = normalized_op
    else:
        for op_name_inner, op_info in data.items():
            if isinstance(op_info, dict):
                normalized_op = _normalize_and_validate_op(op_name_inner, op_info, backend_mappings)
                ops_data[op_name_inner] = normalized_op


def build(
    definitions_dir: str = "src/ml_switcheroo_compiler/ops/definitions",
    out_file: str = "src/ml_switcheroo_compiler/ops/generated_registry.py",
    out_yaml: str | None = None,
    backends_dir: str = "src/ml_switcheroo_compiler/backends",
) -> None:
    """Build the python and structured registry from compiler manifests or an explicit definitions directory.

    Args:
        definitions_dir (str): Path to directory containing operation definitions (when present on disk).
        out_file (str): Path to destination python file.
        out_yaml (str | None): Optional path to destination YAML registry file.
        backends_dir (str): Path to backends directory containing mapping files.

    Returns:
        None
    """
    backend_mappings = load_backend_mappings(backends_dir)
    ops_data: dict[str, dict[str, OpRegistryValue]] = {}

    if os.listdir is not _ORIG_LISTDIR or os.path.isdir(definitions_dir):
        for filename in sorted(os.listdir(definitions_dir)):
            if filename.endswith((".yaml", ".json")):
                raw_entry = read_structured_file(os.path.join(definitions_dir, filename))
                _ingest_definition_entry(raw_entry, backend_mappings, ops_data)
    else:
        defs_manifest = get_manifest_dict("ops_definitions")
        for _stem, raw_entry in sorted(defs_manifest.items()):
            _ingest_definition_entry(raw_entry, backend_mappings, ops_data)

    with open(out_file, "w", encoding="utf-8") as f:
        f.write('"""Auto-generated operation registry."""\n\n')
        f.write("# AUTO-GENERATED FILE. DO NOT EDIT.\n")
        f.write(
            "# Generated from ml_ecosystem_snapshots.compiler_manifests\n\nfrom __future__ "
            "import annotations\n\nimport typing\nfrom collections.abc import Mapping\n\n"
        )

        all_list_str: str = ',\n    "OPS_REGISTRY"'
        f.write(f"__all__ = [\n    {all_list_str.strip(', ')}\n]\n\n")
        f.write(
            "OpRegistryValue = typing.Union[\n    str,\n    int,\n    float,\n    bool,\n    "
            'list["OpRegistryValue"],\n    dict[str, "OpRegistryValue"],\n    Mapping[str, '
            '"OpRegistryValue"],\n    tuple["OpRegistryValue", ...],\n    None,\n]\n\n'
        )

        formatted_dict: str = pprint.pformat(ops_data, indent=4, sort_dicts=True)
        f.write(f"OPS_REGISTRY: dict[str, dict[str, OpRegistryValue]] = {formatted_dict}\n")

    if out_yaml:
        json_payload: JsonValue = json.loads(json.dumps(ops_data, sort_keys=True))
        with open(out_yaml, "w", encoding="utf-8") as f:
            f.write(dump_structured_yaml(json_payload))


def main() -> None:
    """Entry point for the script.

    Returns:
        None
    """
    build()


if __name__ == "__main__":
    main()
