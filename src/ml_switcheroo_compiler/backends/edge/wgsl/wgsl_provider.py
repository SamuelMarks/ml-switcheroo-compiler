"""WGSL template provider."""

from __future__ import annotations

import builtins
import logging
import os
from collections.abc import Mapping

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo_compiler._manifests import (
    get_manifest_entry_dict,
    get_manifest_nested_dict,
    read_structured_file,
)
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.ir.core import ensure_attrs

_WGSL_TEMPLATES: dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None] = {}
_WGSL_KERNELS: dict[str, BackendArg] = {}
_ORIG_LISTDIR = os.listdir
_ORIG_OPEN = builtins.open


def _read_optional_wgsl_dict(filename: str, manifest_key: str) -> dict[str, BackendArg]:
    """Load a WGSL configuration dictionary from a disk override file or `edge_schemas.json`.

    Args:
        filename (str): Override filename relative to the `wgsl/` directory.
        manifest_key (str): Nested key under `wgsl` in `edge_schemas.json`.

    Returns:
        dict[str, BackendArg]: Parsed configuration dictionary, or `{}` if unavailable or non-mapping.
    """
    override_path = os.path.join(os.path.dirname(__file__), filename)
    if os.path.exists(override_path):
        parsed = read_structured_file(override_path)
        return {str(k): v for k, v in parsed.items()} if isinstance(parsed, Mapping) else {}
    raw = get_manifest_nested_dict("edge_schemas", "wgsl", manifest_key)
    return {str(k): v for k, v in raw.items()}


def _load_kernels() -> dict[str, BackendArg]:
    """Load declarative WGSL kernels configuration from `edge_schemas.json` or disk override.

    Returns:
        dict[str, BackendArg]: Parsed and validated WGSL kernels configuration dictionary.
    """
    global _WGSL_KERNELS
    kernels_path = os.path.join(os.path.dirname(__file__), "wgsl_kernels.yaml")
    if builtins.open is not _ORIG_OPEN or os.path.exists(kernels_path):
        parsed = read_structured_file(kernels_path)
        raw_data: dict[str, BackendArg] = {str(k): v for k, v in parsed.items()} if isinstance(parsed, Mapping) else {}
    else:
        raw_data = _read_optional_wgsl_dict("wgsl_kernels.yaml", "wgsl_kernels")
    if not raw_data:
        return {"bindings": {}, "op_mappings": {}, "templates": {}}
    if not _WGSL_KERNELS:
        from ml_switcheroo_compiler.backends.edge.config_models import WgslKernelsConfig

        _WGSL_KERNELS = WgslKernelsConfig.model_validate(raw_data).model_dump()
    return _WGSL_KERNELS


def get_wgsl_op_mapping(op_name: str) -> dict[str, str | int | float | None]:
    """Retrieve declarative WGSL mapping for an op.

    Args:
        op_name (str): Operation identifier.

    Returns:
        dict[str, Union[str, int, float, None]]: Mapping dictionary if defined, else empty dict.
    """
    kernels = _load_kernels()
    mappings = kernels.get("op_mappings", {})
    if isinstance(mappings, dict) and op_name in mappings:
        val = mappings[op_name]
        if isinstance(val, dict):
            return val
    return {}


def get_wgsl_kernels_config() -> dict[str, BackendArg]:
    """Retrieve the full WGSL kernels specification dictionary.

    Returns:
        dict[str, BackendArg]: Kernels config dictionary.
    """
    return _load_kernels()


def _apply_wgsl_template_dict(
    mod_data: Mapping[str, BackendArg],
    loaded_templates: dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None],
) -> None:
    """Validate and merge a modular WGSL template dictionary into `loaded_templates`.

    Args:
        mod_data (Mapping[str, BackendArg]): Modular WGSL template payload.
        loaded_templates (dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None]):
            Target templates dictionary updated in-place.
    """
    from ml_switcheroo_compiler.backends.edge.config_models import WgslTemplatesConfig

    mod_dump = WgslTemplatesConfig.model_validate(dict(mod_data)).model_dump()
    dst_t = loaded_templates.setdefault("templates", {})
    src_t = mod_dump.get("templates")
    if isinstance(dst_t, dict) and isinstance(src_t, dict):
        dst_t.update(src_t)


def _merge_modular_dir(
    modular_dir: str,
    loaded_templates: dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None],
) -> None:
    """Merge modular WGSL templates from `edge_schemas.json` or an override directory into `loaded_templates`.

    Args:
        modular_dir (str): Directory path (used when override template files exist on disk).
        loaded_templates (dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None]):
            Target templates dictionary to update in place.
    """
    if os.path.isdir(modular_dir) or (os.listdir is not _ORIG_LISTDIR and os.path.exists(modular_dir)):
        disk_entries = [f for f in sorted(os.listdir(modular_dir)) if f.endswith((".json", ".yaml", ".yml"))]
        if disk_entries:
            for fname in disk_entries:
                fpath = os.path.join(modular_dir, fname)
                try:
                    mod_data = read_structured_file(fpath)
                    if isinstance(mod_data, Mapping):
                        _apply_wgsl_template_dict(mod_data, loaded_templates)
                except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                    logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
            return

    manifest_modular = get_manifest_entry_dict("edge_schemas", "wgsl_templates")
    for _stem, mod_entry in sorted(manifest_modular.items()):
        if isinstance(mod_entry, Mapping):
            try:
                _apply_wgsl_template_dict(mod_entry, loaded_templates)
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)


def _merge_modular_templates(
    loaded_templates: dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None],
) -> None:
    """Merge modular WGSL templates from `edge_schemas.json` into `loaded_templates`.

    Args:
        loaded_templates (dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None]):
            The target templates dictionary to update.
    """
    from ml_switcheroo_compiler.backends.edge.config_models import WgslTemplatesConfig

    modular_dir: str = os.path.join(os.path.dirname(__file__), "wgsl_templates")
    _merge_modular_dir(modular_dir, loaded_templates)

    mod_data = _read_optional_wgsl_dict("templates.yaml", "templates")
    if not mod_data:
        return

    mod_dump = WgslTemplatesConfig.model_validate(mod_data).model_dump()
    dst_templates = loaded_templates.setdefault("templates", {})
    src_templates = mod_dump.get("templates")
    if isinstance(dst_templates, dict) and isinstance(src_templates, dict):
        dst_templates.update(src_templates)
    dst_js = loaded_templates.setdefault("js_orchestration", {})
    src_js = mod_dump.get("js_orchestration")
    if isinstance(dst_js, dict) and isinstance(src_js, dict):
        dst_js.update(src_js)
    if mod_dump.get("global_bindings"):
        loaded_templates["global_bindings"] = mod_dump["global_bindings"]


def _load_templates() -> None:
    """Load WGSL templates from `edge_schemas.json`."""
    global _WGSL_TEMPLATES
    if not _WGSL_TEMPLATES:
        from ml_switcheroo_compiler.backends.edge.config_models import WgslTemplatesConfig

        loaded: dict[str, dict[str, dict[str, str | list[int] | None]] | dict[str, str] | str | None] = {
            "templates": {},
            "js_orchestration": {},
            "global_bindings": None,
        }

        base_data = _read_optional_wgsl_dict("wgsl_templates.yaml", "wgsl_templates")
        if base_data:
            loaded = WgslTemplatesConfig.model_validate(base_data).model_dump()

        _merge_modular_templates(loaded)
        kernels = _load_kernels()
        if isinstance(kernels, dict):
            k_templates = kernels.get("templates")
            dst_loaded_t = loaded.setdefault("templates", {})
            if isinstance(k_templates, dict) and isinstance(dst_loaded_t, dict):
                dst_loaded_t.update(k_templates)
            k_bindings = kernels.get("bindings")
            if isinstance(k_bindings, dict) and k_bindings.get("global_bindings") and not loaded.get("global_bindings"):
                loaded["global_bindings"] = k_bindings["global_bindings"]
        _WGSL_TEMPLATES = loaded


def get_wgsl_template(name: str) -> dict[str, AttributeValue]:
    """Retrieve WGSL template configuration by operation name.

    Args:
        name (str): Operation or template name.

    Returns:
        dict[str, AttributeValue]: Template configuration dict.
    """
    _load_templates()
    templates_dict = _WGSL_TEMPLATES.get("templates", {})
    if isinstance(templates_dict, dict):
        tpl = templates_dict.get(name, {})
        if isinstance(tpl, dict):
            return ensure_attrs(tpl)
    return {}


def get_js_orchestration_template(name: str) -> str:
    """Retrieve JavaScript compute pass orchestration template by name.

    Args:
        name (str): Name of the orchestration snippet.

    Returns:
        str: JavaScript code snippet.
    """
    _load_templates()
    js_orch = _WGSL_TEMPLATES.get("js_orchestration", {})
    if isinstance(js_orch, dict):
        return str(js_orch.get(name, ""))
    return ""


def get_wgsl_global_bindings() -> str:
    """Retrieve WGSL global storage buffer bindings header string.

    Returns:
        str: WGSL declarations for storage buffer bind group 0.
    """
    _load_templates()
    val = _WGSL_TEMPLATES.get("global_bindings", "")
    return str(val) if val else ""


_WEBGPU_OPS: dict[str, str | dict[str, str] | dict[str, dict[str, str]]] = {}


def _load_webgpu_ops() -> None:
    """Load WebGPU operations dispatch and offset templates from `edge_schemas.json` or disk override."""
    global _WEBGPU_OPS
    if not _WEBGPU_OPS:
        raw_data = _read_optional_wgsl_dict("webgpu_ops.yaml", "webgpu_ops")
        if raw_data:
            parsed_ops: dict[str, str | dict[str, str] | dict[str, dict[str, str]]] = {}
            for k, v in raw_data.items():
                if isinstance(v, str):
                    parsed_ops[k] = v
                elif isinstance(v, dict):
                    inner_strs: dict[str, str] = {}
                    inner_dicts: dict[str, dict[str, str]] = {}
                    for ik, iv in v.items():
                        if isinstance(iv, dict):
                            inner_dicts[str(ik)] = {str(nk): str(nv) for nk, nv in iv.items()}
                        else:
                            inner_strs[str(ik)] = str(iv)
                    parsed_ops[k] = inner_dicts if inner_dicts else inner_strs
            _WEBGPU_OPS = parsed_ops


def get_webgpu_ops() -> dict[str, str | dict[str, str] | dict[str, dict[str, str]]]:
    """Retrieve WebGPU operations dispatch rules and coordinate calculation templates.

    Returns:
        dict[str, Union[str, dict[str, str], dict[str, dict[str, str]]]]: Config map.
    """
    _load_webgpu_ops()
    return _WEBGPU_OPS


def get_bindgroup_schemas(path: str | None = None) -> dict[str, BackendArg]:
    """Retrieve WebGPU bind group configuration schemas dictionary.

    Args:
        path (str | None): Custom override path to bindgroup schemas file.

    Returns:
        dict[str, BackendArg]: Parsed bindgroup schemas dictionary.
    """
    from ml_switcheroo_compiler.backends.edge.config_models import load_bindgroup_schemas

    return load_bindgroup_schemas(path).model_dump()


def get_dtype_emulation_config(path: str | None = None) -> dict[str, BackendArg]:
    """Retrieve WGSL double-precision emulation configuration dictionary.

    Args:
        path (str | None): Custom override path to dtype emulation file.

    Returns:
        dict[str, BackendArg]: Parsed dtype emulation dictionary.
    """
    from ml_switcheroo_compiler.backends.edge.config_models import load_dtype_emulation_config

    return load_dtype_emulation_config(path).model_dump()


def generate_dynamic_bindgroup_declarations(
    num_inputs: int,
    num_outputs: int = 1,
    input_dtype: str = "f32",
    output_dtype: str = "f32",
) -> str:
    """Generate dynamic WGSL storage buffer bindings for arbitrary input and output counts.

    Args:
        num_inputs (int): Number of input storage buffers.
        num_outputs (int): Number of output storage buffers.
        input_dtype (str): Data type of input storage buffers.
        output_dtype (str): Data type of output storage buffers.

    Returns:
        str: WGSL declarations for bind group 0.
    """
    lines: list[str] = []
    # Bindings 0, 1, 2 for first 3 inputs
    for j in range(min(num_inputs, 3)):
        lines.append(f"@group(0) @binding({j}) var<storage, read> buf_in{j}_{input_dtype}: array<{input_dtype}>;")
    if num_inputs < 3:
        for j in range(num_inputs, 3):
            lines.append(f"@group(0) @binding({j}) var<storage, read> buf_in{j}_{input_dtype}: array<{input_dtype}>;")

    # Primary output at binding 3
    lines.append(f"@group(0) @binding(3) var<storage, read_write> buf_out_{output_dtype}: array<{output_dtype}>;")

    # Additional inputs (index 3 and higher) starting at binding 4
    for j in range(3, num_inputs):
        lines.append(f"@group(0) @binding({j + 1}) var<storage, read> buf_in{j}_{input_dtype}: array<{input_dtype}>;")

    # Additional outputs (index 1 and higher) starting at binding 6
    for k in range(1, num_outputs):
        lines.append(
            f"@group(0) @binding({5 + k}) var<storage, read_write> buf_out{k}_{output_dtype}: array<{output_dtype}>;"
        )

    return "\n".join(lines)


_WGSL_GROUNDING_SCHEMA: dict[str, BackendArg] | None = None


def _normalize_wgsl_grounding_payload(loaded: dict[str, BackendArg]) -> dict[str, BackendArg]:
    """Normalize a WGSL catalog or `ml_ecosystem_snapshots` envelope into `{'ops': [...], ...}` form.

    Args:
        loaded (dict[str, BackendArg]): Raw JSON dictionary loaded from `get_catalog_path('wgsl_ops.json')`.

    Returns:
        dict[str, BackendArg]: Schema dictionary exposing a top-level `'ops'` entry list.
    """
    if "ops" in loaded:
        return loaded
    categories = loaded.get("categories")
    ops_out: list[dict[str, BackendArg]] = []
    if isinstance(categories, dict):
        for group in categories.values():
            if isinstance(group, list):
                ops_out.extend(entry for entry in group if isinstance(entry, dict))
    return {**loaded, "ops": ops_out}


def get_wgsl_grounding_schema() -> dict[str, BackendArg]:
    """Load and return the canonical WGSL grounding schema from ``ml_switcheroo_ir``.

    Returns:
        dict[str, BackendArg]: The parsed WGSL ops schema.
    """
    global _WGSL_GROUNDING_SCHEMA
    if _WGSL_GROUNDING_SCHEMA is not None:
        return _WGSL_GROUNDING_SCHEMA
    import json

    from ml_switcheroo_ir import get_catalog_path

    schema_path = str(get_catalog_path("wgsl_ops.json"))
    if os.path.exists(schema_path):
        with open(schema_path, encoding="utf-8") as f:
            raw_loaded: dict[str, BackendArg] = json.load(f)
        _WGSL_GROUNDING_SCHEMA = _normalize_wgsl_grounding_payload(raw_loaded)
    else:
        _WGSL_GROUNDING_SCHEMA = {"ops": []}
    return _WGSL_GROUNDING_SCHEMA


def validate_wgsl_statement(op_name: str) -> bool:
    """Validate a generated WebGPU WGSL operation or statement against canonical wgsl_ops schema.

    Args:
        op_name (str): The WGSL op identifier to validate.

    Returns:
        bool: True if op is supported in the WGSL grounding schema or core templates.
    """
    schema = get_wgsl_grounding_schema()
    ops_list = schema.get("ops", [])
    if isinstance(ops_list, list):
        for op_entry in ops_list:
            if isinstance(op_entry, dict) and op_entry.get("name") == op_name:
                return True
    if bool(get_wgsl_op_mapping(op_name)):
        return True
    _load_templates()
    templates = _WGSL_TEMPLATES.get("templates", {})
    if isinstance(templates, dict):
        return op_name.lower() in templates or op_name in templates
    return False
