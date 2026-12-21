"""WASM Provider for Edge Runtime."""

from __future__ import annotations

import builtins
import typing
from collections.abc import Mapping
from pathlib import Path

from ml_switcheroo_compiler._manifests import (
    get_manifest_dict,
    get_manifest_nested_dict,
    read_structured_file,
)
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.edge.wasm_simd.config_models import WasmTemplatesConfig

_ORIG_OPEN = builtins.open
_WasmTemplateMapVal = typing.Union["dict[str, str]", list[str]]
_WasmTemplatesSection = typing.Union[
    "dict[str, dict[str, str]]",
    "dict[str, _WasmTemplateMapVal]",
    "dict[str, str]",
    list[str],
]
_WASM_TEMPLATES: dict[str, _WasmTemplatesSection] = {}


def load_yaml(file_name: str) -> dict[str, _WasmTemplatesSection]:
    """Load WASM templates configuration from an override file or `edge_schemas.json`.

    Args:
        file_name (str): Template manifest filename or stem.

    Returns:
        dict[str, _WasmTemplatesSection]: Normalized templates payload.
    """
    direct = Path(file_name)
    file_path: Path = direct if direct.is_file() else (Path(__file__).parent / file_name)
    if builtins.open is not _ORIG_OPEN or file_path.is_file():
        raw_loaded = read_structured_file(file_path)
        raw_map: Mapping[str, BackendArg] = raw_loaded if isinstance(raw_loaded, Mapping) else {}
    else:
        raw_map = get_manifest_nested_dict("edge_schemas", "wasm_simd", Path(file_name).stem)
    cfg = WasmTemplatesConfig.model_validate(dict(raw_map))
    templates_out: dict[str, _WasmTemplateMapVal] = {
        k: {str(tk): str(tv) for tk, tv in tcfg.model_dump().items() if tv is not None}
        for k, tcfg in cfg.templates.items()
    }
    return {
        "templates": templates_out,
        "js_orchestration": dict(cfg.js_orchestration),
        "cpp_helpers": list(cfg.cpp_helpers),
    }


def _merge_template_entry(
    data: Mapping[str, BackendArg],
    res: dict[str, _WasmTemplateMapVal],
) -> None:
    """Merge a single parsed WASM template dictionary into `res`.

    Args:
        data (Mapping[str, BackendArg]): Raw template dictionary entry.
        res (dict[str, _WasmTemplateMapVal]): Mutable accumulated templates map.
    """
    raw_source = data.get("templates", data)
    if not isinstance(raw_source, Mapping):
        return
    for k, v in raw_source.items():
        if isinstance(v, Mapping):
            res[str(k)] = {str(ik): str(iv) for ik, iv in v.items() if iv is not None}
        elif isinstance(v, str):
            res[str(k)] = {"body": v}
        elif isinstance(v, list):
            res[str(k)] = [str(item) for item in v]


def load_yaml_dir(dir_name: str) -> dict[str, _WasmTemplatesSection]:
    """Load WASM operation templates from `wasm_templates.json` or an explicit directory override.

    Args:
        dir_name (str): Template directory name or override directory path.

    Returns:
        dict[str, _WasmTemplatesSection]: Merged templates dictionary.
    """
    import glob

    candidate_dir = Path(dir_name)
    dir_path: Path = candidate_dir if candidate_dir.is_dir() else (Path(__file__).parent / dir_name)
    res: dict[str, _WasmTemplateMapVal] = {}
    if dir_path.is_dir():
        disk_files = sorted(glob.glob(str(dir_path / "*.json")) + glob.glob(str(dir_path / "*.yaml")))
        if disk_files:
            for filename in disk_files:
                data = read_structured_file(filename)
                if isinstance(data, Mapping):
                    _merge_template_entry(data, res)
            return {"templates": res}

    if Path(dir_name).name == "wasm_templates":
        manifest = get_manifest_dict("wasm_templates")
        for _op_stem, entry in sorted(manifest.items()):
            if isinstance(entry, Mapping):
                _merge_template_entry(entry, res)
    return {"templates": res}


def get_wasm_template(template_name: str) -> dict[str, str]:
    """Get template.

    Args:
        template_name (str): Name of the template.

    Returns:
        dict[str, str]: Template dictionary mapping string keys to string values.
    """
    global _WASM_TEMPLATES
    if not _WASM_TEMPLATES:
        _WASM_TEMPLATES = load_yaml_dir("wasm_templates")

    templates: _WasmTemplatesSection = _WASM_TEMPLATES.get("templates", {})
    if isinstance(templates, dict):
        res = templates.get(template_name)
        if not res:
            res = next((v for k, v in templates.items() if k.lower() == template_name.lower()), {})
        if isinstance(res, dict):
            return {str(k): str(v) for k, v in res.items()}
    return {}


def get_js_orchestration_template(name: str) -> str:
    """Get js template.

    Args:
        name: Input `name` argument (name).

    Returns:
        str: Computed result.
    """
    global _WASM_TEMPLATES
    if not _WASM_TEMPLATES:
        _WASM_TEMPLATES = load_yaml_dir("wasm_templates")

    js_orch: _WasmTemplatesSection = _WASM_TEMPLATES.get("js_orchestration", {})
    if isinstance(js_orch, dict):
        return str(js_orch.get(name, ""))
    return ""


def get_cpp_helpers() -> list[str]:
    """Get cpp helpers.

    Returns:
        list[str]: Computed result.
    """
    global _WASM_TEMPLATES
    if not _WASM_TEMPLATES:
        _WASM_TEMPLATES = load_yaml_dir("wasm_templates")

    helpers = _WASM_TEMPLATES.get("cpp_helpers", [])
    if isinstance(helpers, list):
        return [str(h) for h in helpers]
    return []


_WASM_SIMD_OPS: dict[str, BackendArg] = {}


def get_wasm_simd_ops() -> dict[str, BackendArg]:
    """Retrieve full WASM SIMD operation mappings from `edge_schemas.json`.

    Returns:
        dict[str, BackendArg]: Parsed WASM SIMD operations dictionary.
    """
    global _WASM_SIMD_OPS
    if not _WASM_SIMD_OPS:
        data = get_manifest_nested_dict("edge_schemas", "wasm_simd", "wasm_simd_ops")
        if data:
            _WASM_SIMD_OPS = {str(k): v for k, v in data.items()}
    return _WASM_SIMD_OPS


def get_wasm_simd_op(op_name: str) -> dict[str, str | int | float | None]:
    """Retrieve SIMD intrinsic specification for an operation.

    Args:
        op_name (str): Operation name.

    Returns:
        dict[str, Union[str, int, float, None]]: Op SIMD configuration or empty dict.
    """
    ops = get_wasm_simd_ops().get("operations", {})
    if isinstance(ops, dict) and op_name in ops:
        val = ops[op_name]
        if isinstance(val, dict):
            return val
    return {}
