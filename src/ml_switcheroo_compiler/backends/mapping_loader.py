"""Backend YAML Mapping Loader and Dynamic Eager Dispatch."""

from __future__ import annotations

import os
import typing
from collections.abc import Sequence

import yaml
from pydantic import BaseModel, Field

from ml_switcheroo_compiler.backends.eager_registry import CANONICAL_OP_CASING_ALIASES, require_callable
from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand as AttributeValue
from ml_switcheroo_compiler.backends.static_module_bindings import read_bound_member
from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.eager_registry import BackendArg


YamlDefaultValue = typing.Union[
    int,
    float,
    str,
    bool,
    list[typing.Union[int, float, str, bool, "None"]],
    dict[str, typing.Union[int, float, str, bool, "None"]],
    "None",
]


class KwargTranslation(BaseModel):
    """Configuration for keyword argument translation between frameworks."""

    target_name: str
    default_value: YamlDefaultValue | None = None


class OpMappingSchema(BaseModel):
    """Schema defining mapping rules for a single operation."""

    operation: str | None = None
    backend: str | None = None
    target_api: str = ""
    is_method: bool = False
    kwarg_map: dict[str, str | None] = Field(default_factory=dict)
    kwarg_translations: dict[str, str] = Field(default_factory=dict)
    dtype_overrides: dict[str, str] = Field(default_factory=dict)
    default_kwargs: dict[str, YamlDefaultValue] = Field(default_factory=dict)
    supported_dtypes: list[str] | None = None
    ast_template: str | None = None
    custom_code: str | None = None


class BackendMappingSchema(BaseModel):
    """Schema representing complete mapping specifications for a backend."""

    backend_name: str
    operations: dict[str, OpMappingSchema]
    helpers: list[str] | None = None


_MAPPING_CACHE: dict[str, BackendMappingSchema] = {}


def _read_and_merge(path: str, target_dict: dict[str, AttributeValue]) -> None:
    """Read a YAML file and merge its operation specifications into target_dict.

    Args:
        path (str): The file path to load.
        target_dict (dict[str, AttributeValue]): Target dictionary to update.
    """
    with open(path, encoding="utf-8") as f:
        data: dict[str, AttributeValue] = yaml.safe_load(f) or {}
    if isinstance(data, dict):
        if "operation" in data and isinstance(data["operation"], str):
            target_dict[data["operation"]] = data
        else:
            ops = data.get("operations")
            if isinstance(ops, dict):
                target_dict.update(ops)
            else:
                target_dict.update(data)


def _load_yaml_dir(yaml_dir: str, target_dict: dict[str, AttributeValue]) -> None:
    """Load all yaml files in directory into target_dict.

    Args:
        yaml_dir (str): Directory containing YAML files.
        target_dict (dict[str, AttributeValue]): Target dictionary to update.
    """
    if not os.path.isdir(yaml_dir):
        return
    for filename in os.listdir(yaml_dir):
        if filename.endswith(".yaml"):
            file_path = os.path.join(yaml_dir, filename)
            _read_and_merge(file_path, target_dict)


def load_backend_mappings(backend_name: str) -> BackendMappingSchema:
    """Load backend operation mappings from declarative YAML files.

    Args:
        backend_name (str): The name of the target backend.

    Returns:
        BackendMappingSchema: Parsed backend mapping schema.
    """
    global _MAPPING_CACHE
    if backend_name in _MAPPING_CACHE:
        return _MAPPING_CACHE[backend_name]

    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    operations_dict: dict[str, AttributeValue] = {}

    _load_yaml_dir(os.path.join(base_dir, backend_name, "mappings"), operations_dict)

    yaml_path = os.path.join(base_dir, backend_name, "mappings.yaml")
    if os.path.exists(yaml_path):
        _read_and_merge(yaml_path, operations_dict)

    eager_yaml_path = os.path.join(base_dir, backend_name, "eager_mappings.yaml")
    if os.path.exists(eager_yaml_path):
        _read_and_merge(eager_yaml_path, operations_dict)

    for op_name, aliases in CANONICAL_OP_CASING_ALIASES.items():
        if op_name in operations_dict:
            for alias in aliases:
                if alias not in operations_dict:
                    operations_dict[alias] = operations_dict[op_name]

    schema = BackendMappingSchema.model_validate({"backend_name": backend_name, "operations": operations_dict})
    _MAPPING_CACHE[backend_name] = schema
    return schema


def _resolve_custom_code(custom_code: str, backend_module: AttributeValue | None) -> AttributeValue | None:
    """Evaluate custom code expression in a restricted namespace.

    Args:
        custom_code (str): Code string to evaluate.
        backend_module (AttributeValue | None): Module container for context.

    Returns:
        AttributeValue | None: Evaluated callable or None.
    """
    import ast

    local_env: dict[str, AttributeValue] = {"backend_module": backend_module}
    try:
        parsed_expr = ast.parse(custom_code, mode="eval")
    except SyntaxError:
        return None
    if backend_module:
        ref_names = {
            n.id
            for n in ast.walk(parsed_expr)
            if isinstance(n, ast.Name) and not n.id.startswith("__") and n.id != "backend_module"
        }
        for k in ref_names:
            found, resolved_val = read_bound_member(backend_module, k)
            if found:
                local_env[k] = resolved_val
    try:
        from ml_switcheroo_compiler.backends._safe_expr_eval import evaluate_safe_expression

        return evaluate_safe_expression(custom_code, local_env)
    except (SyntaxError, ValueError, TypeError, NameError, AttributeError, KeyError):
        return None


def _resolve_by_import(api_str: str) -> AttributeValue | None:
    """Resolve a dotted API path via explicit module symbol tables without inspect.getmembers.

    Args:
        api_str (str): Dot-separated module and symbol path.

    Returns:
        AttributeValue | None: Resolved callable/symbol or ``None`` if unavailable.
    """
    from types import ModuleType

    from ml_switcheroo_compiler.backends.registry import BackendRegistry

    parts: list[str] = api_str.split(".")
    try:
        curr: AttributeValue | ModuleType = BackendRegistry.load_scoped_module(parts[0])
        for idx, part in enumerate(parts[1:], start=1):
            if isinstance(curr, ModuleType):
                found_sym, sym_val = read_bound_member(curr, part)
                if found_sym:
                    curr = sym_val
                    continue
            curr = BackendRegistry.load_scoped_module(".".join(parts[: idx + 1]))
        return None if isinstance(curr, ModuleType) and len(parts) > 1 and parts[-1] not in api_str else curr
    except (ImportError, KeyError, AttributeError, TypeError, ValueError):
        return None


def _resolve_from_backend_module(api_str: str, backend_module: AttributeValue) -> AttributeValue | None:
    """Traverse attribute chain on backend module.

    Args:
        api_str (str): Target API string.
        backend_module (AttributeValue): Backend module.

    Returns:
        AttributeValue | None: Resolved function or None.
    """
    from types import ModuleType

    parts: list[str] = api_str.split(".")
    if len(parts) > 2 and parts[0] == "dask" and parts[1] == "array":
        sub_parts: list[str] = parts[2:]
    elif len(parts) > 1 and parts[0] in (
        "cupy",
        "dask",
        "tensorflow",
        "keras",
        "torch",
        "jax",
        "numpy",
        "np",
        "cp",
        "tf",
        "da",
        "numba",
        "nb",
        "sparse",
        "sp",
    ):
        sub_parts = parts[1:]
    else:
        sub_parts = parts
    curr: AttributeValue | ModuleType = backend_module
    for p in sub_parts:
        found, next_curr = read_bound_member(curr, p)
        if found:
            curr = next_curr
        else:
            has_last, last_val = read_bound_member(backend_module, parts[-1])
            return last_val if has_last else None
    return curr


def resolve_target_api(
    api_str: str,
    custom_code: str | None = None,
    backend_module: AttributeValue | None = None,
) -> AttributeValue | None:
    """Resolve a target function reference from module path or custom code snippet.

    Args:
        api_str (str): Qualified import string or 'custom_op'.
        custom_code (Optional[str]): Lambda expression or snippet to evaluate.
        backend_module (AttributeValue | None): Module or mock container to bind globals.

    Returns:
        Optional[object]: Resolved callable function, or None if unresolvable.
    """
    if api_str == "custom_op" and custom_code:
        return _resolve_custom_code(custom_code, backend_module)

    if not api_str:
        return None

    if backend_module is not None:
        mod_res = _resolve_from_backend_module(api_str, backend_module)
        if mod_res is not None:
            return mod_res

    res = _resolve_by_import(api_str)
    if res is not None:
        return res
    return None


def translate_kwargs(
    kwarg_translations: dict[str, str], kwargs: dict[str, AttributeValue]
) -> dict[str, AttributeValue]:
    """Translate caller keyword arguments according to backend schema mapping.

    Args:
        kwarg_translations (dict[str, str]): Mapping from source kwarg name to target name.
        kwargs (dict[str, AttributeValue]): Keyword arguments provided by caller.

    Returns:
        dict[str, object]: Keyword arguments mapped to target framework parameter names.
    """
    translated: dict[str, AttributeValue] = {}
    for k, v in kwargs.items():
        target_k = kwarg_translations.get(k, k)
        translated[target_k] = v
    return translated


def _prepare_mapped_kwargs(
    op_spec: OpMappingSchema | AttributeValue,
    kwargs: dict[str, AttributeValue | BackendArg],
) -> dict[str, AttributeValue]:
    """Translate and populate default keyword arguments for `op_spec`.

    Args:
        op_spec (OpMappingSchema | AttributeValue): Operation mapping schema or test stub.
        kwargs (dict[str, AttributeValue | BackendArg]): Caller keyword arguments.

    Returns:
        dict[str, AttributeValue]: Translated keyword arguments with defaults applied.
    """
    raw_kt = (
        op_spec.kwarg_translations
        if isinstance(op_spec, OpMappingSchema)
        else read_bound_member(op_spec, "kwarg_translations")[1]
    )
    kwarg_trans: dict[str, str] = {str(k): str(v) for k, v in raw_kt.items()} if isinstance(raw_kt, dict) else {}
    raw_km = op_spec.kwarg_map if isinstance(op_spec, OpMappingSchema) else read_bound_member(op_spec, "kwarg_map")[1]
    if isinstance(raw_km, dict):
        for src_k, dst_k in raw_km.items():
            if dst_k and str(src_k) not in kwarg_trans:
                kwarg_trans[str(src_k)] = str(dst_k)
    translated_kwargs = translate_kwargs(kwarg_trans, kwargs)
    raw_dk = (
        op_spec.default_kwargs
        if isinstance(op_spec, OpMappingSchema)
        else read_bound_member(op_spec, "default_kwargs")[1]
    )
    if isinstance(raw_dk, dict):
        for def_k, def_v in raw_dk.items():
            if str(def_k) not in translated_kwargs:
                translated_kwargs[str(def_k)] = def_v
    return translated_kwargs


def _extract_op_dispatch_meta(
    op_spec: OpMappingSchema | AttributeValue,
) -> tuple[str, str | None, bool]:
    """Extract `(target_api, custom_code, is_method)` from an operation schema or test stub.

    Args:
        op_spec (OpMappingSchema | AttributeValue): Operation mapping schema or test stub.

    Returns:
        tuple[str, str | None, bool]: Resolved target API string, optional custom code, and method flag.
    """
    if isinstance(op_spec, OpMappingSchema):
        return op_spec.target_api, op_spec.custom_code, op_spec.is_method
    target_api = str(read_bound_member(op_spec, "target_api")[1] or "")
    custom_code_raw = read_bound_member(op_spec, "custom_code")[1]
    custom_code = custom_code_raw if isinstance(custom_code_raw, str) else None
    is_method = bool(read_bound_member(op_spec, "is_method")[1])
    return target_api, custom_code, is_method


def dispatch_eager_op(
    backend_name: str,
    op_type: str,
    args: Sequence[AttributeValue | BackendArg],
    kwargs: dict[str, AttributeValue | BackendArg],
    backend_module: AttributeValue | BackendArg | None = None,
) -> BackendArg:
    """Dispatch an eager operation dynamically via declarative YAML mapping.

    Args:
        backend_name (str): The backend identifier (e.g., 'cupy', 'dask', 'tensorflow', 'keras').
        op_type (str): The logical operation name.
        args (Sequence[AttributeValue | BackendArg]): Positional arguments for the op.
        kwargs (dict[str, AttributeValue | BackendArg]): Keyword arguments for the op.
        backend_module (AttributeValue | BackendArg | None): Module or mock to bind custom expressions.

    Returns:
        BackendArg: Result of evaluating the mapped operation.

    Raises:
        BackendNotSupportedError: If op_type is unmapped or cannot be resolved.
    """
    schema = load_backend_mappings(backend_name)
    if op_type not in schema.operations:
        raise BackendNotSupportedError(f"Operation '{op_type}' is not supported by {backend_name} eager backend.")

    op_spec = schema.operations[op_type]
    target_api, custom_code, is_method = _extract_op_dispatch_meta(op_spec)
    func = resolve_target_api(target_api, custom_code, backend_module)
    if func is None or not callable(func):
        raise BackendNotSupportedError(
            f"Operation '{op_type}' target API '{target_api}' could not be resolved for {backend_name}."
        )

    translated_kwargs = _prepare_mapped_kwargs(op_spec, kwargs)
    if is_method and len(args) > 0:
        has_method, method = read_bound_member(args[0], target_api)
        if has_method and callable(method):
            return require_callable(method)(*args[1:], **translated_kwargs)

    return require_callable(func)(*args, **translated_kwargs)
