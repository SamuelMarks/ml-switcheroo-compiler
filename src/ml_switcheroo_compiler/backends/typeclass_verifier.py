"""Static AST, capability trait, and curated YAML verifier for compiler backends.

Enforces Haskell-style capability proofs across registered ``@register_backend`` classes,
live ``CoreEagerTypeclass`` dictionaries, and curated declarative YAML op mappings.
"""

from __future__ import annotations

import ast
import os
import typing
from collections.abc import Mapping

import pydantic
from ml_switcheroo_ir import CodecError, Invalid, NonEmpty, Valid, Validation
from ml_switcheroo_ir.typeclasses import nonempty_semigroup, zip_validation3
from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_compiler._manifests import get_manifest_dict, read_structured_file
from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.mapping_loader import OpMappingSchema
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.backends.typeclasses import (
    CORE_EAGER_REQUIRED_OPS,
    CapabilityKind,
    CoreEagerTypeclass,
    verify_core_eager_candidate,
)
from ml_switcheroo_compiler.core.errors import (
    ArchiveCodecFault,
    BackendCapabilityFault,
    CompilerDomainError,
    format_compiler_domain_error,
)

DENSE_CORE_EAGER_BACKENDS: tuple[str, ...] = (
    "numpy",
    "pure_python",
    "pytorch",
    "jax",
    "tensorflow",
    "keras",
    "mlx",
    "dask",
)
_ALLOWED_MAPPING_KEYS: frozenset[str] = frozenset(OpMappingSchema.model_fields.keys())
_ALLOWED_MANIFEST_MAPPING_KEYS: frozenset[str] = _ALLOWED_MAPPING_KEYS | {"generator_template", "mixin_template"}


@typing.runtime_checkable
class _HasTypeclassDictProtocol(typing.Protocol):
    """Protocol for eager adapters exposing an optional ``.typeclass_dict`` property."""

    @property
    def typeclass_dict(self) -> CoreEagerTypeclass[BackendOperand] | BackendOperand | None:
        """Return bound ``CoreEagerTypeclass`` dictionary or ``None``.

        Returns:
            CoreEagerTypeclass[BackendOperand] | BackendOperand | None: Bound typeclass dictionary or ``None``.
        """
        ...


def _is_register_backend_decorator(dec: ast.expr) -> bool:
    """Return True when ``dec`` is a ``@register_backend(...)`` call expression.

    Args:
        dec (ast.expr): Decorator AST expression.

    Returns:
        bool: True if ``dec`` invokes ``register_backend``.
    """
    if not isinstance(dec, ast.Call):
        return False
    func = dec.func
    if isinstance(func, ast.Name):
        return func.id == "register_backend"
    if isinstance(func, ast.Attribute):
        return func.attr == "register_backend"
    return False


def _collect_class_method_names(cls_node: ast.ClassDef) -> set[str]:
    """Return all function and method names defined directly on ``cls_node``.

    Args:
        cls_node (ast.ClassDef): Backend generator class AST node.

    Returns:
        set[str]: Set of method names defined in ``cls_node.body``.
    """
    return {stmt.name for stmt in cls_node.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _check_registered_class_ast_faults(path: str, cls_node: ast.ClassDef) -> list[CompilerDomainError]:
    """Verify AST-level capability invariants on a ``@register_backend`` class definition.

    Args:
        path (str): Source file path.
        cls_node (ast.ClassDef): Decorated class AST node.

    Returns:
        list[CompilerDomainError]: Fault values, or empty list when compliant.
    """
    faults: list[CompilerDomainError] = []
    methods = _collect_class_method_names(cls_node)
    if not cls_node.bases and "generate" not in methods:
        faults.append(
            BackendCapabilityFault(
                backend=cls_node.name,
                missing_capability=CapabilityKind.CODE_EMIT,
                op_type=None,
                reason=(
                    f"{path}:{cls_node.lineno}: backend '{cls_node.name}' "
                    "lacks CodeEmitterTypeclass 'generate' implementation"
                ),
            )
        )
    if "_compile_aot_impl" not in methods and "compile_aot" not in methods:
        faults.append(
            BackendCapabilityFault(
                backend=cls_node.name,
                missing_capability=CapabilityKind.AOT_COMPILE,
                op_type=None,
                reason=(
                    f"{path}:{cls_node.lineno}: backend '{cls_node.name}' "
                    "lacks AOTCompilerTypeclass '_compile_aot_impl'"
                ),
            )
        )
    return faults


def _collect_ast_capability_faults(backends_dir: str) -> list[CompilerDomainError]:
    """Scan Python modules under ``backends_dir`` and collect ``BackendCapabilityFault`` obligations.

    Args:
        backends_dir (str): Path to ``src/ml_switcheroo_compiler/backends`` or test fixture directory.

    Returns:
        list[CompilerDomainError]: Collected AST capability faults.
    """
    if not os.path.isdir(backends_dir):
        return [
            BackendCapabilityFault(
                backend=backends_dir,
                missing_capability=CapabilityKind.CODE_EMIT,
                op_type=None,
                reason=f"{backends_dir}:1: backends directory does not exist",
            )
        ]
    faults: list[CompilerDomainError] = []
    for root, _, files in sorted(os.walk(backends_dir)):
        for fname in sorted(files):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            with open(fpath, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=fpath)
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and any(
                    _is_register_backend_decorator(d) for d in node.decorator_list
                ):
                    faults.extend(_check_registered_class_ast_faults(fpath, node))
    return faults


def verify_backend_ast_capabilities(backends_dir: str) -> list[str]:
    """Scan Python modules under ``backends_dir`` and verify ``@register_backend`` class obligations.

    Args:
        backends_dir (str): Path to ``src/ml_switcheroo_compiler/backends`` or test fixture directory.

    Returns:
        list[str]: Formatted AST capability violation messages.
    """
    return [format_compiler_domain_error(f) for f in _collect_ast_capability_faults(backends_dir)]


def _verify_single_eager_backend_faults(name: str) -> list[CompilerDomainError]:
    """Verify ``CoreEagerTypeclass`` obligations for a single ``CORE_EAGER`` backend.

    Args:
        name (str): Canonical backend identifier.

    Returns:
        list[CompilerDomainError]: Capability fault list (empty when compliant or optional dependency is absent).
    """
    faults: list[CompilerDomainError] = []
    try:
        adapter = BackendRegistry.get(name).get_eager_adapter()
    except ImportError:
        return []
    bound_keys = set(adapter.bound_operations().keys())
    tc_candidate = adapter.typeclass_dict if isinstance(adapter, _HasTypeclassDictProtocol) else None
    if tc_candidate is None:
        faults.append(
            BackendCapabilityFault(
                backend=name,
                missing_capability=CapabilityKind.CORE_EAGER,
                op_type=None,
                reason=f"{name}: CORE_EAGER backend missing verified typeclass_dict",
            )
        )
    else:
        checked = verify_core_eager_candidate(tc_candidate, backend_name=name)
        if isinstance(checked, Invalid):
            faults.append(
                BackendCapabilityFault(
                    backend=name,
                    missing_capability=CapabilityKind.CORE_EAGER,
                    op_type=None,
                    reason=f"{name}: typeclass_dict does not conform to CoreEagerTypeclass",
                )
            )
    missing = sorted(CORE_EAGER_REQUIRED_OPS - bound_keys)
    if missing:
        faults.append(
            BackendCapabilityFault(
                backend=name,
                missing_capability=CapabilityKind.CORE_EAGER,
                op_type=None,
                reason=f"{name}: CoreEagerTypeclass adapter missing ops: {', '.join(missing)}",
            )
        )
    return faults


def _collect_live_typeclass_faults(
    backend_names: tuple[str, ...] = DENSE_CORE_EAGER_BACKENDS,
) -> list[CompilerDomainError]:
    """Collect ``BackendCapabilityFault`` entries across live registered backends.

    Args:
        backend_names (tuple[str, ...]): Registered backend names to inspect in-process.

    Returns:
        list[CompilerDomainError]: Collected capability faults.
    """
    faults: list[CompilerDomainError] = []
    for name in backend_names:
        try:
            gen_cls = BackendRegistry.get(name)
        except (ImportError, ValueError):
            continue
        caps = gen_cls.declared_capabilities()
        if CapabilityKind.CODE_EMIT not in caps:
            faults.append(
                BackendCapabilityFault(
                    backend=name,
                    missing_capability=CapabilityKind.CODE_EMIT,
                    op_type=None,
                    reason=f"{name}: missing CapabilityKind.CODE_EMIT declaration",
                )
            )
        if CapabilityKind.AOT_COMPILE not in caps:
            faults.append(
                BackendCapabilityFault(
                    backend=name,
                    missing_capability=CapabilityKind.AOT_COMPILE,
                    op_type=None,
                    reason=f"{name}: missing CapabilityKind.AOT_COMPILE declaration",
                )
            )
        if issubclass(gen_cls, BaseGenerator):
            bundle_check = gen_cls.verify_bundle()
            if isinstance(bundle_check, Invalid):
                faults.extend(bundle_check.errors.to_tuple())
        if CapabilityKind.CORE_EAGER in caps:
            faults.extend(_verify_single_eager_backend_faults(name))
    return faults


def verify_live_typeclass_instances(
    backend_names: tuple[str, ...] = DENSE_CORE_EAGER_BACKENDS,
) -> list[str]:
    """Verify that live registered backends satisfy their declared ``CapabilityKind`` contracts.

    Args:
        backend_names (tuple[str, ...]): Registered backend names to inspect in-process.

    Returns:
        list[str]: Violation messages for missing capabilities or incomplete typeclass dictionaries.
    """
    return [format_compiler_domain_error(f) for f in _collect_live_typeclass_faults(backend_names)]


def _yaml_codec_fault(fpath: str, actual_desc: str, message: str) -> ArchiveCodecFault:
    """Build an ``ArchiveCodecFault`` wrapping a structured 4-field ``CodecError``.

    Args:
        fpath (str): Source YAML path.
        actual_desc (str): Encountered payload description.
        message (str): Detailed schema error message.

    Returns:
        ArchiveCodecFault: Wrapped codec fault.
    """
    return ArchiveCodecFault(
        CodecError(
            path=(fpath,),
            expected="OpMappingSchema",
            actual_description=actual_desc,
            message=message,
        )
    )


def _validate_mapping_payload_faults(
    source_label: str,
    raw: JsonValue,
    allowed_keys: frozenset[str] = _ALLOWED_MAPPING_KEYS,
) -> list[CompilerDomainError]:
    """Validate a single mapping payload dictionary against ``OpMappingSchema``.

    Args:
        source_label (str): Source path or manifest label.
        raw (JsonValue): Parsed mapping payload.
        allowed_keys (frozenset[str]): Allowed top-level mapping field names.

    Returns:
        list[CompilerDomainError]: Schema fault list for ``source_label``.
    """
    if not isinstance(raw, Mapping):
        return [
            _yaml_codec_fault(
                source_label,
                "non-dict YAML",
                f"{source_label}:1: expected YAML mapping dictionary",
            )
        ]
    unknown_keys = sorted(set(str(k) for k in raw) - allowed_keys)
    if unknown_keys:
        return [
            _yaml_codec_fault(
                source_label,
                "unknown keys",
                f"{source_label}:1: unknown OpMappingSchema keys: {', '.join(unknown_keys)}",
            )
        ]
    filtered = {str(k): v for k, v in raw.items() if str(k) in _ALLOWED_MAPPING_KEYS}
    try:
        parsed = OpMappingSchema.model_validate(filtered)
    except pydantic.ValidationError as exc:
        return [
            _yaml_codec_fault(
                source_label,
                "invalid schema",
                f"{source_label}:1: invalid OpMappingSchema: {exc.errors()[0]['msg']}",
            )
        ]
    if parsed.operation is not None and not parsed.operation.strip():
        return [
            _yaml_codec_fault(
                source_label,
                "blank operation",
                f"{source_label}:1: 'operation' field must not be blank",
            )
        ]
    return []


def _validate_single_mapping_file_faults(fpath: str) -> list[CompilerDomainError]:
    """Validate a single curated ``mappings/*.yaml`` or ``*.json`` file against ``OpMappingSchema``.

    Args:
        fpath (str): Path to a backend mapping file.

    Returns:
        list[CompilerDomainError]: Schema fault list for ``fpath``.
    """
    try:
        raw = read_structured_file(fpath)
    except ValueError as exc:
        return [_yaml_codec_fault(fpath, "malformed syntax", f"{fpath}:1: {exc}")]
    return _validate_mapping_payload_faults(fpath, raw, _ALLOWED_MAPPING_KEYS)


def _collect_manifest_mapping_faults() -> list[CompilerDomainError]:
    """Validate consolidated ``backend_mappings.json`` entries against ``OpMappingSchema``.

    Returns:
        list[CompilerDomainError]: Collected manifest mapping faults.
    """
    faults: list[CompilerDomainError] = []
    manifest = get_manifest_dict("backend_mappings")
    for backend_name in sorted(manifest):
        if backend_name.startswith("_"):
            continue
        entry = manifest[backend_name]
        if not isinstance(entry, Mapping):
            continue
        ops = entry.get("operations")
        if not isinstance(ops, Mapping):
            continue
        for op_name in sorted(ops):
            label = f"backend_mappings:{backend_name}:{op_name}"
            faults.extend(_validate_mapping_payload_faults(label, ops[op_name], _ALLOWED_MANIFEST_MAPPING_KEYS))
    return faults


def _collect_curated_yaml_faults(backends_dir: str) -> list[CompilerDomainError]:
    """Collect ``ArchiveCodecFault`` violations across curated backend mappings.

    Args:
        backends_dir (str): Path to ``src/ml_switcheroo_compiler/backends`` or test fixture directory.

    Returns:
        list[CompilerDomainError]: Collected mapping schema faults.
    """
    if not os.path.isdir(backends_dir):
        return [
            _yaml_codec_fault(
                backends_dir,
                "missing directory",
                f"{backends_dir}:1: backends directory does not exist",
            )
        ]
    faults: list[CompilerDomainError] = []
    found_disk_files = False
    for entry in sorted(os.listdir(backends_dir)):
        mappings_dir = os.path.join(backends_dir, entry, "mappings")
        if not os.path.isdir(mappings_dir):
            continue
        for fname in sorted(os.listdir(mappings_dir)):
            if fname.endswith((".yaml", ".json")):
                found_disk_files = True
                faults.extend(_validate_single_mapping_file_faults(os.path.join(mappings_dir, fname)))
    if not found_disk_files and os.path.abspath(backends_dir) == os.path.abspath(os.path.dirname(__file__)):
        return _collect_manifest_mapping_faults()
    return faults


def verify_curated_yaml_mappings(backends_dir: str) -> list[str]:
    """Validate retained curated ``mappings/*.yaml`` files across all backend subdirectories.

    Args:
        backends_dir (str): Path to ``src/ml_switcheroo_compiler/backends`` or test fixture directory.

    Returns:
        list[str]: Schema violation messages across curated YAML mappings.
    """
    return [format_compiler_domain_error(f) for f in _collect_curated_yaml_faults(backends_dir)]


def _to_unit_fault_validation(
    faults: list[CompilerDomainError],
) -> Validation[NonEmpty[CompilerDomainError], None]:
    """Convert a list of ``CompilerDomainError`` items into ``Valid(None)`` or ``Invalid(NonEmpty)``.

    Args:
        faults (list[CompilerDomainError]): Collected domain error values.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]: Applicative validation value.
    """
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(None)


def validate_all_typeclasses_checked(
    backends_dir: str = "src/ml_switcheroo_compiler/backends",
    live_backends: tuple[str, ...] = DENSE_CORE_EAGER_BACKENDS,
) -> Validation[NonEmpty[CompilerDomainError], tuple[str, ...]]:
    """Applicatively validate AST capabilities, live typeclass dictionaries, and YAML schemas without short-circuiting.

    Args:
        backends_dir (str): Root directory containing compiler backend packages.
        live_backends (tuple[str, ...]): Dense eager backends to verify live when installed.

    Returns:
        Validation[NonEmpty[CompilerDomainError], tuple[str, ...]]:
            ``Valid(live_backends)`` or ``Invalid(NonEmpty[CompilerDomainError])`` with all violations.
    """
    v_ast = _to_unit_fault_validation(_collect_ast_capability_faults(backends_dir))
    v_live = _to_unit_fault_validation(_collect_live_typeclass_faults(live_backends))
    v_yaml = _to_unit_fault_validation(_collect_curated_yaml_faults(backends_dir))
    return zip_validation3(
        nonempty_semigroup(),
        v_ast,
        v_live,
        v_yaml,
        lambda _a, _b, _c: live_backends,
    )


def verify_all_typeclasses(
    backends_dir: str = "src/ml_switcheroo_compiler/backends",
    live_backends: tuple[str, ...] = DENSE_CORE_EAGER_BACKENDS,
) -> list[str]:
    """Execute AST capability verification, live typeclass checks, and curated YAML schema checks.

    Args:
        backends_dir (str): Root directory containing compiler backend packages.
        live_backends (tuple[str, ...]): Dense eager backends to verify live when installed.

    Returns:
        list[str]: Combined list of formatted verification violations (empty when 100% compliant).
    """
    checked = validate_all_typeclasses_checked(backends_dir=backends_dir, live_backends=live_backends)
    if isinstance(checked, Valid):
        return []
    return [format_compiler_domain_error(err) for err in checked.errors]


__all__ = [
    "DENSE_CORE_EAGER_BACKENDS",
    "validate_all_typeclasses_checked",
    "verify_all_typeclasses",
    "verify_backend_ast_capabilities",
    "verify_curated_yaml_mappings",
    "verify_live_typeclass_instances",
]
