"""Static Grounding Engine for Backend API Mappings using ml-ecosystem-snapshots.

This module provides schema-validated utilities to verify backend mapping declarations
against static JSON and compressed JSON.GZ snapshots extracted by the
ml-ecosystem-snapshots library.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
    AcyclicSchemaShardingPhase,
    Err,
    FullyVerifiedPhase,
    GroundedPhase,
    GroundingAuditBatchError,
    GroundingDiagnostic,
    Invalid,
    LogicalGraph,
    NonEmpty,
    Ok,
    ProvenGraph,
    Result,
    Valid,
    Validation,
    prove_grounded,
    upgrade_to_fully_verified,
)
from ml_switcheroo_ir.schema.ghost import ExtendedGhostRef
from ml_switcheroo_ir.typeclasses import invalid_one, traverse_validation_ne
from ml_switcheroo_ir.validation import ValidationError
from ml_switcheroo_ir.validation import compute_levenshtein as _ir_compute_levenshtein
from pydantic import BaseModel, Field

from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file
from ml_switcheroo_compiler.core.errors import (
    BackendCapabilityFault,
    CapabilityKind,
    CompilerDomainError,
    IrUpstreamFault,
    SnapshotGroundingError,
    _opt_op_name,
)
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.shape import OpValue as AttributeValue


@typing.runtime_checkable
class _DiscoverTargetFilesProtocol(typing.Protocol):
    """Protocol for grounding engines exposing `._discover_target_files(...)`."""

    def _discover_target_files(self, framework: str) -> AttributeValue:
        """Discover target snapshot files for `framework`.

        Args:
            framework (str): Target framework name.

        Returns:
            AttributeValue: Discovered target files.
        """
        ...


@typing.runtime_checkable
class _LoadTargetProtocol(typing.Protocol):
    """Protocol for grounding engines exposing `.load_target(...)`."""

    def load_target(self, framework: str) -> dict[str, ExtendedGhostRef]:
        """Load target ghost references for `framework`.

        Args:
            framework (str): Target framework name.

        Returns:
            dict[str, ExtendedGhostRef]: Loaded ghost references.
        """
        ...


@typing.runtime_checkable
class _SuggestClosestSymbolProtocol(typing.Protocol):
    """Protocol for grounding engines exposing `.suggest_closest_symbol(...)`."""

    def suggest_closest_symbol(
        self,
        framework: str,
        candidate: str,
        max_distance: int = 4,
    ) -> str | None:
        """Suggest closest symbol in `framework` to `candidate`.

        Args:
            framework (str): Target framework name.
            candidate (str): Candidate symbol string.
            max_distance (int): Maximum edit distance.

        Returns:
            str | None: Suggested symbol or `None`.
        """
        ...


@typing.runtime_checkable
class _ModelDumpProtocol(typing.Protocol):
    """Protocol for Pydantic models exposing `.model_dump()`."""

    def model_dump(self) -> dict[str, AttributeValue]:
        """Dump model fields to dictionary.

        Returns:
            dict[str, AttributeValue]: Dumped dictionary.
        """
        ...


@typing.runtime_checkable
class _OverloadParamsProtocol(typing.Protocol):
    """Protocol for overload objects exposing `.params`."""

    params: list[AttributeValue]


@typing.runtime_checkable
class _FailOnMissingProtocol(typing.Protocol):
    """Protocol for engine instances exposing `._fail_on_missing`."""

    _fail_on_missing: bool


class BackendSnapshotTargetModel(BaseModel):
    """Pydantic specification for a target backend framework snapshot binding."""

    framework: str = Field(description="Canonical framework name in ml-ecosystem-snapshots.")
    snapshot_glob: str = Field(description="Glob pattern for locating JSON snapshot file.")
    status: str = Field(
        default="available",
        description="Snapshot status in ml-ecosystem-snapshots ('available' or 'missing_upstream').",
    )
    framework_file: str | None = Field(
        default=None,
        description="Optional framework specification file in ml_ecosystem_snapshots/frameworks.",
    )
    fallback_schema: str | None = Field(
        default=None,
        description="Fallback schema policy when snapshot is missing upstream.",
    )
    canonical_roots: list[str] = Field(
        default_factory=list,
        description="List of valid root module names recognized for this target backend.",
    )


class BackendSnapshotTargetsConfig(BaseModel):
    """Root configuration model for backend snapshot targets."""

    version: str = Field(default="1.0.0", description="Configuration schema version.")
    targets: dict[str, BackendSnapshotTargetModel] = Field(
        default_factory=dict,
        description="Dictionary mapping backend identifiers to snapshot targets.",
    )


def load_backend_snapshot_targets(
    config_path: str | None = None,
) -> BackendSnapshotTargetsConfig:
    """Load and validate the backend snapshot targets configuration from compiler manifests or an override path.

    Args:
        config_path (str | None): Optional custom file path to a structured configuration override.

    Returns:
        BackendSnapshotTargetsConfig: Validated snapshot targets configuration model.

    Raises:
        FileNotFoundError: If an explicit override configuration file cannot be found.
        ValueError: If structured parsing fails or validation fails.
    """
    if config_path is None:
        manifest_data = get_manifest_entry_dict("transpiler_rules", "backend_snapshot_targets")
        return BackendSnapshotTargetsConfig.model_validate(manifest_data)

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Snapshot targets configuration not found at {config_path}")

    parsed = read_structured_file(config_path)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Invalid snapshot targets configuration in {config_path}")
    return BackendSnapshotTargetsConfig.model_validate(dict(parsed))


def _should_bind_endpoint_key(
    key_str: str,
    new_api_path: str,
    existing_api_path: str | None,
) -> bool:
    """Return True when ``key_str`` should bind or overwrite an existing short-name entry.

    Fully-qualified keys (containing ``'.'``) or previously unbound keys always bind.
    For unqualified short names, shallower module paths (e.g. ``numpy.diagonal``) take
    precedence over deeper submodule paths (e.g. ``numpy.linalg.diagonal``).

    Args:
        key_str (str): Candidate lookup key (qualified path, short name, or alias).
        new_api_path (str): Canonical ``api_path`` of the incoming snapshot entry.
        existing_api_path (str | None): Canonical ``api_path`` of any existing bound entry.

    Returns:
        bool: True if the incoming entry should be stored under ``key_str``.
    """
    if "." in key_str or not existing_api_path or not new_api_path:
        return True
    return new_api_path.count(".") <= existing_api_path.count(".")


def _extract_item_endpoints(
    item: dict[str, AttributeValue],
    endpoints: set[str],
    item_map: dict[str, dict[str, AttributeValue]] | None = None,
) -> None:
    """Extract individual API path, name, and aliases from a snapshot item.

    Args:
        item (dict[str, AttributeValue]): An entity dictionary from snapshot JSON.
        endpoints (set[str]): Destination set to populate with valid endpoint strings.
        item_map (dict[str, dict[str, AttributeValue]] | None): Optional destination map from endpoint to item data.
    """
    raw_api_path: AttributeValue = item.get("api_path")
    new_api_path: str = raw_api_path if isinstance(raw_api_path, str) else ""
    for key in ("api_path", "name", "mnemonic"):
        val: AttributeValue = item.get(key)
        if isinstance(val, str) and val:
            endpoints.add(val)
            if item_map is not None:
                prev_item = item_map.get(val)
                prev_path_raw: AttributeValue = prev_item.get("api_path") if prev_item is not None else None
                prev_path: str | None = prev_path_raw if isinstance(prev_path_raw, str) else None
                if _should_bind_endpoint_key(val, new_api_path, prev_path):
                    item_map[val] = item

    aliases_obj: AttributeValue = item.get("aliases")
    if isinstance(aliases_obj, (list, tuple)):
        for a in aliases_obj:
            if isinstance(a, str) and a:
                endpoints.add(a)
                if item_map is not None:
                    item_map[a] = item


def _extract_category_endpoints(
    categories_obj: AttributeValue,
    endpoints: set[str],
    item_map: dict[str, dict[str, AttributeValue]] | None = None,
) -> None:
    """Extract endpoints from category groupings in snapshot data.

    Args:
        categories_obj (AttributeValue): Categories mapping from snapshot JSON.
        endpoints (set[str]): Destination set to populate with valid endpoint strings.
        item_map (dict[str, dict[str, AttributeValue]] | None): Optional destination map from endpoint to item data.
    """
    if not isinstance(categories_obj, dict):
        return
    for items_obj in categories_obj.values():
        if isinstance(items_obj, (list, tuple)):
            for item_obj in items_obj:
                if isinstance(item_obj, dict):
                    _extract_item_endpoints(item_obj, endpoints, item_map)


class GroundingValidationError(SnapshotGroundingError, ValueError):
    """Exception raised when an API call fails static framework snapshot verification."""


def _load_standard_arg_map() -> dict[str, str]:
    """Load standard argument mapping for canonical parameter normalization.

    Returns:
        dict[str, str]: Mapping from variant argument names to standardized names.
    """
    return {
        "x": "input",
        "inputs": "input",
        "input_tensor": "input",
        "y": "other",
        "other_tensor": "other",
        "dim": "dim",
        "axis": "dim",
        "keepdim": "keepdims",
        "keep_dims": "keepdims",
        "keepdims": "keepdims",
    }


STANDARD_ARG_MAP: dict[str, str] = _load_standard_arg_map()


DISCREPANCY_PAIRS: list[tuple[str, str]] = [
    ("dim", "axis"),
    ("axis", "dim"),
    ("dims", "axis"),
    ("axis", "dims"),
    ("dimension", "axis"),
    ("axis", "dimension"),
    ("dim", "dimension"),
    ("dimension", "dim"),
    ("keepdim", "keepdims"),
    ("keepdims", "keepdim"),
    ("input", "a"),
    ("a", "input"),
    ("input", "x"),
    ("x", "input"),
    ("a", "x"),
    ("x", "a"),
    ("input_tensor", "input"),
    ("input", "input_tensor"),
    ("input_tensor", "x"),
    ("x", "input_tensor"),
    ("input_tensor", "a"),
    ("a", "input_tensor"),
    ("tensor", "input"),
    ("input", "tensor"),
    ("other", "b"),
    ("b", "other"),
    ("other", "y"),
    ("y", "other"),
    ("b", "y"),
    ("y", "b"),
    ("split_size_or_sections", "indices_or_sections"),
    ("indices_or_sections", "split_size_or_sections"),
    ("num_or_size_splits", "indices_or_sections"),
    ("indices_or_sections", "num_or_size_splits"),
    ("num_or_size_splits", "split_size_or_sections"),
    ("split_size_or_sections", "num_or_size_splits"),
    ("ord", "p"),
    ("p", "ord"),
    ("unbiased", "ddof"),
    ("ddof", "unbiased"),
    ("correction", "ddof"),
    ("ddof", "correction"),
    ("unbiased", "correction"),
    ("correction", "unbiased"),
    ("generator", "seed"),
    ("seed", "generator"),
    ("generator", "key"),
    ("key", "generator"),
    ("seed", "key"),
    ("key", "seed"),
    ("dtype", "output_type"),
    ("output_type", "dtype"),
]


def _find_discrepancy_replacement(
    kw: str,
    allowed_kwargs: set[str],
    ep_allowed: set[str],
    backend_name: str,
    endpoint: str,
) -> str | None:
    """Find a canonical replacement for a mismatched keyword argument.

    Args:
        kw (str): Provided keyword argument name.
        allowed_kwargs (set[str]): Allowed keyword arguments in the specific signature overload.
        ep_allowed (set[str]): All allowed keyword arguments across all signature overloads.
        backend_name (str): Target framework name.
        endpoint (str): Fully qualified API endpoint.

    Returns:
        str | None: Suggested canonical argument replacement if found.
    """
    std: str | None = STANDARD_ARG_MAP.get(kw)
    if std is not None:
        for cand in sorted(allowed_kwargs | ep_allowed):
            if cand != kw and STANDARD_ARG_MAP.get(cand) == std:
                return cand

    for provided, expected in DISCREPANCY_PAIRS:
        if kw == provided and (expected in allowed_kwargs or expected in ep_allowed):
            return expected

    return None


def _validate_keyword_args(
    keyword_arg_names: list[str],
    allowed_kwargs: set[str],
    pos_only_kwargs: set[str],
    has_var_kw: bool,
    backend_name: str,
    endpoint: str,
    endpoint_allowed_kwargs: set[str] | None = None,
) -> list[str]:
    """Validate keyword arguments against allowed kwargs and check discrepancy pairs.

    Args:
        keyword_arg_names (list[str]): List of keyword argument names.
        allowed_kwargs (set[str]): Allowed keyword arguments.
        pos_only_kwargs (set[str]): Positional-only parameter names.
        has_var_kw (bool): Whether backend endpoint accepts arbitrary var keywords.
        backend_name (str): Target backend framework identifier.
        endpoint (str): Fully qualified endpoint string.
        endpoint_allowed_kwargs (set[str] | None): Full set of allowed keyword arguments across all endpoint overloads.

    Returns:
        list[str]: Validation error messages.
    """
    errors: list[str] = []
    if has_var_kw:
        return errors

    ep_allowed: set[str] = endpoint_allowed_kwargs if endpoint_allowed_kwargs is not None else allowed_kwargs

    for kw in keyword_arg_names:
        if not kw or kw in allowed_kwargs or kw.startswith("_"):
            continue
        if kw in pos_only_kwargs:
            errors.append(
                f"Argument '{kw}' for endpoint '{endpoint}' in backend '{backend_name}' is positional-only "
                "and cannot be passed as keyword"
            )
            continue

        replacement: str | None = _find_discrepancy_replacement(kw, allowed_kwargs, ep_allowed, backend_name, endpoint)
        if replacement is not None:
            errors.append(
                f"Endpoint '{endpoint}' in backend '{backend_name}' does not accept keyword '{kw}'. Did you "
                f"mean '{replacement}'?"
            )
        else:
            errors.append(f"Unknown keyword argument '{kw}' for endpoint '{endpoint}' in backend '{backend_name}'")
    return errors


def _extract_stub_endpoints(backend_name: str, endpoints: set[str]) -> None:
    """Extract declared function endpoints from a backend snapshot_stubs.pyi file.

    Args:
        backend_name (str): Backend directory name.
        endpoints (set[str]): Destination set to populate with valid function names.
    """
    stub_path: str = os.path.join(os.path.dirname(__file__), backend_name, "snapshot_stubs.pyi")
    if os.path.exists(stub_path):
        with open(stub_path, encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines:
            sline: str = line.strip()
            if sline.startswith("def "):
                func_name: str = sline[4:].split("(")[0].strip()
                if func_name and func_name.isidentifier():
                    endpoints.add(func_name)


def _resolve_env_or_package_snapshot_dir() -> str | None:
    """Resolve snapshot directory from environment variables or installed packages.

    Returns:
        str | None: Absolute path to the located snapshot directory, or None if not found.
    """
    for env_var in ("ML_ECOSYSTEM_SNAPSHOTS_DIR", "ML_FRAMEWORK_SNAPSHOTS_DIR"):
        env_dir: str | None = os.environ.get(env_var)
        if env_dir and os.path.exists(env_dir):
            return os.path.abspath(env_dir)

    import importlib.util

    spec = importlib.util.find_spec("ml_ecosystem_snapshots")
    if spec is not None and spec.origin is not None:
        cand: str = os.path.join(os.path.dirname(spec.origin), "snapshots")
        if os.path.exists(cand) and any(f.endswith(".json") or f.endswith(".json.gz") for f in os.listdir(cand)):
            return os.path.abspath(cand)

    return None


def _resolve_default_snapshot_dir() -> str:
    """Resolve default static snapshot directory across environment, packages, and caches.

    Returns:
        str: Absolute path to the located snapshot directory.
    """
    env_or_pkg: str | None = _resolve_env_or_package_snapshot_dir()
    if env_or_pkg is not None:
        return env_or_pkg

    candidate_dirs: list[str] = [
        os.path.expanduser(os.path.join("~", ".cache", "ml_ecosystem_snapshots", "snapshots")),
        os.path.expanduser(os.path.join("~", ".cache", "ml_ecosystem_snapshots")),
        os.path.expanduser(os.path.join("~", ".cache", "ml_switcheroo_compiler", "snapshots")),
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "..",
                "..",
                "ml-ecosystem-snapshots",
                "src",
                "ml_ecosystem_snapshots",
                "snapshots",
            )
        ),
    ]
    for cdir in candidate_dirs:
        if os.path.exists(cdir) and any(f.endswith(".json") or f.endswith(".json.gz") for f in os.listdir(cdir)):
            return cdir

    return candidate_dirs[3]


def _is_snapshot_file_complete(file_path: str, backend_name: str) -> bool:
    """Verify if candidate snapshot JSON contains required operational categories.

    Args:
        file_path (str): Candidate snapshot file path (.json or .json.gz).
        backend_name (str): Target backend name.

    Returns:
        bool: True if snapshot contains required categories or is non-dask.
    """
    if backend_name != "dask":
        return True
    try:
        if file_path.endswith(".gz"):
            with gzip.open(file_path, "rt", encoding="utf-8") as gf:
                data: AttributeValue = json.load(gf)
        else:
            with open(file_path, encoding="utf-8") as f:
                data = json.load(f)
        categories: AttributeValue = data.get("categories") if isinstance(data, dict) else None
        return isinstance(categories, dict) and "array" in categories
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return False


DOCSTRING_SECTION_HEADERS: frozenset[str] = frozenset(
    {
        "Examples",
        "Notes",
        "References",
        "Parameters",
        "Returns",
        "Yields",
        "Raises",
        "See",
        "Also",
        "Attributes",
        "Methods",
        "Warns",
        "Warnings",
    }
)


def compute_levenshtein(s1: str, s2: str) -> int:
    """Compute the Levenshtein edit distance between two strings via Tier-1 ``ml_switcheroo_ir``.

    Args:
        s1 (str): First string.
        s2 (str): Second string.

    Returns:
        int: Edit distance between s1 and s2.
    """
    return _ir_compute_levenshtein(s1, s2)


def _split_signature_params(
    raw_params: Sequence[AttributeValue] | Sequence[dict[str, AttributeValue]],
) -> list[list[dict[str, AttributeValue]]]:
    """Split concatenated or malformed parameter lists into coherent Python signatures.

    Args:
        raw_params (Sequence[AttributeValue] | Sequence[dict[str, AttributeValue]]): Raw sequence of parameter dicts.

    Returns:
        list[list[dict[str, AttributeValue]]]: Extracted distinct signature parameter lists.
    """
    signatures: list[list[dict[str, AttributeValue]]] = []
    curr_sig: list[dict[str, AttributeValue]] = []
    seen_pos_or_kw: bool = False
    for p in raw_params:
        if not isinstance(p, dict):
            continue
        p_name: AttributeValue = p.get("name")
        if not isinstance(p_name, str) or not p_name.isidentifier() or p_name in DOCSTRING_SECTION_HEADERS:
            continue
        kind: AttributeValue = p.get("kind")
        if kind in ("POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY"):
            seen_pos_or_kw = True
        elif kind == "POSITIONAL_ONLY" and seen_pos_or_kw:
            signatures.append(curr_sig)
            curr_sig = []
            seen_pos_or_kw = False
        curr_sig.append(p)
    if curr_sig:
        signatures.append(curr_sig)
    return signatures


def _hydrate_ghost_ref(data: dict[str, AttributeValue]) -> ExtendedGhostRef | None:
    """Hydrate a snapshot item dictionary into an ExtendedGhostRef model if compatible.

    Args:
        data (dict[str, AttributeValue]): Raw dictionary representing an API symbol.

    Returns:
        ExtendedGhostRef | None: Hydrated ExtendedGhostRef instance, or None if invalid.
    """
    clean_data: dict[str, AttributeValue] = dict(data)
    if "kind" not in clean_data or not clean_data["kind"]:
        clean_data["kind"] = "function"
    if "name" not in clean_data or not clean_data["name"]:
        clean_data["name"] = str(clean_data.get("mnemonic") or clean_data.get("api_path") or "unnamed")
    if "api_path" not in clean_data or not clean_data["api_path"]:
        clean_data["api_path"] = str(clean_data["name"])
    if clean_data.get("params") is None:
        clean_data["params"] = []
    if clean_data.get("overloads") is None:
        clean_data["overloads"] = []
    try:
        return ExtendedGhostRef.model_validate(clean_data)
    except (
        AttributeError,
        ImportError,
        LookupError,
        OSError,
        ArithmeticError,
        RuntimeError,
        SyntaxError,
        TypeError,
        ValueError,
    ):
        return None


def _register_ghost_ref(
    sym: str,
    ref: ExtendedGhostRef,
    endpoints: set[str],
    item_map: dict[str, dict[str, AttributeValue]],
    ref_map: dict[str, ExtendedGhostRef],
) -> None:
    """Register an ExtendedGhostRef and its aliases in engine lookup structures.

    Args:
        sym (str): Primary symbol name.
        ref (ExtendedGhostRef): ExtendedGhostRef instance.
        endpoints (set[str]): Destination endpoint set.
        item_map (dict[str, dict[str, AttributeValue]]): Destination dictionary map.
        ref_map (dict[str, ExtendedGhostRef]): Destination model map.
    """
    endpoints.add(sym)
    ref_map[sym] = ref
    dumped = ref.model_dump()
    item_map[sym] = dumped
    new_api_path = ref.api_path or ""
    for key in filter(None, (ref.api_path, ref.name, *(ref.aliases or ()))):
        endpoints.add(key)
        prev_ref = ref_map.get(key)
        prev_path = prev_ref.api_path if prev_ref is not None else None
        if _should_bind_endpoint_key(key, new_api_path, prev_path):
            ref_map[key] = ref
            item_map[key] = dumped


def _populate_from_grounding_engine(
    engine: AttributeValue | None,
    target: BackendSnapshotTargetModel | None,
    endpoints: set[str],
    item_map: dict[str, dict[str, AttributeValue]],
    ref_map: dict[str, ExtendedGhostRef],
) -> None:
    """Populate endpoints and ghost refs from delegating GroundingEngine if available.

    Args:
        engine (AttributeValue | None): GroundingEngine instance.
        target (BackendSnapshotTargetModel | None): Backend snapshot target model.
        endpoints (set[str]): Destination set of API endpoint strings.
        item_map (dict[str, dict[str, AttributeValue]]): Destination map from symbol to dump dict.
        ref_map (dict[str, ExtendedGhostRef]): Destination map from symbol to ghost ref.
    """
    if engine is None or target is None:
        return
    try:
        raw_engine: OpValue | AttributeValue | _DiscoverTargetFilesProtocol | _LoadTargetProtocol = engine
        if (
            endpoints
            and isinstance(raw_engine, _DiscoverTargetFilesProtocol)
            and not raw_engine._discover_target_files(target.framework)
        ):
            return
        if not isinstance(raw_engine, _LoadTargetProtocol):
            return
        target_refs: dict[str, ExtendedGhostRef] = raw_engine.load_target(target.framework)
        for sym, ref in target_refs.items():
            _register_ghost_ref(sym, ref, endpoints, item_map, ref_map)
    except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
        logging.getLogger(__name__).debug("Ignored exception in %s", __name__)


def _extract_ast_canonical_ops(py_path: str) -> list[AttributeValue]:
    """Extract CANONICAL_*_OPS list items from a Python framework AST file.

    Args:
        py_path (str): Path to the Python framework specification file.

    Returns:
        list[AttributeValue]: Extracted canonical operation dictionaries.
    """
    import ast

    with open(py_path, encoding="utf-8") as f:
        tree: ast.Module = ast.parse(f.read(), filename=py_path)
    collected: list[AttributeValue] = []
    for node in tree.body:
        val_node = node.value if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)) else None
        list_node = val_node.args[0] if isinstance(val_node, ast.Call) and val_node.args else val_node
        unparsed = ast.unparse(node) if isinstance(list_node, ast.List) else ""
        if isinstance(list_node, ast.List) and ("CANONICAL_" in unparsed or "_DEFS" in unparsed):
            from ml_switcheroo_compiler.core.errors import require_instance

            raw_ops = require_instance(
                ast.literal_eval(list_node), list, "backends.snapshot_grounding", "canonical_defs_list"
            )
            collected.extend(
                {
                    "name": it[0],
                    "api_path": it[1],
                    "kind": it[2],
                    "params": [{"name": p[0], "kind": p[1], "default": p[2]} for p in it[-2]],
                    "docstring": it[-1],
                }
                if isinstance(it, tuple)
                else it
                for it in raw_ops
            )
    return collected


def _populate_from_framework_ast(
    frameworks_dir: str,
    target: BackendSnapshotTargetModel | None,
    endpoints: set[str],
    item_map: dict[str, dict[str, AttributeValue]],
    ref_map: dict[str, ExtendedGhostRef],
) -> None:
    """Populate endpoints and ghost refs by statically parsing framework AST definitions.

    Args:
        frameworks_dir (str): Directory containing framework specification files.
        target (BackendSnapshotTargetModel | None): Backend snapshot target model.
        endpoints (set[str]): Destination set to populate with valid endpoint strings.
        item_map (dict[str, dict[str, AttributeValue]]): Destination map from endpoint to raw item dict.
        ref_map (dict[str, ExtendedGhostRef]): Destination map from endpoint to hydrated ghost ref.
    """
    if target is None or not os.path.isdir(frameworks_dir):
        return
    fw_name: str = target.framework.lower().replace("-", "_")
    cand_files: list[str] = [f"{fw_name}.py", f"{fw_name}_spec.py"]
    for root in target.canonical_roots:
        r_clean = root.lower().replace("-", "_").split(".")[0]
        if f"{r_clean}.py" not in cand_files:
            cand_files.append(f"{r_clean}.py")
    for cand_file in cand_files:
        py_path: str = os.path.join(frameworks_dir, cand_file)
        if os.path.isfile(py_path):
            raw_ops = _extract_ast_canonical_ops(py_path)
            if raw_ops:
                _populate_from_snapshot_data(raw_ops, endpoints, item_map, ref_map)


def _populate_from_snapshot_data(
    snapshot_data: dict[str, AttributeValue] | Sequence[AttributeValue],
    endpoints: set[str],
    item_map: dict[str, dict[str, AttributeValue]],
    ref_map: dict[str, ExtendedGhostRef],
) -> None:
    """Extract endpoints and hydrate ghost refs from parsed snapshot JSON data.

    Args:
        snapshot_data (dict[str, AttributeValue] | Sequence[AttributeValue]): Parsed snapshot JSON structure.
        endpoints (set[str]): Destination set to populate with valid endpoint strings.
        item_map (dict[str, dict[str, AttributeValue]]): Destination map from endpoint to raw item dict.
        ref_map (dict[str, ExtendedGhostRef]): Destination map from endpoint to hydrated ghost ref.
    """
    if isinstance(snapshot_data, dict):
        _extract_category_endpoints(snapshot_data.get("categories"), endpoints, item_map)
    elif isinstance(snapshot_data, (list, tuple)):
        for item in snapshot_data:
            if isinstance(item, dict):
                _extract_item_endpoints(item, endpoints, item_map)

    for sym, it in list(item_map.items()):
        if sym not in ref_map:
            hydrated: ExtendedGhostRef | None = _hydrate_ghost_ref(it)
            if hydrated is not None:
                ref_map[sym] = hydrated


def _index_method_ghost_refs(
    ref_map: dict[str, ExtendedGhostRef],
) -> dict[str, list[ExtendedGhostRef]]:
    """Index ``kind == 'method'`` ghost references by unqualified short method name.

    Args:
        ref_map (dict[str, ExtendedGhostRef]): Map of endpoint keys to hydrated ghost refs.

    Returns:
        dict[str, list[ExtendedGhostRef]]: Mapping from short method name to distinct method ghost refs.
    """
    by_name: dict[str, list[ExtendedGhostRef]] = {}
    seen_paths: set[str] = set()
    for ref in ref_map.values():
        if ref.kind == "method" and ref.api_path not in seen_paths:
            seen_paths.add(ref.api_path)
            by_name.setdefault(ref.name, []).append(ref)
    return by_name


def _param_to_dict(p: OpValue | AttributeValue) -> dict[str, AttributeValue]:
    """Convert a parameter model or mapping into a dictionary specification.

    Args:
        p (OpValue | AttributeValue): Parameter model or dictionary.

    Returns:
        dict[str, AttributeValue]: Parameter spec dictionary.
    """
    if isinstance(p, _ModelDumpProtocol):
        dumped = p.model_dump()
        if isinstance(dumped, dict):
            return dumped
    if isinstance(p, dict):
        return p
    return {}


def _signatures_from_ghost_ref(ref: ExtendedGhostRef) -> list[list[dict[str, AttributeValue]]]:
    """Extract parameter signatures and overloads from an ExtendedGhostRef.

    Args:
        ref (ExtendedGhostRef): Populated ExtendedGhostRef model.

    Returns:
        list[list[dict[str, AttributeValue]]]: Extracted distinct signature parameter lists.
    """
    signatures: list[list[dict[str, AttributeValue]]] = []
    if ref.params:
        primary_sig: list[dict[str, AttributeValue]] = [_param_to_dict(p) for p in ref.params]
        signatures.extend(_split_signature_params(primary_sig))

    if ref.overloads:
        for ov in ref.overloads:
            raw_ov: OpValue | AttributeValue | _OverloadParamsProtocol = ov
            ov_params: AttributeValue = (
                raw_ov.params
                if isinstance(raw_ov, _OverloadParamsProtocol)
                else (ov.get("params") if isinstance(ov, dict) else None)
            )
            if isinstance(ov_params, (list, tuple)) and ov_params:
                ov_sig: list[dict[str, AttributeValue]] = [_param_to_dict(p) for p in ov_params]
                signatures.extend(_split_signature_params(ov_sig))
    return signatures


def _signatures_from_item(item: dict[str, AttributeValue]) -> list[list[dict[str, AttributeValue]]]:
    """Extract fallback parameter signatures from a raw item dictionary.

    Args:
        item (dict[str, AttributeValue]): Raw snapshot metadata item.

    Returns:
        list[list[dict[str, AttributeValue]]]: Fallback signature parameter lists.
    """
    fallback_signatures: list[list[dict[str, AttributeValue]]] = []
    params_obj: AttributeValue = item.get("params")
    if isinstance(params_obj, (list, tuple)) and params_obj:
        fallback_signatures.extend(_split_signature_params(params_obj))

    overloads_obj: AttributeValue = item.get("overloads")
    if isinstance(overloads_obj, (list, tuple)):
        for ov in overloads_obj:
            if isinstance(ov, dict) and isinstance(ov.get("params"), (list, tuple)) and ov["params"]:
                fallback_signatures.extend(_split_signature_params(ov["params"]))
    return fallback_signatures


class SnapshotGroundingEngine:
    """Grounding engine providing deterministic static verification against framework snapshots."""

    def __init__(
        self,
        snapshot_dir: str | None = None,
        config: BackendSnapshotTargetsConfig | None = None,
        fail_on_missing: bool = True,
    ) -> None:
        """Initialize the SnapshotGroundingEngine.

        Args:
            snapshot_dir (str | None): Path to snapshot directory. Defaults to standard repository location.
            config (BackendSnapshotTargetsConfig | None): Optional loaded targets configuration.
            fail_on_missing (bool): Whether to fail on missing directories.
        """
        if config is None:
            config = load_backend_snapshot_targets()
        self.config: BackendSnapshotTargetsConfig = config
        is_repo_root = (
            snapshot_dir is not None
            and os.path.basename(os.path.normpath(snapshot_dir)) == "ml-ecosystem-snapshots"
            and (
                not os.path.isdir(snapshot_dir)
                or not any(f.endswith((".json", ".json.gz")) for f in os.listdir(snapshot_dir))
            )
        )
        eff_dir = None if is_repo_root else snapshot_dir
        self._is_default_snapshot_dir: bool = eff_dir is None
        self.snapshot_dir: str = os.path.abspath(eff_dir) if eff_dir is not None else _resolve_default_snapshot_dir()

        self._fail_on_missing = fail_on_missing
        self._endpoint_cache: dict[str, set[str]] = {}
        self._endpoint_item_cache: dict[str, dict[str, dict[str, AttributeValue]]] = {}
        self._ghost_ref_cache: dict[str, dict[str, ExtendedGhostRef]] = {}
        self._method_ref_cache: dict[str, dict[str, list[ExtendedGhostRef]]] = {}
        self._raw_snapshots: dict[str, dict[str, AttributeValue] | list[AttributeValue]] = {}
        sibling_fw_dir: str = os.path.abspath(os.path.join(os.path.dirname(self.snapshot_dir), "frameworks"))
        repo_fw_dir: str = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "..",
                "..",
                "ml-ecosystem-snapshots",
                "src",
                "ml_ecosystem_snapshots",
                "frameworks",
            )
        )
        self.frameworks_dir: str = (
            repo_fw_dir
            if (self._is_default_snapshot_dir and not os.path.isdir(sibling_fw_dir) and os.path.isdir(repo_fw_dir))
            else sibling_fw_dir
        )

        self._grounding_engine: AttributeValue | None = None

    def _find_snapshot_in_dir(self, sdir: str, prefix: str, suffix: str) -> str | None:
        """Find the latest matching snapshot file in a directory (.json or .json.gz).

        Args:
            sdir (str): Path to candidate directory.
            prefix (str): File prefix to match.
            suffix (str): File suffix to match.

        Returns:
            str | None: Absolute path to the latest matching snapshot file, or None.
        """
        if not os.path.exists(sdir) or not os.path.isdir(sdir):
            return None
        all_candidates: list[str] = [
            f for f in os.listdir(sdir) if f.startswith(prefix) and (f.endswith(suffix) or f.endswith(f"{suffix}.gz"))
        ]
        if not all_candidates:
            return None
        versioned: list[str] = sorted([f for f in all_candidates if "unknown" not in f])
        selected: str = versioned[-1] if versioned else sorted(all_candidates)[-1]
        return os.path.join(sdir, selected)

    def get_snapshot_path(self, backend_name: str) -> str | None:
        """Locate the latest static JSON snapshot file for a specified backend.

        Args:
            backend_name (str): Identifier of the target backend.

        Returns:
            str | None: Absolute file path to the snapshot JSON, or None if not found.
        """
        target: BackendSnapshotTargetModel | None = self.config.targets.get(backend_name)
        if target is None or target.status == "missing_upstream":
            return None

        prefix: str = target.snapshot_glob.split("*")[0]
        suffix: str = target.snapshot_glob.split("*")[-1]

        dirs_to_check: list[str] = [self.snapshot_dir]
        if self._is_default_snapshot_dir:
            candidate_dirs: list[str] = [
                os.path.abspath(
                    os.path.join(
                        os.path.dirname(__file__),
                        "..",
                        "..",
                        "..",
                        "..",
                        "ml-ecosystem-snapshots",
                        "src",
                        "ml_ecosystem_snapshots",
                        "snapshots",
                    )
                ),
                os.path.expanduser(os.path.join("~", ".cache", "ml_ecosystem_snapshots", "snapshots")),
                os.path.expanduser(os.path.join("~", ".cache", "ml_ecosystem_snapshots")),
                os.path.expanduser(os.path.join("~", ".cache", "ml_switcheroo_compiler", "snapshots")),
            ]
            for cd in candidate_dirs:
                if cd not in dirs_to_check and os.path.exists(cd):
                    dirs_to_check.append(cd)

        for sdir in dirs_to_check:
            cand: str | None = self._find_snapshot_in_dir(sdir, prefix, suffix)
            if cand is not None and _is_snapshot_file_complete(cand, backend_name):
                return cand

        if target.framework_file and os.path.exists(self.frameworks_dir):
            candidate: str = os.path.join(self.frameworks_dir, target.framework_file)
            if os.path.exists(candidate):
                return candidate

        return None

    def load_snapshot(self, backend_name: str) -> dict[str, AttributeValue] | list[AttributeValue]:
        """Load and cache the raw JSON snapshot dictionary for a backend.

        Args:
            backend_name (str): Identifier of the target backend.

        Returns:
            dict[str, AttributeValue] | list[AttributeValue]: Parsed snapshot JSON structure.

        Raises:
            FileNotFoundError: If no snapshot file matches the configured glob.
        """
        if backend_name in self._raw_snapshots:
            return self._raw_snapshots[backend_name]

        path: str | None = self.get_snapshot_path(backend_name)
        if path is None:
            if not self._fail_on_missing:
                return {}
            raise FileNotFoundError(f"No snapshot JSON file found for backend '{backend_name}' in {self.snapshot_dir}")

        if path.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as gf:
                data: dict[str, AttributeValue] | list[AttributeValue] = json.load(gf)
        else:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)

        self._raw_snapshots[backend_name] = data
        return data

    def get_valid_endpoints(self, backend_name: str) -> set[str]:
        """Extract and cache all declared API endpoints from a backend snapshot.

        Args:
            backend_name (str): Identifier of the target backend.

        Returns:
            set[str]: Set of all canonical API paths, short names, and aliases in snapshot.
        """
        if backend_name in self._endpoint_cache:
            return self._endpoint_cache[backend_name]

        endpoints: set[str] = set()
        item_map: dict[str, dict[str, AttributeValue]] = {}
        ref_map: dict[str, ExtendedGhostRef] = {}
        target: BackendSnapshotTargetModel | None = self.config.targets.get(backend_name)

        try:
            snapshot_data: dict[str, AttributeValue] | list[AttributeValue] = self.load_snapshot(backend_name)
            _populate_from_snapshot_data(snapshot_data, endpoints, item_map, ref_map)
        except FileNotFoundError:
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

        _populate_from_grounding_engine(self._grounding_engine, target, endpoints, item_map, ref_map)
        if not endpoints:
            _populate_from_framework_ast(self.frameworks_dir, target, endpoints, item_map, ref_map)
        _extract_stub_endpoints(backend_name, endpoints)

        self._endpoint_cache[backend_name] = endpoints
        self._endpoint_item_cache[backend_name] = item_map
        self._ghost_ref_cache[backend_name] = ref_map
        self._method_ref_cache[backend_name] = _index_method_ghost_refs(ref_map)
        return endpoints

    def _candidate_endpoint_keys(
        self,
        target: BackendSnapshotTargetModel,
        endpoint: str,
    ) -> list[str]:
        """Build ordered lookup keys for ``endpoint`` prioritizing fully-qualified framework paths.

        Args:
            target (BackendSnapshotTargetModel): Configured snapshot target metadata.
            endpoint (str): Fully qualified or short API path.

        Returns:
            list[str]: Ordered candidate keys to probe against snapshot maps.
        """
        candidates: list[str] = [endpoint]
        for root in target.canonical_roots:
            if endpoint.startswith(f"{root}."):
                suffix: str = endpoint[len(root) + 1 :]
                candidates.extend(
                    [
                        f"{target.framework}.{suffix}",
                        *(f"{alt_root}.{suffix}" for alt_root in target.canonical_roots),
                        suffix,
                        suffix.split(".")[-1],
                    ]
                )
        return candidates

    def get_endpoint_ghost_ref(self, backend_name: str, endpoint: str) -> ExtendedGhostRef | None:
        """Retrieve the canonical ExtendedGhostRef for an endpoint.

        Args:
            backend_name (str): Target backend identifier.
            endpoint (str): Fully qualified or short API path.

        Returns:
            ExtendedGhostRef | None: Populated ExtendedGhostRef model or None.
        """
        target: BackendSnapshotTargetModel | None = self.config.targets.get(backend_name)
        if target is None:
            return None

        self.get_valid_endpoints(backend_name)
        ref_map: dict[str, ExtendedGhostRef] = self._ghost_ref_cache.get(backend_name, {})

        for cand in self._candidate_endpoint_keys(target, endpoint):
            if cand in ref_map:
                return ref_map[cand]

        return None

    def get_endpoint_item(self, backend_name: str, endpoint: str) -> dict[str, AttributeValue] | None:
        """Retrieve the raw snapshot metadata item dictionary for an endpoint.

        Args:
            backend_name (str): Target backend identifier.
            endpoint (str): Fully qualified or short API path.

        Returns:
            dict[str, AttributeValue] | None: Snapshot entity dictionary or None if not found.
        """
        target: BackendSnapshotTargetModel | None = self.config.targets.get(backend_name)
        if target is None:
            return None

        self.get_valid_endpoints(backend_name)
        item_map: dict[str, dict[str, AttributeValue]] = self._endpoint_item_cache.get(backend_name, {})

        for cand in self._candidate_endpoint_keys(target, endpoint):
            if cand in item_map:
                return item_map[cand]

        return None

    def get_endpoint_signatures(self, backend_name: str, endpoint: str) -> list[list[dict[str, AttributeValue]]]:
        """Retrieve all declared parameter signatures (base and overloads) for an endpoint.

        Args:
            backend_name (str): Target backend identifier.
            endpoint (str): Fully qualified or short API path.

        Returns:
            list[list[dict[str, AttributeValue]]]: List of parameter signatures.
        """
        ref: ExtendedGhostRef | None = self.get_endpoint_ghost_ref(backend_name, endpoint)
        if ref is not None:
            signatures: list[list[dict[str, AttributeValue]]] = _signatures_from_ghost_ref(ref)
            if "." not in endpoint:
                for mref in self._method_ref_cache.get(backend_name, {}).get(endpoint, ()):
                    if mref.api_path != ref.api_path:
                        signatures.extend(_signatures_from_ghost_ref(mref))
            if signatures:
                return signatures

        item: dict[str, AttributeValue] | None = self.get_endpoint_item(backend_name, endpoint)
        if item is None:
            return []
        return _signatures_from_item(item)

    def get_endpoint_parameters(self, backend_name: str, endpoint: str) -> list[dict[str, AttributeValue]] | None:
        """Retrieve list of declared parameter specifications for an endpoint.

        Args:
            backend_name (str): Target backend identifier.
            endpoint (str): Fully qualified or short API path.

        Returns:
            list[dict[str, AttributeValue]] | None: List of parameter spec dictionaries, or None if endpoint not found.
        """
        item: dict[str, AttributeValue] | None = self.get_endpoint_item(backend_name, endpoint)
        if item is None:
            return None
        signatures: list[list[dict[str, AttributeValue]]] = self.get_endpoint_signatures(backend_name, endpoint)
        if not signatures:
            params_obj: AttributeValue = item.get("params")
            if params_obj is None and item.get("overloads") is None:
                return None
            return []
        seen_names: set[str] = set()
        res: list[dict[str, AttributeValue]] = []
        for sig in signatures:
            for p in sig:
                p_name: str = str(p.get("name") or "")
                if p_name and p_name not in seen_names:
                    seen_names.add(p_name)
                    res.append(p)
                elif not p_name:
                    res.append(p)
        return res

    def get_endpoint_return_type(self, backend_name: str, endpoint: str) -> str | None:
        """Retrieve declared return type annotation string for an endpoint.

        Args:
            backend_name (str): Target backend identifier.
            endpoint (str): Fully qualified or short API path.

        Returns:
            str | None: Return type annotation string, or None if not found or unannotated.
        """
        item: dict[str, AttributeValue] | None = self.get_endpoint_item(backend_name, endpoint)
        if item is None:
            return None
        ret_type: AttributeValue = item.get("returns_type")
        if isinstance(ret_type, str) and ret_type:
            return ret_type
        return None

    def is_endpoint_valid(self, backend_name: str, endpoint: str) -> bool:
        """Verify whether an API endpoint exists in the static framework snapshot.

        Args:
            backend_name (str): Target backend name.
            endpoint (str): Fully qualified or short API path (e.g. 'torch.add', 'jax.numpy.sin').

        Returns:
            bool: True if the endpoint is validated against the static snapshot, False otherwise.
        """
        target: BackendSnapshotTargetModel | None = self.config.targets.get(backend_name)
        if target is None:
            return False

        valid_set: set[str] = self.get_valid_endpoints(backend_name)
        if not valid_set:
            return False

        if endpoint in valid_set:
            return True

        for root in target.canonical_roots:
            if endpoint.startswith(f"{root}."):
                suffix: str = endpoint[len(root) + 1 :]
                candidates: tuple[str, ...] = (
                    suffix,
                    f"{target.framework}.{suffix}",
                    *(f"{alt_root}.{suffix}" for alt_root in target.canonical_roots),
                    suffix.split(".")[-1],
                )
                if any(cand in valid_set for cand in candidates):
                    return True

        return False

    def suggest_closest_endpoint(self, backend_name: str, candidate: str, max_distance: int = 4) -> str | None:
        """Suggest the closest valid endpoint for a typo candidate using Levenshtein distance.

        Args:
            backend_name (str): Identifier of the target backend.
            candidate (str): Mistyped endpoint candidate name.
            max_distance (int): Maximum allowable Levenshtein distance. Defaults to 4.

        Returns:
            str | None: Best matching valid endpoint, or None if no close match is found.
        """
        target: BackendSnapshotTargetModel | None = self.config.targets.get(backend_name)
        if target is not None and self._grounding_engine is not None:
            try:
                raw_ge: OpValue | AttributeValue | _SuggestClosestSymbolProtocol = self._grounding_engine
                if isinstance(raw_ge, _SuggestClosestSymbolProtocol):
                    suggested: str | None = raw_ge.suggest_closest_symbol(
                        target.framework, candidate, max_distance=max_distance
                    )
                    if suggested:
                        return suggested
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

        valid: set[str] = self.get_valid_endpoints(backend_name)
        if not valid:
            return None
        candidate_lower: str = candidate.lower()
        best_match: str | None = None
        min_dist: int = max_distance + 1
        for endpoint in sorted(valid):
            dist: int = compute_levenshtein(candidate_lower, endpoint.lower())
            if dist < min_dist:
                min_dist = dist
                best_match = endpoint
        return best_match

    def validate_parameter_contract(
        self,
        backend_name: str,
        endpoint: str,
        positional_args_count: int,
        keyword_arg_names: list[str],
        raise_on_error: bool = False,
    ) -> list[str]:
        """Validate parameter positions, kinds, defaults, and keywords against static snapshot schema.

        Args:
            backend_name (str): Target backend framework identifier.
            endpoint (str): Fully qualified or short API endpoint string.
            positional_args_count (int): Number of positional arguments provided in call.
            keyword_arg_names (list[str]): List of keyword argument names provided in call.
            raise_on_error (bool): If True, raises GroundingValidationError when violations occur.

        Returns:
            list[str]: List of validation error messages, or empty list if valid.

        Raises:
            GroundingValidationError: If raise_on_error is True and parameter validation fails.
        """
        signatures: list[list[dict[str, AttributeValue]]] = self.get_endpoint_signatures(backend_name, endpoint)
        if not signatures:
            params: list[dict[str, AttributeValue]] | None = self.get_endpoint_parameters(backend_name, endpoint)
            if not params:
                return []
            signatures = [params]

        all_sig_errors: list[list[str]] = []
        kw_set: set[str] = set(keyword_arg_names)
        all_params: list[dict[str, AttributeValue]] = self.get_endpoint_parameters(backend_name, endpoint) or []
        endpoint_allowed_kwargs: set[str] = {
            str(p.get("name")) for p in all_params if p.get("kind") in ("POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY")
        }

        for sig in signatures:
            sig_errors: list[str] = []
            has_var_kw: bool = any(p.get("kind") == "VAR_KEYWORD" for p in sig)
            allowed_kwargs: set[str] = {
                str(p.get("name")) for p in sig if p.get("kind") in ("POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY")
            }
            pos_only_kwargs: set[str] = {str(p.get("name")) for p in sig if p.get("kind") == "POSITIONAL_ONLY"}

            sig_errors.extend(
                _validate_keyword_args(
                    keyword_arg_names,
                    allowed_kwargs,
                    pos_only_kwargs,
                    has_var_kw,
                    backend_name,
                    endpoint,
                    endpoint_allowed_kwargs=endpoint_allowed_kwargs,
                )
            )

            has_var_pos: bool = any(p.get("kind") == "VAR_POSITIONAL" for p in sig)
            pos_params: list[dict[str, AttributeValue]] = [
                p for p in sig if p.get("kind") in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")
            ]
            max_pos: int = len(pos_params)

            if not has_var_pos and positional_args_count > max_pos:
                sig_errors.append(
                    f"Too many positional arguments ({positional_args_count} > {max_pos}) for endpoint "
                    f"'{endpoint}' in backend '{backend_name}'"
                )

            min_required: int = 0
            for p in pos_params:
                p_name: str = str(p.get("name") or "")
                is_mandatory: bool = bool(p.get("is_mandatory", True))
                default_val: AttributeValue = p.get("default")
                if is_mandatory and default_val is None and p_name not in kw_set:
                    min_required += 1

            if positional_args_count < min_required:
                sig_errors.append(
                    f"Missing required arguments (expected at least {min_required}, got {positional_args_count}) "
                    f"for endpoint '{endpoint}' in backend '{backend_name}'"
                )

            if not sig_errors:
                return []
            all_sig_errors.append(sig_errors)

        chosen_errors: list[str] = min(all_sig_errors, key=len) if all_sig_errors else []

        if chosen_errors and raise_on_error:
            raise GroundingValidationError("; ".join(chosen_errors))

        return chosen_errors

    def resolve_backend_name(self, target_or_backend: str) -> str | None:
        """Resolve a compiler backend key or framework identifier to a configured backend name.

        Args:
            target_or_backend (str): Backend key (e.g. ``"pytorch"``) or framework name (e.g. ``"torch"``).

        Returns:
            str | None: Canonical configured backend identifier, or ``None`` if unrecognized.
        """
        if target_or_backend in self.config.targets:
            return target_or_backend
        for backend_key, target_cfg in self.config.targets.items():
            if target_cfg.framework == target_or_backend or target_or_backend in target_cfg.canonical_roots:
                return backend_key
        return None

    def get_symbol(self, target: str, symbol: str) -> ExtendedGhostRef | None:
        """Look up a hydrated ``ExtendedGhostRef`` by framework/backend ``target`` (Tier-1 protocol).

        Args:
            target (str): Backend name or target framework identifier.
            symbol (str): Candidate API symbol path.

        Returns:
            ExtendedGhostRef | None: Hydrated ``ExtendedGhostRef`` when grounded, else ``None``.
        """
        resolved = self.resolve_backend_name(target)
        if resolved is None:
            return None
        return self.get_endpoint_ghost_ref(resolved, symbol)

    def suggest_closest_symbol(self, target: str, symbol: str, max_distance: int = 3) -> str | None:
        """Suggest closest valid symbol for ``target`` using Levenshtein distance (Tier-1 protocol).

        Args:
            target (str): Backend name or target framework identifier.
            symbol (str): Mistyped symbol candidate.
            max_distance (int): Maximum Levenshtein distance threshold.

        Returns:
            str | None: Closest valid endpoint or ``None``.
        """
        resolved = self.resolve_backend_name(target)
        if resolved is None:
            return None
        return self.suggest_closest_endpoint(resolved, symbol, max_distance=max_distance)

    def load_snapshot_result(
        self,
        backend_name: str,
    ) -> Result[FileNotFoundError, dict[str, AttributeValue] | list[AttributeValue]]:
        """Load a backend snapshot into an explicit ``Ok`` / ``Err`` ``Result``.

        Args:
            backend_name (str): Identifier of the target backend.

        Returns:
            Result[FileNotFoundError, dict[str, AttributeValue] | list[AttributeValue]]:
                ``Ok`` parsed snapshot data or ``Err(FileNotFoundError)``.
        """
        try:
            return Ok(self.load_snapshot(backend_name))
        except FileNotFoundError as exc:
            return Err(exc)

    def validate_parameter_contract_checked(
        self,
        backend_name: str,
        endpoint: str,
        positional_args_count: int,
        keyword_arg_names: Sequence[str],
    ) -> Validation[NonEmpty[str], None]:
        """Validate parameter contracts as an applicative ``Validation[NonEmpty[str], None]``.

        Args:
            backend_name (str): Target backend framework identifier.
            endpoint (str): Fully qualified or short API endpoint string.
            positional_args_count (int): Number of positional arguments supplied.
            keyword_arg_names (Sequence[str]): Keyword argument names supplied.

        Returns:
            Validation[NonEmpty[str], None]: ``Valid(None)`` when valid, else ``Invalid`` non-empty error batch.
        """
        errs = self.validate_parameter_contract(
            backend_name,
            endpoint,
            positional_args_count,
            list(keyword_arg_names),
            raise_on_error=False,
        )
        if errs:
            return Invalid(NonEmpty(head=errs[0], tail=tuple(errs[1:])))
        return Valid(None)

    def prove_graph_grounded(
        self,
        graph: LogicalGraph,
    ) -> Validation[NonEmpty[GroundingDiagnostic | ValidationError], ProvenGraph[GroundedPhase]]:
        """Audit ``graph`` against ``self.snapshot_dir`` and mint ``ProvenGraph[GroundedPhase]``.

        Args:
            graph (LogicalGraph): Candidate computation graph to ground.

        Returns:
            Validation[NonEmpty[GroundingDiagnostic | ValidationError], ProvenGraph[GroundedPhase]]:
                ``Valid`` proven grounded graph or ``Invalid`` non-empty grounding diagnostic batch.
        """
        snap_arg: str | None = self.snapshot_dir if os.path.isdir(self.snapshot_dir) else None
        return prove_grounded(graph, snapshots_path=snap_arg)

    def validate_endpoints_batch_checked(
        self,
        backend_name: str,
        endpoints: Sequence[str],
    ) -> Validation[NonEmpty[str], tuple[str, ...]]:
        """Applicatively validate a batch of API endpoints, accumulating all errors and Levenshtein hints.

        Args:
            backend_name (str): Target backend name.
            endpoints (Sequence[str]): Candidate API endpoint strings to verify against snapshots.

        Returns:
            Validation[NonEmpty[str], tuple[str, ...]]: ``Valid(tuple(endpoints))`` or ``Invalid`` non-empty errors.
        """

        def _check_one(ep: str) -> Validation[NonEmpty[str], str]:
            """Validate a single endpoint ``ep`` and attach Levenshtein suggestion on failure.

            Args:
                ep (str): Single endpoint path string.

            Returns:
                Validation[NonEmpty[str], str]: ``Valid(ep)`` or ``Invalid(NonEmpty[str])`` diagnostic.
            """
            if self.is_endpoint_valid(backend_name, ep):
                return Valid(ep)
            suggestion = self.suggest_closest_endpoint(backend_name, ep)
            if suggestion is not None:
                return invalid_one(f"{backend_name}: invalid endpoint {ep!r} (did you mean {suggestion!r}?)")
            return invalid_one(f"{backend_name}: invalid endpoint {ep!r}")

        return traverse_validation_ne(endpoints, _check_one)

    def validate_endpoints_batch_domain(
        self,
        backend_name: str,
        endpoints: Sequence[str],
    ) -> Validation[NonEmpty[CompilerDomainError], tuple[str, ...]]:
        """Applicatively validate endpoints into ``Validation[NonEmpty[CompilerDomainError], tuple[str, ...]]``.

        Args:
            backend_name (str): Target backend name.
            endpoints (Sequence[str]): Candidate API endpoint strings to verify against snapshots.

        Returns:
            Validation[NonEmpty[CompilerDomainError], tuple[str, ...]]:
                ``Valid(tuple(endpoints))`` or ``Invalid`` accumulating ``BackendCapabilityFault`` witnesses.
        """

        def _check_domain(ep: str) -> Validation[NonEmpty[CompilerDomainError], str]:
            """Validate one endpoint ``ep`` into a ``CompilerDomainError`` witness.

            Args:
                ep (str): Candidate endpoint path.

            Returns:
                Validation[NonEmpty[CompilerDomainError], str]: ``Valid(ep)`` or ``Invalid`` fault.
            """
            if self.is_endpoint_valid(backend_name, ep):
                return Valid(ep)
            suggestion = self.suggest_closest_endpoint(backend_name, ep)
            hint = f" (did you mean {suggestion!r}?)" if suggestion is not None else ""
            fault: CompilerDomainError = BackendCapabilityFault(
                backend=backend_name,
                missing_capability=CapabilityKind.CORE_EAGER,
                op_type=_opt_op_name(ep),
                reason=f"{backend_name}: invalid snapshot endpoint {ep!r}{hint}",
            )
            return invalid_one(fault)

        return traverse_validation_ne(endpoints, _check_domain)

    def upgrade_to_fully_verified_grounded(
        self,
        proven: ProvenGraph[AcyclicSchemaShardingPhase],
    ) -> Validation[NonEmpty[CompilerDomainError], ProvenGraph[FullyVerifiedPhase]]:
        """Upgrade ``ProvenGraph[AcyclicSchemaShardingPhase]`` to ``ProvenGraph[FullyVerifiedPhase]``.

        Args:
            proven (ProvenGraph[AcyclicSchemaShardingPhase]): Graph already proven acyclic, schema-valid, and sharded.

        Returns:
            Validation[NonEmpty[CompilerDomainError], ProvenGraph[FullyVerifiedPhase]]:
                ``Valid`` cumulative ``FullyVerifiedPhase`` witness or ``Invalid`` ``CompilerDomainError`` batch.
        """
        snap_arg: str | None = self.snapshot_dir if os.path.isdir(self.snapshot_dir) else None
        upgraded = upgrade_to_fully_verified(proven, snapshots_path=snap_arg)
        if isinstance(upgraded, Valid):
            return upgraded
        fault: CompilerDomainError = IrUpstreamFault(GroundingAuditBatchError(diagnostics=upgraded.errors))
        return invalid_one(fault)


def validate_endpoints_batch_checked(
    backend_name: str,
    endpoints: Sequence[str],
    *,
    engine: SnapshotGroundingEngine | None = None,
) -> Validation[NonEmpty[str], tuple[str, ...]]:
    """Applicatively validate a batch of API endpoints using ``engine`` or a default ``SnapshotGroundingEngine``.

    Args:
        backend_name (str): Target backend name.
        endpoints (Sequence[str]): Candidate API endpoint strings to verify against snapshots.
        engine (SnapshotGroundingEngine | None): Optional pre-configured grounding engine instance.

    Returns:
        Validation[NonEmpty[str], tuple[str, ...]]: ``Valid(tuple(endpoints))`` or ``Invalid`` non-empty errors.
    """
    active_engine = engine if engine is not None else SnapshotGroundingEngine()
    return active_engine.validate_endpoints_batch_checked(backend_name, endpoints)
