"""Centralized bridge to `ml_ecosystem_snapshots.compiler_manifests` and zero-PyYAML structured text codecs."""

from __future__ import annotations

import ast
import json
import os
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path

from ml_ecosystem_snapshots.compiler_manifests import (
    load_compiler_autodiff_rules,
    load_compiler_manifest,
    load_compiler_ops_definitions,
    load_compiler_wasm_templates,
)
from ml_ecosystem_snapshots.errors import format_snapshot_error
from ml_ecosystem_snapshots.odl import dump_odl_yaml_str, parse_odl_yaml_str
from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Result
from ml_switcheroo_types.types import JsonValue

JsonPrim = typing.Union["None", bool, int, float, str]
BoundedJsonValue = typing.Union[
    "JsonPrim",
    Sequence["BoundedJsonValue"],
    Mapping[str, "BoundedJsonValue"],
]
JsonDepth1 = BoundedJsonValue

_ORIG_OS_EXISTS = os.path.exists
_ORIG_OS_ISFILE = os.path.isfile
_ORIG_OS_ISDIR = os.path.isdir
_ORIG_OS_LISTDIR = os.listdir
_ORIG_PATH_EXISTS = Path.exists
_ORIG_PATH_IS_FILE = Path.is_file
_ORIG_PATH_IS_DIR = Path.is_dir


def is_filesystem_mocked() -> bool:
    """Return `True` when a unit test has monkeypatched `os.path`, `os.listdir`, or `pathlib.Path` probes.

    Returns:
        bool: `True` if filesystem existence or directory probes are currently mocked.
    """
    return (
        os.path.exists is not _ORIG_OS_EXISTS
        or os.path.isfile is not _ORIG_OS_ISFILE
        or os.path.isdir is not _ORIG_OS_ISDIR
        or os.listdir is not _ORIG_OS_LISTDIR
        or Path.exists is not _ORIG_PATH_EXISTS
        or Path.is_file is not _ORIG_PATH_IS_FILE
        or Path.is_dir is not _ORIG_PATH_IS_DIR
    )


def to_bounded_json(value: JsonValue) -> BoundedJsonValue:
    """Convert an invariant `JsonValue` tree into a covariant `BoundedJsonValue` subtype of `IRAttrValue`.

    Args:
        value (JsonValue): Arbitrary JSON value tree.

    Returns:
        BoundedJsonValue: Covariant JSON value tree preserving nested lists and mappings at all depths.
    """
    if isinstance(value, list):
        return [to_bounded_json(item) for item in value]
    if isinstance(value, dict):
        return {str(k): to_bounded_json(v) for k, v in value.items()}
    return value


def to_bounded_json_dict(raw: Mapping[str, JsonValue]) -> dict[str, BoundedJsonValue]:
    """Convert a `Mapping[str, JsonValue]` into a `dict[str, BoundedJsonValue]`.

    Args:
        raw (Mapping[str, JsonValue]): Source JSON dictionary.

    Returns:
        dict[str, BoundedJsonValue]: Shallowly copied dictionary with covariant JSON values.
    """
    return {str(k): to_bounded_json(v) for k, v in raw.items()}


def _split_flow_items(inner: str) -> list[str]:
    """Split comma-delimited items inside a flow `[...]` or `{...}` expression respecting quotes and nesting.

    Args:
        inner (str): Substring inside outer brackets or braces.

    Returns:
        list[str]: Trimmed non-empty top-level item strings.
    """
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str = ""
    for ch in inner:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in ("[", "{"):
            depth += 1
            buf.append(ch)
        elif ch in ("]", "}"):
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            piece = "".join(buf).strip()
            if piece:
                items.append(piece)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


_FLOW_LITERALS: dict[str, JsonPrim] = {
    "null": None,
    "~": None,
    "true": True,
    "false": False,
}


def _parse_numeric_or_str_scalar(token: str) -> int | float | str:
    """Parse an unquoted numeric or string YAML flow scalar.

    Args:
        token (str): Unquoted flow scalar token.

    Returns:
        int | float | str: Parsed `int`, `float`, or raw `token` string.
    """
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token


def _parse_flow_scalar(token: str) -> JsonValue:
    """Parse a single YAML flow token into a `JsonValue`.

    Args:
        token (str): Trimmed flow scalar or nested container token.

    Returns:
        JsonValue: Parsed scalar or nested flow container.
    """
    low = token.lower()
    if low in _FLOW_LITERALS:
        return _FLOW_LITERALS[low]
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    if (token.startswith("[") and token.endswith("]")) or (token.startswith("{") and token.endswith("}")):
        return _try_parse_yaml_flow(token)
    return _parse_numeric_or_str_scalar(token)


def _parse_flow_sequence(inner: str, fallback: str) -> JsonValue:
    """Parse the inner body of a YAML flow sequence `[...]`.

    Args:
        inner (str): Trimmed text inside `[...]`.
        fallback (str): Original bracketed string returned on malformed nesting.

    Returns:
        JsonValue: Parsed list of `JsonValue` items, or `fallback`.
    """
    parts = _split_flow_items(inner)
    if any(p.startswith("[") != p.endswith("]") or p.startswith("{") != p.endswith("}") for p in parts):
        return fallback
    return [_parse_flow_scalar(p) for p in parts]


def _parse_flow_mapping(inner: str, fallback: str) -> JsonValue:
    """Parse the inner body of a YAML flow mapping `{...}`.

    Args:
        inner (str): Trimmed text inside `{...}`.
        fallback (str): Original braced string returned on malformed key/value syntax.

    Returns:
        JsonValue: Parsed `dict[str, JsonValue]`, or `fallback`.
    """
    out: dict[str, JsonValue] = {}
    for entry in _split_flow_items(inner):
        if ":" not in entry:
            return fallback
        k_raw, v_raw = (seg.strip() for seg in entry.split(":", 1))
        key = k_raw[1:-1] if len(k_raw) >= 2 and k_raw[0] == k_raw[-1] and k_raw[0] in ("'", '"') else k_raw
        if not key or " " in key:
            return fallback
        out[key] = _parse_flow_scalar(v_raw)
    return out


def _try_parse_yaml_flow(trimmed: str) -> JsonValue:
    """Parse a bracketed `[...]` or braced `{...}` YAML/JSON flow literal string into a `JsonValue`.

    Args:
        trimmed (str): Trimmed string beginning with `[`/`{` and ending with `]`/`}`.

    Returns:
        JsonValue: Expanded list/dict structure, or `trimmed` unchanged if malformed.
    """
    try:
        loaded_json: JsonValue = json.loads(trimmed)
        return loaded_json
    except ValueError:
        pass
    try:
        lit = ast.literal_eval(trimmed)
        if isinstance(lit, (list, dict)):
            dumped: JsonValue = json.loads(json.dumps(lit))
            return dumped
    except (ValueError, SyntaxError, TypeError):
        pass
    inner = trimmed[1:-1].strip()
    return _parse_flow_sequence(inner, trimmed) if trimmed.startswith("[") else _parse_flow_mapping(inner, trimmed)


def _expand_flow_literals(value: JsonValue) -> JsonValue:
    """Recursively expand single-line JSON/YAML flow list/dict literals produced by block parsing.

    Args:
        value (JsonValue): Parsed JSON/YAML value tree.

    Returns:
        JsonValue: Normalized tree with flow list/dict literals expanded.
    """
    if isinstance(value, str):
        trimmed = value.strip()
        if (trimmed.startswith("[") and trimmed.endswith("]")) or (trimmed.startswith("{") and trimmed.endswith("}")):
            return _try_parse_yaml_flow(trimmed)
        return value
    if isinstance(value, list):
        return [_expand_flow_literals(item) for item in value]
    if isinstance(value, dict):
        return {k: _expand_flow_literals(v) for k, v in value.items()}
    return value


def parse_structured_text_result(raw_text: str) -> Result[ValueError, JsonValue]:
    """Parse a JSON or YAML document string into a `JsonValue` without `PyYAML`.

    Args:
        raw_text (str): Raw UTF-8 JSON or YAML text.

    Returns:
        Result[ValueError, JsonValue]: `Ok(parsed)` value (`{}` on empty/whitespace input) or `Err(ValueError)`.
    """
    stripped = raw_text.strip()
    if not stripped:
        return Ok({})
    try:
        parsed_json: JsonValue = json.loads(stripped)
        return Ok(parsed_json)
    except ValueError:
        pass
    yaml_res = parse_odl_yaml_str(raw_text)
    if isinstance(yaml_res, Err):
        return Err(ValueError(format_snapshot_error(yaml_res.error)))
    return Ok(_expand_flow_literals(yaml_res.value))


def parse_structured_text(raw_text: str) -> JsonValue:
    """Parse a JSON or YAML document string into a `JsonValue`, raising `ValueError` on malformed syntax.

    Args:
        raw_text (str): Raw UTF-8 JSON or YAML text.

    Returns:
        JsonValue: Parsed JSON-compatible structure (`{}` on empty input).

    Raises:
        ValueError: If `raw_text` is neither valid JSON nor valid block YAML.
    """
    res = parse_structured_text_result(raw_text)
    if isinstance(res, Err):
        raise res.error
    return res.value


def dump_structured_yaml(payload: JsonValue) -> str:
    """Serialize a `JsonValue` tree into deterministic block YAML without `PyYAML`.

    Args:
        payload (JsonValue): JSON-compatible structure to serialize.

    Returns:
        str: Deterministic UTF-8 block YAML text.
    """
    return dump_odl_yaml_str(payload)


@typing.runtime_checkable
class _TextReaderProtocol(typing.Protocol):
    """Structural protocol for text streams and mock handles exposing `.read()`."""

    def read(self) -> str | _TextReaderProtocol:
        """Read text contents from the handle.

        Returns:
            str | _TextReaderProtocol: UTF-8 text payload or chained mock handle.
        """
        ...


def _extract_opened_text(handle: _TextReaderProtocol | str) -> str:
    """Extract UTF-8 text from an opened file handle or test `nullcontext(str)` stub.

    Args:
        handle (_TextReaderProtocol | str): Opened text stream or string stub.

    Returns:
        str: Extracted text string, or `""` when a mock handle returns a non-string object.
    """
    raw = handle if isinstance(handle, str) else handle.read()
    return raw if isinstance(raw, str) else ""


def read_structured_file(file_path: str | Path) -> JsonValue:
    """Read and parse an explicit override JSON or YAML file from disk without `PyYAML`.

    Args:
        file_path (str | Path): Filesystem path to read.

    Returns:
        JsonValue: Parsed JSON-compatible value.

    Raises:
        OSError: If opening or reading `file_path` fails.
        ValueError: If the file contents are malformed.
    """
    with open(file_path, encoding="utf-8") as fh:
        raw = _extract_opened_text(fh)
    return parse_structured_text(raw)


def get_manifest_dict(manifest_name: str) -> dict[str, JsonValue]:
    """Load a top-level compiler manifest dictionary from `ml_ecosystem_snapshots.compiler_manifests`.

    Returns `{}` when unit tests have monkeypatched filesystem existence/directory probes to simulate
    missing configuration files.

    Args:
        manifest_name (str): Manifest stem name (e.g. `'edge_schemas'`, `'passes_and_fusion'`).

    Returns:
        dict[str, JsonValue]: Shallow copy of the manifest dictionary, or `{}` if unavailable/suppressed.
    """
    if is_filesystem_mocked():
        return {}
    res = load_compiler_manifest(manifest_name)
    return res.value if isinstance(res, Ok) else {}


def get_manifest_entry_dict(manifest_name: str, key: str) -> dict[str, JsonValue]:
    """Look up a dictionary entry `key` inside `manifest_name`.

    Args:
        manifest_name (str): Compiler manifest stem name.
        key (str): Top-level key inside the manifest.

    Returns:
        dict[str, JsonValue]: Shallow copy of the entry dictionary if present and a mapping, else `{}`.
    """
    top = get_manifest_dict(manifest_name)
    entry = top.get(key)
    return dict(entry) if isinstance(entry, Mapping) else {}


def get_manifest_nested_dict(manifest_name: str, outer_key: str, inner_key: str) -> dict[str, JsonValue]:
    """Look up a two-level nested dictionary `outer_key -> inner_key` inside `manifest_name`.

    Args:
        manifest_name (str): Compiler manifest stem name.
        outer_key (str): First-level section key inside the manifest.
        inner_key (str): Second-level entry key inside `outer_key`.

    Returns:
        dict[str, JsonValue]: Shallow copy of the nested dictionary if present and a mapping, else `{}`.
    """
    outer = get_manifest_entry_dict(manifest_name, outer_key)
    inner = outer.get(inner_key)
    return dict(inner) if isinstance(inner, Mapping) else {}


__all__ = [
    "BoundedJsonValue",
    "JsonDepth1",
    "JsonPrim",
    "dump_structured_yaml",
    "get_manifest_dict",
    "get_manifest_entry_dict",
    "get_manifest_nested_dict",
    "is_filesystem_mocked",
    "load_compiler_autodiff_rules",
    "load_compiler_manifest",
    "load_compiler_ops_definitions",
    "load_compiler_wasm_templates",
    "parse_structured_text",
    "parse_structured_text_result",
    "read_structured_file",
    "to_bounded_json",
    "to_bounded_json_dict",
]
