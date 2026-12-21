"""Operation registry loader synthesized from declarative YAML definitions."""

from __future__ import annotations

import logging
import os
import typing
from collections.abc import Mapping

from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_compiler._manifests import get_manifest_dict, read_structured_file
from ml_switcheroo_compiler.ops.config_models import OperationDefinitionModel

CPP_SCALAR_EXPR: dict[str, str] = {
    "Abs": "std::abs(in0_val)",
    "Acos": "std::acos(in0_val)",
    "Acosh": "std::acosh(in0_val)",
    "Add": "in0_val + in1_val",
    "Asin": "std::asin(in0_val)",
    "Asinh": "std::asinh(in0_val)",
    "Atan": "std::atan(in0_val)",
    "Atan2": "std::atan2(in0_val, in1_val)",
    "Atanh": "std::atanh(in0_val)",
    "BitwiseAnd": "(int64_t)in0_val & (int64_t)in1_val",
    "BitwiseOr": "(int64_t)in0_val | (int64_t)in1_val",
    "BitwiseXor": "(int64_t)in0_val ^ (int64_t)in1_val",
    "Broadcast": "in0_val",
    "BroadcastTo": "in0_val",
    "Cast": "(float)in0_val",
    "Cbrt": "std::cbrt(in0_val)",
    "Ceil": "std::ceil(in0_val)",
    "Clone": "in0_val",
    "Copy": "in0_val",
    "Cos": "std::cos(in0_val)",
    "Cosh": "std::cosh(in0_val)",
    "Div": "in0_val / in1_val",
    "Divide": "in0_val / in1_val",
    "Elu": "in0_val > 0 ? in0_val : std::exp(in0_val) - 1.0f",
    "Equal": "in0_val == in1_val ? 1.0f : 0.0f",
    "Erf": "std::erf(in0_val)",
    "Erfc": "std::erfc(in0_val)",
    "Exp": "std::exp(in0_val)",
    "Exp2": "std::exp2(in0_val)",
    "Expm1": "std::expm1(in0_val)",
    "Floor": "std::floor(in0_val)",
    "FloorDiv": "std::floor(in0_val / in1_val)",
    "FloorDivide": "std::floor(in0_val / in1_val)",
    "Fmax": "std::fmax(in0_val, in1_val)",
    "Fmin": "std::fmin(in0_val, in1_val)",
    "Fmod": "std::fmod(in0_val, in1_val)",
    "Gelu": "0.5f * in0_val * (1.0f + std::erf(in0_val * 0.70710678f))",
    "Greater": "in0_val > in1_val ? 1.0f : 0.0f",
    "GreaterEqual": "in0_val >= in1_val ? 1.0f : 0.0f",
    "HardSigmoid": "std::max(0.0f, std::min(1.0f, 0.2f * in0_val + 0.5f))",
    "Hypot": "std::hypot(in0_val, in1_val)",
    "Identity": "in0_val",
    "LeakyRelu": "in0_val > 0 ? in0_val : 0.01f * in0_val",
    "Less": "in0_val < in1_val ? 1.0f : 0.0f",
    "LessEqual": "in0_val <= in1_val ? 1.0f : 0.0f",
    "Log": "std::log(in0_val)",
    "Log10": "std::log10(in0_val)",
    "Log1p": "std::log1p(in0_val)",
    "Log2": "std::log2(in0_val)",
    "Maximum": "std::max(in0_val, in1_val)",
    "Minimum": "std::min(in0_val, in1_val)",
    "Mish": "in0_val * std::tanh(std::log1p(std::exp(in0_val)))",
    "Mod": "std::fmod(in0_val, in1_val)",
    "Mul": "in0_val * in1_val",
    "Multiply": "in0_val * in1_val",
    "Neg": "-in0_val",
    "Negative": "-in0_val",
    "NotEqual": "in0_val != in1_val ? 1.0f : 0.0f",
    "Pow": "std::pow(in0_val, in1_val)",
    "Relu": "std::max(0.0f, in0_val)",
    "Remainder": "std::remainder(in0_val, in1_val)",
    "Rint": "std::rint(in0_val)",
    "Round": "std::round(in0_val)",
    "Rsqrt": "1.0f / std::sqrt(in0_val)",
    "Selu": "1.0507f * (in0_val > 0 ? in0_val : 1.67326f * (std::exp(in0_val) - 1.0f))",
    "Sigmoid": "1.0f / (1.0f + std::exp(-in0_val))",
    "Sign": "(in0_val > 0.0f) - (in0_val < 0.0f)",
    "Silu": "in0_val / (1.0f + std::exp(-in0_val))",
    "Sin": "std::sin(in0_val)",
    "Sinh": "std::sinh(in0_val)",
    "Softplus": "std::log1p(std::exp(in0_val))",
    "Sqrt": "std::sqrt(in0_val)",
    "Sub": "in0_val - in1_val",
    "Subtract": "in0_val - in1_val",
    "Swish": "in0_val / (1.0f + std::exp(-in0_val))",
    "Tan": "std::tan(in0_val)",
    "Tanh": "std::tanh(in0_val)",
    "TrueDivide": "in0_val / in1_val",
    "Trunc": "std::trunc(in0_val)",
    "TruncateDiv": "(float)((int64_t)in0_val / (int64_t)in1_val)",
    "TruncateMod": "(float)((int64_t)in0_val % (int64_t)in1_val)",
}


def _load_backend_mappings_from_manifest() -> dict[str, dict[str, str]]:
    """Extract `{backend: {op_name: target_api}}` mappings from `backend_mappings.json`.

    Returns:
        dict[str, dict[str, str]]: Backend target API lookup dictionary.
    """
    raw_bm = get_manifest_dict("backend_mappings")
    mappings: dict[str, dict[str, str]] = {}
    for backend, b_val in sorted(raw_bm.items()):
        if backend == "_auxiliary" or not isinstance(b_val, Mapping):
            continue
        ops = b_val.get("operations")
        if isinstance(ops, Mapping):
            mappings[backend] = {
                str(op_k): str(op_v["target_api"])
                for op_k, op_v in ops.items()
                if isinstance(op_v, Mapping) and isinstance(op_v.get("target_api"), str) and op_v.get("target_api")
            }
    return mappings


def _read_mapping_override_file(file_path: str, target: dict[str, str]) -> None:
    """Read a structured backend mapping file on disk into `target`.

    Args:
        file_path (str): Path to the `.json` or `.yaml` mapping file.
        target (dict[str, str]): Mutable `op_name -> target_api` map to populate.
    """
    try:
        parsed = read_structured_file(file_path)
        if isinstance(parsed, dict):
            for op_key, op_val in parsed.items():
                if isinstance(op_val, dict) and "target_api" in op_val:
                    target[str(op_key)] = str(op_val["target_api"])
    except (OSError, ValueError):
        logging.getLogger(__name__).debug("Ignored exception in %s", __name__)


def load_backend_mappings(backends_dir: str = "src/ml_switcheroo_compiler/backends") -> dict[str, dict[str, str]]:
    """Load backend mappings from `ml_ecosystem_snapshots.compiler_manifests` or an explicit directory override.

    Args:
        backends_dir (str): Root backends directory path (used when custom override files exist on disk).

    Returns:
        dict[str, dict[str, str]]: Mappings dictionary per backend and op.
    """
    if not os.path.isdir(backends_dir):
        return {}

    mappings: dict[str, dict[str, str]] = {}
    found_disk_files = False
    for backend_name in sorted(os.listdir(backends_dir)):
        map_dir = os.path.join(backends_dir, backend_name, "mappings")
        if not os.path.isdir(map_dir):
            continue
        mappings[backend_name] = {}
        for filename in sorted(os.listdir(map_dir)):
            if filename.endswith((".json", ".yaml")):
                found_disk_files = True
                _read_mapping_override_file(os.path.join(map_dir, filename), mappings[backend_name])
    if found_disk_files:
        return mappings
    return _load_backend_mappings_from_manifest()


_RegistryScalar = typing.Union["int", float, bool, str]
OpRegistryValue = typing.Union[
    "_RegistryScalar",
    list["OpRegistryValue"],
    dict[str, "OpRegistryValue"],
    Mapping[str, "OpRegistryValue"],
    tuple["OpRegistryValue", ...],
    None,
]


def _normalize_backend_variant_rule(
    op_name: str,
    backend: str,
    rule: OpRegistryValue,
    backend_mappings: dict[str, dict[str, str]],
) -> dict[str, OpRegistryValue]:
    """Normalize a single backend variant dictionary for an operation.

    Args:
        op_name (str): Canonical operation name.
        backend (str): Target backend identifier.
        rule (OpRegistryValue): Raw variant rule specification.
        backend_mappings (dict[str, dict[str, str]]): Loaded backend mappings per target framework.

    Returns:
        dict[str, OpRegistryValue]: Normalized backend variant rule dictionary.
    """
    if not isinstance(rule, Mapping) or len(rule) == 0:
        if backend in backend_mappings and op_name in backend_mappings[backend]:
            return {
                "target_api": backend_mappings[backend][op_name],
                "supported": True,
            }
        return {"supported": False}

    rule_dict: dict[str, OpRegistryValue] = {str(k): v for k, v in rule.items()}
    if (
        backend == "llvm_cpp"
        and rule_dict.get("scalar_expr") == "in0_val"
        and op_name.lower() not in ("identity", "copy", "clone", "passthrough")
    ):
        if op_name in CPP_SCALAR_EXPR:
            rule_dict["scalar_expr"] = CPP_SCALAR_EXPR[op_name]
            rule_dict["supported"] = True
            return rule_dict
        return {"supported": False}

    rule_dict.setdefault("supported", True)
    return rule_dict


def _normalize_and_validate_op(
    op_name: str,
    op_data: dict[str, OpRegistryValue],
    backend_mappings: dict[str, dict[str, str]],
    validate: bool = True,
) -> dict[str, OpRegistryValue]:
    """Audit, normalize, and validate operation entry, purging untyped/empty variant dictionaries.

    Args:
        op_name (str): The canonical name of the operation.
        op_data (dict[str, OpRegistryValue]): Raw dictionary data for the operation.
        backend_mappings (dict[str, dict[str, str]]): Loaded backend mappings per target framework.
        validate (bool): Whether to run Pydantic schema validation on the normalized dictionary.

    Returns:
        dict[str, OpRegistryValue]: Normalized and validated operation dictionary.
    """
    data: dict[str, OpRegistryValue] = dict(op_data)
    variants = data.get("variants")
    if isinstance(variants, dict):
        data["variants"] = {
            backend: _normalize_backend_variant_rule(op_name, backend, rule, backend_mappings)
            for backend, rule in variants.items()
        }

    if "math_semantics" not in data:
        data["math_semantics"] = {
            "is_commutative": op_name in {"Add", "Mul", "BitwiseAnd", "BitwiseOr", "BitwiseXor", "Equal", "NotEqual"},
            "is_associative": op_name in {"Add", "Mul", "BitwiseAnd", "BitwiseOr", "BitwiseXor"},
            "is_idempotent": op_name in {"Relu", "Floor", "Ceil", "Round", "Abs"},
            "differentiable": True,
        }

    if validate:
        OperationDefinitionModel.model_validate(data)
    return data


_KNOWN_OP_DEF_FIELDS: frozenset[str] = frozenset(OperationDefinitionModel.model_fields.keys()) | {"aliases"}


def _json_to_op_registry_val(val: JsonValue) -> OpRegistryValue:
    """Convert a `JsonValue` tree into an `OpRegistryValue` tree.

    Args:
        val (JsonValue): Input JSON value.

    Returns:
        OpRegistryValue: Normalized `OpRegistryValue` preserving nested lists and dicts.
    """
    if isinstance(val, list):
        return [_json_to_op_registry_val(item) for item in val]
    if isinstance(val, dict):
        return {str(k): _json_to_op_registry_val(v) for k, v in val.items()}
    return val


def _build_ops_registry() -> dict[str, dict[str, OpRegistryValue]]:
    """Load and normalize the operation registry from `ml_ecosystem_snapshots.compiler_manifests`.

    Returns:
        dict[str, dict[str, OpRegistryValue]]: Normalized operation registry dictionary.
    """
    backends_dir = os.path.join(os.path.dirname(__file__), "..", "backends")
    backend_mappings = load_backend_mappings(backends_dir)
    defs_raw = get_manifest_dict("ops_definitions")
    ops_data: dict[str, dict[str, OpRegistryValue]] = {}

    for _stem, raw_entry in sorted(defs_raw.items()):
        if not isinstance(raw_entry, Mapping):
            continue
        data: dict[str, OpRegistryValue] = {str(k): _json_to_op_registry_val(v) for k, v in raw_entry.items()}
        nested_ops = {k: v for k, v in data.items() if k not in _KNOWN_OP_DEF_FIELDS and isinstance(v, dict)}
        if nested_ops:
            for op_name_inner, op_info in nested_ops.items():
                ops_data[op_name_inner] = _normalize_and_validate_op(
                    op_name_inner,
                    op_info,
                    backend_mappings,
                    validate=False,
                )
        elif "operation" in data:
            op_name = str(data["operation"])
            normalized_op = _normalize_and_validate_op(op_name, data, backend_mappings, validate=False)
            ops_data[op_name] = normalized_op
            aliases = data.get("aliases")
            if isinstance(aliases, list):
                for alias in aliases:
                    ops_data[str(alias)] = normalized_op
    return ops_data


OPS_REGISTRY: dict[str, dict[str, OpRegistryValue]] = _build_ops_registry()

__all__ = ["CPP_SCALAR_EXPR", "OPS_REGISTRY", "_normalize_and_validate_op", "load_backend_mappings"]
