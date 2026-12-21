"""Diagnostics and types registry schema and validation for non-math metadata classes."""

from __future__ import annotations

import os
import typing
from collections.abc import Mapping

from pydantic import BaseModel

from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file

MetadataValue = typing.Union[str, int, float, "bool", list[str], list[dict[str, typing.Union[str, "bool"]]]]


class TypeDefinition(BaseModel):
    """Metadata specification for a non-math class, type, or exception.

    Attributes:
        name: Name of the non-math type or class.
        description: Description of the type or exception.
        category: Classification category (exception, class, state, spec).
        attributes: Additional metadata attributes.
    """

    name: str
    description: str = ""
    category: str = "type"
    attributes: dict[str, MetadataValue] = {}


class TypesRegistryConfig(BaseModel):
    """Registry holding isolated non-math metadata types and exceptions.

    Attributes:
        types: Dictionary mapping type name to TypeDefinition.
    """

    types: dict[str, TypeDefinition] = {}


def load_types_registry(yaml_path: str | None = None) -> TypesRegistryConfig:
    """Load non-math types registry from compiler manifests or an explicit configuration path.

    Args:
        yaml_path: Optional path to a structured types registry file.

    Returns:
        TypesRegistryConfig: Populated types registry configuration.
    """
    if yaml_path is None:
        default_path = os.path.join(os.path.dirname(__file__), "types_registry.yaml")
        loaded = (
            read_structured_file(default_path)
            if os.path.exists(default_path)
            else get_manifest_entry_dict("runtime_schemas", "diagnostics/types_registry")
        )
    else:
        if not os.path.exists(yaml_path):
            return TypesRegistryConfig(types={})
        loaded = read_structured_file(yaml_path)
    if not isinstance(loaded, Mapping):
        return TypesRegistryConfig(types={})
    return TypesRegistryConfig.model_validate(dict(loaded))


_TYPES_CACHE: set[str] | None = None


def is_non_math_type(name: str) -> bool:
    """Check whether a given operation symbol is a non-math type, class, or exception.

    Args:
        name: The name or symbol to check.

    Returns:
        bool: True if the symbol is a non-math type/exception, False otherwise.
    """
    global _TYPES_CACHE
    if _TYPES_CACHE is None:
        cfg = load_types_registry()
        _TYPES_CACHE = set(cfg.types.keys())
    return name in _TYPES_CACHE
