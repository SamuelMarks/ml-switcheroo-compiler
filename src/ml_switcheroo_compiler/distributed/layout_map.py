"""LayoutMap API for annotating tensors with sharding constraints."""

from __future__ import annotations

import re
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_compiler.core.shape import OpValue

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.distributed.device_mesh import DeviceMesh

_EqT = typing.TypeVar("_EqT")


def _spec_entry_to_json(spec_val: Mapping[str, str | list[str | None] | None]) -> JsonValue:
    """Convert a single serialized sharding spec dictionary into a `JsonValue`.

    Args:
        spec_val (Mapping[str, str | list[str | None] | None]): Raw spec entry from `LayoutMap.to_dict()`.

    Returns:
        JsonValue: JSON-compatible dictionary entry.
    """
    mesh_name_raw = spec_val.get("mesh_name")
    mapping_raw = spec_val.get("mesh_mapping")
    mesh_mapping_json: list[JsonValue] = [item for item in mapping_raw] if isinstance(mapping_raw, list) else []
    return {
        "mesh_name": mesh_name_raw if isinstance(mesh_name_raw, str) else None,
        "mesh_mapping": mesh_mapping_json,
    }


@typing.runtime_checkable
class _NamedMeshProtocol(typing.Protocol):
    """Protocol for mesh objects exposing a `.name` attribute."""

    @property
    def name(self) -> str | None:
        """Return mesh name.

        Returns:
            str | None: Mesh name.
        """
        ...


class ShardingSpec:
    """Specification of how a tensor is sharded across a DeviceMesh."""

    def __init__(self, mesh: OpValue, mesh_mapping: Sequence[str | None]) -> None:
        """Initialize ShardingSpec.

        Args:
            mesh (OpValue): The DeviceMesh.
            mesh_mapping (Sequence[Optional[str]]): Sequence of mesh axis names or None for replicated dimensions.
        """
        self.mesh = mesh
        self.mesh_mapping = tuple(mesh_mapping)

    def __repr__(self) -> str:
        """Return string representation of `ShardingSpec`.

        Returns:
            str: String representation.
        """
        return f"ShardingSpec(mesh={self.mesh}, mapping={self.mesh_mapping})"

    def __eq__(self, other: _EqT) -> bool:
        """Check equality with another `ShardingSpec`.

        Args:
            other (_EqT): Other object to compare.

        Returns:
            bool: True if equal.
        """
        if not isinstance(other, ShardingSpec):
            return False
        return bool(self.mesh == other.mesh) and self.mesh_mapping == other.mesh_mapping

    _eq = __eq__


class LayoutMap:
    """Mapping of logical tensor paths to ShardingSpecs."""

    def __init__(self, device_mesh: OpValue = None) -> None:
        """Initialize LayoutMap.

        Args:
            device_mesh (OpValue): Optional device mesh.
        """
        self.device_mesh = device_mesh
        self._map: dict[str, ShardingSpec] = {}

    def insert(self, path: str, spec: ShardingSpec) -> None:
        """Insert a sharding specification for a tensor path.

        Args:
            path: The tensor path (e.g., regex or explicit name).
            spec: The ShardingSpec.
        """
        self._map[path] = spec

    def get(self, path: str) -> ShardingSpec | None:
        """Get the sharding specification for a tensor path.

        Args:
            path: The tensor path.

        Returns:
            The ShardingSpec or None if not found.
        """
        # Simple exact match for now, could be extended to regex
        for k, v in self._map.items():
            if re.fullmatch(k, path):
                return v
        return None

    def __repr__(self) -> str:
        """Return representation.

        Returns:
        str: Computed `str` output.
        """
        return f"LayoutMap(size={len(self._map)})"

    def __setitem__(self, key: str, value: ShardingSpec) -> None:
        """Set a sharding spec for a given key.

        Args:
            key: Path key.
            value: ShardingSpec.
        """
        self._map[key] = value

    def __getitem__(self, key: str) -> ShardingSpec | None:
        """Get the sharding spec for a given key.

        Args:
            key: Path key.

        Returns:
            The ShardingSpec or None.
        """
        return self._map.get(key)

    def to_dict(self) -> dict[str, str | dict[str, dict[str, str | list[str | None] | None]] | None]:
        """Convert LayoutMap to a serializable dictionary.

        Returns:
            dict[str, str | dict[str, dict[str, str | list[str | None] | None]] | None]: Serialized layout map
                representation.
        """
        specs_dict: dict[str, dict[str, str | list[str | None] | None]] = {}
        for path, spec in self._map.items():
            raw_mesh: OpValue = spec.mesh
            specs_dict[path] = {
                "mesh_name": (raw_mesh.name if isinstance(raw_mesh, _NamedMeshProtocol) else "default")
                if spec.mesh
                else None,
                "mesh_mapping": list(spec.mesh_mapping),
            }
        raw_dev_mesh: OpValue = self.device_mesh
        return {
            "version": "1.0",
            "device_mesh": (raw_dev_mesh.name if isinstance(raw_dev_mesh, _NamedMeshProtocol) else None)
            if self.device_mesh
            else None,
            "specs": specs_dict,
        }

    def to_yaml(self) -> str:
        """Serialize LayoutMap to declarative YAML text.

        Returns:
            str: Valid YAML formatted string.
        """
        from ml_switcheroo_compiler._manifests import dump_structured_yaml

        raw_dict = self.to_dict()
        raw_specs = raw_dict.get("specs")
        spec_items = list(raw_specs.items()) if isinstance(raw_specs, dict) else []
        specs_payload: dict[str, JsonValue] = {
            path_key: _spec_entry_to_json(spec_val) for path_key, spec_val in spec_items
        }
        dev_mesh_raw = raw_dict.get("device_mesh")
        payload: dict[str, JsonValue] = {
            "version": str(raw_dict.get("version", "1.0")),
            "device_mesh": dev_mesh_raw if isinstance(dev_mesh_raw, str) else None,
            "specs": specs_payload,
        }
        return dump_structured_yaml(payload)

    @classmethod
    def from_yaml(cls, yaml_content: str, device_mesh: DeviceMesh | None = None) -> LayoutMap:
        """Construct a LayoutMap from declarative YAML content.

        Args:
            yaml_content (str): YAML string or filesystem path.
            device_mesh (Optional[DeviceMesh]): Associated DeviceMesh instance.

        Returns:
            LayoutMap: Initialized and populated LayoutMap.
        """
        import os

        from ml_switcheroo_compiler._manifests import parse_structured_text, read_structured_file
        from ml_switcheroo_compiler.distributed.config_models import LayoutMapYamlConfig

        parsed = (
            read_structured_file(yaml_content) if os.path.isfile(yaml_content) else parse_structured_text(yaml_content)
        )
        validated = LayoutMapYamlConfig.model_validate(parsed or {})

        layout = cls(device_mesh=device_mesh)
        for path, spec_cfg in validated.specs.items():
            layout.insert(path, ShardingSpec(mesh=device_mesh, mesh_mapping=spec_cfg.mesh_mapping))
        return layout
