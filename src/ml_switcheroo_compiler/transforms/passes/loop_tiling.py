"""Loop tiling preparation pass for edge optimization heuristics."""

from __future__ import annotations

import os
import typing
from collections.abc import Mapping

from ml_switcheroo_ir import AttributeValue, IRGraph

from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file, to_bounded_json_dict
from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.errors import describe_callable_name


@typing.runtime_checkable
class _NamedBackendProtocol(typing.Protocol):
    """Protocol for backends exposing a `__name__` attribute."""

    @property
    def __name__(self) -> str:
        """Return backend name.

        Returns:
            str: Backend name.
        """
        ...


def _load_heuristics() -> dict[str, AttributeValue]:
    """Load optimization heuristics from compiler manifests or disk override.

    Returns:
        dict[str, AttributeValue]: The loaded heuristics.
    """
    yaml_path = os.path.join(os.path.dirname(__file__), "cost_models.yaml")
    if os.path.exists(yaml_path):
        res = read_structured_file(yaml_path)
        return dict(to_bounded_json_dict(res)) if isinstance(res, Mapping) else {}
    return dict(to_bounded_json_dict(get_manifest_entry_dict("passes_and_fusion", "transforms/passes/cost_models")))


def _get_tiling_config() -> dict[str, AttributeValue]:
    """Get the tiling configuration based on active backend.

    Returns:
        dict[str, AttributeValue]: The tiling configuration.
    """
    heuristics = _load_heuristics()
    if not heuristics:
        return {}

    backend = get_active_backend()
    backend_name = str(describe_callable_name(backend)).lower()

    profile_name = "default_wgsl" if ("wgsl" in backend_name or "webgpu" in backend_name) else "default_wasm"
    raw_profiles = heuristics.get("tiling_profiles", {})
    profiles = raw_profiles if isinstance(raw_profiles, dict) else {}

    raw_prof = profiles.get(profile_name, profiles.get("default_wasm", {}))
    prof = raw_prof if isinstance(raw_prof, dict) else {}
    raw_tiling = prof.get("tiling", {})
    return raw_tiling if isinstance(raw_tiling, dict) else {}


def _should_tile(
    op_type: str,
    shape: tuple[AttributeValue, ...] | list[AttributeValue] | dict[str, AttributeValue] | None,
    op_config: dict[str, AttributeValue],
) -> bool:
    """Determine if a node should be tiled based on shape and thresholds.

    Args:
        op_type (str): The operation type.
        shape (tuple[AttributeValue, ...] | list[AttributeValue] | dict[str, AttributeValue] | None):
            The node's shape metadata.
        op_config (dict[str, AttributeValue]): The operation's configuration.

    Returns:
        bool: True if the node should be tiled.
    """
    if not isinstance(shape, (tuple, list)):
        return False

    # Data-driven checks based on config
    if "threshold_M" in op_config and "threshold_N" in op_config:
        m = shape[-2] if len(shape) >= 2 and isinstance(shape[-2], int) else 0
        n = shape[-1] if len(shape) >= 2 and isinstance(shape[-1], int) else 0
        tm = op_config["threshold_M"]
        tn = op_config["threshold_N"]
        if (isinstance(tm, int) and m >= tm) or (isinstance(tn, int) and n >= tn):
            return True

    if "threshold_HW" in op_config:
        h = shape[1] if len(shape) >= 4 and isinstance(shape[1], int) else 0
        w = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) else 0
        thw = op_config["threshold_HW"]
        if isinstance(thw, int) and (h * w) >= thw:
            return True

    return False


def _split_shape(
    op_type: str, shape: tuple[AttributeValue, ...], op_config: typing.Mapping[str, AttributeValue]
) -> tuple[AttributeValue, ...]:
    """Split multi-dimensional shape into outer/inner tile chunks.

    Args:
        op_type (str): Operation type.
        shape (tuple[AttributeValue, ...]): The original shape.
        op_config (typing.Mapping[str, AttributeValue]): Tiling config.

    Returns:
        tuple: The tiled shape.
    """
    if "TILE_M" in op_config and "TILE_N" in op_config and len(shape) >= 2:
        tile_m = op_config["TILE_M"]
        tile_n = op_config["TILE_N"]
        m = shape[-2]
        n = shape[-1]
        prefix = shape[:-2]
        if isinstance(m, int) and isinstance(n, int) and isinstance(tile_m, int) and isinstance(tile_n, int):
            m_outer = (m + tile_m - 1) // tile_m
            n_outer = (n + tile_n - 1) // tile_n
            return (*prefix, m_outer, tile_m, n_outer, tile_n)

    if "TILE_H" in op_config and "TILE_W" in op_config and len(shape) >= 4:
        tile_h = op_config["TILE_H"]
        tile_w = op_config["TILE_W"]
        n = shape[0]
        h = shape[1]
        w = shape[2]
        c = shape[3]
        if isinstance(h, int) and isinstance(w, int) and isinstance(tile_h, int) and isinstance(tile_w, int):
            h_outer = (h + tile_h - 1) // tile_h
            w_outer = (w + tile_w - 1) // tile_w
            return (n, h_outer, tile_h, w_outer, tile_w, c)

    return shape


@typing.runtime_checkable
class _NodeAttributesProtocol(typing.Protocol):
    """Protocol for nodes exposing an `attributes` mapping."""

    attributes: dict[str, AttributeValue]


def loop_tiling_pass(graph: IRGraph) -> bool:
    """Pad shapes or add attributes for loop tiling based on heuristics.

    Args:
        graph (IRGraph): The IR graph.

    Returns:
        bool: True if modified.
    """
    tiling_config = _get_tiling_config()
    if not tiling_config:
        return False

    modified = False
    for node in list(graph.nodes.values()):
        op_type = str(node.op_type).lower()
        if op_type not in tiling_config:
            continue

        op_config = tiling_config[op_type]
        shape = node.shape_metadata

        if not isinstance(op_config, dict) or not op_config or not shape:
            continue

        if _should_tile(op_type, shape, op_config):
            raw_node: _NodeAttributesProtocol | str = node
            if not isinstance(raw_node, _NodeAttributesProtocol):
                node.attributes = {}

            # Perform actual IR mutation (splitting the shape for tile chunks)
            new_shape = _split_shape(op_type, tuple(shape), op_config)
            if new_shape != shape:
                node.shape_metadata = tuple(d for d in new_shape if isinstance(d, (int, str)))
                node.attributes["tiling"] = True

                # Copy all TILE_* attributes dynamically
                for k, v in op_config.items():
                    if k.startswith("TILE_"):
                        node.attributes[k.lower()] = v
                modified = True

    return modified
