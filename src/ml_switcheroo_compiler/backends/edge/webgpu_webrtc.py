"""WebRTC Javascript string template emitters for Edge Backends."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping

from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_compiler._manifests import (
    get_manifest_entry_dict,
    get_manifest_nested_dict,
    read_structured_file,
)
from ml_switcheroo_compiler.backends.edge.config_models import WebrtcCollectivesConfig, WebrtcTopologyConfig


def _load_webrtc_topology_raw() -> dict[str, JsonValue]:
    """Load `webrtc_topology` from disk override or `distributed_topologies.json`.

    Returns:
        dict[str, JsonValue]: Raw WebRTC topology dictionary, or `{}` if unavailable.
    """
    topo_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "distributed", "webrtc_topology.yaml")
    )
    if os.path.exists(topo_path):
        parsed = read_structured_file(topo_path)
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return get_manifest_entry_dict("distributed_topologies", "webrtc_topology")


def _load_webrtc_collectives_raw() -> dict[str, JsonValue]:
    """Load `webrtc_collectives` from disk override or `edge_schemas.json`.

    Returns:
        dict[str, JsonValue]: Raw WebRTC collectives dictionary, or `{}` if unavailable.
    """
    coll_path = os.path.join(os.path.dirname(__file__), "webrtc_collectives.yaml")
    if os.path.exists(coll_path):
        parsed = read_structured_file(coll_path)
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return get_manifest_nested_dict("edge_schemas", "edge", "webrtc_collectives")


def emit_webrtc_init() -> str:
    """Emit WebRTC initialization JavaScript string.

    Returns:
        str: Computed result.
    """
    raw_topo = _load_webrtc_topology_raw()
    if not raw_topo:
        return ""

    data = WebrtcTopologyConfig.model_validate(raw_topo).model_dump()
    raw_handlers = _load_webrtc_collectives_raw()
    if raw_handlers:
        handlers_data = WebrtcCollectivesConfig.model_validate(raw_handlers).model_dump()
        handlers = handlers_data.get("handlers", {})
    else:
        handlers = {}

    config = json.dumps(data.get("webrtc_config", {}))
    templates = data.get("templates", {})
    init_tpl = templates.get("init_peer_connection", "")

    return str(
        init_tpl.format(
            config=config,
            allreduce_handler=handlers.get("allreduce_handler", ""),
            allgather_handler=handlers.get("allgather_handler", ""),
            alltoall_handler=handlers.get("alltoall_handler", ""),
            reducescatter_handler=handlers.get("reducescatter_handler", ""),
            broadcast_handler=handlers.get("broadcast_handler", ""),
        )
    )


def emit_webrtc_op(op_type: str, local_tensor_var: str, op_id: str) -> str:
    """Emit WebRTC collective operation JavaScript string.

    Args:
        op_type (str): Collective operation type name.
        local_tensor_var (str): JavaScript variable holding the local tensor buffer.
        op_id (str): Unique collective operation identifier.

    Returns:
        str: Computed result.
    """
    raw_topo = _load_webrtc_topology_raw()
    if not raw_topo:
        return ""

    data = WebrtcTopologyConfig.model_validate(raw_topo).model_dump()
    raw_handlers = _load_webrtc_collectives_raw()
    if raw_handlers:
        handlers_data = WebrtcCollectivesConfig.model_validate(raw_handlers).model_dump()
        chunk_size = handlers_data.get("schema_def", {}).get("chunk_size_bytes", 65536)
    else:
        chunk_size = 65536

    templates = data.get("templates", {})
    key = f"{op_type.lower()}_emit"
    if key not in templates:
        return ""

    return str(
        templates[key].format(
            local_tensor_data=local_tensor_var,
            op_id=op_id,
            chunk_size=chunk_size,
        )
    )
