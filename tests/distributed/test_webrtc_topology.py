"""Unit tests for WebRTC topology manifest validation."""

from __future__ import annotations

from ml_switcheroo_compiler._manifests import get_manifest_entry_dict
from ml_switcheroo_compiler.backends.edge.config_models import WebrtcTopologyConfig


def test_webrtc_topology() -> None:
    """Validate `webrtc_topology` manifest entry against WebrtcTopologyConfig schema."""
    raw = get_manifest_entry_dict("distributed_topologies", "webrtc_topology")
    assert len(raw) > 0

    validated = WebrtcTopologyConfig.model_validate(raw)
    assert len(validated.webrtc_config.ice_servers) >= 1
    assert "init_peer_connection" in validated.templates
    assert "allreduce_emit" in validated.templates
    assert "allgather_emit" in validated.templates
    assert "alltoall_emit" in validated.templates
    assert "reducescatter_emit" in validated.templates
