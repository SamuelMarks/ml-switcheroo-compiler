"""Unit tests for distributed topology and device mesh configuration models."""

from __future__ import annotations

import json
import typing
from pathlib import Path

from ml_switcheroo_compiler._manifests import get_manifest_entry_dict
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.distributed.config_models import (
    ClusterMeshConfig,
    CommunicationTopologyConfig,
    DeviceMeshYamlConfig,
    MeshMappingConfig,
    MicrobatchSplittingConfig,
    PipelineTopologiesConfig,
    StageCommunicationConfig,
)

if typing.TYPE_CHECKING:
    pass


def test_pipeline_config_model() -> None:
    """Test pipeline topologies configuration validation and accessors."""
    data = {
        "default": {
            "microbatch_splitting": {"num_microbatches": 4, "strategy": "chunk"},
            "mesh_mapping": {"devices_per_stage": 1},
            "stage_communication": {"protocol": "p2p_queue"},
        }
    }
    config = PipelineTopologiesConfig.model_validate(data)
    default_config = config.get("default")
    assert default_config is not None
    assert default_config.microbatch_splitting.num_microbatches == 4
    assert default_config.stage_communication.protocol == "p2p_queue"

    assert list(config.items())[0][0] == "default"
    assert config.model_dump()["default"]["mesh_mapping"]["devices_per_stage"] == 1
    assert config.model_dump(mode="json")["default"]["mesh_mapping"]["devices_per_stage"] == 1
    assert config.get("missing") is None

    assert MicrobatchSplittingConfig(num_microbatches=1, strategy="strat").num_microbatches == 1
    assert MeshMappingConfig(devices_per_stage=2).devices_per_stage == 2
    assert StageCommunicationConfig(protocol="p").protocol == "p"


def test_pipeline_topologies_yaml_file_validation() -> None:
    """Validate that `pipeline_topologies` manifest entry conforms strictly to PipelineTopologiesConfig schema."""
    raw_data = get_manifest_entry_dict("distributed_topologies", "pipeline_topologies")
    validated = PipelineTopologiesConfig.model_validate(raw_data)
    assert "default" in validated.root
    assert "1f1b" in validated.root
    assert "gpipe" in validated.root
    assert "pipedream" in validated.root
    assert "webrtc_pipeline" in validated.root
    assert "zero_bubble" in validated.root


def test_device_mesh_yaml_file_validation() -> None:
    """Validate that `device_mesh` manifest entry conforms strictly to DeviceMeshYamlConfig schema."""
    raw_data = get_manifest_entry_dict("distributed_topologies", "device_mesh")
    validated = DeviceMeshYamlConfig.model_validate(raw_data)
    assert validated.version == "1.0"
    assert "default" in validated.cluster_meshes
    assert "mesh_2d_2x2" in validated.cluster_meshes
    assert "ring" in validated.communication_topologies

    cm = ClusterMeshConfig(shape=[2, 2], axis_names=["x", "y"], devices=[0, 1, 2, 3], topology="grid")
    assert cm.shape == [2, 2]

    ct = CommunicationTopologyConfig(type="ring", description="cyclic ring")
    assert ct.type == "ring"


def test_consolidated_distributed_topology_models() -> None:
    """Test instantiation and validation of consolidated topology models."""
    from ml_switcheroo_compiler.distributed.config_models import (
        ClusterTopologyConfig,
        CollectiveAlgorithmConfig,
        DeviceMeshGridConfig,
        DistributedTopologyConfig,
        InterconnectBandwidthConfig,
    )

    ib = InterconnectBandwidthConfig(bus_type="nvlink", bandwidth_gbps=900.0, latency_us=0.5, bidirectional=True)
    assert ib.bus_type == "nvlink"
    assert ib.bandwidth_gbps == 900.0

    cluster = ClusterTopologyConfig(num_nodes=2, devices_per_node=8, interconnect=ib, network_type="nvlink_mesh")
    assert cluster.num_nodes == 2

    alg = CollectiveAlgorithmConfig(collective_op="AllReduce", algorithm="ring", topology_type="ring")
    assert alg.collective_op == "AllReduce"

    grid = DeviceMeshGridConfig(shape=[2, 2], axis_names=["dp", "tp"], devices=[0, 1, 2, 3], topology="grid")
    assert grid.shape == [2, 2]

    dist_cfg = DistributedTopologyConfig(
        version="1.0",
        cluster_topologies={"c1": cluster},
        device_mesh_grids={"g1": grid},
        collective_algorithms=[alg],
    )
    assert "c1" in dist_cfg.cluster_topologies
    assert "g1" in dist_cfg.device_mesh_grids
    assert len(dist_cfg.collective_algorithms) == 1


def test_load_consolidated_topology_file() -> None:
    """Test load_consolidated_topology against distributed_topology.yaml."""
    from ml_switcheroo_compiler.distributed.config_models import load_consolidated_topology

    cfg = load_consolidated_topology()
    assert cfg.version == "1.0"
    assert "h100_nvlink_8gpu" in cfg.cluster_topologies
    assert "mesh_2d_2x2" in cfg.device_mesh_grids
    assert any(a.collective_op == "AllReduce" for a in cfg.collective_algorithms)
    assert "default" in cfg.pipeline_topologies
    assert cfg.webrtc_topology is not None


def test_load_consolidated_topology_fallback(tmp_path: Path) -> None:
    """Test load_consolidated_topology fallback when `distributed_topology` entry or override files are used.

    Args:
        tmp_path: Test parameter `tmp_path`.
    """
    from unittest.mock import patch

    from ml_switcheroo_types.types import JsonValue

    from ml_switcheroo_compiler.distributed.config_models import load_consolidated_topology

    real_get_entry = get_manifest_entry_dict

    def mock_get_no_consolidated(manifest_name: str, entry_key: str) -> dict[str, JsonValue]:
        """Return empty dict for `distributed_topology` so sibling entries consolidate.

        Args:
            manifest_name (str): Manifest name.
            entry_key (str): Entry key.

        Returns:
            dict[str, JsonValue]: Entry dictionary or empty dict.
        """
        if entry_key == "distributed_topology":
            return {}
        return real_get_entry(manifest_name, entry_key)

    with patch(
        "ml_switcheroo_compiler.distributed.config_models.get_manifest_entry_dict",
        side_effect=mock_get_no_consolidated,
    ):
        cfg = load_consolidated_topology()
        assert cfg.version == "1.0"
        assert "default" in cfg.device_mesh_grids
        assert "default" in cfg.pipeline_topologies
        assert cfg.webrtc_topology is not None

    # Simulate all manifest entries missing
    with patch("ml_switcheroo_compiler.distributed.config_models.get_manifest_entry_dict", return_value={}):
        cfg_empty = load_consolidated_topology()
        assert cfg_empty.version == "1.0"
        assert cfg_empty.device_mesh_grids == {}
        assert cfg_empty.pipeline_topologies == {}
        assert cfg_empty.webrtc_topology is None

    # Explicit override file on disk
    custom_file = tmp_path / "custom_consolidated.yaml"
    custom_file.write_text(json.dumps({"version": "2.0"}), encoding="utf-8")
    cfg_custom = load_consolidated_topology(yaml_path=str(custom_file))
    assert cfg_custom.version == "2.0"


def test_load_distributed_topologies(tmp_path: Path) -> None:
    """Test load_distributed_topologies loader function.

    Args:
        tmp_path: Test parameter `tmp_path`.
    """
    from ml_switcheroo_compiler.distributed.config_models import load_distributed_topologies

    # Default path
    cfg = load_distributed_topologies()
    assert describe_type_name(cfg) == "DistributedTopologiesConfig"
    assert "mesh_dp_tp" in cfg.cluster_meshes

    # Custom path written to tmp_path
    custom_path = tmp_path / "distributed_topologies.yaml"
    custom_path.write_text(
        json.dumps(get_manifest_entry_dict("distributed_topologies", "distributed_topologies")),
        encoding="utf-8",
    )
    cfg_custom = load_distributed_topologies(path=str(custom_path))
    assert describe_type_name(cfg_custom) == "DistributedTopologiesConfig"


def test_load_cluster_topology(tmp_path: Path) -> None:
    """Test load_cluster_topology loader with default and custom paths.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    from ml_switcheroo_compiler.distributed.config_models import load_cluster_topology

    # Default path (path is None)
    cfg_default = load_cluster_topology()
    assert cfg_default.version == "1.0"
    assert "default" in cfg_default.cluster_meshes

    # Custom path written to tmp_path
    custom_path = tmp_path / "device_mesh.yaml"
    custom_path.write_text(
        json.dumps(get_manifest_entry_dict("distributed_topologies", "device_mesh")),
        encoding="utf-8",
    )
    cfg_custom = load_cluster_topology(path=str(custom_path))
    assert cfg_custom.version == "1.0"
    assert "default" in cfg_custom.cluster_meshes
