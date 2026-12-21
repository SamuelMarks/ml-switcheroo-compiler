"""Tests for Wave 03 `_manifests` zero-PyYAML bridge and Tier-0 `ml-switcheroo-types` unification."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import ml_switcheroo_types as mst
import pytest
from ml_switcheroo_ir import Err, Ok

from ml_switcheroo_compiler._manifests import (
    _expand_flow_literals,
    dump_structured_yaml,
    get_manifest_dict,
    get_manifest_entry_dict,
    get_manifest_nested_dict,
    parse_structured_text,
    parse_structured_text_result,
    read_structured_file,
    to_bounded_json,
    to_bounded_json_dict,
)
from ml_switcheroo_compiler.backends.mapping_loader import (
    BackendMappingSchema,
    KwargTranslation,
    OpMappingSchema,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
    ConvKernelLayout,
    SpatialLayout,
    StateParadigm,
)
from ml_switcheroo_compiler.contracts.iso import (
    CheckedIso,
    PartialIso,
    codec_to_checked_iso,
    compose_checked_iso,
    identity_checked_iso,
    invert_checked_iso,
)
from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs
from ml_switcheroo_compiler.core.device import DEVICE_STR_CODEC, Device, DeviceType
from ml_switcheroo_compiler.core.dtype import COMPILER_DTYPE_EQ, DType, QuantDType
from ml_switcheroo_compiler.distributed.sharding_lattice import (
    COMPILER_SHARDING_PRETTY,
    SHARDING_LATTICE,
    ShardingLatticeElem,
)
from ml_switcheroo_compiler.grad.typeclasses import (
    SCALAR_TANGENT_MONOID,
    ScalarTangentElem,
    TangentKind,
)
from ml_switcheroo_compiler.ops.config_models import (
    AutodiffConfig,
    BackendMappingRuleModel,
    DtypeRulesModel,
    InvariantsModel,
    OperationDefinitionModel,
    OpSignatureModel,
    ShapeSignatureModel,
)
from ml_switcheroo_compiler.serialization.codecs import UTF8_BYTES_STR_CODEC
from ml_switcheroo_compiler.tree_util import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    COMPILER_PYTREE_REGISTRY,
    AuxData,
    PyTreeRegistry,
)


def test_bounded_json_conversions_all_depths() -> None:
    """Verify `to_bounded_json` and `to_bounded_json_dict` across scalar, list, and depth-3 structures."""
    assert to_bounded_json(42) == 42
    assert to_bounded_json("hello") == "hello"
    assert to_bounded_json(None) is None

    bounded_list = to_bounded_json([1, ["a", ["deep"]], {"k": {"nested": 2}, "s": "ok"}])
    assert isinstance(bounded_list, list)
    assert bounded_list[0] == 1
    assert bounded_list[1] == ["a", ["deep"]]
    assert bounded_list[2] == {"k": {"nested": 2}, "s": "ok"}

    bounded_dict = to_bounded_json_dict(
        {
            "prim": True,
            "seq": [10, {"d2": 20}],
            "map": {"inner_list": [1, 2], "inner_prim": 3.5},
        }
    )
    assert bounded_dict["prim"] is True
    assert bounded_dict["seq"] == [10, {"d2": 20}]
    assert bounded_dict["map"] == {"inner_list": [1, 2], "inner_prim": 3.5}


def test_structured_text_and_file_codecs(tmp_path: Path) -> None:
    """Verify zero-PyYAML JSON/YAML parsing, flow literal expansion, dumping, and error handling.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    empty_res = parse_structured_text_result("   \n  ")
    assert isinstance(empty_res, Ok)
    assert empty_res.value == {}

    json_val = parse_structured_text('{"alpha": [1, 2], "beta": true}')
    assert json_val == {"alpha": [1, 2], "beta": True}

    yaml_text = (
        "name: demo\n"
        'items: "[1, 2, 3]"\n'
        "py_items: \"['a', 'b']\"\n"
        "flow_map: \"{backend: 'numpy', count: 2, active: true, ratio: 1.5, none_v: null, empty_l: [], empty_d: {}}\"\n"
        'bad_flow: "[{unbalanced]"\n'
        'bad_obj: "{also bad}"\n'
        'bad_key: "{bad key: 1}"\n'
        "count: 5\n"
    )
    parsed_yaml = parse_structured_text(yaml_text)
    assert isinstance(parsed_yaml, dict)
    assert parsed_yaml["name"] == "demo"
    assert parsed_yaml["items"] == [1, 2, 3]
    assert parsed_yaml["py_items"] == ["a", "b"]
    assert parsed_yaml["flow_map"] == {
        "backend": "numpy",
        "count": 2,
        "active": True,
        "ratio": 1.5,
        "none_v": None,
        "empty_l": [],
        "empty_d": {},
    }
    assert parsed_yaml["bad_flow"] == "[{unbalanced]"
    assert parsed_yaml["bad_obj"] == "{also bad}"
    assert parsed_yaml["bad_key"] == "{bad key: 1}"
    assert parsed_yaml["count"] == 5

    assert _expand_flow_literals(['{"x": 1}', "plain", 7]) == [{"x": 1}, "plain", 7]

    bad_yaml = "top:\n    indented: 1\n  bad_dedent: 2\n"
    err_res = parse_structured_text_result(bad_yaml)
    assert isinstance(err_res, Err)
    with pytest.raises(ValueError):
        parse_structured_text(bad_yaml)

    dumped = dump_structured_yaml({"a": 1, "b": ["x", "y"]})
    assert parse_structured_text(dumped) == {"a": 1, "b": ["x", "y"]}

    sample_file = tmp_path / "override.yaml"
    sample_file.write_text(dumped, encoding="utf-8")
    assert read_structured_file(sample_file) == {"a": 1, "b": ["x", "y"]}
    assert read_structured_file(str(sample_file)) == {"a": 1, "b": ["x", "y"]}


def test_manifest_dictionary_accessors() -> None:
    """Verify `get_manifest_dict`, `get_manifest_entry_dict`, and `get_manifest_nested_dict` lookups."""
    edge_manifest = get_manifest_dict("edge_schemas")
    assert "edge" in edge_manifest
    assert get_manifest_dict("__missing_manifest_stem__") == {}

    edge_section = get_manifest_entry_dict("edge_schemas", "edge")
    assert "memory_schemas" in edge_section
    assert get_manifest_entry_dict("edge_schemas", "__missing_key__") == {}

    mem_schemas = get_manifest_nested_dict("edge_schemas", "edge", "memory_schemas")
    assert "schemas" in mem_schemas
    assert get_manifest_nested_dict("edge_schemas", "edge", "__missing_inner__") == {}
    with patch("os.path.exists", return_value=False):
        assert get_manifest_dict("edge_schemas") == {}


def test_tier0_algebraic_types_and_contracts_unification() -> None:
    """Verify compiler core types, witnesses, schemas, and contracts share identity with `ml_switcheroo_types`."""
    assert DType is mst.DType
    assert QuantDType is mst.QuantDType
    assert COMPILER_DTYPE_EQ is mst.DTYPE_EQ

    assert DeviceType is mst.DeviceType
    assert issubclass(Device, mst.Device)
    assert DEVICE_STR_CODEC is mst.DEVICE_STR_CODEC
    dev = Device("cuda:2")
    assert dev.device_type == DeviceType.CUDA
    assert dev.index == 2
    custom_dev = Device("dev")
    assert custom_dev.type == "dev"
    assert repr(custom_dev) == "Device(dev:0)"

    assert is_mock_with_attrs(dev, "device_type") is False

    assert AuxData is mst.AuxData
    assert BOOL_ALL_MONOID is mst.BOOL_ALL_MONOID
    assert BOOL_ANY_MONOID is mst.BOOL_ANY_MONOID
    assert isinstance(COMPILER_PYTREE_REGISTRY, PyTreeRegistry)
    assert PyTreeRegistry is mst.PyTreeRegistry

    assert TangentKind is mst.TangentKind
    assert ScalarTangentElem is mst.ScalarTangentElem
    assert SCALAR_TANGENT_MONOID is mst.SCALAR_TANGENT_MONOID

    assert ShardingLatticeElem is mst.ShardingLatticeElem
    assert SHARDING_LATTICE is mst.SHARDING_LATTICE
    assert COMPILER_SHARDING_PRETTY.render(SHARDING_LATTICE.bottom()) == "Sharding(⊥:replicated)"
    assert COMPILER_SHARDING_PRETTY.render(SHARDING_LATTICE.top()) == "Sharding(⊤)"
    assert COMPILER_SHARDING_PRETTY.render(ShardingLatticeElem(axes=("dp", None))) == "Sharding(dp, *)"

    assert SpatialLayout is mst.SpatialLayout
    assert ConvKernelLayout is mst.ConvKernelLayout
    assert StateParadigm is mst.StateParadigm
    assert PartialIso is mst.PartialIso


def test_tier0_iso_and_odl_schemas_unification() -> None:
    """Verify `CheckedIso` adapters, `UTF8_BYTES_STR_CODEC`, and ODL schema models match Tier-0."""
    id_iso: CheckedIso[str, str] = identity_checked_iso()
    utf8_iso: CheckedIso[str, bytes] = codec_to_checked_iso(UTF8_BYTES_STR_CODEC)
    composed = compose_checked_iso(id_iso, utf8_iso)
    encoded = composed.to_target("hello")
    assert isinstance(encoded, Ok) and encoded.value == b"hello"
    decoded = invert_checked_iso(composed).to_target(b"hello")
    assert isinstance(decoded, Ok) and decoded.value == "hello"
    bad_bytes = utf8_iso.from_target(b"\xff")
    assert isinstance(bad_bytes, Err)

    assert issubclass(OperationDefinitionModel, mst.OperationDefinitionModel)
    assert BackendMappingRuleModel is mst.BackendMappingRuleModel
    assert OpSignatureModel is mst.OpSignatureModel
    assert DtypeRulesModel is mst.DtypeRulesModel
    assert ShapeSignatureModel is mst.ShapeSignatureModel
    assert InvariantsModel is mst.InvariantsModel
    assert AutodiffConfig is mst.AutodiffConfig
    assert KwargTranslation is mst.KwargTranslation
    assert OpMappingSchema is mst.OpMappingSchema
    assert BackendMappingSchema is mst.BackendMappingSchema
    assert UTF8_BYTES_STR_CODEC is mst.UTF8_BYTES_STR_CODEC
