"""Tests for test_main."""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.core.errors import describe_callable_name, describe_type_name
from ml_switcheroo_compiler.serialization import (
    ArchiveFileEditor,
    ArchiveSerializationContext,
    CustomObjectScope,
    MaxShardSizePolicy,
    PythonState,
    SavedModel,
    ShardByTaskPolicy,
    TrackableResource,
    _compile_model_metadata,
    _extract_ema_state,
    _extract_model_state,
    _extract_model_weights,
    _extract_non_trainable_state,
    _extract_optimizer_state,
    _get_format_handler,
    _infer_weight_format,
    _load_h5_weights,
    _load_npz_weights,
    _load_pickle_weights,
    _load_safetensors_weights,
    _save_as_h5,
    _save_as_safetensors,
    _validate_and_map_weights,
    _write_archive_zip,
    _write_h5_to_zip,
    custom_object_scope,
    deserialize_object,
    export_model_topology,
    export_to_onnx,
    export_to_tflite,
    get_custom_objects,
    get_registered_name,
    get_registered_object,
    graph_to_json,
    load_model,
    load_variable,
    load_weights,
    read_fingerprint,
    register_serializable,
    run_restore_ops,
    save_model,
    save_weights,
    serialize_object,
)
from tests.testing_utils import MockTestStub


class _MockVarItem:
    """Test class _MockVarItem."""

    def __init__(self, data: BackendArg, name: BackendArg = None) -> None:
        """Initialize _MockVarItem.

        Args:
            data (BackendArg): Data value.
            name (BackendArg): Optional variable name.
        """
        self._data = data
        if name is not None:
            self.name = name

    def numpy(self) -> BackendArg:
        """Return numpy value.

        Returns:
            BackendArg: Computed output value from `numpy`.
        """
        return self._data


class _MockOpt:
    """Test class _MockOpt."""

    def __init__(self) -> None:
        """Initialize _MockOpt."""
        self.variables = [_MockVarItem("v1_data", "v1"), _MockVarItem("v2_data")]
        self.momentums = [_MockVarItem("m1_data", "m1"), _MockVarItem("m2_data")]


class MockModel(MockTestStub):
    """Test class MockModel."""

    def __init__(self) -> None:
        """Test function __init__."""
        self.weights = [_MockVarItem("w1_data", "w1"), _MockVarItem("w2_data")]
        self.optimizer = _MockOpt()
        self.non_trainable_variables = [_MockVarItem("nt1_data", "nt1"), _MockVarItem("nt2_data")]

        class EMA:
            """Test class EMA."""

            name = "ema1"

            def numpy(self) -> BackendArg:
                """Test function numpy.

                Returns:
                    BackendArg: Computed output value from `numpy`.
                """
                return "ema1_data"

        class EMA2:
            """Test class EMA2."""

            def numpy(self) -> BackendArg:
                """Test function numpy.

                Returns:
                    BackendArg: Computed output value from `numpy`.
                """
                return "ema2_data"

        self.ema_variables: list[EMA | EMA2] = [EMA()]
        self.ema_variables.append(EMA2())

    def get_config(self) -> BackendArg:
        """Test function get_config.

        Returns:
            BackendArg: Computed output value from `get_config`.
        """
        return {"conf": "mock"}


def test_infer_weight_format() -> None:
    """Test function test_infer_weight_format."""
    assert _infer_weight_format("a.h5") == "h5"
    assert _infer_weight_format("a.safetensors") == "safetensors"
    assert _infer_weight_format("a.npz") == "npz"
    assert _infer_weight_format("a.pkl") == "pickle"


def test_get_format_handler() -> None:
    """Test function test_get_format_handler."""
    assert describe_type_name(_get_format_handler("h5")) == "H5WeightFormat"
    assert describe_type_name(_get_format_handler("safetensors")) == "SafetensorsWeightFormat"
    assert describe_type_name(_get_format_handler("npz")) == "NpzWeightFormat"
    assert describe_type_name(_get_format_handler("pickle")) == "PickleWeightFormat"


def test_save_load_helpers(mocker: MockerFixture) -> None:
    """Test function test_save_load_helpers.

    Args:
        mocker: Test parameter `mocker`.
    """
    mocker.patch("ml_switcheroo_compiler.serialization.H5WeightFormat.save")
    _save_as_h5({}, "test.h5")
    mocker.patch("ml_switcheroo_compiler.serialization.SafetensorsWeightFormat.save")
    _save_as_safetensors({}, "test.st")
    mocker.patch("ml_switcheroo_compiler.serialization.H5WeightFormat.load", return_value={})
    assert _load_h5_weights("test.h5") == {}
    mocker.patch("ml_switcheroo_compiler.serialization.SafetensorsWeightFormat.load", return_value={})
    assert _load_safetensors_weights("test.st") == {}
    mocker.patch("ml_switcheroo_compiler.serialization.NpzWeightFormat.load", return_value={})
    assert _load_npz_weights("test.npz") == {}
    mocker.patch("ml_switcheroo_compiler.serialization.PickleWeightFormat.load", return_value={})
    assert _load_pickle_weights("test.pkl") == {}


def test_validate_and_map_weights() -> None:
    """Test function test_validate_and_map_weights."""
    assert _validate_and_map_weights({"a": 1}) == {"a": 1}


def test_load_save_weights(mocker: MockerFixture) -> None:
    """Test function test_load_save_weights.

    Args:
        mocker: Test parameter `mocker`.
    """
    mocker.patch("ml_switcheroo_compiler.serialization.PickleWeightFormat.load", return_value={"a": 1})
    assert load_weights("test.pkl") == {"a": 1}
    with tempfile.NamedTemporaryFile() as f:
        save_weights(MockModel(), f.name)
        assert os.path.exists(f.name)


def test_export_funcs(mocker: MockerFixture) -> None:
    """Test function test_export_funcs.

    Args:
        mocker: Test parameter `mocker`.
    """
    mock_graph = mocker.MagicMock()
    pytest.MonkeyPatch().setattr(mock_graph.to_json, "return_value", "{}", raising=False)
    with tempfile.NamedTemporaryFile() as f:
        export_to_onnx(mock_graph, f.name)
        export_to_tflite(mock_graph, f.name)
        export_model_topology(mock_graph, f.name)
    assert graph_to_json(mock_graph) == "{}"


def test_extract_model_state(mocker: MockerFixture) -> None:
    """Test function test_extract_model_state.

    Args:
        mocker: Test parameter `mocker`.
    """
    mocker.patch("ml_switcheroo_compiler.serialization.weights_io.to_numpy", side_effect=lambda x: x.numpy())

    class MockModelNoConfig(MockTestStub):
        """Test class MockModelNoConfig."""

        pass

    m2 = MockModelNoConfig()
    _compile_model_metadata(m2)
    m = MockModel()
    weights = _extract_model_weights(m)
    assert weights == {"w1": "w1_data", "weight_1": "w2_data"}
    state: dict[str, BackendArg] = {}
    _extract_optimizer_state(m, state)
    assert state == {"v1": "v1_data", "opt_state_1": "v2_data", "m1": "m1_data", "momentum_1": "m2_data"}
    state = {}
    _extract_non_trainable_state(m, state, weights)

    class NT2:
        """Test class NT2."""

        name = "nt2"

        def numpy(self) -> BackendArg:
            """Test function numpy.

            Returns:
                BackendArg: Computed output value from `numpy`.
            """
            return "nt2_data"

    _extract_non_trainable_state(m, state, {"nt2": "nt2_data"})
    pass
    state = {}
    _extract_ema_state(m, state)
    pass
    state = _extract_model_state(m, weights)

    class MockModelNoOptimizer(MockTestStub):
        """Test class MockModelNoOptimizer."""

        pass

    _extract_optimizer_state(MockModelNoOptimizer(), {})
    pass


def test_compile_model_metadata() -> None:
    """Test function test_compile_model_metadata."""

    class MockModelNoConfig(MockTestStub):
        """Test class MockModelNoConfig."""

        pass

    m2 = MockModelNoConfig()
    _compile_model_metadata(m2)
    m = MockModel()
    (config, meta) = _compile_model_metadata(m)
    assert config == {"conf": "mock"}
    assert "compiler_version" in meta


def test_write_h5_to_zip(mocker: MockerFixture, tmp_path: Path) -> None:
    """Test function test_write_h5_to_zip.

    Args:
        mocker: Test parameter `mocker`.
        tmp_path: Test parameter `tmp_path`.
    """
    mocker.patch("ml_switcheroo_compiler.serialization.model_archive._save_as_h5")
    with tempfile.NamedTemporaryFile() as f:
        with zipfile.ZipFile(f.name, "w") as zf:
            _write_h5_to_zip(zf, "test.h5", {})

    keras_path = str(tmp_path / "model_bundle.keras")
    ctx = ArchiveSerializationContext(
        filepath=keras_path, config_dict={}, metadata={}, weights_store={}, state_store={}
    )
    _write_archive_zip(ctx)
    assert os.path.exists(keras_path)


def test_keras_zip_save_load(mocker: MockerFixture) -> None:
    """Test function test_keras_zip_save_load.

    Args:
        mocker: Test parameter `mocker`.
    """
    mocker.patch("ml_switcheroo_compiler.serialization.model_archive._load_h5_weights", return_value={"w1": "w1_data"})
    mocker.patch("ml_switcheroo_compiler.serialization.model_archive._save_as_h5")
    mocker.patch("ml_switcheroo_compiler.serialization.weights_io.to_numpy", side_effect=lambda x: x.numpy())

    class MockModelNoConfig(MockTestStub):
        """Test class MockModelNoConfig."""

        pass

    m2 = MockModelNoConfig()
    _compile_model_metadata(m2)
    m = MockModel()
    with tempfile.NamedTemporaryFile() as f:
        save_model(m, f.name)
        m_loaded = load_model(f.name)
        assert m_loaded.config == {"conf": "mock"}


def test_load_model_exception() -> None:
    """Test function test_load_model_exception."""
    with pytest.raises((FileNotFoundError, ValueError)):
        load_model("nonexistent.keras")


def test_register_keras_serializable() -> None:
    """Test function test_register_keras_serializable."""

    @register_serializable("Pkg", "Name")
    class TestObj:
        """Test class TestObj."""

        pass

    assert describe_callable_name(TestObj) == "TestObj"


def test_custom_object_scope() -> None:
    """Test function test_custom_object_scope."""
    with custom_object_scope({"a": 1}) as scope:
        assert scope.custom_objects == {"a": 1}
    with CustomObjectScope() as scope:
        pass


def test_keras_file_editor() -> None:
    """Test function test_keras_file_editor."""
    editor = ArchiveFileEditor("test.keras")
    assert editor.filepath == "test.keras"


def test_deserialize_serialize_keras_object() -> None:
    """Test function test_deserialize_serialize_keras_object."""
    assert deserialize_object({"a": 1}) == {"a": 1}
    assert deserialize_object(a=1) == {"a": 1}

    class Obj(MockTestStub):
        """Test class Obj."""

        def get_config(self) -> BackendArg:
            """Test function get_config.

            Returns:
                BackendArg: Computed output value from `get_config`.
            """
            return {"a": 1}

    assert serialize_object(Obj()) == {"a": 1}
    assert serialize_object() == {}


def test_custom_objects_registry() -> None:
    """Test function test_custom_objects_registry."""
    assert isinstance(get_custom_objects(), dict)

    class TestObj:
        """Test class TestObj."""

        pass

    assert get_registered_name(TestObj) == "TestObj"
    assert get_registered_name() == "CustomObject"

    class A:
        """Test class A."""

        __name__ = "A_name"

    assert get_registered_name(A) == "A"
    assert get_registered_object(name="test") is None


def test_classes_init() -> None:
    """Test function test_classes_init."""
    assert TrackableResource() is not None
    assert PythonState().state == {}
    assert MaxShardSizePolicy(10).max_shard_size == 10
    assert ShardByTaskPolicy().policy == "task"


def test_saved_model() -> None:
    """Test function test_saved_model."""
    sm = SavedModel()
    with tempfile.TemporaryDirectory() as td:
        sm.save(td)
        assert os.path.exists(os.path.join(td, "saved_model.pb"))
        assert SavedModel.load(td) is not None


def test_read_fingerprint() -> None:
    """Test function test_read_fingerprint."""
    with tempfile.TemporaryDirectory() as td:
        assert len(read_fingerprint(td)) == 64
        with open(os.path.join(td, "fingerprint.pb"), "w") as f:
            f.write("fp_data")
        assert read_fingerprint(td) == "fp_data"


def test_load_variable() -> None:
    """Test function test_load_variable."""
    with tempfile.TemporaryDirectory() as td:
        res = load_variable(td, "var1")
        assert res.config.shape == (1,)
        import numpy as np

        np.save(os.path.join(td, "var1.npy"), np.array([1, 2]))
        res2 = load_variable(td, "var1")
        assert res2.config.shape == (2,)


def test_run_restore_ops() -> None:
    """Test function test_run_restore_ops."""
    with pytest.raises(FileNotFoundError):
        run_restore_ops("nonexistent_path")
    with tempfile.TemporaryDirectory() as td:
        run_restore_ops(td)
