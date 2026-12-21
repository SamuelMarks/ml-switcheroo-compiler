"""Validation test suite asserting static grounding of backend mappings against framework snapshots."""

from __future__ import annotations

import typing

import pytest
from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_compiler._manifests import get_manifest_dict
from ml_switcheroo_compiler.backends.snapshot_grounding import (
    GroundingValidationError,
    SnapshotGroundingEngine,
)
from scripts.validate_backend_mappings import (
    BUILTIN_OPS,
    extract_endpoints_from_ast,
    resolve_api_endpoint,
)

if typing.TYPE_CHECKING:
    pass


def _check_op_spec_grounding(
    backend_name: str,
    op_name: str,
    spec: dict[str, JsonValue],
    source_id: str,
    engine: SnapshotGroundingEngine,
) -> list[str]:
    """Validate target_api and ast_template in a single operation mapping spec.

    Args:
        backend_name (str): Target backend name.
        op_name (str): Canonical operation name.
        spec (dict[str, JsonValue]): Operation mapping specification dictionary.
        source_id (str): Source manifest identifier.
        engine (SnapshotGroundingEngine): Snapshot grounding engine instance.

    Returns:
        list[str]: List of unverified endpoint error strings.
    """
    unverified: list[str] = []
    target_api: str = str(spec.get("target_api") or "")
    if target_api and target_api != "custom_op":
        clean: str = target_api.strip("'\"").split("(")[0].strip()
        if clean and not clean.startswith("{") and not resolve_api_endpoint(clean, backend_name, engine):
            unverified.append(f"{backend_name}::{op_name} -> {clean} ({source_id})")

    ast_template: str = str(spec.get("ast_template") or "")
    if ast_template and ast_template != "custom_op":
        calls = extract_endpoints_from_ast(ast_template, backend_name)
        for ep, _, _ in calls:
            clean = ep.split("(")[0].strip()
            is_helper = (
                clean in BUILTIN_OPS
                or clean.startswith("_")
                or f"{backend_name}_" in clean
                or "prefix" in clean
                or f"_{backend_name}" in clean
                or (backend_name == "numpy" and clean.startswith("np_"))
            )
            if clean and not is_helper and not resolve_api_endpoint(clean, backend_name, engine):
                unverified.append(f"{backend_name}::{op_name} [template] -> {clean} ({source_id})")
    return unverified


def _check_backend_manifest_grounding(
    backend_name: str,
    data: JsonValue,
    engine: SnapshotGroundingEngine,
) -> list[str]:
    """Validate all operations inside a single backend entry of `backend_mappings`.

    Args:
        backend_name (str): Backend identifier.
        data (JsonValue): Raw backend manifest entry.
        engine (SnapshotGroundingEngine): Snapshot grounding engine instance.

    Returns:
        list[str]: List of unverified endpoint error strings.
    """
    if backend_name not in engine.config.targets:
        return []
    if engine.config.targets[backend_name].status == "missing_upstream":
        return []
    if not isinstance(data, dict):
        return []

    ops = data.get("operations", data)
    if not isinstance(ops, dict):
        return []

    unverified: list[str] = []
    for op_name, spec in ops.items():
        if isinstance(spec, dict):
            if (
                ("generator_template" in spec or "mixin_template" in spec)
                and "ast_template" not in spec
                and "custom_code" not in spec
                and (
                    spec.get("target_api") == spec.get("generator_template")
                    or spec.get("target_api") == spec.get("mixin_template")
                )
            ):
                continue
            unverified.extend(
                _check_op_spec_grounding(
                    backend_name,
                    str(op_name),
                    spec,
                    f"backend_mappings[{backend_name}]",
                    engine,
                )
            )
    return unverified


def test_all_backend_mappings_snapshot_grounded() -> None:
    """Assert that declared `backend_mappings` manifest entries resolve against framework snapshots."""
    engine: SnapshotGroundingEngine = SnapshotGroundingEngine()
    mappings_manifest = get_manifest_dict("backend_mappings")
    total_ops = sum(
        len(ops)
        for v in mappings_manifest.values()
        if isinstance(v, dict)
        for ops in (v.get("operations"),)
        if isinstance(ops, dict)
    )
    assert total_ops > 100, f"Expected >100 mapped operations, found {total_ops}"

    unverified_endpoints: list[str] = []
    for backend_name, data in sorted(mappings_manifest.items()):
        unverified_endpoints.extend(_check_backend_manifest_grounding(backend_name, data, engine))

    err_msg: str = "\n".join(unverified_endpoints[:20])
    assert not unverified_endpoints, f"Found {len(unverified_endpoints)} unverified endpoints:\n{err_msg}"


def test_validate_parameter_contract_positional_and_kwargs() -> None:
    """Test parameter positions, kinds, and keywords validation in SnapshotGroundingEngine."""
    engine: SnapshotGroundingEngine = SnapshotGroundingEngine()

    # Valid call to torch.matmul(input, other)
    errors = engine.validate_parameter_contract("pytorch", "torch.matmul", 2, [])
    assert not errors

    # Valid call to torch.matmul with out keyword
    errors = engine.validate_parameter_contract("pytorch", "torch.matmul", 2, ["out"])
    assert not errors

    # Too many positional arguments to torch.matmul (max 2)
    errors = engine.validate_parameter_contract("pytorch", "torch.matmul", 5, [])
    assert len(errors) == 1
    assert "Too many positional arguments" in errors[0]

    # Unknown keyword argument to torch.matmul
    errors = engine.validate_parameter_contract("pytorch", "torch.matmul", 2, ["nonexistent_kwarg_123"])
    assert len(errors) == 1
    assert "Unknown keyword argument" in errors[0]


def test_validate_parameter_contract_discrepancy_detection() -> None:
    """Test detection of framework discrepancy pairs (dim vs axis)."""
    engine: SnapshotGroundingEngine = SnapshotGroundingEngine()

    # PyTorch sum expects 'dim', not 'axis'
    errors = engine.validate_parameter_contract("pytorch", "torch.sum", 1, ["axis"])
    assert any("does not accept keyword 'axis'. Did you mean 'dim'?" in e for e in errors)

    # NumPy sum expects 'axis', not 'dim'
    np_errors = engine.validate_parameter_contract("numpy", "numpy.sum", 1, ["dim"])
    assert any("does not accept keyword 'dim'. Did you mean 'axis'?" in e for e in np_errors)


def test_validate_parameter_contract_raise_on_error() -> None:
    """Test GroundingValidationError is raised when raise_on_error is True."""
    engine: SnapshotGroundingEngine = SnapshotGroundingEngine()

    with pytest.raises(GroundingValidationError) as exc_info:
        engine.validate_parameter_contract("pytorch", "torch.matmul", 10, ["fake_kw"], raise_on_error=True)

    assert "Too many positional arguments" in str(exc_info.value)


def test_all_backend_mappings_zero_parameter_hallucinations() -> None:
    """Validate that 100% of all backend mapping files have zero parameter hallucinations."""
    from scripts.validate_parameters import validate_backend_mappings_parameters

    engine: SnapshotGroundingEngine = SnapshotGroundingEngine()
    errors: list[str] = validate_backend_mappings_parameters(engine)
    assert not errors, "Detected parameter hallucinations in backend mappings:\n" + "\n".join(errors)
