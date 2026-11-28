"""Unit tests for closed CompilerDomainError ADT, boundary exceptions, and frozen template loading."""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest
from ml_switcheroo_ir import (
    CodecError,
    Err,
    GraphCycleDiagnosticError,
    NodeId,
    Ok,
    OpName,
)

import ml_switcheroo_compiler.core.errors as err_mod
from ml_switcheroo_compiler.core.errors import (
    COMPILER_DOMAIN_ERROR_EQ,
    COMPILER_DOMAIN_ERROR_PRETTY,
    ArchiveCodecFault,
    AutodiffError,
    AutodiffFault,
    AutodiffLinkageError,
    BackendCapabilityFault,
    BackendDecouplingError,
    BackendEmitFault,
    BackendNotSupportedError,
    CapabilityKind,
    CompilationError,
    CompilerDomainError,
    CompilerError,
    DependencyViolationError,
    DistributedTopologyFault,
    DTypePromotionError,
    DTypeValidationError,
    EvaluationError,
    FrontendBoundaryViolationError,
    FrontendLiftFault,
    InterpreterEvalFault,
    InvariantViolationFault,
    IrUpstreamFault,
    MissingJVPRuleError,
    PassExecutionFault,
    ShapeDTypeFault,
    ShapeInferenceError,
    ShapeMismatchError,
    SnapshotGroundingError,
    SwitcherooError,
    SymbolicDifferentiationError,
    TracingError,
    UnimplementedMathError,
    _opt_node_id,
    _opt_op_name,
    format_compiler_domain_error,
    load_error_templates,
    raise_compiler_boundary,
    to_compiler_boundary_exception,
)


def test_error_subclasses_and_context_metadata() -> None:
    """Verify all compiler error classes inherit from CompilerError, attach domain_error, and format metadata."""
    assert SwitcherooError is CompilerError

    base_err = SwitcherooError("Direct message")
    assert str(base_err) == "Direct message"
    assert isinstance(base_err.domain_error, InvariantViolationFault)

    trace_only_err = CompilerError("", trace_context="trace_only")
    assert str(trace_only_err) == "Context: trace_only"
    assert isinstance(trace_only_err.domain_error, InvariantViolationFault)
    assert trace_only_err.domain_error.context == "trace_only"

    ctx_err = CompilerError(
        "Ctx msg",
        node_id="n1",
        op_type="Add",
        backend_target="numpy",
        trace_context="line 1",
    )
    rendered = str(ctx_err)
    assert rendered == "Ctx msg | Node ID: n1 | Op Type: Add | Backend: numpy | Context: line 1"
    assert ctx_err.node_id == "n1"
    assert ctx_err.op_type == "Add"
    assert ctx_err.backend_target == "numpy"
    assert ctx_err.trace_context == "line 1"

    assert _opt_node_id("n1") == NodeId("n1")
    assert _opt_node_id(None) is None
    assert _opt_op_name("Add") == OpName("Add")
    assert _opt_op_name("") is None

    error_classes: list[type[CompilerError]] = [
        FrontendBoundaryViolationError,
        BackendDecouplingError,
        DependencyViolationError,
        UnimplementedMathError,
        AutodiffError,
        ShapeInferenceError,
        SnapshotGroundingError,
        TracingError,
        CompilationError,
        ShapeMismatchError,
        DTypePromotionError,
        DTypeValidationError,
        BackendNotSupportedError,
        MissingJVPRuleError,
        EvaluationError,
        AutodiffLinkageError,
        SymbolicDifferentiationError,
    ]
    for cls in error_classes:
        inst = cls("Test error")
        assert isinstance(inst, CompilerError)
        assert str(inst) == "Test error"


def test_compiler_domain_error_adt_formatting_and_boundary_raising() -> None:
    """Verify exhaustive formatting, Eq/Pretty witnesses, and raise_compiler_boundary across all 11 variants."""
    nid = NodeId("node_1")
    op = OpName("MatMul")
    variants: tuple[tuple[CompilerDomainError, type[CompilerError], str], ...] = (
        (
            IrUpstreamFault(GraphCycleDiagnosticError(cycle_nodes=(nid,), message="cycle")),
            CompilationError,
            "IrUpstreamFault:",
        ),
        (
            FrontendLiftFault(source_span=(10, 4), node_type="IfExp", reason="dynamic predicate"),
            TracingError,
            "FrontendLiftFault[IfExp@10:4]: dynamic predicate",
        ),
        (
            FrontendLiftFault(source_span=None, node_type="While", reason="unbounded"),
            TracingError,
            "FrontendLiftFault[While]: unbounded",
        ),
        (
            PassExecutionFault(pass_name="dce", node_id=nid, op_type=op, reason="dangling"),
            CompilationError,
            "PassExecutionFault[dce] (node=node_1, op=MatMul): dangling",
        ),
        (
            PassExecutionFault(pass_name="cse", node_id=None, op_type=None, reason="empty"),
            CompilationError,
            "PassExecutionFault[cse]: empty",
        ),
        (
            ShapeDTypeFault(node_id=nid, op_type=op, expected="(2, 3)", actual="(2, 4)", reason="mismatch"),
            ShapeMismatchError,
            "ShapeDTypeFault (node=node_1, op=MatMul): expected (2, 3), got (2, 4) (mismatch)",
        ),
        (
            AutodiffFault(mode="vjp", op_type=op, node_id=nid, reason="missing rule"),
            AutodiffError,
            "AutodiffFault[vjp] (node=node_1, op=MatMul): missing rule",
        ),
        (
            BackendCapabilityFault(
                backend="onnx",
                missing_capability=CapabilityKind.CORE_EAGER,
                op_type=op,
                reason="offline only",
            ),
            BackendNotSupportedError,
            "BackendCapabilityFault[backend=onnx, capability=core_eager, op=MatMul]: offline only",
        ),
        (
            BackendCapabilityFault(
                backend="onnx",
                missing_capability=CapabilityKind.CODE_EMIT,
                op_type=None,
                reason="missing",
            ),
            BackendNotSupportedError,
            "BackendCapabilityFault[backend=onnx, capability=code_emit]: missing",
        ),
        (
            BackendEmitFault(backend="jax", node_id=nid, op_type=op, reason="emit failed"),
            CompilationError,
            "BackendEmitFault[jax] (node=node_1, op=MatMul): emit failed",
        ),
        (
            BackendEmitFault(backend="jax", node_id=None, op_type=None, reason="root failed"),
            CompilationError,
            "BackendEmitFault[jax]: root failed",
        ),
        (
            InterpreterEvalFault(node_id=nid, op_type=op, reason="unbound"),
            EvaluationError,
            "InterpreterEvalFault (node=node_1, op=MatMul): unbound",
        ),
        (
            InterpreterEvalFault(node_id=None, op_type=None, reason="missing output"),
            EvaluationError,
            "InterpreterEvalFault: missing output",
        ),
        (
            DistributedTopologyFault(mesh_axes=("dp", "tp"), reason="axis rank mismatch"),
            CompilationError,
            "DistributedTopologyFault[axes=(dp, tp)]: axis rank mismatch",
        ),
        (
            ArchiveCodecFault(
                CodecError(
                    path=("nodes",),
                    expected="LogicalGraph",
                    actual_description="str",
                    message="bad json",
                )
            ),
            CompilationError,
            "ArchiveCodecFault:",
        ),
        (
            InvariantViolationFault(subsystem="grad.jit", invariant="non_empty", context="empty args"),
            CompilerError,
            "InvariantViolationFault[grad.jit:non_empty]: empty args",
        ),
    )

    assert raise_compiler_boundary(Ok(42)) == 42

    for variant, expected_cls, expected_substr in variants:
        assert COMPILER_DOMAIN_ERROR_EQ.eq(variant, variant)
        text = COMPILER_DOMAIN_ERROR_PRETTY.render(variant)
        assert expected_substr in text
        assert format_compiler_domain_error(variant) == text
        exc = to_compiler_boundary_exception(variant)
        assert isinstance(exc, expected_cls)
        assert exc.domain_error == variant
        direct_from_domain = CompilerError(domain_error=variant)
        assert expected_substr in str(direct_from_domain)
        with pytest.raises(expected_cls) as exc_info:
            raise_compiler_boundary(Err(variant))
        assert exc_info.value.domain_error == variant


def test_error_templates_from_yaml_and_fallbacks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify frozen MappingProxyType YAML template loading, keyword formatting, and missing/non-dict YAML fallbacks.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
        tmp_path (Path): Temporary directory fixture.
    """
    load_error_templates.cache_clear()
    templates = load_error_templates()
    assert "ShapeMismatchError" in templates

    err_shape = ShapeMismatchError(shape1="[2, 3]", shape2="[2, 4]")
    assert str(err_shape) == "Shape mismatch during static inference: [2, 3] != [2, 4]"

    err_missing_kw = ShapeMismatchError(shape1="[2, 3]")
    assert str(err_missing_kw) == "Shape mismatch during static inference: {shape1} != {shape2}"

    err_explicit = ShapeMismatchError(message="explicit override", shape1="[1]", shape2="[2]")
    assert str(err_explicit) == "explicit override"

    monkeypatch.setattr(
        err_mod,
        "load_error_templates",
        lambda: types.MappingProxyType({"SwitcherooError": "Generic: {detail}"}),
    )
    err_fallback = SwitcherooError(detail="bad_input")
    assert str(err_fallback) == "Generic: bad_input"

    # Also test non-dict YAML and missing YAML branches on load_error_templates itself
    non_dict_yaml = tmp_path / "error_messages.yaml"
    non_dict_yaml.write_text(os.linesep.join(["- item1", "- item2"]), encoding="utf-8")
    monkeypatch.undo()
    load_error_templates.cache_clear()
    monkeypatch.setattr(os.path, "dirname", lambda _p: str(tmp_path))
    assert dict(load_error_templates()) == {}

    load_error_templates.cache_clear()
    non_dict_yaml.unlink()
    assert dict(load_error_templates()) == {}
    load_error_templates.cache_clear()
