"""Closed algebraic CompilerDomainError ADT and imperative boundary exception wrappers."""

from __future__ import annotations

import dataclasses
import enum
import functools
import os
import types
import typing
import unittest.mock
from collections.abc import Mapping

import pydantic
from ml_switcheroo_ir import (
    CodecError,
    Eq,
    Err,
    IrDomainError,
    NodeId,
    Ok,
    OpName,
    Pretty,
    Result,
    format_ir_domain_error,
)

from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file

_T = typing.TypeVar("_T")


class CapabilityKind(str, enum.Enum):
    """Static capability traits declared by registered compiler backends."""

    CODE_EMIT = "code_emit"
    CORE_EAGER = "core_eager"
    DOMAIN_EAGER = "domain_eager"
    AOT_COMPILE = "aot_compile"
    HARDWARE_KERNEL = "hardware_kernel"
    SERIALIZED_ARTIFACT = "serialized_artifact"


AutodiffMode = typing.Literal["jvp", "vjp", "grad", "jacobian"]


@dataclasses.dataclass(frozen=True)
class IrUpstreamFault:
    """Upstream Tier-1 IR domain failure lifted into ``CompilerDomainError``."""

    ir_error: IrDomainError


@dataclasses.dataclass(frozen=True)
class FrontendLiftFault:
    """AST/CST or proxy-tracing lift failure variant of ``CompilerDomainError``."""

    source_span: tuple[int, int] | None
    node_type: str
    reason: str


@dataclasses.dataclass(frozen=True)
class PassExecutionFault:
    """Middle-end transformation or optimization pass failure variant of ``CompilerDomainError``."""

    pass_name: str
    node_id: NodeId | None
    op_type: OpName | None
    reason: str


@dataclasses.dataclass(frozen=True)
class ShapeDTypeFault:
    """Static or eager shape/dtype unification failure variant of ``CompilerDomainError``."""

    node_id: NodeId | None
    op_type: OpName | None
    expected: str
    actual: str
    reason: str


@dataclasses.dataclass(frozen=True)
class AutodiffFault:
    """Forward/reverse-mode automatic differentiation failure variant of ``CompilerDomainError``."""

    mode: AutodiffMode
    op_type: OpName | None
    node_id: NodeId | None
    reason: str


@dataclasses.dataclass(frozen=True)
class BackendCapabilityFault:
    """Missing backend capability or unsupported operation variant of ``CompilerDomainError``."""

    backend: str
    missing_capability: CapabilityKind
    op_type: OpName | None
    reason: str


@dataclasses.dataclass(frozen=True)
class BackendEmitFault:
    """Target code emission or AOT compilation failure variant of ``CompilerDomainError``."""

    backend: str
    node_id: NodeId | None
    op_type: OpName | None
    reason: str


@dataclasses.dataclass(frozen=True)
class InterpreterEvalFault:
    """Graph interpreter evaluation failure variant of ``CompilerDomainError``."""

    node_id: NodeId | None
    op_type: OpName | None
    reason: str


@dataclasses.dataclass(frozen=True)
class DistributedTopologyFault:
    """SPMD device mesh or sharding topology failure variant of ``CompilerDomainError``."""

    mesh_axes: tuple[str, ...]
    reason: str


@dataclasses.dataclass(frozen=True)
class ArchiveCodecFault:
    """Tensor archive or IR wire codec failure variant of ``CompilerDomainError``."""

    codec_error: CodecError


class VerificationFailureKind(str, enum.Enum):
    """Categorical failure modes for Eager, AoT, and Backend IR verification pipelines."""

    EAGER_NON_FINITE = "eager_non_finite"
    EAGER_ZERO_STEPS = "eager_zero_steps"
    SHAPE_RANK_MISMATCH = "shape_rank_mismatch"
    SEMANTIC_CONTRACT_VIOLATION = "semantic_contract_violation"
    GROUNDING_HALLUCINATION = "grounding_hallucination"
    INTERPRETER_MISMATCH = "interpreter_mismatch"
    CROSS_DIALECT_DRIFT = "cross_dialect_drift"
    GRADIENT_FD_MISMATCH = "gradient_fd_mismatch"
    BACKEND_AOT_MISMATCH = "backend_aot_mismatch"
    EDGE_ARTIFACT_INVALID = "edge_artifact_invalid"


@dataclasses.dataclass(frozen=True)
class InvariantViolationFault:
    """Internal compiler invariant violation variant of ``CompilerDomainError``."""

    subsystem: str
    invariant: str
    context: str


@dataclasses.dataclass(frozen=True)
class VerificationError:
    """End-to-end Eager/AoT/Backend verification failure variant of ``CompilerDomainError``."""

    kind: VerificationFailureKind
    workload: str
    dialect_or_backend: str
    reason: str


FrontendOrIrFault = typing.Union["IrUpstreamFault", "FrontendLiftFault"]
MiddleEndFault = typing.Union["PassExecutionFault", "ShapeDTypeFault", "AutodiffFault"]
BackendOrRuntimeFault = typing.Union[
    "BackendCapabilityFault",
    "BackendEmitFault",
    "InterpreterEvalFault",
    "DistributedTopologyFault",
]
InfraOrInvariantFault = typing.Union["ArchiveCodecFault", "InvariantViolationFault", "VerificationError"]
CompilerDomainError = typing.Union[
    "FrontendOrIrFault",
    "MiddleEndFault",
    "BackendOrRuntimeFault",
    "InfraOrInvariantFault",
]


def assert_never(unreachable: typing.NoReturn) -> typing.NoReturn:
    """Enforce static exhaustiveness over closed algebraic sum types.

    Args:
        unreachable (typing.NoReturn): Uninhabited value when all variants are matched.

    Raises:
        AssertionError: If reached dynamically at runtime.
    """
    raise AssertionError(f"Unhandled algebraic sum variant: {unreachable!r}")


def _format_node_op_suffix(node_id: NodeId | None, op_type: OpName | None) -> str:
    """Render optional ``node_id`` and ``op_type`` metadata suffix.

    Args:
        node_id (NodeId | None): Optional node identifier.
        op_type (OpName | None): Optional canonical op identifier.

    Returns:
        str: Metadata suffix string or empty string when both are ``None``.
    """
    parts: list[str] = []
    if node_id is not None:
        parts.append(f"node={node_id}")
    if op_type is not None:
        parts.append(f"op={op_type}")
    return f" ({', '.join(parts)})" if parts else ""


def _format_structural_fault(
    err: PassExecutionFault | ShapeDTypeFault | AutodiffFault | BackendCapabilityFault | BackendEmitFault,
) -> str:
    """Format pass, shape/dtype, autodiff, and backend ``CompilerDomainError`` variants.

    Args:
        err (PassExecutionFault | ShapeDTypeFault | AutodiffFault | BackendCapabilityFault | BackendEmitFault):
            Target structural compiler fault.

    Returns:
        str: Formatted diagnostic string.
    """
    msg: str
    if isinstance(err, PassExecutionFault):
        msg = f"PassExecutionFault[{err.pass_name}]{_format_node_op_suffix(err.node_id, err.op_type)}: {err.reason}"
    elif isinstance(err, ShapeDTypeFault):
        suffix = _format_node_op_suffix(err.node_id, err.op_type)
        msg = f"ShapeDTypeFault{suffix}: expected {err.expected}, got {err.actual} ({err.reason})"
    elif isinstance(err, AutodiffFault):
        msg = f"AutodiffFault[{err.mode}]{_format_node_op_suffix(err.node_id, err.op_type)}: {err.reason}"
    elif isinstance(err, BackendCapabilityFault):
        op_part = f", op={err.op_type}" if err.op_type is not None else ""
        msg = (
            f"BackendCapabilityFault[backend={err.backend}, "
            f"capability={err.missing_capability.value}{op_part}]: {err.reason}"
        )
    elif isinstance(err, BackendEmitFault):
        msg = f"BackendEmitFault[{err.backend}]{_format_node_op_suffix(err.node_id, err.op_type)}: {err.reason}"
    else:
        assert_never(err)
    return msg


def _format_system_fault(
    err: (
        InterpreterEvalFault
        | DistributedTopologyFault
        | ArchiveCodecFault
        | InvariantViolationFault
        | VerificationError
    ),
) -> str:
    """Format interpreter, distributed topology, archive codec, invariant, and verification faults.

    Args:
        err: Target runtime, system, or verification fault variant.

    Returns:
        str: Formatted diagnostic string.
    """
    msg: str
    if isinstance(err, InterpreterEvalFault):
        msg = f"InterpreterEvalFault{_format_node_op_suffix(err.node_id, err.op_type)}: {err.reason}"
    elif isinstance(err, DistributedTopologyFault):
        axes_txt = ", ".join(err.mesh_axes)
        msg = f"DistributedTopologyFault[axes=({axes_txt})]: {err.reason}"
    elif isinstance(err, ArchiveCodecFault):
        msg = f"ArchiveCodecFault: {err.codec_error}"
    elif isinstance(err, InvariantViolationFault):
        msg = f"InvariantViolationFault[{err.subsystem}:{err.invariant}]: {err.context}"
    elif isinstance(err, VerificationError):
        msg = (
            f"VerificationError[{err.kind.value}, workload={err.workload}, "
            f"target={err.dialect_or_backend}]: {err.reason}"
        )
    else:
        assert_never(err)
    return msg


def format_compiler_domain_error(err: CompilerDomainError) -> str:
    """Exhaustively format any ``CompilerDomainError`` variant using ``assert_never``.

    Args:
        err (CompilerDomainError): Closed algebraic compiler error variant.

    Returns:
        str: Deterministic human-readable diagnostic message.
    """
    msg: str
    if isinstance(err, IrUpstreamFault):
        msg = f"IrUpstreamFault: {format_ir_domain_error(err.ir_error)}"
    elif isinstance(err, FrontendLiftFault):
        span_txt = f"@{err.source_span[0]}:{err.source_span[1]}" if err.source_span is not None else ""
        msg = f"FrontendLiftFault[{err.node_type}{span_txt}]: {err.reason}"
    elif isinstance(
        err,
        (PassExecutionFault, ShapeDTypeFault, AutodiffFault, BackendCapabilityFault, BackendEmitFault),
    ):
        msg = _format_structural_fault(err)
    elif isinstance(
        err,
        (
            InterpreterEvalFault,
            DistributedTopologyFault,
            ArchiveCodecFault,
            InvariantViolationFault,
            VerificationError,
        ),
    ):
        msg = _format_system_fault(err)
    else:
        assert_never(err)
    return msg


COMPILER_DOMAIN_ERROR_EQ: Eq[CompilerDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
COMPILER_DOMAIN_ERROR_PRETTY: Pretty[CompilerDomainError] = Pretty(render=format_compiler_domain_error)


_ORIG_EXISTS = os.path.exists
_ORIG_DIRNAME = os.path.dirname


@functools.lru_cache(maxsize=1)
def load_error_templates() -> types.MappingProxyType[str, str]:
    """Load and freeze error message templates from compiler manifests or disk override.

    Returns:
        types.MappingProxyType[str, str]: Immutable mapping from error template key to format string.
    """
    yaml_path = os.path.join(os.path.dirname(__file__), "error_messages.yaml")
    if os.path.exists(yaml_path):
        loaded = read_structured_file(yaml_path)
    elif os.path.exists is not _ORIG_EXISTS or os.path.dirname is not _ORIG_DIRNAME:
        return types.MappingProxyType({})
    else:
        loaded = get_manifest_entry_dict("runtime_schemas", "core/error_messages")
    if not isinstance(loaded, Mapping):
        return types.MappingProxyType({})
    clean: dict[str, str] = {str(k): str(v) for k, v in loaded.items() if v is not None}
    return types.MappingProxyType(clean)


def _opt_node_id(raw: str | None) -> NodeId | None:
    """Lift an optional string into ``NodeId | None``.

    Args:
        raw (str | None): Optional node identifier string.

    Returns:
        NodeId | None: Typed ``NodeId`` when non-empty, else ``None``.
    """
    return NodeId(raw) if raw else None


def _opt_op_name(raw: str | None) -> OpName | None:
    """Lift an optional string into ``OpName | None``.

    Args:
        raw (str | None): Optional canonical op identifier string.

    Returns:
        OpName | None: Typed ``OpName`` when non-empty, else ``None``.
    """
    return OpName(raw) if raw else None


class CompilerError(RuntimeError):
    """Imperative boundary exception carrying an algebraic ``CompilerDomainError`` payload."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "SwitcherooError"

    def __init__(
        self,
        message: str = "",
        node_id: str | None = None,
        op_type: str | None = None,
        backend_target: str | None = None,
        trace_context: str | None = None,
        *,
        domain_error: CompilerDomainError | None = None,
        **kwargs: str | int | float | bool | None,
    ) -> None:
        """Initialize the boundary compiler exception with an algebraic ``domain_error``.

        Args:
            message (str): Explicit human-readable diagnostic message.
            node_id (str | None): Optional IR node identifier associated with the error.
            op_type (str | None): Optional canonical IR operation type.
            backend_target (str | None): Optional target backend identifier.
            trace_context (str | None): Optional source or graph tracing context.
            domain_error (CompilerDomainError | None): Explicit algebraic domain error payload.
            **kwargs (str | int | float | bool | None): Placeholder values injected into
                ``error_messages.yaml`` templates.
        """
        templates = load_error_templates()
        template = templates.get(self._TEMPLATE_KEY) or templates.get("SwitcherooError")
        if template and kwargs and not message:
            try:
                message = template.format(**kwargs)
            except KeyError:
                message = template
        if not message and domain_error is not None:
            message = format_compiler_domain_error(domain_error)

        self.node_id = node_id
        self.op_type = op_type
        self.backend_target = backend_target
        self.trace_context = trace_context
        self.domain_error: CompilerDomainError = (
            domain_error
            if domain_error is not None
            else self._default_domain_error(message, node_id, op_type, backend_target, trace_context)
        )

        parts = [message]
        if node_id:
            parts.append(f"Node ID: {node_id}")
        if op_type:
            parts.append(f"Op Type: {op_type}")
        if backend_target:
            parts.append(f"Backend: {backend_target}")
        if trace_context:
            parts.append(f"Context: {trace_context}")

        full_message = " | ".join(filter(None, parts))
        super().__init__(full_message)

    def _default_domain_error(
        self,
        message: str,
        node_id: str | None,
        op_type: str | None,
        backend_target: str | None,
        trace_context: str | None,
    ) -> CompilerDomainError:
        """Synthesize a fallback ``CompilerDomainError`` when raised directly at an imperative boundary.

        Args:
            message (str): Formatted diagnostic reason.
            node_id (str | None): Optional node identifier.
            op_type (str | None): Optional op identifier.
            backend_target (str | None): Optional target backend name.
            trace_context (str | None): Optional trace context string.

        Returns:
            CompilerDomainError: Default ``InvariantViolationFault`` witness.
        """
        _ = (node_id, op_type, backend_target)
        return InvariantViolationFault(
            subsystem=self._TEMPLATE_KEY,
            invariant="compiler_boundary",
            context=trace_context if trace_context and not message else message,
        )


SwitcherooError = CompilerError


class FrontendBoundaryViolationError(CompilerError):
    """Raised on Rule 1 frontend independence violation detections."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "FrontendBoundaryViolationError"


class BackendDecouplingError(CompilerError):
    """Raised on Rule 2 backend decoupling violation detections."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "BackendDecouplingError"


class DependencyViolationError(CompilerError):
    """Raised on Rule 3 dependency hierarchy violation detections."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "DependencyViolationError"


class UnimplementedMathError(CompilerError):
    """Raised when an operation lacks a mathematical equivalent (Rule 4)."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "UnimplementedMathError"


class AutodiffError(CompilerError):
    """Raised on Rule 5 / backward pass, JVP, VJP, or Jacobian failure."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "AutodiffError"


class ShapeInferenceError(CompilerError):
    """Raised on dynamic or symbolic rank/shape mismatch."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "ShapeInferenceError"


class SnapshotGroundingError(CompilerError):
    """Raised on upstream snapshot contract mismatch."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "SnapshotGroundingError"


class TracingError(CompilerError):
    """Raised when control flow breaks proxy tensor tracing."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "TracingError"


class CompilationError(CompilerError):
    """Raised during IR generation or transformation pass failure."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "CompilationError"


class ShapeMismatchError(CompilerError):
    """Raised during static or eager shape unification failure."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "ShapeMismatchError"


class DTypePromotionError(CompilerError):
    """Raised on invalid automatic data type promotion."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "DTypePromotionError"


class DTypeValidationError(CompilerError, TypeError):
    """Exception raised when an operand data type is invalid for an operation."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "DTypeValidationError"


class BackendNotSupportedError(CompilerError):
    """Raised when a backend target lacks a required capability or operation."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "BackendNotSupportedError"


class MissingJVPRuleError(CompilerError):
    """Exception raised when a required JVP/VJP rule is missing for an operation."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "MissingJVPRuleError"


class EvaluationError(CompilerError):
    """Raised during eager or graph-interpreter node evaluation failure."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "EvaluationError"


class AutodiffLinkageError(AutodiffError):
    """Raised on VJP node link extraction failure."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "AutodiffLinkageError"


class SymbolicDifferentiationError(AutodiffError):
    """Raised on symbolic AST derivative simplification failure."""

    _TEMPLATE_KEY: typing.ClassVar[str] = "SymbolicDifferentiationError"


def _structural_to_boundary_exception(
    err: PassExecutionFault | ShapeDTypeFault | AutodiffFault | BackendCapabilityFault | BackendEmitFault,
) -> CompilerError:
    """Convert a structural ``CompilerDomainError`` variant to its ``CompilerError`` subclass.

    Args:
        err (PassExecutionFault | ShapeDTypeFault | AutodiffFault | BackendCapabilityFault | BackendEmitFault):
            Structural domain error variant.

    Returns:
        CompilerError: Populated boundary exception subclass.
    """
    rendered = format_compiler_domain_error(err)
    exc: CompilerError
    if isinstance(err, PassExecutionFault):
        exc = CompilationError(
            rendered,
            node_id=str(err.node_id) if err.node_id is not None else None,
            op_type=str(err.op_type) if err.op_type is not None else None,
            domain_error=err,
        )
    elif isinstance(err, ShapeDTypeFault):
        exc = ShapeMismatchError(
            rendered,
            node_id=str(err.node_id) if err.node_id is not None else None,
            op_type=str(err.op_type) if err.op_type is not None else None,
            domain_error=err,
        )
    elif isinstance(err, AutodiffFault):
        exc = AutodiffError(
            rendered,
            node_id=str(err.node_id) if err.node_id is not None else None,
            op_type=str(err.op_type) if err.op_type is not None else None,
            domain_error=err,
        )
    elif isinstance(err, BackendCapabilityFault):
        exc = BackendNotSupportedError(
            rendered,
            op_type=str(err.op_type) if err.op_type is not None else None,
            backend_target=err.backend,
            domain_error=err,
        )
    elif isinstance(err, BackendEmitFault):
        exc = CompilationError(
            rendered,
            node_id=str(err.node_id) if err.node_id is not None else None,
            op_type=str(err.op_type) if err.op_type is not None else None,
            backend_target=err.backend,
            domain_error=err,
        )
    else:
        assert_never(err)
    return exc


def _system_to_boundary_exception(
    err: (
        InterpreterEvalFault
        | DistributedTopologyFault
        | ArchiveCodecFault
        | InvariantViolationFault
        | VerificationError
    ),
) -> CompilerError:
    """Convert a runtime/system/verification ``CompilerDomainError`` variant to its ``CompilerError`` subclass.

    Args:
        err: Runtime, system, or verification domain error variant.

    Returns:
        CompilerError: Populated boundary exception subclass.
    """
    rendered = format_compiler_domain_error(err)
    exc: CompilerError
    if isinstance(err, InterpreterEvalFault):
        exc = EvaluationError(
            rendered,
            node_id=str(err.node_id) if err.node_id is not None else None,
            op_type=str(err.op_type) if err.op_type is not None else None,
            domain_error=err,
        )
    elif isinstance(err, (DistributedTopologyFault, ArchiveCodecFault)):
        exc = CompilationError(rendered, domain_error=err)
    elif isinstance(err, InvariantViolationFault):
        exc = CompilerError(rendered, domain_error=err)
    elif isinstance(err, VerificationError):
        exc = EvaluationError(rendered, backend_target=err.dialect_or_backend, domain_error=err)
    else:
        assert_never(err)
    return exc


def to_compiler_boundary_exception(err: CompilerDomainError) -> CompilerError:
    """Project any ``CompilerDomainError`` variant to a typed ``CompilerError`` boundary exception.

    Args:
        err (CompilerDomainError): Algebraic compiler error value.

    Returns:
        CompilerError: Imperative ``CompilerError`` subclass carrying ``domain_error=err``.
    """
    rendered = format_compiler_domain_error(err)
    exc: CompilerError
    if isinstance(err, IrUpstreamFault):
        exc = CompilationError(rendered, domain_error=err)
    elif isinstance(err, FrontendLiftFault):
        exc = TracingError(rendered, domain_error=err)
    elif isinstance(
        err,
        (PassExecutionFault, ShapeDTypeFault, AutodiffFault, BackendCapabilityFault, BackendEmitFault),
    ):
        exc = _structural_to_boundary_exception(err)
    elif isinstance(
        err,
        (
            InterpreterEvalFault,
            DistributedTopologyFault,
            ArchiveCodecFault,
            InvariantViolationFault,
            VerificationError,
        ),
    ):
        exc = _system_to_boundary_exception(err)
    else:
        assert_never(err)
    return exc


@typing.overload
def raise_compiler_boundary(res: Err[CompilerDomainError]) -> typing.NoReturn: ...


@typing.overload
def raise_compiler_boundary(res: Result[CompilerDomainError, _T]) -> _T: ...


def raise_compiler_boundary(res: Result[CompilerDomainError, _T]) -> _T:
    """Unwrap ``Ok(value)`` or raise ``CompilerError`` carrying ``domain_error`` at imperative boundaries.

    Args:
        res (Result[CompilerDomainError, _T]): Total algebraic compiler computation result.

    Returns:
        _T: Unwrapped success payload when ``isinstance(res, Ok)``.

    Raises:
        CompilerError: Subclass matching the ``Err(CompilerDomainError)`` variant.
    """
    if isinstance(res, Ok):
        return res.value
    elif isinstance(res, Err):
        raise to_compiler_boundary_exception(res.error)
    else:
        assert_never(res)


_InT = typing.TypeVar("_InT")


def describe_type_name(val: _InT) -> str:
    """Return the unqualified Python type name of ``val`` (or ``val`` itself if it is a ``type``) without dunders.

    Args:
        val (_InT): Runtime value or ``type`` object.

    Returns:
        str: Unqualified type or class name (for example ``'int'``, ``'Tensor'``, ``'NoneType'``).
    """
    target_cls = val if isinstance(val, type) else type(val)
    raw_repr = str(target_cls)
    segments = raw_repr.split("'")
    if len(segments) >= 2 and segments[1]:
        return segments[1].rsplit(".", 1)[-1]
    return raw_repr.strip("<>").rsplit(".", 1)[-1]


@typing.runtime_checkable
class _HasDunderNameProto(typing.Protocol):
    """Runtime-checkable protocol for objects explicitly exposing a string `__name__` attribute."""

    __name__: str


@typing.runtime_checkable
class _AdapterDisplayNameProto(typing.Protocol):
    """Runtime-checkable protocol for backend module adapters exposing `adapter_display_name`."""

    def adapter_display_name(self) -> str:
        """Return display identifier for the wrapped module or generator class.

        Returns:
            str: Wrapped module/class name or backend identifier fallback.
        """
        ...


class _DunderNameProbe(pydantic.BaseModel):
    """Pydantic schema extracting explicit `__name__` string attributes without reflection."""

    model_config = pydantic.ConfigDict(from_attributes=True, populate_by_name=True)
    name_val: str = pydantic.Field(validation_alias="__name__")


def _extract_explicit_dunder_name(val: _InT) -> str | None:
    """Return explicit string `__name__` on `val` when structurally present, else `None`.

    Args:
        val (_InT): Candidate runtime object.

    Returns:
        str | None: Non-empty string name if statically/explicitly bound, else `None`.
    """
    if isinstance(val, dict) or not isinstance(val, _HasDunderNameProto):
        return None
    try:
        extracted = _DunderNameProbe.model_validate(val).name_val
    except pydantic.ValidationError:
        return None
    return extracted if extracted else None


def describe_module_name(val: _InT) -> str:
    """Return the module name of ``val`` (if a ``ModuleType`` or ``type``) or ``type(val)`` without dunders.

    Args:
        val (_InT): Runtime module, ``type``, or instance.

    Returns:
        str: Dotted module path (or empty string if unavailable).
    """
    import inspect

    if type(val) is types.ModuleType or (isinstance(val, types.ModuleType) and "'" not in repr(val)):
        mod_parts = repr(val).split("'")
        return mod_parts[1] if len(mod_parts) >= 2 else ""
    if inspect.isfunction(val) or inspect.ismethod(val):
        fn_mod = inspect.getmodule(val)
        fn_parts = repr(fn_mod).split("'") if fn_mod is not None else []
        return fn_parts[1] if len(fn_parts) >= 2 else ""
    target_cls = val if isinstance(val, type) else type(val)
    segments = str(target_cls).split("'")
    if len(segments) >= 2 and "." in segments[1]:
        return segments[1].rsplit(".", 1)[0]
    return "builtins" if len(segments) >= 2 and segments[1] else ""


def _describe_mock_callable_name(fn: unittest.mock.NonCallableMock) -> str:
    """Extract the unqualified callable name from a ``unittest.mock.NonCallableMock`` instance.

    Args:
        fn (unittest.mock.NonCallableMock): Mock callable or object instance.

    Returns:
        str: Unqualified mock name or mock class name fallback.
    """
    named_children = [
        child_v
        for child_k, child_v in fn._mock_children.items()
        if child_k.strip("_") == "name" and child_k != "name" and isinstance(child_v, str) and child_v
    ]
    if named_children:
        return named_children[0].rsplit(".", 1)[-1]
    explicit_mock_name = _extract_explicit_dunder_name(fn)
    if explicit_mock_name is not None:
        return explicit_mock_name.rsplit(".", 1)[-1]
    if isinstance(fn._mock_name, str) and fn._mock_name:
        return fn._mock_name.rsplit(".", 1)[-1]
    return describe_type_name(fn)


def _describe_callable_from_repr(raw: str) -> str | None:
    """Parse an unqualified callable or ufunc identifier from a standard Python `repr(...)` string.

    Args:
        raw (str): String representation produced by `repr(fn)`.

    Returns:
        str | None: Parsed identifier if `raw` matches a standard function/method/ufunc repr, else `None`.
    """
    if raw.startswith(("<function ", "<bound method ", "<built-in function ", "<built-in method ")):
        token = raw[1:].rstrip(">").split(" at ", 1)[0].split(" of ", 1)[0]
        return token.split()[-1].rsplit(".", 1)[-1]
    if raw.startswith("<") and "'" in raw:
        parts = raw.split("'")
        if len(parts) >= 2 and parts[1]:
            return parts[1].rsplit(".", 1)[-1]
    return None


def describe_callable_name(fn: _InT) -> str:
    """Return the unqualified name of a class, function, ufunc, module, or callable instance without dunders.

    Args:
        fn (_InT): Callable, class, module, or runtime value.

    Returns:
        str: Unqualified callable, module, or class identifier.
    """
    from unittest.mock import NonCallableMock

    if type(fn) is types.ModuleType:
        return describe_module_name(fn)
    if isinstance(fn, type):
        return describe_type_name(fn)
    if isinstance(fn, NonCallableMock):
        return _describe_mock_callable_name(fn)
    if isinstance(fn, _AdapterDisplayNameProto):
        return fn.adapter_display_name()
    from_repr = _describe_callable_from_repr(repr(fn))
    if from_repr is not None:
        return from_repr
    explicit_name = _extract_explicit_dunder_name(fn)
    return explicit_name.rsplit(".", 1)[-1] if explicit_name is not None else describe_type_name(fn)


def require_invariant(
    condition: bool,
    subsystem: str,
    invariant: str,
    context: str = "",
) -> None:
    """Verify ``condition`` holds or raise ``CompilerError`` carrying ``InvariantViolationFault``.

    Args:
        condition (bool): Runtime invariant predicate.
        subsystem (str): Originating compiler subsystem identifier.
        invariant (str): Violated invariant specification.
        context (str): Diagnostic context string.

    Raises:
        CompilerError: When ``condition`` evaluates to ``False``.
    """
    if not condition:
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant=invariant,
                    context=context,
                )
            )
        )


def require_not_none(
    val: _T | None,
    subsystem: str,
    invariant: str = "non_none_required",
    context: str = "",
) -> _T:
    """Narrow ``val`` away from ``None`` or raise ``CompilerError`` carrying ``InvariantViolationFault``.

    Args:
        val (_T | None): Candidate optional value.
        subsystem (str): Originating compiler subsystem identifier.
        invariant (str): Violated invariant specification.
        context (str): Diagnostic context string.

    Returns:
        _T: Non-``None`` value.

    Raises:
        CompilerError: When ``val is None``.
    """
    if val is None:
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant=invariant,
                    context=context,
                )
            )
        )
    return val


def require_instance(
    val: _InT,
    target_type: type[_T],
    subsystem: str,
    context: str = "",
) -> _T:
    """Narrow ``val`` to concrete ``target_type`` or raise ``CompilerError`` carrying ``InvariantViolationFault``.

    Args:
        val (_InT): Candidate runtime value.
        target_type (type[_T]): Expected concrete Python class.
        subsystem (str): Originating compiler subsystem identifier.
        context (str): Diagnostic context string.

    Returns:
        _T: Verified ``target_type`` instance.

    Raises:
        CompilerError: When ``not isinstance(val, target_type)``.
    """
    if not isinstance(val, target_type):
        expected_name = describe_type_name(target_type)
        actual_name = describe_type_name(val)
        detail = f"{context}: expected {expected_name}, got {actual_name}" if context else f"got {actual_name}"
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant=f"isinstance({expected_name})",
                    context=detail,
                )
            )
        )
    return val


__all__ = [
    "ArchiveCodecFault",
    "AutodiffError",
    "AutodiffFault",
    "AutodiffLinkageError",
    "AutodiffMode",
    "BackendCapabilityFault",
    "BackendDecouplingError",
    "BackendEmitFault",
    "BackendNotSupportedError",
    "COMPILER_DOMAIN_ERROR_EQ",
    "COMPILER_DOMAIN_ERROR_PRETTY",
    "CapabilityKind",
    "CompilationError",
    "CompilerDomainError",
    "CompilerError",
    "DTypePromotionError",
    "DTypeValidationError",
    "DependencyViolationError",
    "DistributedTopologyFault",
    "EvaluationError",
    "FrontendBoundaryViolationError",
    "FrontendLiftFault",
    "InterpreterEvalFault",
    "InvariantViolationFault",
    "IrUpstreamFault",
    "MissingJVPRuleError",
    "PassExecutionFault",
    "ShapeDTypeFault",
    "ShapeInferenceError",
    "ShapeMismatchError",
    "SnapshotGroundingError",
    "SwitcherooError",
    "SymbolicDifferentiationError",
    "TracingError",
    "UnimplementedMathError",
    "VerificationError",
    "VerificationFailureKind",
    "_opt_node_id",
    "_opt_op_name",
    "assert_never",
    "describe_callable_name",
    "describe_module_name",
    "describe_type_name",
    "format_compiler_domain_error",
    "load_error_templates",
    "raise_compiler_boundary",
    "require_instance",
    "require_invariant",
    "require_not_none",
    "to_compiler_boundary_exception",
]
