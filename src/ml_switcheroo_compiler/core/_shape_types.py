"""Core type unions and Pydantic annotations for Shape Layer 2."""

from __future__ import annotations

import typing
from collections.abc import Callable, Mapping, Sequence

import pydantic
from ml_switcheroo_ir import (
    ArrayBufferProtocol as IRArrayBufferProtocol,
)
from ml_switcheroo_ir import (
    CustomRuleHandleProtocol as IRCustomRuleHandleProtocol,
)
from ml_switcheroo_ir import (
    DeviceLikeProtocol,
    DTypeLikeProtocol,
    IRGraph,
    LogicalGraph,
    LogicalNode,
    LoopOptionsProtocol,
    PartitionSpec,
    SubgraphLikeProtocol,
    SymbolicIntWrapperProtocol,
    SymbolicNodeProtocol,
    TensorShape,
    TensorSpec,
)
from ml_switcheroo_ir import (
    DType as IRDType,
)
from ml_switcheroo_ir import (
    SymInt as IRSymInt,
)
from ml_switcheroo_ir import (
    SymNode as IRSymNode,
)

from ml_switcheroo_compiler.core._shape_protocols import (
    CallableObjectProtocol,
    CtypesArrayProtocol,
    DataHolderProtocol,
    DeviceHolderProtocol,
    DTypeHolderProtocol,
    ShapeMetadataProtocol,
    ShapeProtocol,
    SliceProtocol,
    TypedVariadicCallable,
    UfuncProtocol,
    VariadicCallableProtocol,
    _ItemMemberProtocol,
    _R_co,
)
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.ir.shape_system import SymInt, SymNode, SymVar

if typing.TYPE_CHECKING:
    from typing import TypeAlias

    from ml_switcheroo_compiler.core.tensor import Tensor

_OpValueSelf: TypeAlias = "OpValue"
_IRAttrSelf: TypeAlias = "IRAttrValue"

_PassValT = typing.TypeVar("_PassValT")


@typing.runtime_checkable
class EllipsisProtocol(typing.Protocol):
    """Structural protocol matching Python's ``Ellipsis`` singleton across Python versions."""

    def __reduce__(self) -> str | tuple[str, ...]:
        """Return pickle reduction identifier for ``Ellipsis``.

        Returns:
            str | tuple[str, ...]: Pickle reduction representation.
        """
        ...


def _passthrough_identity(val: _PassValT) -> _PassValT:
    """Return ``val`` unchanged for Pydantic core schema validation.

    Args:
        val (_PassValT): Candidate input value.

    Returns:
        _PassValT: Unmodified input value.
    """
    return val


class _PassthroughPydanticAnnotation:
    """Non-recursive Pydantic v2 annotation accepting validated compiler domain values."""

    def __get_pydantic_core_schema__(
        self,
        _source_type: type,
        _handler: pydantic.GetCoreSchemaHandler,
    ) -> Mapping[str, str | Mapping[str, str | Callable[[_PassValT], _PassValT]]]:
        """Build a plain pass-through Pydantic core schema without expanding recursive unions.

        Args:
            _source_type (type): Annotated union type.
            _handler (pydantic.GetCoreSchemaHandler): Pydantic schema handler.

        Returns:
            Mapping[str, str | Mapping[str, str | Callable[[_PassValT], _PassValT]]]: Plain validator schema dict.
        """
        return {"type": "function-plain", "function": {"type": "no-info", "function": _passthrough_identity}}


_AttributeValuePydanticAnnotation = _PassthroughPydanticAnnotation()

SliceType = SliceProtocol
CallableLike = typing.Union[
    "Callable[[], _R_co]",
    Callable[[typing.NoReturn], _R_co],
    Callable[[typing.NoReturn, typing.NoReturn], _R_co],
    Callable[[typing.NoReturn, typing.NoReturn, typing.NoReturn], _R_co],
    Callable[[typing.NoReturn, typing.NoReturn, typing.NoReturn, typing.NoReturn], _R_co],
    Callable[[typing.NoReturn, typing.NoReturn, typing.NoReturn, typing.NoReturn, typing.NoReturn], _R_co],
    TypedVariadicCallable[_R_co],
]
SymbolicDim = typing.Union[
    "str",
    SymNode,
    SymInt,
    SymVar,
    IRSymNode,
    IRSymInt,
    SymbolicNodeProtocol,
    SymbolicIntWrapperProtocol,
]
_OptSymbolicElem = typing.Union["int", SymbolicDim, None]
ShapeLike = typing.Annotated[
    typing.Union[
        "int",
        tuple[_OptSymbolicElem, ...],
        Sequence[_OptSymbolicElem],
        SymbolicDim,
        TensorShape,
        ShapeProtocol,
        None,
    ],
    _AttributeValuePydanticAnnotation,
]
AxesLike = typing.Annotated[
    typing.Union["int", Sequence[int], ShapeProtocol, None],
    _AttributeValuePydanticAnnotation,
]
Scalar = typing.Union["int", float, bool, complex]
ScalarLike = Scalar
TensorOperand = typing.Union["Tensor", Scalar]
T_Tensor = typing.TypeVar("T_Tensor", bound=ShapeProtocol)


@typing.runtime_checkable
class CustomRuleHandleProtocol(typing.Protocol):
    """Protocol for serializable custom AD rule handles."""

    @property
    def rule_id(self) -> str:
        """Return unique registered rule identifier.

        Returns:
            str: Registered callback identifier.
        """
        ...


IRProtocolLeaf = typing.Union[
    "None",
    IRDType,
    DTypeLikeProtocol,
    DeviceLikeProtocol,
    IRCustomRuleHandleProtocol,
    IRArrayBufferProtocol,
    pydantic.BaseModel,
]
IRTypeMeta = typing.Union[
    "None",
    DType,
    Device,
    TensorShape,
    TensorSpec,
    PartitionSpec,
    IRProtocolLeaf,
]
IRGraphOrHook = typing.Union[
    "None",
    LogicalNode,
    LogicalGraph,
    IRGraph,
    SubgraphLikeProtocol,
    LoopOptionsProtocol,
    CustomRuleHandleProtocol,
]
IRDescriptor = typing.Union["None", IRTypeMeta, IRGraphOrHook]
IRLeafOrDescriptor = typing.Union["bytes", Scalar, SymbolicDim, None, IRDescriptor, ShapeProtocol]
IRAttrValue = typing.Annotated[
    typing.Union[
        "None",
        IRLeafOrDescriptor,
        Sequence[_IRAttrSelf],
        Mapping[str, _IRAttrSelf],
    ],
    _AttributeValuePydanticAnnotation,
]


@typing.runtime_checkable
class CompilerConfigProtocol(typing.Protocol):
    """Protocol for structured operator/compiler configuration models exposing ``model_dump``."""

    def model_dump(self) -> dict[str, IRAttrValue]:
        """Serialize configuration fields into a dictionary.

        Returns:
            dict[str, IRAttrValue]: Serialized configuration mapping.
        """
        ...


@typing.runtime_checkable
class NdimHolderProtocol(typing.Protocol):
    """Protocol for multidimensional array buffers exposing ``.ndim``."""

    @property
    def ndim(self) -> int:
        """Return tensor rank.

        Returns:
            int: Number of dimensions.
        """
        ...


_BufferMetaProtocol = typing.Union[
    "memoryview",
    DTypeHolderProtocol,
    DeviceHolderProtocol,
    DataHolderProtocol,
    CtypesArrayProtocol,
    _ItemMemberProtocol,
]
ArrayBufferProtocol = typing.Union[
    "memoryview",
    ShapeProtocol,
    NdimHolderProtocol,
    ShapeMetadataProtocol,
    _BufferMetaProtocol,
]
IndexSpec = typing.Union["None", SliceType, EllipsisProtocol]
OpCallableOrConfig = typing.Union[
    "type",
    CallableObjectProtocol,
    UfuncProtocol,
    VariadicCallableProtocol,
    CompilerConfigProtocol,
]
_OpNonBufferLeaf = typing.Union["type", IndexSpec, OpCallableOrConfig]
_StrOrIntKey = typing.Union["str", int]
OpValue = typing.Annotated[
    typing.Union[
        "None",
        IRLeafOrDescriptor,
        ArrayBufferProtocol,
        _OpNonBufferLeaf,
        TypedVariadicCallable[_OpValueSelf],
        Sequence[_OpValueSelf],
        Mapping[str, _OpValueSelf],
        Mapping[_StrOrIntKey, _OpValueSelf],
    ],
    _AttributeValuePydanticAnnotation,
]
