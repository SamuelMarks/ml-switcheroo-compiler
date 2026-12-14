"""Tracing engine for constructing LogicalGraphs via operator overloading."""

from __future__ import annotations

import collections
import threading
import types
import typing
import weakref
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    Err,
    GraphCycleDiagnosticError,
    LogicalGraph,
    NodeId,
    Ok,
    ProvenGraph,
    Result,
    TensorSpec,
    prove_acyclic_sorted,
)

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    FrontendLiftFault,
    IrUpstreamFault,
    describe_type_name,
)
from ml_switcheroo_compiler.core.mixins import (
    TensorArithmeticMixin,
    TensorBitwiseMixin,
    TensorLogicalMixin,
)

if typing.TYPE_CHECKING:
    from ml_switcheroo_ir import IRNode, NodeDict

    from ml_switcheroo_compiler.contracts.iso import CheckedIso
    from ml_switcheroo_compiler.core.shape import OpValue, ShapeDim, ShapeTuple
    from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.tracing.state import global_tracing_state as global_tracing_state
from ml_switcheroo_compiler.tracing.tracer_mixins import ProxyMathOverloadsMixin

T = typing.TypeVar("T", bound="ProxyTensor")
FrontendOutputT = typing.TypeVar("FrontendOutputT")


@typing.runtime_checkable
class OnDeviceTraceTensorProtocol(typing.Protocol):
    """Canonical structural protocol for symbolic trace tensors (``ProxyTensor`` / ``OnDeviceTraceTensor``)."""

    id: str
    shape: tuple[ShapeDim, ...]
    dtype: str


class TraceableCallableProtocol(typing.Protocol):
    """Protocol for symbolic callables traced over positional ``ProxyTensor`` arguments."""

    def __call__(
        self,
        *args: ProxyTensor,
    ) -> OnDeviceTraceTensorProtocol | Tensor | Sequence[OnDeviceTraceTensorProtocol | Tensor]:
        """Execute symbolic trace body over positional ``ProxyTensor`` arguments.

        Args:
            *args (ProxyTensor): Symbolic input trace tensors.

        Returns:
            OnDeviceTraceTensorProtocol | Tensor | Sequence[OnDeviceTraceTensorProtocol | Tensor]:
                Output trace tensor(s).
        """
        ...


@typing.runtime_checkable
class _ActiveGraphInputsProtocol(typing.Protocol):
    """Protocol for graph objects exposing `inputs` and `nodes`."""

    inputs: list[str]
    nodes: NodeDict


@typing.runtime_checkable
class _ActiveGraphSpecsProtocol(typing.Protocol):
    """Protocol for graph objects exposing `input_specs`."""

    input_specs: dict[str, TensorSpec]


_TRACE_COUNTS_LOCK = threading.Lock()
_WEAK_TRACE_COUNTS: weakref.WeakKeyDictionary[OpValue, int] = weakref.WeakKeyDictionary()
_FALLBACK_TRACE_COUNTS: collections.OrderedDict[int, int] = collections.OrderedDict()
_MAX_FALLBACK_TRACE_ENTRIES = 1024


def get_trace_count(func: OpValue) -> int:
    """Return the number of times the function has been traced.

    Args:
        func (OpValue): The function to check.

    Returns:
        int: The number of times the function has been traced.
    """
    with _TRACE_COUNTS_LOCK:
        try:
            return _WEAK_TRACE_COUNTS.get(func, 0)
        except TypeError:
            return _FALLBACK_TRACE_COUNTS.get(id(func), 0)


def increment_trace_count(func: OpValue) -> None:
    """Increment the trace count for the given function.

    Args:
        func (OpValue): The function to increment the trace count for.
    """
    with _TRACE_COUNTS_LOCK:
        try:
            _WEAK_TRACE_COUNTS[func] = _WEAK_TRACE_COUNTS.get(func, 0) + 1
        except TypeError:
            fid = id(func)
            _FALLBACK_TRACE_COUNTS[fid] = _FALLBACK_TRACE_COUNTS.get(fid, 0) + 1
            _FALLBACK_TRACE_COUNTS.move_to_end(fid)
            while len(_FALLBACK_TRACE_COUNTS) > _MAX_FALLBACK_TRACE_ENTRIES:
                _FALLBACK_TRACE_COUNTS.popitem(last=False)


def reset_trace_count(func: OpValue) -> None:
    """Reset the trace count for the given function.

    Args:
        func (OpValue): The function to reset the trace count for.
    """
    with _TRACE_COUNTS_LOCK:
        try:
            _WEAK_TRACE_COUNTS.pop(func, None)
        except TypeError:
            _FALLBACK_TRACE_COUNTS.pop(id(func), None)


class TracerTape:
    """Context-isolated tape facade delegating to `ContextVar`-backed `global_tracing_state`."""

    def __init__(self) -> None:
        """Initialize the tracer tape."""

    def start_tracing(self, name: str = "Model") -> LogicalGraph:
        """Begin tracking operations and constructing a new computational graph.

        Args:
            name (str): The string identifier used to name the newly created graph.

        Returns:
            LogicalGraph: The newly initialized empty graph ready for node insertion.
        """
        return global_tracing_state.start_tracing(name)

    def stop_tracing(self) -> LogicalGraph | None:
        """Stop tracking operations and finalize the current computational graph.

        Returns:
            LogicalGraph | None: The finalized graph containing all traced operations, or None if no trace was active.
        """
        return global_tracing_state.stop_tracing()

    def add_node(self, node: IRNode) -> None:
        """Append a newly constructed intermediate representation node to the active graph.

        Args:
            node (IRNode): The intermediate representation node to insert.
        """
        global_tracing_state.add_node(node)


# Global tracer instance
_tracer = TracerTape()


class ProxyTensor(ProxyMathOverloadsMixin, TensorArithmeticMixin, TensorBitwiseMixin, TensorLogicalMixin):
    """Provide a proxy object that intercepts mathematical operations and builds the IR graph.

    Attributes:
        id (str): The ID of the IRNode producing this tensor.
        shape (tuple[int | str, ...]): The shape of the tensor.
        dtype (str): The data type of the tensor.
        sparsity (dict[str, str | int | float | bool] | None): Optional sparsity pattern metadata (e.g. CSR, COO, BCOO).
    """

    concrete_value: OpValue = None

    def __init__(
        self,
        id: str,
        shape: Sequence[ShapeDim],
        dtype: str = "float32",
        sparsity: dict[str, str | int | float | bool] | None = None,
    ) -> None:
        """Initialize a ProxyTensor.

        Args:
            id (str): Node ID producing this tensor.
            shape (Sequence[ShapeDim]): Tensor shape.
            dtype (str, optional): Tensor data type. Defaults to "float32".
            sparsity (dict[str, str | int | float | bool] | None, optional): Sparsity pattern metadata. Defaults to
                None.
        """
        self.id = id
        self.shape: ShapeTuple = tuple(shape)
        self.dtype = dtype
        self.sparsity = sparsity

        if global_tracing_state.is_tracing and global_tracing_state.active_graph is not None:
            active_g = global_tracing_state.active_graph
            if isinstance(active_g, _ActiveGraphInputsProtocol):
                if self.id not in active_g.nodes and self.id not in active_g.inputs:
                    active_g.inputs.append(self.id)
                    if isinstance(active_g, _ActiveGraphSpecsProtocol):
                        from ml_switcheroo_ir import DType as IRDType

                        ir_dt: IRDType
                        try:
                            ir_dt = IRDType.from_str(str(self.dtype))
                        except ValueError:
                            ir_dt = IRDType.float32
                        spec_shape = tuple(
                            d if isinstance(d, int) else (str(d) if d is not None else "?") for d in self.shape
                        )
                        active_g.input_specs[self.id] = TensorSpec(shape=spec_shape, dtype=ir_dt)


OnDeviceTraceTensor = ProxyTensor


class TracerSession:
    """Deterministic context manager scoping an isolated ``TracerTape`` session."""

    def __init__(self, name: str = "TracedGraph") -> None:
        """Initialize a scoped ``TracerSession``.

        Args:
            name (str): Name assigned to the traced ``LogicalGraph``.
        """
        self._name = name
        self._tape = TracerTape()
        self.graph: LogicalGraph = LogicalGraph(name=name)

    def __enter__(self) -> TracerSession:
        """Enter tracing context and initialize ``self.graph``.

        Returns:
            TracerSession: Active tracing session handle.
        """
        self.graph = self._tape.start_tracing(self._name)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        """Exit tracing context and finalize ``self.graph``.

        Args:
            exc_type (type[BaseException] | None): Optional exception type.
            exc_val (BaseException | None): Optional exception value.
            exc_tb (types.TracebackType | None): Optional traceback object.
        """
        _ = exc_type, exc_val, exc_tb
        finalized = self._tape.stop_tracing()
        if finalized is not None:
            self.graph = finalized


def _resolve_traced_output_id(
    item: OnDeviceTraceTensorProtocol | Tensor | FrontendOutputT,
    tensor_iso: CheckedIso[FrontendOutputT, Tensor] | None = None,
) -> Result[CompilerDomainError, str]:
    """Extract the recorded graph node ID from a traced proxy, ``Tensor``, or frontend tensor via ``tensor_iso``.

    Args:
        item (OnDeviceTraceTensorProtocol | Tensor | FrontendOutputT):
            Output ``ProxyTensor``, ``Tensor`` wrapping a ``ProxyTensor``, or frontend dialect tensor.
        tensor_iso (CheckedIso[FrontendOutputT, Tensor] | None):
            Optional frontend-to-compiler tensor isomorphism used to lift dialect wrappers.

    Returns:
        Result[CompilerDomainError, str]: ``Ok(node_id)`` or ``Err(FrontendLiftFault)``.
    """
    from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor

    if isinstance(item, OnDeviceTraceTensorProtocol):
        return Ok(item.id)
    if isinstance(item, CompilerTensor):
        if isinstance(item._data, OnDeviceTraceTensorProtocol):
            return Ok(item._data.id)
        return Err(
            FrontendLiftFault(
                source_span=None,
                node_type=describe_type_name(item),
                reason="Traced callable returned an un-traced concrete tensor without a symbolic ProxyTensor.",
            )
        )
    if tensor_iso is not None:
        lifted = tensor_iso.to_target(item)
        if isinstance(lifted, Err):
            return lifted
        if isinstance(lifted.value._data, OnDeviceTraceTensorProtocol):
            return Ok(lifted.value._data.id)
    return Err(
        FrontendLiftFault(
            source_span=None,
            node_type=describe_type_name(item),
            reason="Traced callable returned an un-traced concrete tensor without a symbolic ProxyTensor.",
        )
    )


def trace_callable_to_proven_graph(
    fn: TraceableCallableProtocol,
    input_specs: Mapping[str, TensorSpec],
    name: str = "TracedGraph",
) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Trace ``fn`` over ``OnDeviceTraceTensor`` inputs into a proven ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        fn (TraceableCallableProtocol):
            Symbolic callable consuming positional ``ProxyTensor`` / ``OnDeviceTraceTensor`` arguments.
        input_specs (Mapping[str, TensorSpec]): Ordered mapping from input node IDs to ``TensorSpec``s.
        name (str): Name assigned to the traced graph.

    Returns:
        Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
            ``Ok(ProvenGraph[AcyclicSortedPhase])`` or ``Err(CompilerDomainError)``.
    """
    from ml_switcheroo_ir import LogicalNode

    with TracerSession(name=name) as session:
        proxy_args: list[ProxyTensor] = []
        for inp_id, spec in input_specs.items():
            dt_str = spec.dtype.value
            norm_dims: tuple[int | str, ...] = tuple(d if isinstance(d, (int, str)) else str(d) for d in spec.shape)
            session.graph.nodes[inp_id] = LogicalNode(
                id=inp_id,
                op_type="Input",
                domain="ai.onnx",
                inputs=[],
                shape_metadata=norm_dims,
            )
            session.graph.inputs.append(inp_id)
            proxy_args.append(ProxyTensor(inp_id, list(norm_dims), dtype=dt_str))
        try:
            raw_out = fn(*proxy_args)
        except Exception as exc:
            return Err(FrontendLiftFault(source_span=None, node_type=name, reason=str(exc)))
        out_items: list[OnDeviceTraceTensorProtocol | Tensor] = (
            list(raw_out) if isinstance(raw_out, Sequence) else [raw_out]
        )
        out_ids: list[str] = []
        for item in out_items:
            id_res = _resolve_traced_output_id(item)
            if isinstance(id_res, Err):
                return id_res
            out_ids.append(id_res.value)
        session.graph.outputs = out_ids
    traced = session.graph
    proven_res = prove_acyclic_sorted(traced)
    if isinstance(proven_res, Err):
        return Err(
            IrUpstreamFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=tuple(NodeId(nid) for nid in traced.nodes),
                    message=str(proven_res.error),
                )
            )
        )
    return proven_res


__all__ = [
    "OnDeviceTraceTensor",
    "OnDeviceTraceTensorProtocol",
    "ProxyTensor",
    "TraceableCallableProtocol",
    "TracerSession",
    "TracerTape",
    "get_trace_count",
    "global_tracing_state",
    "increment_trace_count",
    "reset_trace_count",
    "trace_callable_to_proven_graph",
]
