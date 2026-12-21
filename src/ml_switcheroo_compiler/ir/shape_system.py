"""Unified Tier-2 Shape System delegating Semiring/Polynomial shape algebra to ``ml_switcheroo_ir.shapes``."""

from __future__ import annotations

import dataclasses
import os
import re
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_ir import (
    AttributeValue,
    BoundedLattice,
    DimensionType,
    DType,
    EndoRewrite,
    Eq,
    Err,
    HashableWitness,
    LogicalGraph,
    LogicalNode,
    Monoid,
    NodeId,
    NonBoolInt,
    NonNegativeInt,
    Ok,
    OpName,
    Result,
    Ring,
    Semigroup,
    Semiring,
    TensorShape,
    TensorSpec,
    is_non_bool_int,
)
from ml_switcheroo_ir.shapes import (
    DEFAULT_SHAPE_RULE_REGISTRY,
    DIMENSION_SEMIRING,
    SHAPE_RULE_REGISTRY_MONOID,
    SYM_EXPR_EQ,
    SYM_EXPR_HASH,
    Polynomial,
    ShapeInferenceRuleRegistry,
    ShapeTransferContext,
    ShapeTransferWitness,
    SymBinaryOp,
    SymbolicParseError,
    SymbolicSolver,
    SymConst,
    SymInt,
    SymNode,
    SymPiecewise,
    SymUnaryOp,
    SymVar,
    parse_symbolic_expr,
    tokenize_symbolic_expr_result,
)
from ml_switcheroo_ir.shapes import (
    POLYNOMIAL_EQ as COMPILER_POLYNOMIAL_EQ,
)
from ml_switcheroo_ir.shapes import (
    POLYNOMIAL_HASH as COMPILER_POLYNOMIAL_HASH,
)
from ml_switcheroo_ir.shapes import (
    POLYNOMIAL_RING as COMPILER_POLYNOMIAL_RING,
)
from ml_switcheroo_ir.shapes import (
    POLYNOMIAL_SEMIRING as COMPILER_POLYNOMIAL_SEMIRING,
)
from ml_switcheroo_ir.shapes import (
    ShapeMismatchError as _IRShapeMismatchError,
)
from ml_switcheroo_ir.shapes import (
    SymbolicConstraintTracker as _IRSymbolicConstraintTracker,
)
from ml_switcheroo_ir.shapes import (
    broadcast_dimension_result as _ir_broadcast_dimension_result,
)
from ml_switcheroo_ir.shapes import (
    broadcast_shapes_result as _ir_broadcast_shapes_result,
)
from ml_switcheroo_ir.shapes import (
    matmul_shape_result as _ir_matmul_shape_result,
)
from ml_switcheroo_ir.shapes import (
    normalize_axis_result as _ir_normalize_axis_result,
)
from ml_switcheroo_ir.shapes import (
    poly_to_symnode as _poly_to_symnode,
)
from pydantic import BaseModel

from ml_switcheroo_compiler.core.constants import BINARY_OP_ARITY, MATRIX_RANK
from ml_switcheroo_compiler.core.errors import ShapeDTypeFault, ShapeMismatchError

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.core.shape import OpValue

ShapeDimElem = typing.Union["int", str, SymNode, SymInt]
ShapeType = tuple[ShapeDimElem, ...]


@typing.runtime_checkable
class _TrackableGraphNodeProtocol(typing.Protocol):
    """Protocol for graph nodes exposing ``op``, ``inputs``, and ``shape``."""

    op: str
    inputs: Sequence[_TrackableGraphNodeProtocol]
    shape: tuple[ShapeDimElem, ...] | None


@typing.runtime_checkable
class _ShapeMetadataNodeProtocol(typing.Protocol):
    """Protocol for graph nodes exposing ``id`` and ``shape_metadata``."""

    id: str
    shape_metadata: Sequence[ShapeDimElem | None] | int | None


@typing.runtime_checkable
class _ShapeAttrNodeProtocol(typing.Protocol):
    """Protocol for graph nodes exposing ``id`` and ``shape``."""

    id: str
    shape: Sequence[ShapeDimElem | None] | None


@typing.runtime_checkable
class _GraphNodesProtocol(typing.Protocol):
    """Protocol for graph containers exposing ``.nodes``."""

    nodes: (
        Mapping[str, LogicalNode | _ShapeMetadataNodeProtocol | _ShapeAttrNodeProtocol | _TrackableGraphNodeProtocol]
        | Sequence[LogicalNode | _ShapeMetadataNodeProtocol | _ShapeAttrNodeProtocol | _TrackableGraphNodeProtocol]
    )


class AlgebraicRuleModel(BaseModel):
    """Pydantic schema representing a single declarative algebraic rewrite rule."""

    name: str
    category: str
    pattern: str
    replacement: str
    description: str


class AlgebraicRuleSetModel(BaseModel):
    """Pydantic schema representing the complete set of algebraic rewrite rules."""

    version: str
    description: str
    rules: list[AlgebraicRuleModel]


def load_algebraic_rules(yaml_path: str | None = None) -> AlgebraicRuleSetModel:
    """Load and validate declarative algebraic rewrite rules from compiler manifests or an override path.

    Args:
        yaml_path (str | None): Optional path override to a custom rules manifest file.

    Returns:
        AlgebraicRuleSetModel: Validated rule catalog or empty fallback model.
    """
    from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file

    fallback = AlgebraicRuleSetModel(version="1.0.0", description="Fallback empty rules", rules=[])
    if yaml_path is None:
        raw_manifest = get_manifest_entry_dict("passes_and_fusion", "ir/algebraic_rules")
        return AlgebraicRuleSetModel.model_validate(raw_manifest) if raw_manifest else fallback
    if not os.path.exists(yaml_path):
        return fallback
    try:
        raw = read_structured_file(yaml_path)
    except (OSError, ValueError):
        return fallback
    if not isinstance(raw, dict):
        return fallback
    return AlgebraicRuleSetModel.model_validate(raw)


def _tokenize_expr(expr_str: str) -> list[str]:
    """Tokenize ``expr_str`` delegating to Tier-1 ``tokenize_symbolic_expr_result`` with regex fallback.

    Args:
        expr_str (str): Raw symbolic expression string.

    Returns:
        list[str]: Token list.
    """
    res = tokenize_symbolic_expr_result(expr_str)
    if isinstance(res, Ok):
        return list(res.value)
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|//|\*\*|[+\-*/%()<>]", expr_str)


def _parse_sym_str(expr_str: str) -> SymNode:
    """Parse ``expr_str`` into a Tier-1 ``SymNode`` falling back to ``SymVar`` on syntax errors.

    Args:
        expr_str (str): Symbolic expression string.

    Returns:
        SymNode: Parsed symbolic AST node.
    """
    try:
        return parse_symbolic_expr(expr_str)
    except (SymbolicParseError, ValueError, TypeError):
        return SymVar(expr_str.strip())


def _rewrite_sym_node_children(node: SymNode, fn: Callable[[SymNode], SymNode]) -> SymNode:
    """Apply ``fn`` to immediate child ``SymNode`` operands of ``node``.

    Args:
        node (SymNode): Expression node whose children should be transformed.
        fn (Callable[[SymNode], SymNode]): Endomorphic child rewrite function.

    Returns:
        SymNode: Reconstructed ``SymNode`` with transformed immediate children.
    """
    if isinstance(node, SymBinaryOp):
        return SymBinaryOp(node.op, fn(node.left), fn(node.right))
    if isinstance(node, SymUnaryOp):
        return SymUnaryOp(node.op, fn(node.operand))
    if isinstance(node, SymPiecewise):
        rewritten_cases: list[tuple[Callable[[dict[str, int]], bool] | SymNode | bool | str, SymNode]] = [
            (fn(cond) if isinstance(cond, SymNode) else cond, fn(expr)) for cond, expr in node.cases
        ]
        return SymPiecewise(rewritten_cases, fn(node.default))
    return node


_SYM_EXPR_TUP = (SymConst, SymVar, SymBinaryOp, SymUnaryOp, SymPiecewise)
COMPILER_SYM_NODE_EQ: Eq[SymNode] = Eq(
    eq=lambda a, b: SYM_EXPR_EQ.eq(a, b) if isinstance(a, _SYM_EXPR_TUP) and isinstance(b, _SYM_EXPR_TUP) else a == b
)
COMPILER_SYM_NODE_HASH: HashableWitness[SymNode] = HashableWitness(
    eq_witness=COMPILER_SYM_NODE_EQ,
    hash_value=lambda a: SYM_EXPR_HASH.hash_value(a) if isinstance(a, _SYM_EXPR_TUP) else hash(a),
)
COMPILER_SYM_NODE_REWRITE: EndoRewrite[SymNode] = EndoRewrite(map_children=_rewrite_sym_node_children)


class SymbolicConstraintTracker(_IRSymbolicConstraintTracker):
    """Compiler constraint tracker delegating disjoint-set and ``Polynomial`` unification to Tier 1."""

    def _fail_contradiction(self, message: str) -> typing.NoReturn:
        """Mark tracker inconsistent and raise compiler ``ShapeMismatchError`` carrying ``ShapeDTypeFault``.

        Args:
            message (str): Diagnostic contradiction message.

        Raises:
            ShapeMismatchError: Always raised on symbolic constraint contradiction.
        """
        self._contradiction = True
        self._error_msg = message
        raise ShapeMismatchError(
            message,
            domain_error=ShapeDTypeFault(
                node_id=None,
                op_type=None,
                expected="consistent symbolic constraint",
                actual="contradiction",
                reason=message,
            ),
        )

    def solve(self) -> dict[str, int]:
        """Solve for all bound symbolic identifiers and return resolved integer values.

        Returns:
            dict[str, int]: Mapping of variable names to resolved integer constants.
        """
        solved = super().solve()
        for var, root in list(self._parent.items()):
            actual_root = self._find(root)
            if actual_root in self._const_map and not var.lstrip("-").isdigit():
                solved.setdefault(var, self._const_map[actual_root])
        return solved

    def track_graph(self, graph: LogicalGraph | _GraphNodesProtocol) -> None:
        """Traverse ``graph`` to extract and unify symbolic dimension equality constraints.

        Args:
            graph (LogicalGraph | _GraphNodesProtocol): Target logical or mock graph.
        """
        raw_nodes = graph.nodes
        node_iterable = raw_nodes.values() if isinstance(raw_nodes, Mapping) else raw_nodes
        for node in node_iterable:
            if not isinstance(node, _TrackableGraphNodeProtocol):
                continue
            inputs = node.inputs
            op = node.op
            if op == "matmul" and len(inputs) == BINARY_OP_ARITY:
                s1 = inputs[0].shape
                s2 = inputs[1].shape
                if s1 and s2 and len(s1) >= 1 and len(s2) >= 1:
                    self.record_equality(s1[-1], s2[-2 if len(s2) > 1 else -1])
            elif op in ("add", "sub", "mul", "div") and len(inputs) == BINARY_OP_ARITY:
                s1 = inputs[0].shape
                s2 = inputs[1].shape
                if s1 and s2:
                    broadcast_shapes(s1, s2, tracker=self)


def _is_purely_symbolic_dim(dim: ShapeDimElem) -> bool:
    """Return ``True`` when ``dim`` is a non-constant symbolic dimension.

    Args:
        dim (ShapeDimElem): Candidate dimension value.

    Returns:
        bool: ``True`` if ``dim`` represents an unresolved symbolic dimension.
    """
    if isinstance(dim, (int, SymConst)):
        return False
    if isinstance(dim, SymInt):
        return not dim.is_constant
    if isinstance(dim, str):
        return not dim.lstrip("-").isdigit()
    return True


def _narrow_dim_elem(dim: DimensionType) -> ShapeDimElem:
    """Narrow a Tier-1 ``DimensionType`` into a ``ShapeDimElem``.

    Args:
        dim (DimensionType): Concrete or symbolic Tier-1 dimension.

    Returns:
        ShapeDimElem: Narrowed ``int``, ``str``, ``SymNode``, or ``SymInt``.
    """
    return dim if isinstance(dim, (int, str, SymNode, SymInt)) else str(dim)


def _broadcast_dim(
    d_a: ShapeDimElem,
    d_b: ShapeDimElem,
    tracker: SymbolicConstraintTracker | None = None,
) -> ShapeDimElem:
    """Broadcast two dimensions via ``ml_switcheroo_ir.shapes.broadcast_dimension_result``.

    Args:
        d_a (ShapeDimElem): First dimension.
        d_b (ShapeDimElem): Second dimension.
        tracker (SymbolicConstraintTracker | None): Optional constraint tracker.

    Returns:
        ShapeDimElem: Broadcasted dimension representative.

    Raises:
        ShapeMismatchError: If dimensions cannot broadcast.
    """
    effective_tracker = (
        SymbolicConstraintTracker()
        if tracker is None and _is_purely_symbolic_dim(d_a) and _is_purely_symbolic_dim(d_b)
        else tracker
    )
    res = _ir_broadcast_dimension_result(d_a, d_b, tracker=effective_tracker)
    if isinstance(res, Ok):
        return _narrow_dim_elem(res.value)
    err = res.error
    raise ShapeMismatchError(
        str(err),
        domain_error=ShapeDTypeFault(
            node_id=None,
            op_type=OpName("Broadcast"),
            expected=str(d_a),
            actual=str(d_b),
            reason=str(err),
        ),
    )


def broadcast_shapes(
    shape_a: ShapeType,
    shape_b: ShapeType,
    tracker: SymbolicConstraintTracker | None = None,
) -> ShapeType:
    """Broadcast two shapes delegating to ``ml_switcheroo_ir.shapes.broadcast_shapes_result``.

    Args:
        shape_a (ShapeType): First shape tuple.
        shape_b (ShapeType): Second shape tuple.
        tracker (SymbolicConstraintTracker | None): Optional constraint tracker.

    Returns:
        ShapeType: Broadcasted shape tuple.

    Raises:
        ShapeMismatchError: If shapes are incompatible.
    """
    res = _ir_broadcast_shapes_result(shape_a, shape_b, tracker=tracker)
    if isinstance(res, Ok):
        return tuple(_narrow_dim_elem(d) for d in res.value)
    if tracker is None:
        max_len = max(len(shape_a), len(shape_b))
        pad_a = (1,) * (max_len - len(shape_a)) + shape_a
        pad_b = (1,) * (max_len - len(shape_b)) + shape_b
        return tuple(_broadcast_dim(a, b, tracker=None) for a, b in zip(pad_a, pad_b))
    err = res.error
    raise ShapeMismatchError(
        str(err),
        domain_error=ShapeDTypeFault(
            node_id=None,
            op_type=OpName("Broadcast"),
            expected=str(shape_a),
            actual=str(shape_b),
            reason=str(err),
        ),
    )


def _matmul_shape_1d(shape_a: ShapeType, shape_b: ShapeType) -> ShapeType:
    """Compute 1-D dot product output shape.

    Args:
        shape_a (ShapeType): LHS 1-D shape.
        shape_b (ShapeType): RHS 1-D shape.

    Returns:
        ShapeType: Scalar shape ``()``.

    Raises:
        ValueError: If 1-D lengths disagree.
    """
    if not SymbolicSolver.is_consistent(shape_a[0], shape_b[0]):
        raise ValueError(f"Incompatible 1D dot product shapes: {shape_a}, {shape_b}")
    return ()


def _matmul_shape_2d(shape_a: ShapeType, shape_b: ShapeType) -> ShapeType:
    """Compute 2-D matrix multiplication output shape via Tier-1 ``matmul_shape_result``.

    Args:
        shape_a (ShapeType): LHS 2-D shape.
        shape_b (ShapeType): RHS 2-D shape.

    Returns:
        ShapeType: ``(M, N)`` output shape.

    Raises:
        ShapeMismatchError: If contracting dimensions disagree.
    """
    res = _ir_matmul_shape_result(shape_a, shape_b)
    if isinstance(res, Ok):
        return tuple(_narrow_dim_elem(d) for d in res.value)
    raise ShapeMismatchError(f"Incompatible 2D matmul shapes: {shape_a}, {shape_b}")


def matmul_shape(shape_a: ShapeType, shape_b: ShapeType) -> ShapeType:
    """Compute matrix multiplication output shape delegating to ``ml_switcheroo_ir.shapes``.

    Args:
        shape_a (ShapeType): Left operand shape.
        shape_b (ShapeType): Right operand shape.

    Returns:
        ShapeType: Contracted output shape.

    Raises:
        ShapeMismatchError: If operands are rank-0 or contracting/batch dimensions disagree.
        ValueError: If underlying shape transfer raises a non-mismatch ``ValueError``.
    """
    if len(shape_a) == 0 or len(shape_b) == 0:
        raise ShapeMismatchError("Scalars cannot be matrix multiplied.")
    if len(shape_a) == 1 and len(shape_b) == 1:
        return _matmul_shape_1d(shape_a, shape_b)
    if len(shape_a) == MATRIX_RANK and len(shape_b) == MATRIX_RANK:
        return _matmul_shape_2d(shape_a, shape_b)
    res = _ir_matmul_shape_result(shape_a, shape_b)
    if isinstance(res, Ok):
        return tuple(_narrow_dim_elem(d) for d in res.value)
    raise ShapeMismatchError(str(res.error))


def normalize_axis(
    axis: int | tuple[int, ...] | list[int] | OpValue,
    ndim: int,
) -> int | tuple[int, ...]:
    """Normalize negative axis or sequence of axes delegating to ``ml_switcheroo_ir.shapes``.

    Args:
        axis (int | tuple[int, ...] | list[int] | OpValue): Axis or sequence of axes.
        ndim (int): Tensor rank.

    Returns:
        int | tuple[int, ...]: Non-negative normalized axis or tuple of axes.

    Raises:
        ShapeMismatchError: If an axis is out of bounds for ``ndim``.
        TypeError: If ``axis`` is neither an ``int`` nor an integer sequence.
    """
    if is_non_bool_int(axis):
        res_int = _ir_normalize_axis_result(int(axis), ndim)
        if isinstance(res_int, Ok):
            return res_int.value
        raise ShapeMismatchError(str(res_int.error))
    if isinstance(axis, (tuple, list)) and all(is_non_bool_int(ax) for ax in axis):
        seq_ints: list[int] = [int(ax) for ax in axis if is_non_bool_int(ax)]
        res_seq = _ir_normalize_axis_result(seq_ints, ndim)
        if isinstance(res_seq, Ok):
            return res_seq.value
        raise ShapeMismatchError(str(res_seq.error))
    raise TypeError(f"Invalid type for axis: {type(axis)}")


def broadcast_shapes_result(
    shape_a: ShapeType,
    shape_b: ShapeType,
    tracker: SymbolicConstraintTracker | None = None,
) -> Result[ShapeMismatchError, ShapeType]:
    """Broadcast two shapes and return an explicit ``Result[ShapeMismatchError, ShapeType]``.

    Args:
        shape_a (ShapeType): First shape tuple.
        shape_b (ShapeType): Second shape tuple.
        tracker (SymbolicConstraintTracker | None): Optional constraint tracker.

    Returns:
        Result[ShapeMismatchError, ShapeType]: ``Ok(ShapeType)`` or ``Err(ShapeMismatchError)``.
    """
    try:
        return Ok(broadcast_shapes(shape_a, shape_b, tracker=tracker))
    except ShapeMismatchError as exc:
        return Err(exc)


def matmul_shape_result(
    shape_a: ShapeType,
    shape_b: ShapeType,
) -> Result[ShapeMismatchError | ValueError, ShapeType]:
    """Compute matrix multiplication shape as ``Result[ShapeMismatchError | ValueError, ShapeType]``.

    Args:
        shape_a (ShapeType): Left operand shape.
        shape_b (ShapeType): Right operand shape.

    Returns:
        Result[ShapeMismatchError | ValueError, ShapeType]: ``Ok(ShapeType)`` or ``Err``.
    """
    try:
        return Ok(matmul_shape(shape_a, shape_b))
    except (ShapeMismatchError, ValueError) as exc:
        return Err(exc)


def normalize_axis_result(
    axis: int | tuple[int, ...] | list[int] | OpValue,
    ndim: int,
) -> Result[ShapeMismatchError | TypeError, int | tuple[int, ...]]:
    """Normalize an axis specification into ``Result[ShapeMismatchError | TypeError, int | tuple[int, ...]]``.

    Args:
        axis (int | tuple[int, ...] | list[int] | OpValue): Axis or sequence of axes.
        ndim (int): Tensor rank.

    Returns:
        Result[ShapeMismatchError | TypeError, int | tuple[int, ...]]: ``Ok`` normalized axis or ``Err``.
    """
    try:
        return Ok(normalize_axis(axis, ndim))
    except (ShapeMismatchError, TypeError) as exc:
        return Err(exc)


def _to_str_shape(
    shape: Sequence[DimensionType | SymNode | SymInt | None] | TensorShape,
) -> tuple[int | str, ...]:
    """Convert shape sequence or ``TensorShape`` to ``tuple[int | str, ...]``.

    Args:
        shape (Sequence[DimensionType | SymNode | SymInt | None] | TensorShape): Input shape.

    Returns:
        tuple[int | str, ...]: Normalized ``(int | str)`` shape tuple.
    """
    dims = shape.dims if isinstance(shape, TensorShape) else shape
    return tuple(x if is_non_bool_int(x) else str(x) for x in dims)


def _from_str_shape(shape: Sequence[ShapeDimElem]) -> tuple[int | SymInt, ...]:
    """Convert ``(int | str)`` shape representation back into ``tuple[int | SymInt, ...]``.

    Args:
        shape (Sequence[ShapeDimElem]): String/symbolic shape sequence.

    Returns:
        tuple[int | SymInt, ...]: Concrete ``int`` or ``SymInt`` shape tuple.
    """
    return tuple(int(d) if isinstance(d, (int, str)) and str(d).isdigit() else SymInt(str(d)) for d in shape)


def _set_node_shape_metadata(node: _ShapeMetadataNodeProtocol, dims: tuple[int, ...]) -> None:
    """Assign ``dims`` to ``node.shape_metadata``.

    Args:
        node (_ShapeMetadataNodeProtocol): Target node exposing ``shape_metadata``.
        dims (tuple[int, ...]): Concrete dimension tuple.
    """
    node.shape_metadata = dims


def _set_node_shape_attr(node: _ShapeAttrNodeProtocol, dims: tuple[int, ...]) -> None:
    """Assign ``dims`` to ``node.shape``.

    Args:
        node (_ShapeAttrNodeProtocol): Target node exposing ``shape``.
        dims (tuple[int, ...]): Concrete dimension tuple.
    """
    node.shape = dims


def _extract_node_raw_dims(
    node: LogicalNode | _ShapeMetadataNodeProtocol | _ShapeAttrNodeProtocol | _TrackableGraphNodeProtocol,
) -> tuple[Sequence[DimensionType | None], Callable[[tuple[int, ...]], None]] | None:
    """Extract raw shape dimensions and a typed mutation witness from ``node``.

    Args:
        node (LogicalNode | _ShapeMetadataNodeProtocol | _ShapeAttrNodeProtocol | _TrackableGraphNodeProtocol):
            Candidate graph node.

    Returns:
        tuple[Sequence[DimensionType | None], Callable[[tuple[int, ...]], None]] | None:
            ``(dims, setter)`` when ``node`` carries a list/tuple shape, else ``None``.
    """
    if isinstance(node, _ShapeMetadataNodeProtocol) and isinstance(node.shape_metadata, (list, tuple)):
        return tuple(node.shape_metadata), lambda d, n=node: _set_node_shape_metadata(n, d)
    if isinstance(node, _ShapeAttrNodeProtocol) and isinstance(node.shape, (list, tuple)):
        return tuple(node.shape), lambda d, n=node: _set_node_shape_attr(n, d)
    return None


class ShapeTracker:
    """Calculate exact output shapes given ``TensorSpec`` inputs and telemetry feedback."""

    @staticmethod
    def infer_elementwise(inputs: list[TensorSpec]) -> tuple[int | SymInt, ...]:
        """Infer broadcasted output shape for elementwise ``TensorSpec`` inputs.

        Args:
            inputs (list[TensorSpec]): Input tensor specifications.

        Returns:
            tuple[int | SymInt, ...]: Broadcasted output shape.
        """
        if not inputs:
            return ()
        shape: ShapeType = _to_str_shape(inputs[0].shape)
        for spec in inputs[1:]:
            shape = _to_str_shape(broadcast_shapes(shape, _to_str_shape(spec.shape)))
        return _from_str_shape(shape)

    @staticmethod
    def infer_matmul(input1: TensorSpec, input2: TensorSpec) -> tuple[int | SymInt, ...]:
        """Infer contracted output shape for matrix multiplication.

        Args:
            input1 (TensorSpec): Left operand spec.
            input2 (TensorSpec): Right operand spec.

        Returns:
            tuple[int | SymInt, ...]: Matrix product shape.
        """
        return _from_str_shape(matmul_shape(_to_str_shape(input1.shape), _to_str_shape(input2.shape)))

    @staticmethod
    def update_from_feedback(
        feedback_telemetry: Mapping[str, Sequence[int] | Mapping[str, Sequence[int] | int] | int],
        tracker: SymbolicConstraintTracker | None = None,
    ) -> dict[str, tuple[int, ...]]:
        """Unify runtime telemetry feedback into concrete ``tuple[int, ...]`` node shapes.

        Args:
            feedback_telemetry (Mapping[str, Sequence[int] | Mapping[str, Sequence[int] | int] | int]):
                Runtime shape telemetry mapping.
            tracker (SymbolicConstraintTracker | None): Optional constraint tracker.

        Returns:
            dict[str, tuple[int, ...]]: Concrete shape per node ID.
        """
        raw_shapes: dict[str, Sequence[int]] = {}
        nested = feedback_telemetry.get("shapes")
        if isinstance(nested, Mapping):
            for k, v in nested.items():
                if isinstance(v, (list, tuple)):
                    raw_shapes[str(k)] = [int(x) for x in v]
        else:
            for k_outer, v_outer in feedback_telemetry.items():
                if isinstance(v_outer, (list, tuple)):
                    raw_shapes[str(k_outer)] = [int(x) for x in v_outer]
        resolved: dict[str, tuple[int, ...]] = {}
        for node_id, dims in raw_shapes.items():
            clean = tuple(int(d) for d in dims)
            resolved[node_id] = clean
            if tracker is not None:
                for idx, d_val in enumerate(clean):
                    tracker.add_constraint(f"{node_id}_dim_{idx}", d_val)
        return resolved

    @staticmethod
    def resolve_dynamic_bounds(
        graph: LogicalGraph | _GraphNodesProtocol,
        telemetry: Mapping[str, Sequence[int] | Mapping[str, Sequence[int] | int] | int],
        tracker: SymbolicConstraintTracker | None = None,
    ) -> dict[str, int]:
        """Resolve symbolic dimensions across ``graph`` from concrete runtime telemetry observations.

        Args:
            graph (LogicalGraph | _GraphNodesProtocol): Target graph containing symbolic shapes.
            telemetry (Mapping[str, Sequence[int] | Mapping[str, Sequence[int] | int] | int]): Runtime observations.
            tracker (SymbolicConstraintTracker | None): Optional constraint tracker to populate.

        Returns:
            dict[str, int]: Solved mapping from symbolic dimension name to concrete integer bound.
        """
        active_tracker = tracker if tracker is not None else SymbolicConstraintTracker()
        concrete_by_node = ShapeTracker.update_from_feedback(telemetry, tracker=None)
        raw_nodes = graph.nodes
        node_iter = raw_nodes.values() if isinstance(raw_nodes, Mapping) else raw_nodes

        for node in node_iter:
            node_id = node.id if isinstance(node, (_ShapeMetadataNodeProtocol, _ShapeAttrNodeProtocol)) else ""
            if not node_id or node_id not in concrete_by_node:
                continue
            extracted = _extract_node_raw_dims(node)
            if extracted is None:
                continue
            sym_dims, setter = extracted
            observed = concrete_by_node[node_id]
            materialized: list[int] = []
            for idx, s_dim in enumerate(sym_dims):
                concrete_val = int(observed[idx]) if idx < len(observed) else 1
                materialized.append(concrete_val)
                if s_dim is not None and not is_non_bool_int(s_dim) and not str(s_dim).isdigit():
                    active_tracker.add_constraint(str(s_dim), concrete_val)
            setter(tuple(materialized))

        return active_tracker.solve()


def _conv_spatial_dim(
    in_dim: DimensionType,
    k_dim: DimensionType,
    stride: int,
    pad_total: int,
    dilation: int,
) -> DimensionType:
    """Compute 1-D spatial output extent using Tier-0 ``DIMENSION_SEMIRING`` and symbolic floor division.

    Args:
        in_dim (DimensionType): Input spatial extent.
        k_dim (DimensionType): Kernel spatial extent.
        stride (int): Convolution/pooling stride.
        pad_total (int): Total symmetric + asymmetric padding along axis.
        dilation (int): Kernel dilation factor.

    Returns:
        DimensionType: Concrete ``int`` or simplified ``SymNode`` spatial extent.
    """
    eff_k = DIMENSION_SEMIRING.add(
        DIMENSION_SEMIRING.mul(dilation, SymNode.to_node(k_dim) - SymConst(1)),
        DIMENSION_SEMIRING.one(),
    )
    numer = DIMENSION_SEMIRING.add(SymNode.to_node(in_dim), pad_total)
    diff = (SymNode.to_node(numer) - SymNode.to_node(eff_k)).simplify()
    out_expr = (SymBinaryOp("//", diff, SymConst(max(stride, 1))) + SymConst(1)).simplify()
    if isinstance(out_expr, SymConst):
        return out_expr.value
    return out_expr


def _seq_ints(raw: AttributeValue, length: int, default: int) -> tuple[int, ...]:
    """Normalize an integer or sequence attribute to ``length`` integers.

    Args:
        raw (AttributeValue): Raw attribute payload.
        length (int): Spatial rank.
        default (int): Fallback value when ``raw`` is absent.

    Returns:
        tuple[int, ...]: Tuple of ``length`` integers.
    """
    if is_non_bool_int(raw):
        return (int(raw),) * length
    if isinstance(raw, (list, tuple)) and all(is_non_bool_int(v) for v in raw):
        vals = [int(v) for v in raw if is_non_bool_int(v)]
        if len(vals) == length:
            return tuple(vals)
        if len(vals) == 2 * length:
            return tuple(vals[i] + vals[i + length] for i in range(length))
    return (default,) * length


def _transfer_conv(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Infer N-D convolution output shape ``(N, C_out, *spatial_out)`` via ``DIMENSION_SEMIRING``.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Inferred output shape or ``None`` if rank is unknown.
    """
    x_shape = ctx.input_shapes[0] if ctx.input_shapes else None
    w_shape = ctx.input_shapes[1] if len(ctx.input_shapes) > 1 else None
    if x_shape is None or w_shape is None or len(x_shape) < 3 or len(w_shape) < 3:
        return None
    spatial_rank = len(x_shape) - 2
    strides = _seq_ints(ctx.attributes.get("strides", ctx.attributes.get("stride")), spatial_rank, 1)
    dilations = _seq_ints(ctx.attributes.get("dilations", ctx.attributes.get("dilation")), spatial_rank, 1)
    pads = _seq_ints(ctx.attributes.get("pads", ctx.attributes.get("padding")), spatial_rank, 0)
    spatial_out = [
        _conv_spatial_dim(x_shape[2 + i], w_shape[2 + i], strides[i], pads[i], dilations[i])
        for i in range(spatial_rank)
    ]
    return (x_shape[0], w_shape[0], *spatial_out)


def _transfer_pool(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Infer spatial pooling output shape via ``DIMENSION_SEMIRING``.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Pooled output shape or ``None``.
    """
    x_shape = ctx.input_shapes[0] if ctx.input_shapes else None
    if x_shape is None or len(x_shape) < 3:
        return None
    spatial_rank = len(x_shape) - 2
    kernels = _seq_ints(ctx.attributes.get("kernel_shape", ctx.attributes.get("kernel_size")), spatial_rank, 1)
    strides = _seq_ints(ctx.attributes.get("strides", ctx.attributes.get("stride")), spatial_rank, 1)
    pads = _seq_ints(ctx.attributes.get("pads", ctx.attributes.get("padding")), spatial_rank, 0)
    spatial_out = [_conv_spatial_dim(x_shape[2 + i], kernels[i], strides[i], pads[i], 1) for i in range(spatial_rank)]
    return (x_shape[0], x_shape[1], *spatial_out)


def _transfer_global_pool(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Infer global spatial pooling shape ``(N, C, 1, ..., 1)``.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Global-pooled shape.
    """
    x_shape = ctx.input_shapes[0] if ctx.input_shapes else None
    if x_shape is None or len(x_shape) < 2:
        return None
    return (x_shape[0], x_shape[1]) + (1,) * (len(x_shape) - 2)


def _transfer_depth_space(
    is_depth_to_space: bool,
) -> Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]:
    """Build ``DepthToSpace`` or ``SpaceToDepth`` transfer rule over ``DIMENSION_SEMIRING``.

    Args:
        is_depth_to_space (bool): ``True`` for ``DepthToSpace``, ``False`` for ``SpaceToDepth``.

    Returns:
        Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]: Vision rearrangement rule.
    """

    def _rule(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
        """Compute rearranged ``(N, C', H', W')`` shape.

        Args:
            ctx (ShapeTransferContext): Shape transfer evaluation context.

        Returns:
            tuple[DimensionType, ...] | None: Rearranged 4-D vision shape or ``None``.
        """
        x_shape = ctx.input_shapes[0] if ctx.input_shapes else None
        raw_bs = ctx.attributes.get("blocksize", ctx.attributes.get("block_size", 1))
        bs = int(raw_bs) if is_non_bool_int(raw_bs) and int(raw_bs) >= 1 else 1
        if x_shape is None or len(x_shape) != 4:
            return None
        bs_sq = bs * bs
        if is_depth_to_space:
            c_expr = (SymNode.to_node(x_shape[1]) // SymConst(bs_sq)).simplify()
            c_out: DimensionType = c_expr.value if isinstance(c_expr, SymConst) else c_expr
            return (
                x_shape[0],
                c_out,
                DIMENSION_SEMIRING.mul(x_shape[2], bs),
                DIMENSION_SEMIRING.mul(x_shape[3], bs),
            )
        h_expr = (SymNode.to_node(x_shape[2]) // SymConst(bs)).simplify()
        w_expr = (SymNode.to_node(x_shape[3]) // SymConst(bs)).simplify()
        return (
            x_shape[0],
            DIMENSION_SEMIRING.mul(x_shape[1], bs_sq),
            h_expr.value if isinstance(h_expr, SymConst) else h_expr,
            w_expr.value if isinstance(w_expr, SymConst) else w_expr,
        )

    return _rule


def _transfer_gather(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Infer ``Gather`` output shape ``data.shape[:axis] + indices.shape + data.shape[axis+1:]``.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Gathered output shape or ``None``.

    Raises:
        ValueError: If ``axis`` is out of bounds for ``data.shape``.
    """
    data_shape = ctx.input_shapes[0] if ctx.input_shapes else None
    idx_shape = ctx.input_shapes[1] if len(ctx.input_shapes) > 1 else None
    if data_shape is None or idx_shape is None or len(data_shape) == 0:
        return None
    raw_axis = ctx.attributes.get("axis", 0)
    ax = int(raw_axis) if is_non_bool_int(raw_axis) else 0
    norm_ax = ax + len(data_shape) if ax < 0 else ax
    if norm_ax < 0 or norm_ax >= len(data_shape):
        raise ValueError(f"Gather axis {ax} out of bounds for rank {len(data_shape)}")
    return data_shape[:norm_ax] + idx_shape + data_shape[norm_ax + 1 :]


def _transfer_preserve_first(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Return ``ctx.input_shapes[0]`` unchanged for shape-preserving scatter/ragged/sparse ops.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: First operand shape.
    """
    return ctx.input_shapes[0] if ctx.input_shapes else None


def _transfer_dense_shape_attr(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Extract explicit ``dense_shape`` / ``output_shape`` attribute for ragged/sparse densification ops.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Target dense shape or ``ctx.input_shapes[0]``.
    """
    raw = ctx.attributes.get("dense_shape", ctx.attributes.get("output_shape", ctx.attributes.get("shape")))
    if isinstance(raw, (list, tuple)) and all(is_non_bool_int(v) or isinstance(v, str) for v in raw):
        return tuple(int(v) if is_non_bool_int(v) else str(v) for v in raw)
    return ctx.input_shapes[0] if ctx.input_shapes else None


def _nni(val: int) -> NonNegativeInt:
    """Wrap a non-negative integer constant into ``NonNegativeInt``.

    Args:
        val (int): Non-negative integer literal.

    Returns:
        NonNegativeInt: Typed ``NonNegativeInt``.
    """
    return NonNegativeInt(NonBoolInt(val))


_COMPILER_EXTRA_WITNESSES: tuple[ShapeTransferWitness, ...] = (
    ShapeTransferWitness(
        op_names=(OpName("Conv"), OpName("Conv1D"), OpName("Conv2D"), OpName("Conv3D")),
        min_arity=_nni(2),
        transfer_fn=_transfer_conv,
    ),
    ShapeTransferWitness(
        op_names=(
            OpName("MaxPool"),
            OpName("MaxPool1D"),
            OpName("MaxPool2D"),
            OpName("MaxPool3D"),
            OpName("AveragePool"),
            OpName("AvgPool2D"),
        ),
        min_arity=_nni(1),
        transfer_fn=_transfer_pool,
    ),
    ShapeTransferWitness(
        op_names=(OpName("GlobalAveragePool"), OpName("GlobalMaxPool")),
        min_arity=_nni(1),
        transfer_fn=_transfer_global_pool,
    ),
    ShapeTransferWitness(
        op_names=(OpName("DepthToSpace"), OpName("PixelShuffle")),
        min_arity=_nni(1),
        transfer_fn=_transfer_depth_space(True),
    ),
    ShapeTransferWitness(
        op_names=(OpName("SpaceToDepth"), OpName("PixelUnshuffle")),
        min_arity=_nni(1),
        transfer_fn=_transfer_depth_space(False),
    ),
    ShapeTransferWitness(
        op_names=(OpName("Gather"),),
        min_arity=_nni(2),
        transfer_fn=_transfer_gather,
    ),
    ShapeTransferWitness(
        op_names=(
            OpName("ScatterElements"),
            OpName("ScatterND"),
            OpName("ScatterUpdate"),
            OpName("RaggedValues"),
        ),
        min_arity=_nni(1),
        transfer_fn=_transfer_preserve_first,
    ),
    ShapeTransferWitness(
        op_names=(
            OpName("RaggedFromRowSplits"),
            OpName("RaggedToDense"),
            OpName("SparseCOO"),
            OpName("SparseToDense"),
            OpName("Resize"),
        ),
        min_arity=_nni(1),
        transfer_fn=_transfer_dense_shape_attr,
    ),
)

_COMPILER_MIN_ARITIES: dict[str, int] = {
    str(op): int(w.min_arity) for w in _COMPILER_EXTRA_WITNESSES for op in w.op_names
}


def _build_compiler_shape_registry() -> ShapeInferenceRuleRegistry:
    """Construct the frozen ``COMPILER_SHAPE_REGISTRY`` layering compiler witnesses atop Tier 1.

    Returns:
        ShapeInferenceRuleRegistry: Immutable shape transfer witness dictionary.
    """
    extension = ShapeInferenceRuleRegistry.from_witnesses(_COMPILER_EXTRA_WITNESSES)
    return SHAPE_RULE_REGISTRY_MONOID.semigroup.combine(DEFAULT_SHAPE_RULE_REGISTRY, extension)


COMPILER_SHAPE_REGISTRY: ShapeInferenceRuleRegistry = _build_compiler_shape_registry()


def infer_compiler_op_specs_result(
    op_type: str,
    input_specs: Sequence[TensorSpec],
    attributes: Mapping[str, AttributeValue] | None = None,
    *,
    node_id: str | None = None,
    num_outputs: int = 1,
    tracker: SymbolicConstraintTracker | None = None,
    registry: ShapeInferenceRuleRegistry = COMPILER_SHAPE_REGISTRY,
) -> Result[ShapeDTypeFault, tuple[TensorSpec, ...]]:
    """Infer output ``TensorSpec`` tuple via ``COMPILER_SHAPE_REGISTRY`` returning ``Result[ShapeDTypeFault, ...]``.

    Args:
        op_type (str): Canonical or compiler operator name.
        input_specs (Sequence[TensorSpec]): Input ``TensorSpec`` sequence.
        attributes (Mapping[str, AttributeValue] | None): Optional operator attributes.
        node_id (str | None): Optional graph node identifier for fault diagnostics.
        num_outputs (int): Output port count (defaults to ``1``).
        tracker (SymbolicConstraintTracker | None): Optional symbolic constraint tracker.
        registry (ShapeInferenceRuleRegistry): Immutable transfer rule registry.

    Returns:
        Result[ShapeDTypeFault, tuple[TensorSpec, ...]]:
            ``Ok(tuple[TensorSpec, ...])`` on success or ``Err(ShapeDTypeFault)`` on unknown/invalid op shape.
    """
    op_key = OpName(op_type)
    nid_opt = NodeId(node_id) if node_id else None
    transfer_fn = registry.lookup(op_type)
    if transfer_fn is None:
        return Err(
            ShapeDTypeFault(
                node_id=nid_opt,
                op_type=op_key,
                expected="registered ShapeTransferWitness",
                actual=op_type,
                reason=f"No shape transfer witness registered for op {op_type!r}.",
            )
        )
    req_arity = _COMPILER_MIN_ARITIES.get(op_type, 0)
    if len(input_specs) < req_arity:
        return Err(
            ShapeDTypeFault(
                node_id=nid_opt,
                op_type=op_key,
                expected=f">= {req_arity} inputs",
                actual=f"{len(input_specs)} inputs",
                reason=f"Op {op_type!r} requires at least {req_arity} inputs.",
            )
        )
    active_tracker = tracker if tracker is not None else SymbolicConstraintTracker()
    ctx = ShapeTransferContext(
        node_id=node_id or op_type,
        input_shapes=tuple(tuple(s.shape) for s in input_specs),
        attributes=attributes if attributes is not None else {},
        num_outputs=max(num_outputs, 1),
        tracker=active_tracker,
    )
    try:
        out_dims = transfer_fn(ctx)
    except (_IRShapeMismatchError, ShapeMismatchError, ValueError, TypeError) as exc:
        return Err(
            ShapeDTypeFault(
                node_id=nid_opt,
                op_type=op_key,
                expected="compatible operand shapes",
                actual=str(ctx.input_shapes),
                reason=str(exc),
            )
        )
    if out_dims is None:
        return Err(
            ShapeDTypeFault(
                node_id=nid_opt,
                op_type=op_key,
                expected="resolvable output shape",
                actual=str(ctx.input_shapes),
                reason=f"Shape transfer witness for {op_type!r} returned indeterminate shape.",
            )
        )
    lead_dtype = input_specs[0].dtype if input_specs else DType.float32
    spec = TensorSpec(shape=out_dims, dtype=lead_dtype)
    return Ok((spec,) * max(num_outputs, 1))


@dataclasses.dataclass(frozen=True)
class BroadcastShapeElem:
    """Element of the concrete tensor shape broadcast bounded lattice ``(⊥=(), Shape, ⊤=Conflict)``."""

    dims: tuple[int, ...] = ()
    is_conflict: bool = False

    @staticmethod
    def bottom() -> BroadcastShapeElem:
        """Return scalar identity shape ``()`` (``⊥``).

        Returns:
            BroadcastShapeElem: Rank-0 scalar shape element.
        """
        return BroadcastShapeElem(dims=(), is_conflict=False)

    @staticmethod
    def top() -> BroadcastShapeElem:
        """Return unbroadcastable conflict top element ``⊤``.

        Returns:
            BroadcastShapeElem: Conflict top element.
        """
        return BroadcastShapeElem(dims=(), is_conflict=True)

    @staticmethod
    def of(dims: Sequence[int]) -> BroadcastShapeElem:
        """Construct a concrete positive-dimension ``BroadcastShapeElem``.

        Args:
            dims (Sequence[int]): Concrete positive integer tensor dimensions.

        Returns:
            BroadcastShapeElem: Concrete shape lattice element, or ``top()`` if any dimension is ``< 1``.
        """
        tup = tuple(dims)
        if any(d < 1 for d in tup):
            return BroadcastShapeElem.top()
        return BroadcastShapeElem(dims=tup, is_conflict=False)


def _join_broadcast_shape(lhs: BroadcastShapeElem, rhs: BroadcastShapeElem) -> BroadcastShapeElem:
    """Compute least upper bound (broadcast output shape) of two ``BroadcastShapeElem`` values.

    Args:
        lhs (BroadcastShapeElem): Left tensor shape element.
        rhs (BroadcastShapeElem): Right tensor shape element.

    Returns:
        BroadcastShapeElem: Broadcasted shape or ``BroadcastShapeElem.top()`` on dimension conflict.
    """
    if lhs.is_conflict or rhs.is_conflict:
        return BroadcastShapeElem.top()
    res = _ir_broadcast_shapes_result(lhs.dims, rhs.dims)
    if isinstance(res, Ok) and all(is_non_bool_int(d) for d in res.value):
        return BroadcastShapeElem(dims=tuple(int(d) for d in res.value if is_non_bool_int(d)), is_conflict=False)
    return BroadcastShapeElem.top()


def _meet_broadcast_shape(lhs: BroadcastShapeElem, rhs: BroadcastShapeElem) -> BroadcastShapeElem:
    """Compute greatest lower bound (maximal common source shape) of two ``BroadcastShapeElem`` values.

    Args:
        lhs (BroadcastShapeElem): Left tensor shape element.
        rhs (BroadcastShapeElem): Right tensor shape element.

    Returns:
        BroadcastShapeElem: Maximal shape that broadcasts cleanly into both ``lhs`` and ``rhs``.
    """
    if lhs.is_conflict:
        return rhs
    if rhs.is_conflict:
        return lhs
    min_len = min(len(lhs.dims), len(rhs.dims))
    if min_len == 0:
        return BroadcastShapeElem.bottom()
    tail_a = lhs.dims[-min_len:]
    tail_b = rhs.dims[-min_len:]
    common = tuple(da if da == db else 1 for da, db in zip(tail_a, tail_b))
    return BroadcastShapeElem(dims=common, is_conflict=False)


COMPILER_BROADCAST_EQ: Eq[BroadcastShapeElem] = Eq(eq=lambda a, b: a == b)
COMPILER_BROADCAST_HASH: HashableWitness[BroadcastShapeElem] = HashableWitness(
    eq_witness=COMPILER_BROADCAST_EQ,
    hash_value=hash,
)
COMPILER_BROADCAST_LATTICE: BoundedLattice[BroadcastShapeElem] = BoundedLattice(
    eq_witness=COMPILER_BROADCAST_EQ,
    bottom=BroadcastShapeElem.bottom,
    top=BroadcastShapeElem.top,
    join=_join_broadcast_shape,
    meet=_meet_broadcast_shape,
)
COMPILER_BROADCAST_MONOID: Monoid[BroadcastShapeElem] = Monoid(
    empty=BroadcastShapeElem.bottom,
    semigroup=Semigroup(combine=_join_broadcast_shape),
)


def broadcast_many_shapes_result(
    shapes: Sequence[ShapeType],
    tracker: SymbolicConstraintTracker | None = None,
) -> Result[ShapeMismatchError, ShapeType]:
    """Fold N concrete or symbolic shapes via broadcasting into an explicit ``Result``.

    Args:
        shapes (Sequence[ShapeType]): Sequence of input tensor shapes (empty folds to scalar ``()``).
        tracker (SymbolicConstraintTracker | None): Optional symbolic constraint tracker.

    Returns:
        Result[ShapeMismatchError, ShapeType]: ``Ok(ShapeType)`` or ``Err(ShapeMismatchError)`` on incompatibility.
    """
    acc: ShapeType = ()
    for shp in shapes:
        step = broadcast_shapes_result(acc, shp, tracker=tracker)
        if isinstance(step, Err):
            return step
        acc = step.value
    return Ok(acc)


def compute_contiguous_strides(shape: Sequence[int | SymNode | SymInt]) -> tuple[int, ...]:
    """Compute row-major contiguous strides for a concrete or symbolic tensor shape.

    Args:
        shape (Sequence[int | SymNode | SymInt]): Dimensions of the tensor.

    Returns:
        tuple[int, ...]: Contiguous stride tuple.
    """
    if not shape:
        return ()
    strides: list[int] = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        next_dim = shape[i + 1]
        strides[i] = strides[i + 1] * next_dim if is_non_bool_int(next_dim) else strides[i + 1]
    return tuple(strides)


_ = (_IRShapeMismatchError, Ring, Semiring)

__all__ = [
    "AlgebraicRuleModel",
    "AlgebraicRuleSetModel",
    "BroadcastShapeElem",
    "COMPILER_BROADCAST_EQ",
    "COMPILER_BROADCAST_HASH",
    "COMPILER_BROADCAST_LATTICE",
    "COMPILER_BROADCAST_MONOID",
    "COMPILER_POLYNOMIAL_EQ",
    "COMPILER_POLYNOMIAL_HASH",
    "COMPILER_POLYNOMIAL_RING",
    "COMPILER_POLYNOMIAL_SEMIRING",
    "COMPILER_SHAPE_REGISTRY",
    "COMPILER_SYM_NODE_EQ",
    "COMPILER_SYM_NODE_HASH",
    "COMPILER_SYM_NODE_REWRITE",
    "DIMENSION_SEMIRING",
    "Polynomial",
    "ShapeInferenceRuleRegistry",
    "ShapeTracker",
    "ShapeTransferContext",
    "ShapeTransferWitness",
    "ShapeType",
    "SymBinaryOp",
    "SymConst",
    "SymInt",
    "SymNode",
    "SymPiecewise",
    "SymUnaryOp",
    "SymVar",
    "SymbolicConstraintTracker",
    "SymbolicSolver",
    "_broadcast_dim",
    "_from_str_shape",
    "_matmul_shape_1d",
    "_matmul_shape_2d",
    "_parse_sym_str",
    "_poly_to_symnode",
    "_to_str_shape",
    "_tokenize_expr",
    "broadcast_many_shapes_result",
    "broadcast_shapes",
    "broadcast_shapes_result",
    "compute_contiguous_strides",
    "infer_compiler_op_specs_result",
    "load_algebraic_rules",
    "matmul_shape",
    "matmul_shape_result",
    "normalize_axis",
    "normalize_axis_result",
]
