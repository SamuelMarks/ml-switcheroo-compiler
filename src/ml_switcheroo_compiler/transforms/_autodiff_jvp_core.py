"""Forward-mode (JVP) expression compiler and per-node tangent propagation."""

from __future__ import annotations

import ast
import inspect
import typing
import uuid

from ml_switcheroo_ir import AttributeValue, IRGraph, LogicalNode, Ok

import ml_switcheroo_compiler.transforms.autodiff as _ad_mod
from ml_switcheroo_compiler.core.errors import AutodiffFault, MissingJVPRuleError, _opt_node_id, _opt_op_name
from ml_switcheroo_compiler.core.shape import ShapeLike
from ml_switcheroo_compiler.grad.typeclasses import (
    SCALAR_TANGENT_MONOID,
    GraphJvpRuleProtocol,
    ScalarTangentElem,
    TangentKind,
)
from ml_switcheroo_compiler.transforms.autodiff_rules import jvp_registry as _jvp_reg
from ml_switcheroo_compiler.transforms.autodiff_rules.common import UnconnectedGradients
from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import JVPRuleCallable, get_jvp_dictionary

_ORIG_GET_JVP = _jvp_reg.get_jvp

_BINOP_TO_IR_OP: dict[type[ast.operator], str] = {
    ast.Add: "Add",
    ast.Sub: "Subtract",
    ast.Mult: "Multiply",
    ast.Div: "TrueDivide",
}


@typing.runtime_checkable
class JvpRuleCallable(typing.Protocol):
    """Protocol for JVP rule functions (both graph-based and expression-based)."""

    def __call__(
        self, *args: IRGraph | LogicalNode | str | list[str]
    ) -> str | tuple[str, ...] | UnconnectedGradients | None:
        """Execute the JVP rule.

        Args:
            *args: Rule arguments.

        Returns:
            str | tuple[str, ...] | UnconnectedGradients | None: Output tangent node ID(s) or expression string.
        """
        ...


def _scalar_tangent_for_node(graph: IRGraph, node_id: str) -> ScalarTangentElem | None:
    """Extract a ``ScalarTangentElem`` if ``node_id`` is a scalar numeric ``Constant`` node.

    Args:
        graph (IRGraph): Computation graph.
        node_id (str): Candidate tangent node identifier.

    Returns:
        ScalarTangentElem | None: ``ScalarTangentElem`` for scalar numeric constants, else ``None``.
    """
    node = graph.nodes.get(node_id)
    if node is None or node.op_type != "Constant":
        return None
    val = node.attributes.get("value")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        return ScalarTangentElem.zero() if fval == 0.0 else ScalarTangentElem.of(fval)
    return None


def _fold_scalar_add_tangents(graph: IRGraph, left_id: str, right_id: str) -> str | None:
    """Simplify ``Add`` of scalar constant tangents using ``SCALAR_TANGENT_MONOID``.

    Args:
        graph (IRGraph): Target IR graph.
        left_id (str): Left tangent node ID.
        right_id (str): Right tangent node ID.

    Returns:
        str | None: Simplified tangent node ID when foldable, else ``None``.
    """
    lhs_tan = _scalar_tangent_for_node(graph, left_id)
    rhs_tan = _scalar_tangent_for_node(graph, right_id)
    if lhs_tan is not None and lhs_tan.kind == TangentKind.ZERO:
        return right_id
    if rhs_tan is not None and rhs_tan.kind == TangentKind.ZERO:
        return left_id
    if lhs_tan is not None and rhs_tan is not None:
        combined = SCALAR_TANGENT_MONOID.semigroup.combine(lhs_tan, rhs_tan)
        folded_id = f"jvp_const_{uuid.uuid4().hex[:6]}"
        graph.nodes[folded_id] = LogicalNode(
            id=folded_id,
            op_type="Constant",
            attributes={"value": combined.value},
            shape_metadata=(),
        )
        return folded_id
    return None


def _get_input_tangents(new_graph: IRGraph, node: LogicalNode, tangents: dict[str, str]) -> list[str]:
    """Get or create input tangents for a node using ``ScalarTangentElem.zero()`` materialization.

    Args:
        new_graph (IRGraph): The IR graph being constructed.
        node (LogicalNode): The IR node.
        tangents (dict[str, str]): Mapping of node IDs to tangent node IDs.

    Returns:
        list[str]: A list of input tangent node IDs.
    """
    zero_elem = SCALAR_TANGENT_MONOID.empty()
    input_tangents: list[str] = []
    for inp in node.inputs:
        if inp in tangents:
            input_tangents.append(tangents[inp])
        else:
            zero_id = f"jvp_zeros_{uuid.uuid4().hex[:6]}"
            zeros_node = LogicalNode(
                id=zero_id,
                op_type="Constant",
                attributes={"value": zero_elem.value},
                shape_metadata=new_graph.nodes[inp].shape_metadata,
            )
            new_graph.nodes[zero_id] = zeros_node
            input_tangents.append(zero_id)
    return input_tangents


def _emit_jvp_binop(
    graph: IRGraph,
    op_node: ast.operator,
    left_id: str,
    right_id: str,
    norm_shape: tuple[int | str, ...] | list[int | str] | None,
) -> str:
    """Emit or fold a binary operator AST node inside a JVP expression.

    Args:
        graph (IRGraph): Target IR graph.
        op_node (ast.operator): Binary operator AST node.
        left_id (str): Left operand IR node ID.
        right_id (str): Right operand IR node ID.
        norm_shape (tuple[int | str, ...] | list[int | str] | None): Expected shape metadata.

    Returns:
        str: Emitted or folded IR node ID.

    Raises:
        ValueError: If ``op_node`` is unsupported.
    """
    from ml_switcheroo_compiler.ops.base import emit_ir_node

    if isinstance(op_node, ast.Add):
        folded = _fold_scalar_add_tangents(graph, left_id, right_id)
        if folded is not None:
            return folded
    op_type = _BINOP_TO_IR_OP.get(type(op_node))
    if op_type is None:
        raise ValueError(f"Unsupported binary operator in JVP expression: {type(op_node)}")
    return emit_ir_node(graph, op_type, [left_id, right_id], norm_shape)


def _compile_jvp_expr(expr_str: str, graph: IRGraph, shape_metadata: ShapeLike, inverse_map: dict[str, str]) -> str:
    """Compile a JVP expression string into IR nodes with ``SCALAR_TANGENT_MONOID`` simplification.

    Args:
        expr_str (str): The expression string.
        graph (IRGraph): The target IR graph.
        shape_metadata (ShapeLike): Expected shape.
        inverse_map (dict[str, str]): Variable substitution map.

    Returns:
        str: The ID of the final tangent node.
    """
    from ml_switcheroo_compiler.ops.base import emit_ir_node

    root = ast.parse(expr_str, mode="eval").body
    norm_shape: tuple[int | str, ...] | list[int | str] | None = (
        tuple(int(d) if isinstance(d, int) else str(d) for d in shape_metadata)
        if isinstance(shape_metadata, (list, tuple))
        else None
    )

    def _convert(ast_node: ast.AST) -> str:
        """Recursively convert an AST node to IR.

        Args:
            ast_node (ast.AST): The AST node.

        Returns:
            str: Generated IR node ID.

        Raises:
            ValueError: If an unsupported AST node is encountered.
        """
        if isinstance(ast_node, ast.Name):
            return inverse_map.get(ast_node.id, ast_node.id)
        if isinstance(ast_node, ast.BinOp):
            return _emit_jvp_binop(graph, ast_node.op, _convert(ast_node.left), _convert(ast_node.right), norm_shape)
        if isinstance(ast_node, ast.UnaryOp):
            operand_id = _convert(ast_node.operand)
            return (
                emit_ir_node(graph, "Negative", [operand_id], norm_shape)
                if isinstance(ast_node.op, ast.USub)
                else operand_id
            )
        if isinstance(ast_node, ast.Constant):
            const_id = f"jvp_const_{uuid.uuid4().hex[:6]}"
            c_val: AttributeValue = ast_node.value if isinstance(ast_node.value, (int, float, str, bool)) else None
            graph.nodes[const_id] = LogicalNode(
                id=const_id,
                op_type="Constant",
                attributes={"value": c_val},
                shape_metadata=(),
            )
            return const_id
        raise ValueError(f"Unsupported AST node in JVP expression: {type(ast_node)}")

    return _convert(root)


def _invoke_style2_jvp_rule(
    jvp_func: JvpRuleCallable | JVPRuleCallable | GraphJvpRuleProtocol,
    sig: inspect.Signature,
    new_graph: IRGraph,
    node: LogicalNode,
    input_tangents: list[str],
) -> str | tuple[str, ...] | UnconnectedGradients | None:
    """Invoke a JVP rule using the 'style 2' parameter mapping.

    Args:
        jvp_func (JvpRuleCallable | JVPRuleCallable | GraphJvpRuleProtocol): The JVP function.
        sig (inspect.Signature): The signature of the JVP function.
        new_graph (IRGraph): The target IR graph.
        node (LogicalNode): The IR node.
        input_tangents (list[str]): The list of input tangents.

    Returns:
        str | tuple[str, ...] | UnconnectedGradients | None: The result of the JVP rule.

    Raises:
        MissingJVPRuleError: If executing ``jvp_func`` fails or ``jvp_func`` is not callable.
    """
    args = input_tangents + list(node.inputs)
    param_keys = [
        name
        for name, param in sig.parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    call_args = args[: len(param_keys)]

    safe_id_map: dict[str, str] = {}
    inverse_map: dict[str, str] = {}
    for i, orig_id in enumerate(call_args):
        safe_id = f"safe_id_{i}"
        safe_id_map[orig_id] = safe_id
        inverse_map[safe_id] = orig_id

    safe_call_args = [safe_id_map[orig_id] for orig_id in call_args]

    try:
        if not isinstance(jvp_func, JvpRuleCallable):
            raise TypeError(f"JVP rule for {node.op_type} is not callable")
        expr = jvp_func(*safe_call_args)
        if isinstance(expr, str):
            return _ad_mod._compile_jvp_expr(expr, new_graph, node.shape_metadata, inverse_map)
        return expr
    except (
        AttributeError,
        ImportError,
        LookupError,
        OSError,
        ArithmeticError,
        RuntimeError,
        SyntaxError,
        TypeError,
        ValueError,
    ) as e:
        fault = AutodiffFault(
            mode="jvp",
            op_type=_opt_op_name(node.op_type),
            node_id=_opt_node_id(node.id),
            reason=f"Failed to execute JVP rule for {node.op_type}: {e}",
        )
        raise MissingJVPRuleError(fault.reason, domain_error=fault) from e


def _invoke_jvp_rule(
    jvp_func: JvpRuleCallable | JVPRuleCallable | GraphJvpRuleProtocol,
    new_graph: IRGraph,
    node: LogicalNode,
    input_tangents: list[str],
) -> str | tuple[str, ...] | UnconnectedGradients | None:
    """Invoke a JVP rule function, auto-detecting the style.

    Args:
        jvp_func (JvpRuleCallable | JVPRuleCallable | GraphJvpRuleProtocol): The JVP function.
        new_graph (IRGraph): The target IR graph.
        node (LogicalNode): The IR node.
        input_tangents (list[str]): The list of input tangents.

    Returns:
        str | tuple[str, ...] | UnconnectedGradients | None: The result of the JVP rule.

    Raises:
        MissingJVPRuleError: If no valid JVP signature matches or execution fails.
    """
    sig = inspect.signature(jvp_func)
    if "graph" in sig.parameters and "node" in sig.parameters:
        try:
            tan_arg: list[str] | str = input_tangents[0] if len(input_tangents) == 1 else input_tangents
            return jvp_func(new_graph, node, tan_arg)
        except (
            AttributeError,
            ImportError,
            LookupError,
            OSError,
            ArithmeticError,
            RuntimeError,
            SyntaxError,
            TypeError,
            ValueError,
        ) as e:
            fault = AutodiffFault(
                mode="jvp",
                op_type=_opt_op_name(node.op_type),
                node_id=_opt_node_id(node.id),
                reason=f"Failed to execute JVP rule for {node.op_type}: {e}",
            )
            raise MissingJVPRuleError(fault.reason, domain_error=fault) from e

    has_tangent_param = any("tangent" in p_name for p_name in sig.parameters)
    if len(sig.parameters) >= 2 and has_tangent_param:
        return _ad_mod._invoke_style2_jvp_rule(jvp_func, sig, new_graph, node, input_tangents)

    raw_node: LogicalNode | None = node
    reason = f"No valid JVP rule signature matched for {raw_node.op_type if raw_node is not None else None}"
    fault = AutodiffFault(
        mode="jvp",
        op_type=_opt_op_name(raw_node.op_type if raw_node is not None else None),
        node_id=_opt_node_id(raw_node.id if raw_node is not None else None),
        reason=reason,
    )
    raise MissingJVPRuleError(reason, domain_error=fault)


def _emit_jvp_output_node(new_graph: IRGraph, node: LogicalNode, tangents: dict[str, str]) -> None:
    """Emit a ``jvp_output_*`` ``Output`` node gathering or zero-filling output tangents.

    Args:
        new_graph (IRGraph): Target JVP graph.
        node (LogicalNode): Primal ``Output`` node.
        tangents (dict[str, str]): Mutable node-ID to tangent-ID mapping.
    """
    zero_elem = SCALAR_TANGENT_MONOID.empty()
    out_tangent_ids: list[str] = []
    for inp in node.inputs:
        if inp in tangents:
            out_tangent_ids.append(tangents[inp])
        else:
            zero_id = f"jvp_zeros_{uuid.uuid4().hex[:6]}"
            new_graph.nodes[zero_id] = LogicalNode(
                id=zero_id,
                op_type="Constant",
                attributes={"value": zero_elem.value},
                shape_metadata=new_graph.nodes[inp].shape_metadata,
            )
            tangents[inp] = zero_id
            out_tangent_ids.append(zero_id)

    jvp_out_node_id = f"jvp_output_{uuid.uuid4().hex[:6]}"
    new_graph.nodes[jvp_out_node_id] = LogicalNode(
        id=jvp_out_node_id,
        op_type="Output",
        inputs=out_tangent_ids,
        shape_metadata=(),
    )
    tangents[node.id] = jvp_out_node_id


def _resolve_jvp_rule_witness(node: LogicalNode) -> JvpRuleCallable | JVPRuleCallable | GraphJvpRuleProtocol:
    """Resolve the JVP rule witness for ``node`` via ``DifferentiableOpDictionary`` or patched ``get_jvp``.

    Args:
        node (LogicalNode): Primal node being differentiated.

    Returns:
        JvpRuleCallable | JVPRuleCallable | GraphJvpRuleProtocol: Resolved JVP rule callable.

    Raises:
        ValueError: If no JVP rule is registered for ``node.op_type``.
    """
    if _jvp_reg.get_jvp is _ORIG_GET_JVP:
        dict_res = get_jvp_dictionary(node.op_type)
        if not isinstance(dict_res, Ok) or dict_res.value.jvp_rule is None:
            raise ValueError(f"Missing JVP rule for operation: {node.op_type}")
        return _jvp_reg._JVP_REGISTRY.get(node.op_type, dict_res.value.jvp_rule)
    try:
        return _jvp_reg.get_jvp(node.op_type)
    except ValueError:
        raise ValueError(f"Missing JVP rule for operation: {node.op_type}") from None


def _process_jvp_node(
    new_graph: IRGraph,
    node: LogicalNode,
    tangents: dict[str, str],
) -> None:
    """Process a single node for forward-mode JVP via ``DifferentiableOpDictionary`` witnesses.

    Args:
        new_graph (IRGraph): The target IR graph.
        node (LogicalNode): The IR node to process.
        tangents (dict[str, str]): Mapping of node IDs to tangent node IDs.

    Raises:
        ValueError: If a required JVP rule is missing.
        MissingJVPRuleError: If the resolved JVP rule fails during invocation.
    """
    if node.op_type == "Output":
        _emit_jvp_output_node(new_graph, node, tangents)
        return
    if node.op_type in ("Input", "Constant", "StopGradient") or not any(inp in tangents for inp in node.inputs):
        return

    jvp_func = _resolve_jvp_rule_witness(node)
    input_tangents = _ad_mod._get_input_tangents(new_graph, node, tangents)
    try:
        out_tangent = _ad_mod._invoke_jvp_rule(jvp_func, new_graph, node, input_tangents)
        if out_tangent is not None and out_tangent != UnconnectedGradients.NONE:
            tangents[node.id] = str(out_tangent)
    except ValueError:
        raise ValueError(f"Missing JVP rule for operation: {node.op_type}") from None
