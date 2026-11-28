"""Common autodiff rules definitions."""

from __future__ import annotations

import enum
import typing
from collections.abc import Callable, Sequence
from types import MappingProxyType

from ml_switcheroo_ir import LogicalGraph, LogicalNode

from ml_switcheroo_compiler.grad.typeclasses import (
    DifferentiableOpDictionary,
    GraphJvpRuleProtocol,
    GraphVjpRuleProtocol,
)


class UnconnectedGradients(enum.Enum):
    """Enum representing handling of unconnected gradients."""

    NONE = "none"
    ZERO = "zero"


VJPCallable = Callable[[LogicalGraph, LogicalNode, str], tuple[UnconnectedGradients, ...]]
JVPCallable = Callable[[LogicalGraph, LogicalNode, typing.Union["str", Sequence[str]]], str]

_DIFFERENTIABLE_OP_WITNESSES: dict[str, DifferentiableOpDictionary] = {}


def register_differentiable_op_witness(
    op_name: str,
    *,
    jvp_rule: GraphJvpRuleProtocol | None = None,
    vjp_rule: GraphVjpRuleProtocol | None = None,
) -> DifferentiableOpDictionary:
    """Register or merge a frozen ``DifferentiableOpDictionary`` witness for ``op_name``.

    Args:
        op_name (str): Canonical IR operation name.
        jvp_rule (GraphJvpRuleProtocol | None): Optional forward-mode JVP rule witness.
        vjp_rule (GraphVjpRuleProtocol | None): Optional reverse-mode VJP rule witness.

    Returns:
        DifferentiableOpDictionary: Registered frozen witness dictionary.
    """
    existing = _DIFFERENTIABLE_OP_WITNESSES.get(op_name)
    updated = (
        existing.with_graph_rules(jvp_rule=jvp_rule, vjp_rule=vjp_rule)
        if existing is not None
        else DifferentiableOpDictionary.from_graph_rules(op_name, jvp_rule=jvp_rule, vjp_rule=vjp_rule)
    )
    _DIFFERENTIABLE_OP_WITNESSES[op_name] = updated
    return updated


def get_registered_op_witness(op_name: str) -> DifferentiableOpDictionary | None:
    """Look up a registered ``DifferentiableOpDictionary`` witness for ``op_name``.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        DifferentiableOpDictionary | None: Registered frozen witness or ``None``.
    """
    return _DIFFERENTIABLE_OP_WITNESSES.get(op_name)


def snapshot_registered_op_witnesses() -> MappingProxyType[str, DifferentiableOpDictionary]:
    """Return an immutable ``MappingProxyType`` view of registered ``DifferentiableOpDictionary`` witnesses.

    Returns:
        MappingProxyType[str, DifferentiableOpDictionary]: Frozen snapshot of registered AD witnesses.
    """
    return MappingProxyType(dict(_DIFFERENTIABLE_OP_WITNESSES))


def make_zero_vjp(name: str) -> VJPCallable:
    """Create a VJP function that returns zero gradients for a given operation.

    Args:
        name (str): The name of the operation.

    Returns:
        VJPCallable: The generated VJP function.
    """

    def vjp(graph: LogicalGraph, node: LogicalNode, cotangent: str) -> tuple[UnconnectedGradients, ...]:
        """Return zero gradients for all inputs.

        Args:
            graph (LogicalGraph): The IR graph.
            node (LogicalNode): The node.
            cotangent (str): The cotangent ID.

        Returns:
            tuple[UnconnectedGradients, ...]: Tuple of ZERO values.
        """
        return tuple(UnconnectedGradients.ZERO for _ in node.inputs)

    return vjp


def make_zero_jvp(name: str) -> JVPCallable:
    """Create a JVP function that returns zero gradients for a given operation.

    Args:
        name (str): The name of the operation.

    Returns:
        JVPCallable: The generated JVP function.
    """

    def jvp(graph: LogicalGraph, node: LogicalNode, tangents: Sequence[str] | str) -> str:
        """Return empty string to represent a zero tangent.

        Args:
            graph (LogicalGraph): The IR graph.
            node (LogicalNode): The node.
            tangents (Sequence[str] | str): The input tangents.

        Returns:
            str: Empty string representing zero tangent.
        """
        return ""

    return jvp
