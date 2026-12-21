"""Provide a registry for Jacobian-Vector Product (JVP) rules backed by ``DifferentiableOpDictionary`` witnesses."""

from __future__ import annotations

import os
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Err, LogicalGraph, LogicalNode, Ok, Result
from pydantic import BaseModel, Field

from ml_switcheroo_compiler._manifests import get_manifest_nested_dict, read_structured_file
from ml_switcheroo_compiler.core.errors import AutodiffFault, _opt_op_name
from ml_switcheroo_compiler.grad.typeclasses import DifferentiableOpDictionary, GraphJvpRuleProtocol
from ml_switcheroo_compiler.transforms.autodiff_rules.common import (
    UnconnectedGradients,
    get_registered_op_witness,
    register_differentiable_op_witness,
)


@typing.runtime_checkable
class JVPRuleCallable(typing.Protocol):
    """Protocol for Jacobian-Vector Product (JVP) rule callables."""

    def __call__(
        self,
        graph: LogicalGraph,
        node: LogicalNode,
        tangents: Sequence[str] | str,
        /,
    ) -> str | tuple[str, ...] | UnconnectedGradients | None:
        """Evaluate the JVP rule for a node.

        Args:
            graph (LogicalGraph): Target IR graph.
            node (LogicalNode): Target IR node.
            tangents (Sequence[str] | str): Incoming tangent node ID(s).

        Returns:
            str | tuple[str, ...] | UnconnectedGradients | None: Output tangent(s).
        """
        ...


class JVPRuleModel(BaseModel):
    """Declarative Jacobian-Vector Product (JVP) rule specification."""

    jvp: str = Field(description="Symbolic derivative expression for the forward tangent propagation.")
    description: str | None = Field(default=None, description="Human-readable description of the rule.")


class PrimitiveJVPsModel(BaseModel):
    """Container model for primitive JVP rules."""

    rules: dict[str, JVPRuleModel] = Field(default_factory=dict, description="Mapping of op_name to JVP rule.")


_DECLARATIVE_JVP_CACHE: dict[str, JVPRuleModel] | None = None


def load_primitive_jvp_rules(path: str | None = None) -> dict[str, JVPRuleModel]:
    """Load and validate declarative primitive JVP rules via Pydantic model.

    Args:
        path (str | None): Optional custom override path to a primitive JVPs file.

    Returns:
        dict[str, JVPRuleModel]: Parsed and validated JVP rule specifications.
    """
    global _DECLARATIVE_JVP_CACHE
    if _DECLARATIVE_JVP_CACHE is not None and path is None:
        return _DECLARATIVE_JVP_CACHE

    loaded_rules: dict[str, JVPRuleModel] = {}
    if path is None:
        data = get_manifest_nested_dict("autodiff_rules", "domain_files", "primitive_jvps")
        if not data:
            data = get_manifest_nested_dict("autodiff_rules", "domain_files", "jvp_rules")
    elif os.path.exists(path):
        parsed = read_structured_file(path)
        data = dict(parsed) if isinstance(parsed, dict) else {}
    else:
        data = {}

    for k, v in data.items():
        if isinstance(v, dict) and "jvp" in v:
            jvp_val = v.get("jvp")
            desc_val = v.get("description")
            if isinstance(jvp_val, str) and (desc_val is None or isinstance(desc_val, str)):
                loaded_rules[k] = JVPRuleModel(jvp=jvp_val, description=desc_val)

    if path is None:
        _DECLARATIVE_JVP_CACHE = loaded_rules
    return loaded_rules


_JVP_REGISTRY: dict[str, JVPRuleCallable] = {}
_CANONICAL_BUILTIN_JVPS: dict[str, JVPRuleCallable] = {}


def freeze_canonical_builtin_jvps() -> None:
    """Snapshot all currently registered and declarative built-in JVP rules into ``_CANONICAL_BUILTIN_JVPS``."""
    for op_name in load_primitive_jvp_rules():
        if op_name not in _CANONICAL_BUILTIN_JVPS:
            data_fn = get_jvp_from_data(op_name)
            if data_fn is not None:
                _CANONICAL_BUILTIN_JVPS[op_name] = data_fn
    _CANONICAL_BUILTIN_JVPS.update(_JVP_REGISTRY)


def _adapt_jvp_witness(func: JVPRuleCallable) -> GraphJvpRuleProtocol:
    """Adapt ``JVPRuleCallable`` into a ``GraphJvpRuleProtocol`` witness.

    Args:
        func (JVPRuleCallable): Registered JVP rule callable.

    Returns:
        GraphJvpRuleProtocol: Protocol-typed JVP rule witness.
    """
    if isinstance(func, GraphJvpRuleProtocol):
        return func
    from ml_switcheroo_compiler.core.errors import InvariantViolationFault, raise_compiler_boundary

    raise_compiler_boundary(
        Err(
            InvariantViolationFault(
                subsystem="autodiff.jvp_registry", invariant="GraphJvpRuleProtocol", context=repr(func)
            )
        )
    )


def register_jvp(op_name: str, *, strict: bool = False) -> Callable[[JVPRuleCallable], JVPRuleCallable]:
    """Register a Jacobian-Vector Product (JVP) rule and update its ``DifferentiableOpDictionary`` witness.

    Args:
        op_name (str): Canonical IR operation name.
        strict (bool): When ``True``, raise ``ValueError`` on duplicate registration.

    Returns:
        Callable[[JVPRuleCallable], JVPRuleCallable]: Decorator function.
    """

    def decorator(func: JVPRuleCallable) -> JVPRuleCallable:
        """Register ``func`` in ``_JVP_REGISTRY`` and ``_DIFFERENTIABLE_OP_WITNESSES``.

        Args:
            func (JVPRuleCallable): JVP rule callable.

        Returns:
            JVPRuleCallable: Unmodified JVP rule callable.

        Raises:
            ValueError: If ``strict`` is ``True`` and a JVP rule is already registered for ``op_name``.
        """
        if (op_name in _JVP_REGISTRY or op_name in _CANONICAL_BUILTIN_JVPS) and strict:
            msg = f"JVP for operation '{op_name}' is already registered."
            raise ValueError(msg)
        if not strict and op_name in _CANONICAL_BUILTIN_JVPS:
            canon_fn = _CANONICAL_BUILTIN_JVPS[op_name]
            _JVP_REGISTRY[op_name] = canon_fn
            register_differentiable_op_witness(op_name, jvp_rule=_adapt_jvp_witness(canon_fn))
            return func
        _JVP_REGISTRY[op_name] = func
        register_differentiable_op_witness(op_name, jvp_rule=_adapt_jvp_witness(func))
        return func

    return decorator


def get_jvp_from_data(op_name: str) -> JVPRuleCallable | None:
    """Delegate JVP lookup to ``autodiff_provider.get_jvp_from_data`` without circular top-level imports.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        JVPRuleCallable | None: Data-driven JVP rule callable or ``None``.
    """
    from ml_switcheroo_compiler.transforms.autodiff_rules import autodiff_provider

    return autodiff_provider.get_jvp_from_data(op_name)


def get_jvp_dictionary(op_name: str) -> Result[AutodiffFault, DifferentiableOpDictionary]:
    """Resolve the frozen ``DifferentiableOpDictionary`` witness carrying a JVP rule for ``op_name``.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        Result[AutodiffFault, DifferentiableOpDictionary]: ``Ok(witness)`` when resolved, else ``Err(AutodiffFault)``.
    """
    if op_name in _JVP_REGISTRY:
        reg_fn = _JVP_REGISTRY[op_name]
        existing = get_registered_op_witness(op_name)
        witness = (
            existing
            if existing is not None and existing.jvp_rule is reg_fn
            else register_differentiable_op_witness(op_name, jvp_rule=_adapt_jvp_witness(reg_fn))
        )
        return Ok(witness)
    if op_name in _CANONICAL_BUILTIN_JVPS:
        canon_fn = _CANONICAL_BUILTIN_JVPS[op_name]
        _JVP_REGISTRY[op_name] = canon_fn
        return Ok(register_differentiable_op_witness(op_name, jvp_rule=_adapt_jvp_witness(canon_fn)))
    data_jvp = get_jvp_from_data(op_name)
    if data_jvp is not None:
        return Ok(DifferentiableOpDictionary.from_graph_rules(op_name, jvp_rule=_adapt_jvp_witness(data_jvp)))
    if op_name in _JVP_REGISTRY:
        return Ok(register_differentiable_op_witness(op_name, jvp_rule=_adapt_jvp_witness(_JVP_REGISTRY[op_name])))
    return Err(
        AutodiffFault(
            mode="jvp",
            op_type=_opt_op_name(op_name),
            node_id=None,
            reason=f"No JVP rule registered for operation: {op_name}",
        )
    )


def get_jvp(op_name: str) -> JVPRuleCallable:
    """Retrieve the forward-mode JVP rule callable for ``op_name``.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        JVPRuleCallable: Registered or data-driven JVP rule callable.

    Raises:
        ValueError: If no JVP rule is registered for ``op_name``.
    """
    if op_name in _JVP_REGISTRY:
        return _JVP_REGISTRY[op_name]
    if op_name in _CANONICAL_BUILTIN_JVPS:
        canon_fn = _CANONICAL_BUILTIN_JVPS[op_name]
        _JVP_REGISTRY[op_name] = canon_fn
        return canon_fn
    data_jvp = get_jvp_from_data(op_name)
    if data_jvp is not None:
        return data_jvp
    if op_name in _JVP_REGISTRY:
        return _JVP_REGISTRY[op_name]
    raise ValueError(f"No JVP rule registered for operation: {op_name}")


def has_jvp(op_name: str) -> bool:
    """Return ``True`` if a forward-mode JVP rule is available for ``op_name``.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        bool: ``True`` if a JVP rule exists.
    """
    return (
        op_name in _JVP_REGISTRY
        or op_name in _CANONICAL_BUILTIN_JVPS
        or get_jvp_from_data(op_name) is not None
        or op_name in _JVP_REGISTRY
    )
