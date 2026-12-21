"""Provide a registry for Vector-Jacobian Product (VJP) rules backed by ``DifferentiableOpDictionary`` witnesses."""

from __future__ import annotations

import os
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Err, LogicalGraph, LogicalNode, Ok, Result
from pydantic import BaseModel, Field

from ml_switcheroo_compiler._manifests import get_manifest_nested_dict, read_structured_file
from ml_switcheroo_compiler.core.errors import AutodiffFault, _opt_op_name
from ml_switcheroo_compiler.grad.typeclasses import DifferentiableOpDictionary
from ml_switcheroo_compiler.transforms.autodiff_rules.common import (
    UnconnectedGradients,
    get_registered_op_witness,
    register_differentiable_op_witness,
)


@typing.runtime_checkable
class VJPRuleCallable(typing.Protocol):
    """Protocol for Vector-Jacobian Product (VJP) rule callables."""

    def __call__(
        self,
        graph: LogicalGraph,
        node: LogicalNode,
        cotangent: str,
        /,
    ) -> Sequence[str | UnconnectedGradients | None] | str:
        """Evaluate the VJP rule for a node.

        Args:
            graph (LogicalGraph): Target IR graph.
            node (LogicalNode): Target IR node.
            cotangent (str): Incoming cotangent node ID.

        Returns:
            Sequence[str | UnconnectedGradients | None] | str: Input adjoints.
        """
        ...


class VJPRuleModel(BaseModel):
    """Declarative Vector-Jacobian Product (VJP) rule specification."""

    vjp: list[str] = Field(description="List of symbolic derivative expressions for each input operand.")
    description: str | None = Field(default=None, description="Human-readable description of the rule.")


class PrimitiveVJPsModel(BaseModel):
    """Container model for primitive VJP rules."""

    rules: dict[str, VJPRuleModel] = Field(default_factory=dict, description="Mapping of op_name to VJP rule.")


_DECLARATIVE_VJP_CACHE: dict[str, VJPRuleModel] | None = None


def load_primitive_vjp_rules(path: str | None = None) -> dict[str, VJPRuleModel]:
    """Load and validate declarative primitive VJP rules via Pydantic model.

    Args:
        path (str | None): Optional custom override path to a primitive VJPs file.

    Returns:
        dict[str, VJPRuleModel]: Parsed and validated VJP rule specifications.
    """
    global _DECLARATIVE_VJP_CACHE
    if _DECLARATIVE_VJP_CACHE is not None and path is None:
        return _DECLARATIVE_VJP_CACHE

    loaded_rules: dict[str, VJPRuleModel] = {}
    if path is None:
        data = get_manifest_nested_dict("autodiff_rules", "domain_files", "primitive_vjps")
        if not data:
            data = get_manifest_nested_dict("autodiff_rules", "domain_files", "vjp_rules")
    elif os.path.exists(path):
        parsed = read_structured_file(path)
        data = dict(parsed) if isinstance(parsed, dict) else {}
    else:
        data = {}

    for k, v in data.items():
        if isinstance(v, dict) and "vjp" in v:
            vjp_raw = v.get("vjp")
            desc_val = v.get("description")
            if isinstance(vjp_raw, list) and (desc_val is None or isinstance(desc_val, str)):
                loaded_rules[k] = VJPRuleModel(vjp=[str(item) for item in vjp_raw], description=desc_val)

    if path is None:
        _DECLARATIVE_VJP_CACHE = loaded_rules
    return loaded_rules


_VJP_REGISTRY: dict[str, VJPRuleCallable] = {}
_CANONICAL_BUILTIN_VJPS: dict[str, VJPRuleCallable] = {}


def freeze_canonical_builtin_vjps() -> None:
    """Snapshot all currently registered and declarative built-in VJP rules into ``_CANONICAL_BUILTIN_VJPS``."""
    for op_name in load_primitive_vjp_rules():
        if op_name not in _CANONICAL_BUILTIN_VJPS:
            data_fn = get_vjp_from_data(op_name)
            if data_fn is not None:
                _CANONICAL_BUILTIN_VJPS[op_name] = data_fn
    _CANONICAL_BUILTIN_VJPS.update(_VJP_REGISTRY)


class _VJPRuleDecorator:
    """Callable VJP rule registration decorator storing ``op_type`` and ``strict`` metadata."""

    def __init__(self, op_name: str, *, strict: bool = False) -> None:
        """Initialize VJP rule decorator for ``op_name``.

        Args:
            op_name (str): Canonical IR operation name.
            strict (bool): When ``True``, raise ``ValueError`` if ``op_name`` is already registered.
        """
        self.op_type: str = op_name
        self.strict: bool = strict

    def __call__(self, func: VJPRuleCallable) -> VJPRuleCallable:
        """Register ``func`` in ``_VJP_REGISTRY`` and ``_DIFFERENTIABLE_OP_WITNESSES``.

        Args:
            func (VJPRuleCallable): Custom VJP rule callable.

        Returns:
            VJPRuleCallable: Registered VJP rule callable.

        Raises:
            ValueError: If ``self.strict`` is ``True`` and a VJP rule for ``self.op_type`` is already registered.
        """
        if (self.op_type in _VJP_REGISTRY or self.op_type in _CANONICAL_BUILTIN_VJPS) and self.strict:
            msg = f"VJP for operation '{self.op_type}' is already registered."
            raise ValueError(msg)
        if not self.strict and self.op_type in _CANONICAL_BUILTIN_VJPS:
            canonical_fn = _CANONICAL_BUILTIN_VJPS[self.op_type]
            _VJP_REGISTRY[self.op_type] = canonical_fn
            register_differentiable_op_witness(self.op_type, vjp_rule=canonical_fn)
            return func
        _VJP_REGISTRY[self.op_type] = func
        register_differentiable_op_witness(self.op_type, vjp_rule=func)
        return func


def register_vjp(op_name: str, *, strict: bool = False) -> Callable[[VJPRuleCallable], VJPRuleCallable]:
    """Register a Vector-Jacobian Product (VJP) rule and update its ``DifferentiableOpDictionary`` witness.

    Args:
        op_name (str): Canonical IR operation name.
        strict (bool): When ``True``, raise ``ValueError`` on duplicate registration.

    Returns:
        Callable[[VJPRuleCallable], VJPRuleCallable]: Decorator function.
    """
    return _VJPRuleDecorator(op_name, strict=strict)


def get_vjp_from_data(op_name: str) -> VJPRuleCallable | None:
    """Delegate VJP lookup to ``autodiff_provider.get_vjp_from_data`` without circular top-level imports.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        VJPRuleCallable | None: Data-driven VJP rule callable or ``None``.
    """
    from ml_switcheroo_compiler.transforms.autodiff_rules import autodiff_provider

    return autodiff_provider.get_vjp_from_data(op_name)


def get_vjp_dictionary(op_name: str) -> Result[AutodiffFault, DifferentiableOpDictionary]:
    """Resolve the frozen ``DifferentiableOpDictionary`` witness carrying a VJP rule for ``op_name``.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        Result[AutodiffFault, DifferentiableOpDictionary]: ``Ok(witness)`` when resolved, else ``Err(AutodiffFault)``.
    """
    if op_name in _VJP_REGISTRY:
        reg_fn = _VJP_REGISTRY[op_name]
        existing = get_registered_op_witness(op_name)
        witness = (
            existing
            if existing is not None and existing.vjp_rule is reg_fn
            else register_differentiable_op_witness(op_name, vjp_rule=reg_fn)
        )
        return Ok(witness)
    if op_name in _CANONICAL_BUILTIN_VJPS:
        canon_fn = _CANONICAL_BUILTIN_VJPS[op_name]
        _VJP_REGISTRY[op_name] = canon_fn
        return Ok(register_differentiable_op_witness(op_name, vjp_rule=canon_fn))
    data_vjp = get_vjp_from_data(op_name)
    if data_vjp is not None:
        return Ok(DifferentiableOpDictionary.from_graph_rules(op_name, vjp_rule=data_vjp))
    if op_name in _VJP_REGISTRY:
        return Ok(register_differentiable_op_witness(op_name, vjp_rule=_VJP_REGISTRY[op_name]))
    return Err(
        AutodiffFault(
            mode="vjp",
            op_type=_opt_op_name(op_name),
            node_id=None,
            reason=f"No VJP rule registered for operation: {op_name}",
        )
    )


def get_vjp(op_name: str) -> VJPRuleCallable:
    """Retrieve the reverse-mode VJP rule callable for ``op_name``.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        VJPRuleCallable: Registered or data-driven VJP rule callable.

    Raises:
        ValueError: If no VJP rule is registered for ``op_name``.
    """
    res = get_vjp_dictionary(op_name)
    if isinstance(res, Ok) and res.value.vjp_rule is not None:
        return res.value.vjp_rule
    raise ValueError(f"No VJP rule registered for operation: {op_name}")


def has_vjp(op_name: str) -> bool:
    """Return ``True`` if a reverse-mode VJP rule is available for ``op_name``.

    Args:
        op_name (str): Canonical IR operation name.

    Returns:
        bool: ``True`` if a VJP rule exists.
    """
    return isinstance(get_vjp_dictionary(op_name), Ok)
