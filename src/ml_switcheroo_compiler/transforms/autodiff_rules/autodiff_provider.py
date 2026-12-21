"""Autodiff Provider for Data-Driven Rules."""

from __future__ import annotations

import logging
import re
import typing
from collections.abc import Callable, Mapping

from ml_switcheroo_ir import AttributeValue, IRGraph, IRNode

from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.ir.core import as_opt_graph
from ml_switcheroo_compiler.ops.base import emit_ir_node

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.grad.config_models import AutodiffRulesManifestModel
    from ml_switcheroo_compiler.grad.typeclasses import DifferentiableOpDictionary


@typing.runtime_checkable
class _ShapeMetadataNodeProtocol(typing.Protocol):
    """Protocol for graph nodes exposing optional `shape_metadata`."""

    shape_metadata: tuple[int | str, ...] | list[int | str] | None


@typing.runtime_checkable
class _IdNodeProtocol(typing.Protocol):
    """Protocol for graph nodes exposing an `id` attribute."""

    id: str


def _get_node_shape_meta(node: IRNode | OpValue | None) -> tuple[int | str, ...] | list[int | str] | None:
    """Safely extract `shape_metadata` from a node or return None.

    Args:
        node (IRNode | OpValue | None): Candidate node object.

    Returns:
        tuple[int | str, ...] | list[int | str] | None: Shape metadata if present, else None.
    """
    cand_node: IRNode | OpValue | _ShapeMetadataNodeProtocol | None = node
    return cand_node.shape_metadata if isinstance(cand_node, _ShapeMetadataNodeProtocol) else None


def _split_nested_args(args_str: str) -> list[str]:
    """Split comma-separated arguments while respecting nested parentheses and brackets.

    Args:
        args_str (str): The arguments string to partition.

    Returns:
        list[str]: Extracted individual argument substrings.
    """
    args: list[str] = []
    depth = 0
    current_arg = ""
    for char in args_str:
        if char in ("(", "[", "{"):
            depth += 1
        elif char in (")", "]", "}"):
            depth -= 1
        elif char == "," and depth == 0:
            args.append(current_arg.strip())
            current_arg = ""
            continue
        current_arg += char
    if current_arg:
        args.append(current_arg.strip())
    return args


def _parse_args_and_attrs(
    graph: IRGraph,
    args: list[str],
    node: IRNode,
    cotangent: str | None = None,
    tangents: list[str] | None = None,
) -> tuple[list[str], dict[str, AttributeValue]]:
    """Parse positional input expressions and keyword attribute definitions.

    Args:
        graph (IRGraph): The computation graph.
        args (list[str]): List of argument strings.
        node (IRNode): The primal node.
        cotangent (Optional[str]): Cotangent identifier.
        tangents (Optional[list[str]]): Tangent identifiers.

    Returns:
        tuple[list[str], dict[str, AttributeValue]]: Parsed input identifiers and keyword attributes.
    """
    parsed_inputs: list[str] = []
    parsed_attrs: dict[str, AttributeValue] = {}
    for arg in args:
        if "=" in arg and not arg.startswith("("):
            k, v = arg.split("=", 1)
            import ast

            try:
                parsed_attrs[k.strip()] = ast.literal_eval(v.strip())
            except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
                parsed_attrs[k.strip()] = v.strip()
        else:
            parsed_inputs.append(_parse_expression(graph, arg, node, cotangent, tangents))
    return parsed_inputs, parsed_attrs


def _build_parsed_call(
    graph: IRGraph,
    op: str,
    args: list[str],
    node: IRNode,
    cotangent: str | None = None,
    tangents: list[str] | None = None,
) -> str:
    """Build an IR node for an invocation parsed from derivative expression rules.

    Args:
        graph (IRGraph): The computation graph.
        op (str): Name of the operator to construct.
        args (list[str]): Raw string arguments.
        node (IRNode): The primal IR node.
        cotangent (Optional[str]): The cotangent identifier.
        tangents (Optional[list[str]]): Tangent identifiers.

    Returns:
        str: Identifier of the created IR node.
    """
    parsed_inputs, parsed_attrs = _parse_args_and_attrs(graph, args, node, cotangent, tangents)

    alias_map = {
        "Neg": "Negative",
        "Sub": "Subtract",
        "Mul": "Multiply",
        "Div": "TrueDivide",
        "Divide": "TrueDivide",
    }
    op = alias_map.get(op, op)

    if op == "Constant":
        val = float(parsed_inputs[0]) if parsed_inputs else 0.0
        node_id = f"cst_ad_{id(node)}_{val}".replace(".", "_").replace("-", "neg_")
        if node_id not in graph.nodes:
            from ml_switcheroo_ir import LogicalNode

            new_node = LogicalNode(
                id=node_id, op_type="Constant", attributes={"value": val}, shape_metadata=_get_node_shape_meta(node)
            )
            graph.nodes[node_id] = new_node
        return node_id

    if op in ("BroadcastAlign", "BroadcastReduce"):
        cot_id, tgt_id = parsed_inputs[0], parsed_inputs[1]
        shape_meta = _get_node_shape_meta(graph.nodes.get(tgt_id)) if tgt_id in graph.nodes else None
        return emit_ir_node(
            graph, "BroadcastReduce", [cot_id, tgt_id], shape_metadata=shape_meta, attributes={"target_id": tgt_id}
        )

    if op == "BroadcastLike":
        src_id, tgt_id = parsed_inputs[0], parsed_inputs[1]
        shape_meta = _get_node_shape_meta(graph.nodes.get(tgt_id)) if tgt_id in graph.nodes else None
        return emit_ir_node(
            graph, "BroadcastLike", [src_id, tgt_id], shape_metadata=shape_meta, attributes={"target_id": tgt_id}
        )

    attrs = dict(node.attributes) if op == node.op_type else {}
    if not attrs and op == "SetItem":
        attrs = dict(node.attributes)
    if not attrs:
        if (op == "ExpandDims" and node.op_type == "Squeeze") or (op == "Squeeze" and node.op_type == "ExpandDims"):
            attrs = dict(node.attributes)
    attrs.update(parsed_attrs)

    shape_meta = _get_node_shape_meta(node)
    if op == "Reshape" and node.inputs and node.inputs[0] in graph.nodes:
        shape_meta = _get_node_shape_meta(graph.nodes[node.inputs[0]])
    return emit_ir_node(graph, op, parsed_inputs, shape_meta, attributes=attrs or None)


def _resolve_variable_ref(
    expr: str,
    node: IRNode,
    cotangent: str | None,
    tangents: list[str] | None,
) -> str:
    """Resolve a variable placeholder or literal reference in an autodiff rule expression.

    Args:
        expr (str): Stripped variable reference string.
        node (IRNode): The primal IR node being differentiated.
        cotangent (str | None): The output cotangent ID for VJP.
        tangents (list[str] | None): The input tangent IDs for JVP.

    Returns:
        str: Resolved node identifier or literal string.

    Raises:
        CompilerError: If a placeholder reference is malformed or missing its required AD context.
    """
    from ml_switcheroo_ir import Err

    from ml_switcheroo_compiler.core.errors import AutodiffFault, _opt_node_id, _opt_op_name, raise_compiler_boundary

    if expr == "$cotangent":
        if cotangent is None:
            raise_compiler_boundary(
                Err(
                    AutodiffFault(
                        mode="vjp",
                        op_type=_opt_op_name(node.op_type),
                        node_id=_opt_node_id(node.id),
                        reason="$cotangent placeholder referenced without an active cotangent",
                    )
                )
            )
        return cotangent
    if expr == "$output":
        raw_node: OpValue = node
        return str(raw_node.id) if isinstance(raw_node, _IdNodeProtocol) else ""
    if expr.startswith("$input["):
        match = re.match(r"\$input\[(\d+)\]", expr)
        if match is None:
            raise_compiler_boundary(
                Err(
                    AutodiffFault(
                        mode="vjp",
                        op_type=_opt_op_name(node.op_type),
                        node_id=_opt_node_id(node.id),
                        reason=f"Malformed $input placeholder: {expr}",
                    )
                )
            )
        return str(node.inputs[int(match.group(1))])
    if expr.startswith("$tangent["):
        match = re.match(r"\$tangent\[(\d+)\]", expr)
        if tangents is None or match is None:
            raise_compiler_boundary(
                Err(
                    AutodiffFault(
                        mode="jvp",
                        op_type=_opt_op_name(node.op_type),
                        node_id=_opt_node_id(node.id),
                        reason=f"Invalid or unbound $tangent placeholder: {expr}",
                    )
                )
            )
        return tangents[int(match.group(1))]
    return expr


def _parse_expression(
    graph: IRGraph,
    expr: str,
    node: IRNode,
    cotangent: str | None = None,
    tangents: list[str] | None = None,
) -> str:
    """Parse a string expression into IR nodes.

    Args:
        graph (IRGraph): The computation graph being constructed.
        expr (str): String representation of the derivative expression.
        node (IRNode): The primal IR node being differentiated.
        cotangent (Optional[str]): The output cotangent ID for VJP.
        tangents (Optional[list[str]]): The input tangent IDs for JVP.

    Returns:
        str: Emitted IR node identifier representing the evaluated expression.
    """
    expr = expr.strip()
    try:
        float(expr)
        return expr
    except ValueError:
        logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

    if expr.startswith("- ") or (expr.startswith("-") and not expr.startswith("-=")):
        inner_str = expr[2:].strip() if expr.startswith("- ") else expr[1:].strip()
        inner_id = _parse_expression(graph, inner_str, node, cotangent, tangents)
        return emit_ir_node(graph, "Negative", [inner_id], _get_node_shape_meta(node))

    m = re.match(r"^([A-Za-z0-9_]+)\((.*)\)$", expr)
    if m:
        op = m.group(1)
        args = _split_nested_args(m.group(2))
        return _build_parsed_call(graph, op, args, node, cotangent, tangents)

    return _resolve_variable_ref(expr, node, cotangent, tangents)


def _fallback_finite_difference_jvp(
    graph: IRGraph,
    node: IRNode,
    tangents: typing.Sequence[str] | str,
) -> str:
    """Implement a generic finite difference fallback for JVP.

    Args:
        graph (IRGraph): Target IR computation graph.
        node (IRNode): Primal IR node being differentiated.
        tangents (typing.Sequence[str] | str): Incoming tangent node ID(s).

    Returns:
        str: Emitted finite-difference JVP node ID.
    """
    from ml_switcheroo_compiler.ops.base import emit_ir_node

    ir_graph = graph
    ir_node = node
    opt_graph = as_opt_graph(ir_graph)
    node_shape = _get_node_shape_meta(ir_node)

    epsilon = emit_ir_node(opt_graph, "Constant", [], None, attributes={"value": 0.0001})
    two_eps = emit_ir_node(opt_graph, "Constant", [], None, attributes={"value": 0.0002})

    pos_inputs: list[str] = []
    neg_inputs: list[str] = []

    tangents_list: list[str] = [str(t) for t in tangents] if isinstance(tangents, (tuple, list)) else [str(tangents)]
    for _idx, (inp, tang) in enumerate(zip(ir_node.inputs, tangents_list)):
        inp_shape = _get_node_shape_meta(ir_graph.nodes.get(inp))
        eps_t = emit_ir_node(opt_graph, "Multiply", [epsilon, tang], inp_shape)
        pos_inputs.append(emit_ir_node(opt_graph, "Add", [inp, eps_t], inp_shape))
        neg_inputs.append(emit_ir_node(opt_graph, "Subtract", [inp, eps_t], inp_shape))

    for i in range(len(tangents_list), len(ir_node.inputs)):
        pos_inputs.append(ir_node.inputs[i])
        neg_inputs.append(ir_node.inputs[i])

    f_pos = emit_ir_node(opt_graph, ir_node.op_type, pos_inputs, node_shape, attributes=ir_node.attributes)
    f_neg = emit_ir_node(opt_graph, ir_node.op_type, neg_inputs, node_shape, attributes=ir_node.attributes)

    diff = emit_ir_node(opt_graph, "Subtract", [f_pos, f_neg], node_shape)
    return emit_ir_node(opt_graph, "Divide", [diff, two_eps], node_shape)


_MANIFEST_MODEL_CACHE: AutodiffRulesManifestModel | None = None
_MODULAR_RULES_CACHE: dict[str, dict[str, AttributeValue]] | None = None


def _get_autodiff_manifest() -> AutodiffRulesManifestModel | None:
    """Retrieve cached AutodiffRulesManifestModel parsed from modular autodiff rules.

    Returns:
        Optional[AutodiffRulesManifestModel]: Validated AutodiffRulesManifestModel instance or None.
    """
    global _MANIFEST_MODEL_CACHE
    if _MANIFEST_MODEL_CACHE is not None:
        return _MANIFEST_MODEL_CACHE

    from ml_switcheroo_compiler._manifests import get_manifest_entry_dict
    from ml_switcheroo_compiler.grad.config_models import AutodiffRulesManifestModel

    try:
        domain_files = get_manifest_entry_dict("autodiff_rules", "domain_files")
        jvp_data = domain_files.get("jvp_rules")
        vjp_data = domain_files.get("vjp_rules")
        if isinstance(jvp_data, dict) and isinstance(vjp_data, dict):
            _MANIFEST_MODEL_CACHE = AutodiffRulesManifestModel.model_validate(
                {"jvp_rules": jvp_data, "vjp_rules": vjp_data}
            )
            return _MANIFEST_MODEL_CACHE
    except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
        logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
    return None


def _get_modular_rules() -> dict[str, dict[str, AttributeValue]]:
    """Load and cache modular derivative schemas from `ml_ecosystem_snapshots.compiler_manifests`.

    Returns:
        dict[str, dict[str, AttributeValue]]: Dictionary containing parsed jvp_rules and vjp_rules.
    """
    global _MODULAR_RULES_CACHE
    if _MODULAR_RULES_CACHE is not None:
        return _MODULAR_RULES_CACHE

    from ml_switcheroo_compiler._manifests import get_manifest_entry_dict

    combined: dict[str, dict[str, AttributeValue]] = {"jvp_rules": {}, "vjp_rules": {}}
    try:
        domain_files = get_manifest_entry_dict("autodiff_rules", "domain_files")
        for stem in (
            "linalg_derivatives",
            "nn_derivatives",
            "reduction_derivatives",
            "math_derivatives",
        ):
            content = domain_files.get(stem)
            if isinstance(content, dict):
                jvp_sec = content.get("jvp_rules")
                if isinstance(jvp_sec, dict):
                    combined["jvp_rules"].update(jvp_sec)
                vjp_sec = content.get("vjp_rules")
                if isinstance(vjp_sec, dict):
                    combined["vjp_rules"].update(vjp_sec)
    except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
        logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
    _MODULAR_RULES_CACHE = combined
    return combined


def _lookup_manifest_rule(op_type: str, rule_type: str) -> dict[str, AttributeValue] | None:
    """Look up autodiff rule in the typed manifest model.

    Args:
        op_type (str): Name of the operation.
        rule_type (str): 'vjp' or 'jvp'.

    Returns:
        dict[str, AttributeValue] | None: Rule dictionary if found, else None.
    """
    manifest = _get_autodiff_manifest()
    if manifest is None:
        return None
    rules_dict = manifest.vjp_rules if rule_type == "vjp" else manifest.jvp_rules
    for candidate in (op_type, op_type.capitalize(), op_type.lower()):
        if candidate in rules_dict:
            rule_obj = rules_dict[candidate]
            if rule_type == "vjp" and rule_obj.vjp:
                return {"vjp": rule_obj.vjp if isinstance(rule_obj.vjp, list) else [rule_obj.vjp]}
            if rule_type == "jvp" and rule_obj.jvp:
                return {"jvp": rule_obj.jvp}
    return None


def _lookup_modular_rule(op_type: str, rule_type: str) -> dict[str, AttributeValue] | None:
    """Look up autodiff rule in modular derivative YAML caches.

    Args:
        op_type (str): Name of the operation.
        rule_type (str): 'vjp' or 'jvp'.

    Returns:
        dict[str, AttributeValue] | None: Rule dictionary if found, else None.
    """
    modular = _get_modular_rules()
    target_section = "vjp_rules" if rule_type == "vjp" else "jvp_rules"
    section_map = modular.get(target_section, {})
    for candidate in (op_type, op_type.capitalize(), op_type.lower()):
        entry = section_map.get(candidate)
        if isinstance(entry, dict):
            return entry
    return None


def _lookup_primitive_registry_rule(op_type: str, rule_type: str) -> dict[str, AttributeValue] | None:
    """Look up autodiff rule in primitive VJP/JVP registries or OPS_REGISTRY.

    Args:
        op_type (str): Name of the operation.
        rule_type (str): 'vjp' or 'jvp'.

    Returns:
        dict[str, AttributeValue] | None: Rule dictionary if found, else None.
    """
    if rule_type == "vjp":
        from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import load_primitive_vjp_rules

        vjp_rules = load_primitive_vjp_rules()
        for candidate in (op_type, op_type.capitalize(), op_type.lower()):
            if candidate in vjp_rules:
                return {"vjp": vjp_rules[candidate].vjp}
    elif rule_type == "jvp":
        from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import load_primitive_jvp_rules

        jvp_rules = load_primitive_jvp_rules()
        for candidate in (op_type, op_type.capitalize(), op_type.lower()):
            if candidate in jvp_rules:
                return {"jvp": jvp_rules[candidate].jvp}

    from ml_switcheroo_compiler.ops.generated_registry import OPS_REGISTRY

    op_def = OPS_REGISTRY.get(op_type, {})
    if isinstance(op_def, dict):
        ad_rules = op_def.get("autodiff", {})
        if isinstance(ad_rules, dict) and rule_type in ad_rules:
            return ad_rules
    return None


def _load_autodiff_rule(op_type: str, rule_type: str) -> dict[str, AttributeValue] | None:
    """Load autodiff rule from typed manifest model, modular files, registry or YAML files.

    Args:
        op_type (str): Name of the operation.
        rule_type (str): 'vjp' or 'jvp'.

    Returns:
        Optional[dict[str, AttributeValue]]: Rule dictionary if found, else None.
    """
    return (
        _lookup_manifest_rule(op_type, rule_type)
        or _lookup_modular_rule(op_type, rule_type)
        or _lookup_primitive_registry_rule(op_type, rule_type)
        or _load_rule_from_yaml_files(op_type, rule_type)
    )


def _find_candidate_in_dict(
    data: Mapping[str, AttributeValue],
    candidates: tuple[str, ...],
) -> dict[str, AttributeValue] | None:
    """Find the first matching candidate key in a dictionary.

    Args:
        data (Mapping[str, AttributeValue]): Dictionary to search.
        candidates (tuple[str, ...]): Ordered candidate keys.

    Returns:
        dict[str, AttributeValue] | None: Matched rule dictionary or None.
    """
    for name in candidates:
        val = data.get(name)
        if isinstance(val, dict):
            return {str(k): v for k, v in val.items()}
    return None


def _load_rule_from_disk_overrides(
    base_dir: str,
    rule_type: str,
    candidates: tuple[str, ...],
) -> dict[str, AttributeValue] | None:
    """Search explicit disk override rule files for any candidate operation name.

    Args:
        base_dir (str): Directory containing autodiff rule overrides.
        rule_type (str): `'vjp'` or `'jvp'`.
        candidates (tuple[str, ...]): Candidate operation identifier spellings.

    Returns:
        dict[str, AttributeValue] | None: Matching rule dictionary if an override exists, else `None`.
    """
    import os

    from ml_switcheroo_compiler._manifests import read_structured_file

    override_paths = [os.path.join(base_dir, f"{rule_type}_rules.yaml")] + [
        os.path.join(base_dir, "rules", f"{cand}.yaml") for cand in candidates
    ]
    for path in override_paths:
        if os.path.exists(path):
            disk_payload = read_structured_file(path)
            if isinstance(disk_payload, Mapping):
                found = _find_candidate_in_dict({str(k): v for k, v in disk_payload.items()}, candidates)
                if found is not None:
                    return found
    return None


def _load_rule_from_yaml_files(op_type: str, rule_type: str) -> dict[str, AttributeValue] | None:
    """Load autodiff rule from disk overrides or `ml_ecosystem_snapshots.compiler_manifests` per-op rules.

    Args:
        op_type (str): Name of the operation.
        rule_type (str): 'vjp' or 'jvp'.

    Returns:
        Optional[dict[str, AttributeValue]]: Rule dictionary if found, else None.
    """
    import os

    from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, get_manifest_nested_dict

    candidates = (op_type, op_type.lower(), op_type.capitalize())
    disk_found = _load_rule_from_disk_overrides(os.path.dirname(__file__), rule_type, candidates)
    if disk_found is not None:
        return disk_found

    rule_data: dict[str, AttributeValue] = {
        str(k): v for k, v in get_manifest_nested_dict("autodiff_rules", "domain_files", f"{rule_type}_rules").items()
    }
    found = _find_candidate_in_dict(rule_data, candidates)
    if found is not None:
        return found

    rules_map = get_manifest_entry_dict("autodiff_rules", "rules")
    for candidate in candidates:
        cand_entry = rules_map.get(candidate)
        if isinstance(cand_entry, dict):
            cand_dict: dict[str, AttributeValue] = {str(k): v for k, v in cand_entry.items()}
            found = _find_candidate_in_dict(cand_dict, candidates)
            if found is not None:
                return found

    return None


def get_vjp_from_data(op_type: str) -> Callable[[IRGraph, IRNode, str], tuple[str, ...]] | None:
    """Get VJP handler from data-driven rules.

    Args:
        op_type (str): Operation identifier.

    Returns:
        Callable[[IRGraph, IRNode, str], tuple[str, ...]] | None: Evaluator callable or None.
    """
    ad_rules = _load_autodiff_rule(op_type, "vjp")
    if not ad_rules or "vjp" not in ad_rules or not ad_rules["vjp"]:
        return None

    vjp_exprs = ad_rules["vjp"]
    vjp_exprs_list: list[str] = (
        [str(e) for e in vjp_exprs] if isinstance(vjp_exprs, (list, tuple)) else [str(vjp_exprs)]
    )

    def data_vjp(graph: IRGraph, node: IRNode, cotangent: str) -> tuple[str, ...]:
        """Execute data vjp for compiler processing.

        Args:
            graph (IRGraph): Input `graph` argument (graph).
            node (IRNode): Input `node` argument (node).
            cotangent (str): Input `cotangent` argument (cotangent).

        Returns:
            tuple[str, ...]: Computed `tuple[str, ...]` output.
        """
        adjs = [_parse_expression(graph, expr, node, cotangent=cotangent) for expr in vjp_exprs_list]
        return tuple(adjs)

    return data_vjp


def get_jvp_from_data(op_type: str) -> Callable[[IRGraph, IRNode, typing.Sequence[str] | str], str] | None:
    """Get JVP handler from data-driven rules.

    Args:
        op_type (str): Operation identifier.

    Returns:
        Callable[[IRGraph, IRNode, typing.Sequence[str] | str], str] | None: Evaluator callable.
    """
    ad_rules = _load_autodiff_rule(op_type, "jvp")
    if not ad_rules or "jvp" not in ad_rules or not ad_rules["jvp"]:
        return _fallback_finite_difference_jvp

    jvp_expr = ad_rules["jvp"]

    def data_jvp(graph: IRGraph, node: IRNode, tangents: typing.Sequence[str] | str) -> str:
        """Evaluate JVP expression for `node`.

        Args:
            graph (IRGraph): Target IR computation graph.
            node (IRNode): Primal IR node being differentiated.
            tangents (typing.Sequence[str] | str): Incoming tangent node ID(s).

        Returns:
            str: Emitted JVP tangent node ID.
        """
        tangents_list: list[str] = (
            [str(t) for t in tangents] if isinstance(tangents, (tuple, list)) else [str(tangents)]
        )
        expr_str = jvp_expr if isinstance(jvp_expr, str) else str(jvp_expr)
        return _parse_expression(graph, expr_str, node, tangents=tangents_list)

    return data_jvp


def get_differentiable_op_from_data(
    op_type: str,
    *,
    require_jvp: bool = False,
    require_vjp: bool = False,
) -> DifferentiableOpDictionary | None:
    """Build a frozen ``DifferentiableOpDictionary`` witness from declarative AD manifests for ``op_type``.

    Args:
        op_type (str): Canonical IR operation name.
        require_jvp (bool): When ``True``, require a resolved JVP rule.
        require_vjp (bool): When ``True``, require a resolved VJP rule.

    Returns:
        DifferentiableOpDictionary | None: Frozen operator witness or ``None`` if required rules are absent.
    """
    from ml_switcheroo_compiler.grad.typeclasses import DifferentiableOpDictionary
    from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import _adapt_jvp_witness

    vjp_fn = get_vjp_from_data(op_type)
    jvp_fn = get_jvp_from_data(op_type)
    if require_vjp and vjp_fn is None:
        return None
    if require_jvp and jvp_fn is None:
        return None
    if vjp_fn is None and jvp_fn is None:
        return None
    adapted_jvp = _adapt_jvp_witness(jvp_fn) if jvp_fn is not None else None
    return DifferentiableOpDictionary.from_graph_rules(
        op_type,
        jvp_rule=adapted_jvp,
        vjp_rule=vjp_fn,
    )
