"""Gradient checkpointing and rematerialization utilities.

This module provides declarative rematerialization policy models loaded from YAML
and wrappers for checkpointing and recomputing graph activations during backprop.
"""

from __future__ import annotations

import os
import uuid

from ml_switcheroo_ir import AttributeValue as IRAttributeValue
from ml_switcheroo_ir import LogicalGraph, LogicalNode, Result
from ml_switcheroo_types.types import JsonValue
from pydantic import BaseModel, ConfigDict, Field

from ml_switcheroo_compiler._manifests import (
    get_manifest_entry_dict,
    read_structured_file,
    to_bounded_json,
)
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_compiler.core.shape import OpValue, VariadicCallableProtocol
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.core.tensor_mixins import TracedDataProtocol
from ml_switcheroo_compiler.grad.utils import DifferentiableFn, PrimalTree, as_primal_tree
from ml_switcheroo_compiler.ir.callback_registry import register_custom_rule_handle
from ml_switcheroo_compiler.ops import control_flow_utils
from ml_switcheroo_compiler.tracing.state import global_tracing_state
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

AttributeValue = IRAttributeValue


class RematerializationPolicyModel(BaseModel):
    """Declarative rematerialization policy specification."""

    description: str | None = Field(default=None, description="Policy summary.")
    target_ops: list[str] = Field(default_factory=list, description="Target operations eligible for recomputation.")
    high_cost_ops: list[str] = Field(default_factory=list, description="Operations too expensive to recompute.")
    max_activation_bytes: int | None = Field(default=None, description="Activation byte threshold.")
    evict_activations: bool = Field(default=True, description="Whether to evict activations from forward memory.")
    model_config = ConfigDict(extra="allow")


class RematerializationRulesConfig(BaseModel):
    """Container schema for all rematerialization policies."""

    default_policy: str = Field(default="recompute_all", description="Default policy name.")
    policies: dict[str, RematerializationPolicyModel] = Field(
        default_factory=dict, description="Named policies mapping."
    )
    target_ops: list[str] = Field(default_factory=list, description="Default target operations.")
    high_cost_ops: list[str] = Field(default_factory=list, description="Default high cost operations.")
    model_config = ConfigDict(extra="allow")


_CACHED_REMAT_RULES: RematerializationRulesConfig | None = None


def load_rematerialization_rules(path: str | None = None) -> RematerializationRulesConfig:
    """Load and validate declarative rematerialization rules from compiler manifests or an override path.

    Args:
        path (str | None): Optional custom file path.

    Returns:
        RematerializationRulesConfig: Validated declarative configuration.
    """
    global _CACHED_REMAT_RULES
    if _CACHED_REMAT_RULES is not None and path is None:
        return _CACHED_REMAT_RULES

    if path is None:
        manifest_entry = get_manifest_entry_dict("passes_and_fusion", "grad/rematerialization_rules")
        if not manifest_entry:
            manifest_entry = get_manifest_entry_dict("passes_and_fusion", "transforms/passes/rematerialization_rules")
        raw_data: dict[str, JsonValue] = {str(k): v for k, v in manifest_entry.items()}
    elif os.path.exists(path):
        parsed = read_structured_file(path)
        raw_data = {str(k): v for k, v in parsed.items()} if isinstance(parsed, dict) else {}
    else:
        raw_data = {}

    cfg = RematerializationRulesConfig.model_validate(raw_data)
    if path is None:
        _CACHED_REMAT_RULES = cfg
    return cfg


def get_rematerialization_policy(
    policy: str | RematerializationPolicyModel | None = None,
) -> RematerializationPolicyModel:
    """Retrieve and validate a rematerialization policy.

    Args:
        policy (str | RematerializationPolicyModel | None): Policy name or instance.

    Returns:
        RematerializationPolicyModel: The resolved policy model.

    Raises:
        ValueError: If policy name is unrecognized.
    """
    if isinstance(policy, RematerializationPolicyModel):
        return policy

    cfg = load_rematerialization_rules()
    policy_name = policy or cfg.default_policy

    if policy_name in cfg.policies:
        return cfg.policies[policy_name]

    if policy is None and cfg.target_ops:
        return RematerializationPolicyModel(
            target_ops=cfg.target_ops,
            high_cost_ops=cfg.high_cost_ops,
            evict_activations=True,
        )

    raise ValueError(f"Rematerialization policy '{policy_name}' not found in configuration.")


def checkpoint_call_result(
    fun: DifferentiableFn,
    active_policy: RematerializationPolicyModel,
    args: tuple[OpValue, ...],
    kwargs: dict[str, OpValue],
) -> Result[CompilerDomainError, PrimalTree]:
    """Evaluate a checkpointed function returning ``Result[CompilerDomainError, PrimalTree]``.

    Args:
        fun (DifferentiableFn): Function to checkpoint.
        active_policy (RematerializationPolicyModel): Resolved rematerialization policy.
        args (tuple[OpValue, ...]): Positional call arguments.
        kwargs (dict[str, OpValue]): Keyword call arguments.

    Returns:
        Result[CompilerDomainError, PrimalTree]: ``Ok(result)`` or ``Err(CompilerDomainError)``.
    """
    from ml_switcheroo_ir import Err, Ok

    from ml_switcheroo_compiler.core.errors import CompilerError

    from .utils import require_variadic_callable

    try:
        if config.eager_mode or not global_tracing_state.is_tracing:
            callable_fn = require_variadic_callable(fun, "grad.checkpoint", "checkpoint[eager]")
            return Ok(as_primal_tree(callable_fn(*args, **kwargs)))

        tensor_args = [a for a in args if isinstance(a, Tensor)]
        fwd_block = control_flow_utils._trace_function(fun, tuple(tensor_args), f"checkpoint_{uuid.uuid4().hex[:6]}")

        out_node_id = fwd_block.outputs[0]
        out_node = fwd_block.nodes[out_node_id]
        real_out_node = fwd_block.nodes[out_node.inputs[0]]

        shape: tuple[int | str, ...] = tuple(
            d if isinstance(d, int) else str(d) for d in (real_out_node.shape_metadata or ())
        )
        dtype = "float32"
        if "dtype" in real_out_node.attributes:
            dtype = str(real_out_node.attributes["dtype"])
        elif tensor_args:
            dtype = tensor_args[0].dtype.value

        device: str | Device = "cpu"
        if tensor_args:
            device = tensor_args[0].device

        out_id = str(uuid.uuid4())
        ckpt_attrs: dict[str, IRAttributeValue] = {
            "evicted": active_policy.evict_activations,
            "policy": active_policy.model_dump(),
            "subgraph": fwd_block,
            "fun": register_custom_rule_handle(fun),
        }
        node = LogicalNode(
            id=out_id,
            op_type="Checkpoint",
            inputs=[a.data.id for a in tensor_args if isinstance(a.data, TracedDataProtocol)],
            attributes=ckpt_attrs,
            shape_metadata=shape,
        )
        global_tracing_state.add_node(node)

        proxy = ProxyTensor(id=out_id, shape=shape, dtype=dtype)
        return Ok(Tensor(proxy, TensorConfig(shape, DType(dtype), device)))
    except CompilerError as exc:
        return Err(exc.domain_error)


def checkpoint(
    fun: DifferentiableFn,
    policy: str | RematerializationPolicyModel | None = None,
) -> VariadicCallableProtocol:
    """Apply gradient checkpointing / rematerialization to a function.

    Args:
        fun (DifferentiableFn): The function to checkpoint.
        policy (str | RematerializationPolicyModel | None): Checkpointing policy.

    Returns:
        VariadicCallableProtocol: The checkpointed function.
    """
    active_policy = get_rematerialization_policy(policy)

    def wrapper(
        *args: OpValue,
        **kwargs: OpValue,
    ) -> PrimalTree:
        """Execute checkpointed function wrapper.

        Args:
            *args (OpValue): Positional arguments.
            **kwargs (OpValue): Keyword arguments.

        Returns:
            PrimalTree: Computed result or proxy tensor.

        Raises:
            CompilerError: If checkpoint evaluation or tracing fails.
        """
        from ml_switcheroo_compiler.core.errors import raise_compiler_boundary

        return raise_compiler_boundary(checkpoint_call_result(fun, active_policy, args, kwargs))

    return wrapper


def remat(
    fun: DifferentiableFn,
    policy: str | RematerializationPolicyModel | None = None,
) -> VariadicCallableProtocol:
    """Gradient checkpointing / rematerialization alias.

    Args:
        fun (DifferentiableFn): The function to rematerialize.
        policy (str | RematerializationPolicyModel | None): Checkpointing policy.

    Returns:
        VariadicCallableProtocol: The rematerialized function.
    """
    return checkpoint(fun, policy=policy)


def recompute_grad(
    fun: DifferentiableFn,
    policy: str | RematerializationPolicyModel | None = None,
) -> VariadicCallableProtocol:
    """Gradient checkpointing / rematerialization alias.

    Args:
        fun (DifferentiableFn): The function to recompute gradients for.
        policy (str | RematerializationPolicyModel | None): Checkpointing policy.

    Returns:
        VariadicCallableProtocol: The recomputing function.
    """
    return checkpoint(fun, policy=policy)


_CACHED_COST_MODEL: dict[str, AttributeValue] | None = None


def load_cost_models(path: str | None = None) -> dict[str, AttributeValue]:
    """Load operator compute costs and memory footprints from compiler manifests or an override path.

    Args:
        path (str | None): Custom override path to a cost models file.

    Returns:
        dict[str, AttributeValue]: Parsed cost models dictionary.
    """
    global _CACHED_COST_MODEL
    if _CACHED_COST_MODEL is not None and path is None:
        return _CACHED_COST_MODEL

    if path is None:
        manifest_entry = get_manifest_entry_dict("passes_and_fusion", "transforms/passes/cost_models")
        raw_data: dict[str, AttributeValue] = {str(k): to_bounded_json(v) for k, v in manifest_entry.items()}
    elif os.path.exists(path):
        parsed = read_structured_file(path)
        raw_data = {str(k): to_bounded_json(v) for k, v in parsed.items()} if isinstance(parsed, dict) else {}
    else:
        raw_data = {}
    if path is None:
        _CACHED_COST_MODEL = raw_data
    return raw_data


def _evaluate_node_costs(
    node: LogicalNode,
    memory_sizes: dict[str, AttributeValue] | None,
    heavy_ops: set[str],
    light_ops: set[str],
    heavy_cost: int,
    light_cost: int,
    default_cost: int,
) -> tuple[int, int]:
    """Compute memory footprint bytes and recomputation FLOP cost for a logical node.

    Args:
        node (LogicalNode): The IR node.
        memory_sizes (dict[str, AttributeValue] | None): Mapping from dtype string to byte size.
        heavy_ops (set[str]): Set of compute-heavy operator substrings.
        light_ops (set[str]): Set of compute-light operator substrings.
        heavy_cost (int): Base cost of heavy operators.
        light_cost (int): Base cost of light operators.
        default_cost (int): Base cost of normal operators.

    Returns:
        tuple[int, int]: Tuple of (footprint_bytes, flop_cost).
    """
    shape = node.shape_metadata or ()
    num_elements = 1
    for dim in shape:
        if isinstance(dim, int) and dim > 0:
            num_elements *= dim

    dtype_str = "float32"
    if "dtype" in node.attributes:
        dtype_str = str(node.attributes["dtype"])
    raw_sz = memory_sizes.get(dtype_str, 4) if memory_sizes is not None else 4
    dtype_size = int(raw_sz) if isinstance(raw_sz, (int, float, str)) else 4
    footprint_bytes = num_elements * dtype_size

    op_name = node.op_type
    if any(h in op_name for h in heavy_ops):
        base_flop = heavy_cost
    elif any(light_op in op_name for light_op in light_ops):
        base_flop = light_cost
    else:
        base_flop = default_cost
    flop_cost = base_flop * max(1, num_elements)

    return footprint_bytes, flop_cost


def _solve_01_knapsack_dp(
    cap: int,
    weights: list[int],
    values: list[int],
) -> set[int]:
    """Solve 0/1 knapsack using dynamic programming to find retained item indices.

    Args:
        cap (int): Weight capacity.
        weights (list[int]): Item weights.
        values (list[int]): Item values.

    Returns:
        set[int]: Indices of retained items.
    """
    num_items = len(weights)
    max_cells = 2000
    scale = (cap + max_cells - 1) // max_cells if cap > max_cells else 1
    scaled_cap = cap // scale
    scaled_weights = [max(1, w // scale) for w in weights]

    dp = [0] * (scaled_cap + 1)
    keep = [[False] * (scaled_cap + 1) for _ in range(num_items)]

    for i in range(num_items):
        w = scaled_weights[i]
        v = values[i]
        for c in range(scaled_cap, w - 1, -1):
            if dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
                keep[i][c] = True

    curr_c = scaled_cap
    retained_indices: set[int] = set()
    for i in range(num_items - 1, -1, -1):
        if keep[i][curr_c]:
            retained_indices.add(i)
            curr_c -= scaled_weights[i]
    return retained_indices


def knapsack_memory_scheduler(
    graph: LogicalGraph,
    memory_budget_bytes: int,
    cost_model: dict[str, AttributeValue] | None = None,
) -> list[str]:
    """Solve dynamic 0/1 knapsack problem to find optimal checkpoint cut-points minimizing recomputation FLOPs.

    Given a peak activation memory budget M_bytes, nodes retained in forward memory
    are chosen to maximize saved recomputation FLOPs subject to memory footprint <= M_bytes.
    All nodes not chosen to be retained in forward memory are marked for rematerialization.

    Args:
        graph (LogicalGraph): Computation graph to analyze and transform.
        memory_budget_bytes (int): Maximum peak activation memory in bytes.
        cost_model (dict[str, AttributeValue] | None): Preloaded cost model dictionary.

    Returns:
        list[str]: Node IDs designated for checkpointing/rematerialization.
    """
    cm = cost_model or load_cost_models()
    raw_mem = cm.get("memory_sizes", {})
    memory_sizes: dict[str, AttributeValue] = (
        {str(k): v for k, v in raw_mem.items()} if isinstance(raw_mem, dict) else {}
    )
    compute_costs = cm.get("compute_costs", {})

    raw_heavy_ops = (
        compute_costs.get("heavy_ops", ["Conv", "MatMul"]) if isinstance(compute_costs, dict) else ["Conv", "MatMul"]
    )
    heavy_ops = {str(x) for x in raw_heavy_ops} if isinstance(raw_heavy_ops, (list, tuple, set)) else {"Conv", "MatMul"}
    raw_light_ops = (
        compute_costs.get("light_ops", ["Add", "Sub"]) if isinstance(compute_costs, dict) else ["Add", "Sub"]
    )
    light_ops = {str(x) for x in raw_light_ops} if isinstance(raw_light_ops, (list, tuple, set)) else {"Add", "Sub"}
    raw_hc = compute_costs.get("heavy_cost", 1000) if isinstance(compute_costs, dict) else 1000
    heavy_cost = int(raw_hc) if isinstance(raw_hc, (int, float, str)) else 1000
    raw_lc = compute_costs.get("light_cost", 10) if isinstance(compute_costs, dict) else 10
    light_cost = int(raw_lc) if isinstance(raw_lc, (int, float, str)) else 10
    raw_dc = compute_costs.get("default_cost", 50) if isinstance(compute_costs, dict) else 50
    default_cost = int(raw_dc) if isinstance(raw_dc, (int, float, str)) else 50

    cfg = load_rematerialization_rules()
    target_ops = set(cfg.target_ops)
    high_cost_ops = set(cfg.high_cost_ops)

    candidates: list[str] = []
    weights: list[int] = []
    values: list[int] = []

    fixed_memory = 0
    total_activation_bytes = 0

    for nid, node in graph.nodes.items():
        if node.op_type in ("Input", "Constant", "Checkpoint"):
            continue

        footprint, flop_cost = _evaluate_node_costs(
            node, memory_sizes, heavy_ops, light_ops, heavy_cost, light_cost, default_cost
        )
        total_activation_bytes += footprint

        if node.op_type in high_cost_ops or (target_ops and node.op_type not in target_ops):
            fixed_memory += footprint
            continue

        candidates.append(nid)
        weights.append(footprint)
        values.append(flop_cost)

    if total_activation_bytes <= memory_budget_bytes or not candidates:
        return []

    cap = max(0, memory_budget_bytes - fixed_memory)
    retained_indices = _solve_01_knapsack_dp(cap, weights, values)

    checkpointed_nodes: list[str] = []
    for i, nid in enumerate(candidates):
        if i not in retained_indices:
            node = graph.nodes[nid]
            node.attributes["checkpoint"] = True
            node.attributes["rematerialize"] = True
            checkpointed_nodes.append(nid)

    return checkpointed_nodes


def solve_memory_budget_and_insert_checkpoints(
    graph: LogicalGraph,
    memory_budget_bytes: int,
) -> list[str]:
    """Identify peak memory activation nodes and mark them for checkpointing within a memory budget.

    Args:
        graph (LogicalGraph): Computation graph to analyze and transform.
        memory_budget_bytes (int): Maximum allowable peak activation memory in bytes.

    Returns:
        list[str]: Node IDs designated for checkpointing/rematerialization.
    """
    return knapsack_memory_scheduler(graph, memory_budget_bytes)
