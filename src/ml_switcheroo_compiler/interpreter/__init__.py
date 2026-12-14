"""Interpreter package."""

from __future__ import annotations

from ml_switcheroo_compiler.interpreter.eager_ir import (
    build_eager_proven_graph,
    eager_ir_audit_scope,
    evaluate_eager_op_ir,
    evaluate_eager_submodule_ir,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
    record_eager_proven_graph,
    reset_eager_ir_telemetry,
)
from ml_switcheroo_compiler.interpreter.environment import Environment
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
    EvalEnv,
    build_tensor_core_eager_dictionary,
    evaluate_graph_with_env,
    evaluate_graph_with_typeclass,
    evaluate_tensor_graph,
)

__all__ = [
    "Environment",
    "EvalEnv",
    "build_eager_proven_graph",
    "build_tensor_core_eager_dictionary",
    "eager_ir_audit_scope",
    "evaluate_eager_op_ir",
    "evaluate_eager_submodule_ir",
    "evaluate_graph",
    "evaluate_graph_with_env",
    "evaluate_graph_with_typeclass",
    "evaluate_tensor_graph",
    "get_eager_ir_proven_graphs",
    "get_eager_ir_step_count",
    "record_eager_proven_graph",
    "reset_eager_ir_telemetry",
]
