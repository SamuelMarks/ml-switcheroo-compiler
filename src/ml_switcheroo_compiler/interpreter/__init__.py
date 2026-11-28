"""Interpreter package."""

from __future__ import annotations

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
    "build_tensor_core_eager_dictionary",
    "evaluate_graph",
    "evaluate_graph_with_env",
    "evaluate_graph_with_typeclass",
    "evaluate_tensor_graph",
]
