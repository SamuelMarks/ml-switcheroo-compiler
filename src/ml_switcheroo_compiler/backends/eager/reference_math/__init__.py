"""Canonical backend-parametric mathematical eager reference operations."""

from __future__ import annotations

import importlib

# Registration order preserves canonical eager operator precedence across submodules.
array_manipulation = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.array_manipulation")
fft_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.fft_ops")
linalg_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.linalg_ops")
math_bit = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_bit")
math_creation = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_creation")
math_gamma = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_gamma")
math_general = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_general")
math_internal = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_internal")
math_linalg = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_linalg")
math_log_exp = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_log_exp")
math_manipulation = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_manipulation")
math_matrix_utils = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_matrix_utils")
math_random_sampling = importlib.import_module(
    "ml_switcheroo_compiler.backends.eager.reference_math.math_random_sampling"
)
math_segment = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_segment")
math_set = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_set")
math_signal = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_signal")
math_sorting = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_sorting")
math_string_io = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_string_io")
math_testing = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_testing")
math_tri = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_tri")
math_auxiliary = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_auxiliary")
math_binary = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_binary")
math_fft = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_fft")
math_logical = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_logical")
math_logical_reductions = importlib.import_module(
    "ml_switcheroo_compiler.backends.eager.reference_math.math_logical_reductions"
)
math_nan = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_nan")
math_scatter = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_scatter")
math_special_generic = importlib.import_module(
    "ml_switcheroo_compiler.backends.eager.reference_math.math_special_generic"
)
math_stats = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_stats")
math_trig = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_trig")
math_unary = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.math_unary")
reductions = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.reductions")
search_sort_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.search_sort_ops")
window_reductions = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math.window_reductions")

__all__ = [
    "array_manipulation",
    "fft_ops",
    "linalg_ops",
    "math_auxiliary",
    "math_binary",
    "math_bit",
    "math_creation",
    "math_fft",
    "math_gamma",
    "math_general",
    "math_internal",
    "math_linalg",
    "math_log_exp",
    "math_logical",
    "math_logical_reductions",
    "math_manipulation",
    "math_matrix_utils",
    "math_nan",
    "math_random_sampling",
    "math_scatter",
    "math_segment",
    "math_set",
    "math_signal",
    "math_sorting",
    "math_special_generic",
    "math_stats",
    "math_string_io",
    "math_testing",
    "math_tri",
    "math_trig",
    "math_unary",
    "reductions",
    "search_sort_ops",
    "window_reductions",
]
