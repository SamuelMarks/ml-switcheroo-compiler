"""Eager backend utilities."""

from __future__ import annotations

import importlib

from .audio import istft_eager, mel_filterbank_eager, mfcc_eager
from .core_group_ops import _group_mean, _group_norm, _group_variance
from .core_math_ops import (
    _allclose,
    _einsum,
    _erfinv,
    _fft,
    _fftn,
    _nan_to_num,
    _pmean,
    _psum,
    _rfft,
    _segment_sum,
    _true_divide,
)
from .optimizers import apply_adagrad, apply_adam, apply_ftrl, apply_rmsprop
from .random_ops import prng_key, rand, randint, randn, random_fold_in, random_split
from .signal import gaussian_blur_eager, median_filter_eager
from .types_utils import generic_array, generic_asarray, generic_item, generic_zeros
from .vision_filtering import _extract_volume_patches, extract_bounding_boxes_eager, iou_eager, nms_eager
from .vision_transforms import elastic_transform_eager, perspective_transform_eager, resize_eager

audio_dct_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.audio_dct_ops")
control_flow_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.control_flow_ops")
lookup_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.lookup_ops")
nn_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.nn_ops")
reference_math = importlib.import_module("ml_switcheroo_compiler.backends.eager.reference_math")
sparse_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.sparse_ops")
string_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.string_ops")
variable_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.variable_ops")
vision_ops = importlib.import_module("ml_switcheroo_compiler.backends.eager.vision_ops")

__all__ = [
    "_allclose",
    "_einsum",
    "_erfinv",
    "_extract_volume_patches",
    "_fft",
    "_fftn",
    "_group_mean",
    "_group_norm",
    "_group_variance",
    "_nan_to_num",
    "_pmean",
    "_psum",
    "_rfft",
    "_segment_sum",
    "_true_divide",
    "apply_adagrad",
    "apply_adam",
    "apply_ftrl",
    "apply_rmsprop",
    "audio_dct_ops",
    "control_flow_ops",
    "elastic_transform_eager",
    "extract_bounding_boxes_eager",
    "gaussian_blur_eager",
    "generic_array",
    "generic_asarray",
    "generic_item",
    "generic_zeros",
    "iou_eager",
    "istft_eager",
    "lookup_ops",
    "median_filter_eager",
    "mel_filterbank_eager",
    "mfcc_eager",
    "nms_eager",
    "nn_ops",
    "perspective_transform_eager",
    "prng_key",
    "rand",
    "randint",
    "randn",
    "random_fold_in",
    "random_split",
    "reference_math",
    "resize_eager",
    "sparse_ops",
    "string_ops",
    "variable_ops",
    "vision_ops",
]
