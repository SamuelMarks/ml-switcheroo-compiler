"""Apply normalization operations package."""

from __future__ import annotations

from ml_switcheroo_compiler.ops.base import get_op as get_op

from .api import NormConfig as NormConfig
from .api import group_mean as group_mean
from .api import group_norm as group_norm
from .api import group_variance as group_variance
from .api import spectral_normalization as spectral_normalization
from .basic import GroupMean as GroupMean
from .basic import GroupNorm as GroupNorm
from .basic import GroupVariance as GroupVariance

__all__ = [
    "NormConfig",
    "group_variance",
]
