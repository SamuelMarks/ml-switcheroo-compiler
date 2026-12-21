"""Algebraic bounded lattice and collective transition inference for SPMD tensor sharding.

Unifies `ShardingLatticeElem`, `infer_collective_transition`, and algebraic witnesses onto
Tier-0 `ml_switcheroo_types.distributed`.
"""

from __future__ import annotations

from ml_switcheroo_ir import BoundedLattice, Eq, HashableWitness, Monoid, Pretty
from ml_switcheroo_types.distributed import (
    SHARDING_EQ,
    SHARDING_HASH,
    SHARDING_LATTICE,
    SHARDING_MONOID,
    SHARDING_PRETTY,
    ShardingLatticeElem,
    infer_collective_transition,
)


def _render_sharding(elem: ShardingLatticeElem) -> str:
    """Render a ``ShardingLatticeElem`` as a concise human-readable Unicode layout string.

    Args:
        elem (ShardingLatticeElem): Sharding lattice element to render.

    Returns:
        str: Formatted layout string.
    """
    if elem.is_conflict:
        return "Sharding(⊤)"
    if not elem.axes:
        return "Sharding(⊥:replicated)"
    parts = [ax if ax is not None else "*" for ax in elem.axes]
    return f"Sharding({', '.join(parts)})"


COMPILER_SHARDING_EQ: Eq[ShardingLatticeElem] = SHARDING_EQ
COMPILER_SHARDING_HASH: HashableWitness[ShardingLatticeElem] = SHARDING_HASH
COMPILER_SHARDING_PRETTY: Pretty[ShardingLatticeElem] = Pretty(render=_render_sharding)
COMPILER_SHARDING_LATTICE: BoundedLattice[ShardingLatticeElem] = SHARDING_LATTICE
COMPILER_SHARDING_MONOID: Monoid[ShardingLatticeElem] = SHARDING_MONOID

__all__ = [
    "COMPILER_SHARDING_EQ",
    "COMPILER_SHARDING_HASH",
    "COMPILER_SHARDING_LATTICE",
    "COMPILER_SHARDING_MONOID",
    "COMPILER_SHARDING_PRETTY",
    "SHARDING_EQ",
    "SHARDING_HASH",
    "SHARDING_LATTICE",
    "SHARDING_MONOID",
    "SHARDING_PRETTY",
    "ShardingLatticeElem",
    "infer_collective_transition",
]
