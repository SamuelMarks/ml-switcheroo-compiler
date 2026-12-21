"""Fallible isomorphism (`CheckedIso`) witnesses unified atop Tier-0 `PartialIso`."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import (
    Codec,
    CodecError,
    Eq,
    Err,
    Invalid,
    NonEmpty,
    Result,
    Valid,
    Validation,
)
from ml_switcheroo_types import (
    PartialIso,
    codec_to_partial_iso,
    compose_partial_iso,
    identity_partial_iso,
    invert_partial_iso,
    verify_partial_iso_laws,
)

from ml_switcheroo_compiler.core.errors import (
    ArchiveCodecFault,
    CompilerDomainError,
    InvariantViolationFault,
    format_compiler_domain_error,
)

A = typing.TypeVar("A")
B = typing.TypeVar("B")
C = typing.TypeVar("C")
WireT = typing.TypeVar("WireT")


@dataclasses.dataclass(frozen=True)
class CheckedIso(typing.Generic[A, B]):
    """Total fallible isomorphism between `A` and `B` closed over `CompilerDomainError`.

    Attributes:
        to_target (Callable[[A], Result[CompilerDomainError, B]]): Total forward mapping `A -> Result[..., B]`.
        from_target (Callable[[B], Result[CompilerDomainError, A]]): Total inverse mapping `B -> Result[..., A]`.
    """

    to_target: Callable[[A], Result[CompilerDomainError, B]]
    from_target: Callable[[B], Result[CompilerDomainError, A]]

    def to_partial_iso(self) -> PartialIso[A, B, CompilerDomainError]:
        """Project this `CheckedIso[A, B]` into a Tier-0 `PartialIso[A, B, CompilerDomainError]`.

        Returns:
            PartialIso[A, B, CompilerDomainError]: Equivalent Tier-0 partial isomorphism witness.
        """
        return PartialIso(forward=self.to_target, backward=self.from_target)

    @staticmethod
    def from_partial_iso(partial: PartialIso[A, B, CompilerDomainError]) -> CheckedIso[A, B]:
        """Lift a Tier-0 `PartialIso[A, B, CompilerDomainError]` into a `CheckedIso[A, B]`.

        Args:
            partial (PartialIso[A, B, CompilerDomainError]): Tier-0 partial isomorphism witness.

        Returns:
            CheckedIso[A, B]: Wrapped compiler `CheckedIso`.
        """
        return CheckedIso(to_target=partial.forward, from_target=partial.backward)


def identity_checked_iso() -> CheckedIso[A, A]:
    """Construct the identity `CheckedIso[A, A]` witness via Tier-0 `identity_partial_iso`.

    Returns:
        CheckedIso[A, A]: Identity isomorphism returning `Ok(val)` in both directions.
    """
    base: PartialIso[A, A, CompilerDomainError] = identity_partial_iso()
    return CheckedIso.from_partial_iso(base)


def invert_checked_iso(iso: CheckedIso[A, B]) -> CheckedIso[B, A]:
    """Swap forward and inverse arrows of `iso` via Tier-0 `invert_partial_iso`.

    Args:
        iso (CheckedIso[A, B]): Original isomorphism witness.

    Returns:
        CheckedIso[B, A]: Inverted isomorphism witness.
    """
    return CheckedIso.from_partial_iso(invert_partial_iso(iso.to_partial_iso()))


def compose_checked_iso(
    first: CheckedIso[A, B],
    second: CheckedIso[B, C],
) -> CheckedIso[A, C]:
    """Compose `CheckedIso[A, B]` and `CheckedIso[B, C]` via Tier-0 `compose_partial_iso`.

    Args:
        first (CheckedIso[A, B]): Left isomorphism `A <-> B`.
        second (CheckedIso[B, C]): Right isomorphism `B <-> C`.

    Returns:
        CheckedIso[A, C]: Composed isomorphism `A <-> C`.
    """
    return CheckedIso.from_partial_iso(compose_partial_iso(first.to_partial_iso(), second.to_partial_iso()))


def _lift_codec_error(err: CodecError) -> CompilerDomainError:
    """Wrap a Tier-0/Tier-1 `CodecError` into an `ArchiveCodecFault` (`CompilerDomainError`).

    Args:
        err (CodecError): Wire codec error from `Codec.decode`.

    Returns:
        CompilerDomainError: Wrapped `ArchiveCodecFault` variant.
    """
    return ArchiveCodecFault(err)


def codec_to_checked_iso(codec: Codec[WireT, A]) -> CheckedIso[A, WireT]:
    """Lift a Tier-0/Tier-1 `Codec[WireT, A]` into a `CheckedIso[A, WireT]` via `codec_to_partial_iso`.

    Args:
        codec (Codec[WireT, A]): Bidirectional codec with total `encode` and `CodecError` `decode`.

    Returns:
        CheckedIso[A, WireT]: Isomorphism lifting `CodecError` into `ArchiveCodecFault`.
    """
    wire_to_domain = codec_to_partial_iso(codec, _lift_codec_error)
    return CheckedIso.from_partial_iso(invert_partial_iso(wire_to_domain))


def _check_left_roundtrip(
    iso: CheckedIso[A, B],
    eq_a: Eq[A],
    samples_a: Sequence[A],
    label: str,
) -> list[CompilerDomainError]:
    """Collect left-inverse (`from_target(to_target(a)) == Ok(a)`) law faults.

    Args:
        iso (CheckedIso[A, B]): Candidate isomorphism witness.
        eq_a (Eq[A]): Equality witness on `A`.
        samples_a (Sequence[A]): Test values in `A`.
        label (str): Diagnostic subsystem label.

    Returns:
        list[CompilerDomainError]: Collected law violation faults.
    """
    faults: list[CompilerDomainError] = []
    for idx, item_a in enumerate(samples_a):
        fwd = iso.to_target(item_a)
        if isinstance(fwd, Err):
            faults.append(
                InvariantViolationFault(
                    subsystem=label,
                    invariant="iso_left_forward_ok",
                    context=f"sample[{idx}] forward failed: {format_compiler_domain_error(fwd.error)}",
                )
            )
            continue
        bwd = iso.from_target(fwd.value)
        if isinstance(bwd, Err):
            faults.append(
                InvariantViolationFault(
                    subsystem=label,
                    invariant="iso_left_inverse_ok",
                    context=f"sample[{idx}] inverse failed: {format_compiler_domain_error(bwd.error)}",
                )
            )
        elif not eq_a.eq(item_a, bwd.value):
            faults.append(
                InvariantViolationFault(
                    subsystem=label,
                    invariant="iso_left_roundtrip",
                    context=f"sample[{idx}] roundtrip value did not satisfy Eq[A]",
                )
            )
    return faults


def verify_checked_iso_laws(
    iso: CheckedIso[A, B],
    eq_a: Eq[A],
    eq_b: Eq[B],
    samples_a: Sequence[A],
    samples_b: Sequence[B],
    label: str = "CheckedIso",
) -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify left and right round-trip isomorphism laws across `samples_a` and `samples_b`.

    Args:
        iso (CheckedIso[A, B]): Candidate isomorphism witness.
        eq_a (Eq[A]): Equality witness on `A`.
        eq_b (Eq[B]): Equality witness on `B`.
        samples_a (Sequence[A]): Sample values from `A`.
        samples_b (Sequence[B]): Sample values from `B`.
        label (str): Human-readable witness identifier for fault diagnostics.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]:
            `Valid(None)` when both directions commute, else `Invalid(NonEmpty)` of all faults.
    """
    faults = _check_left_roundtrip(iso, eq_a, samples_a, label)
    inv_faults = _check_left_roundtrip(invert_checked_iso(iso), eq_b, samples_b, f"{label}.inverse")
    all_faults = [*faults, *inv_faults]
    if all_faults:
        return Invalid(NonEmpty(head=all_faults[0], tail=tuple(all_faults[1:])))
    return Valid(None)


__all__ = [
    "CheckedIso",
    "PartialIso",
    "codec_to_checked_iso",
    "codec_to_partial_iso",
    "compose_checked_iso",
    "compose_partial_iso",
    "identity_checked_iso",
    "identity_partial_iso",
    "invert_checked_iso",
    "invert_partial_iso",
    "verify_checked_iso_laws",
    "verify_partial_iso_laws",
]
