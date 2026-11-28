"""Fallible isomorphism (`CheckedIso`) witnesses, combinators, and algebraic round-trip laws."""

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
    Ok,
    Result,
    Valid,
    Validation,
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


def identity_checked_iso() -> CheckedIso[A, A]:
    """Construct the identity `CheckedIso[A, A]` witness.

    Returns:
        CheckedIso[A, A]: Identity isomorphism returning `Ok(val)` in both directions.
    """

    def _id(val: A) -> Result[CompilerDomainError, A]:
        """Return `Ok(val)` unchanged.

        Args:
            val (A): Input domain value.

        Returns:
            Result[CompilerDomainError, A]: Wrapped `Ok(val)`.
        """
        return Ok(val)

    return CheckedIso(to_target=_id, from_target=_id)


def invert_checked_iso(iso: CheckedIso[A, B]) -> CheckedIso[B, A]:
    """Swap forward and inverse arrows of `iso` to form `CheckedIso[B, A]`.

    Args:
        iso (CheckedIso[A, B]): Original isomorphism witness.

    Returns:
        CheckedIso[B, A]: Inverted isomorphism witness.
    """
    return CheckedIso(to_target=iso.from_target, from_target=iso.to_target)


def compose_checked_iso(
    first: CheckedIso[A, B],
    second: CheckedIso[B, C],
) -> CheckedIso[A, C]:
    """Compose `CheckedIso[A, B]` and `CheckedIso[B, C]` into `CheckedIso[A, C]`.

    Args:
        first (CheckedIso[A, B]): Left isomorphism `A <-> B`.
        second (CheckedIso[B, C]): Right isomorphism `B <-> C`.

    Returns:
        CheckedIso[A, C]: Composed isomorphism `A <-> C`.
    """

    def _fwd(val_a: A) -> Result[CompilerDomainError, C]:
        """Map `A -> B -> C` monadically over `Result`.

        Args:
            val_a (A): Source value in `A`.

        Returns:
            Result[CompilerDomainError, C]: Mapped value in `C` or first `CompilerDomainError`.
        """
        mid = first.to_target(val_a)
        if isinstance(mid, Err):
            return mid
        return second.to_target(mid.value)

    def _bwd(val_c: C) -> Result[CompilerDomainError, A]:
        """Map `C -> B -> A` monadically over `Result`.

        Args:
            val_c (C): Target value in `C`.

        Returns:
            Result[CompilerDomainError, A]: Reconstructed value in `A` or first `CompilerDomainError`.
        """
        mid = second.from_target(val_c)
        if isinstance(mid, Err):
            return mid
        return first.from_target(mid.value)

    return CheckedIso(to_target=_fwd, from_target=_bwd)


def codec_to_checked_iso(codec: Codec[WireT, A]) -> CheckedIso[A, WireT]:
    """Lift a Tier-1 `Codec[WireT, A]` into a `CheckedIso[A, WireT]`.

    Args:
        codec (Codec[WireT, A]): Bidirectional Tier-1 codec with total `encode` and `CodecError` `decode`.

    Returns:
        CheckedIso[A, WireT]: Isomorphism lifting `CodecError` into `ArchiveCodecFault`.
    """

    def _encode_ok(val: A) -> Result[CompilerDomainError, WireT]:
        """Encode `val` via `codec.encode` wrapped in `Ok`.

        Args:
            val (A): Domain value to encode.

        Returns:
            Result[CompilerDomainError, WireT]: Always `Ok(encoded)`.
        """
        return Ok(codec.encode(val))

    def _decode_domain(wire: WireT) -> Result[CompilerDomainError, A]:
        """Decode `wire` via `codec.decode`, lifting `CodecError` to `ArchiveCodecFault`.

        Args:
            wire (WireT): Encoded wire value.

        Returns:
            Result[CompilerDomainError, A]: Decoded domain value or `Err(ArchiveCodecFault)`.
        """
        decoded: Result[CodecError, A] = codec.decode(wire)
        if isinstance(decoded, Err):
            return Err(ArchiveCodecFault(decoded.error))
        return Ok(decoded.value)

    return CheckedIso(to_target=_encode_ok, from_target=_decode_domain)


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
    "codec_to_checked_iso",
    "compose_checked_iso",
    "identity_checked_iso",
    "invert_checked_iso",
    "verify_checked_iso_laws",
]
