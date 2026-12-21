"""DType enums and algebraic witnesses for the ml-switcheroo compiler, unified onto Tier-0 `ml_switcheroo_types`."""

from __future__ import annotations

from ml_switcheroo_ir import (
    Codec,
    CodecError,
    Eq,
    Err,
    HashableWitness,
    Ok,
    Ord,
    Ordering,
    Pretty,
    PythonExprEmit,
    Result,
)
from ml_switcheroo_types.types import (
    DTYPE_COMPLEX_FLOATING,
    DTYPE_EQ,
    DTYPE_FLOATING,
    DTYPE_GENERIC,
    DTYPE_HASH,
    DTYPE_INEXACT,
    DTYPE_INTEGER,
    DTYPE_NUMBER,
    DTYPE_ORD,
    DTYPE_PRETTY,
    DTYPE_PYTHON_EMIT,
    DTYPE_SIGNED_INTEGER,
    DTYPE_STR_CODEC,
    DTYPE_UNSIGNED_INTEGER,
    DType,
    QuantDType,
)

from ml_switcheroo_compiler.core.errors import DTypeValidationError as DTypeValidationError

# Type aliases
bfloat16 = DType.BFloat16
float8_e4m3b11fnuz = DType.Float8E4M3B11FNUZ
float8_e4m3fn = DType.Float8E4M3FN
float8_e4m3fnuz = DType.Float8E4M3FNUZ
float8_e5m2 = DType.Float8E5M2
float8_e5m2fnuz = DType.Float8E5M2FNUZ
uint16 = DType.UInt16
uint32 = DType.UInt32
uint64 = DType.UInt64
int4 = DType.Int4
int8 = DType.Int8
int16 = DType.Int16
float16 = DType.Float16
float64 = DType.Float64
cdouble = DType.Complex128
csingle = DType.Complex64
double = DType.Float64
single = DType.Float32
bool_ = DType.Bool
int_ = DType.Int64
float_ = DType.Float64
complex_ = DType.Complex128
object_ = DType.Object

# Type categories (backwards-compatible aliases to Tier-0 category tuples)
floating = (
    DType.Float64,
    DType.Float32,
    DType.Float16,
    DType.BFloat16,
    DType.Float8E4M3B11FNUZ,
    DType.Float8E4M3FN,
    DType.Float8E4M3FNUZ,
    DType.Float8E5M2,
    DType.Float8E5M2FNUZ,
)
complexfloating = DTYPE_COMPLEX_FLOATING
inexact = floating + complexfloating
signedinteger = (DType.Int64, DType.Int32, DType.Int16, DType.Int8, DType.Int4)
unsignedinteger = DTYPE_UNSIGNED_INTEGER
integer = signedinteger + unsignedinteger
number = inexact + integer
generic = number + (DType.Bool, DType.String, DType.Object)


def validate_dtype_for_op(op_name: str, dtype: DType | str) -> tuple[bool, str | None]:
    """Validate that a data type is legally applicable to a mathematical operator.

    Rejects quantized, integer, boolean, and non-numeric types for transcendental
    operations (e.g., 'sin', 'exp', 'log', 'cos', 'sqrt', 'cholesky', 'linalg_inv', 'inv').

    Args:
        op_name (str): Operation or function name.
        dtype (DType | str): Data type or DType enum to validate.

    Returns:
        tuple[bool, str | None]: Tuple of (is_valid, optional_error_message).
    """
    dtype_str: str = dtype.value if isinstance(dtype, DType) else str(dtype)
    clean_op: str = op_name.lower().split(".")[-1]
    transcendental_ops: tuple[str, ...] = (
        "sin",
        "cos",
        "tan",
        "exp",
        "log",
        "sqrt",
        "rsqrt",
        "sigmoid",
        "tanh",
        "cholesky",
        "linalg_inv",
        "inv",
    )
    if clean_op in transcendental_ops:
        clean_dt: str = dtype_str.lower()
        non_float_prefixes: tuple[str, ...] = (
            "int",
            "uint",
            "qint",
            "quint",
            "bool",
            "string",
            "object",
        )
        if any(clean_dt.startswith(p) for p in non_float_prefixes):
            return False, (
                f"Data type '{dtype_str}' is not supported for transcendental operation '{op_name}'. "
                "Floating-point or complex dtype required."
            )
    return True, None


def check_dtype_for_op(op_name: str, dtype: DType | str) -> None:
    """Enforce data type compatibility for an operation, raising DTypeValidationError if rejected.

    Args:
        op_name (str): Operation or function name.
        dtype (DType | str): Data type or DType enum to validate.

    Raises:
        DTypeValidationError: If the data type is incompatible with the operation.
    """
    valid, err = validate_dtype_for_op(op_name, dtype)
    if not valid:
        raise DTypeValidationError(err or f"Invalid dtype '{dtype}' for op '{op_name}'")


def parse_dtype_result(val: DType | str) -> Result[DTypeValidationError, DType]:
    """Parse a ``DType`` or string alias into a total ``Result`` without raising exceptions.

    Args:
        val (DType | str): Canonical ``DType`` member or string alias.

    Returns:
        Result[DTypeValidationError, DType]: ``Ok(DType)`` on success or ``Err(DTypeValidationError)`` on unknown input.
    """
    if isinstance(val, DType):
        return Ok(val)
    clean = val.strip().lower().split(".")[-1]
    if clean == "int":
        return Ok(DType.int64)
    try:
        return Ok(DType.from_str(val))
    except ValueError as exc:
        return Err(DTypeValidationError(str(exc)))


_PREFERRED_DTYPE_ORDER: tuple[DType, ...] = (
    DType.float64,
    DType.float32,
    DType.float16,
    DType.bfloat16,
    DType.float8_e4m3b11fnuz,
    DType.float8_e4m3fn,
    DType.float8_e4m3fnuz,
    DType.float8_e5m2,
    DType.float8_e5m2fnuz,
    DType.complex64,
    DType.complex128,
    DType.int64,
    DType.int32,
    DType.int16,
    DType.int8,
    DType.int4,
    DType.int2,
    DType.uint64,
    DType.uint32,
    DType.uint16,
    DType.uint8,
    DType.uint4,
    DType.qint8,
    DType.quint8,
    DType.qint4,
    DType.bool,
    DType.string,
    DType.object_,
)
_DTYPE_CANONICAL_ORDER: tuple[DType, ...] = _PREFERRED_DTYPE_ORDER + tuple(
    dt for dt in DType if dt not in _PREFERRED_DTYPE_ORDER
)
_DTYPE_RANK_MAP: dict[DType, int] = {dt: idx for idx, dt in enumerate(_DTYPE_CANONICAL_ORDER)}


def _compare_dtypes(lhs: DType, rhs: DType) -> Ordering:
    """Compare two ``DType`` values deterministically according to canonical declaration rank.

    Args:
        lhs (DType): Left-hand ``DType``.
        rhs (DType): Right-hand ``DType``.

    Returns:
        Ordering: ``Ordering.LT``, ``Ordering.EQ``, or ``Ordering.GT``.
    """
    rank_l: int = _DTYPE_RANK_MAP[lhs]
    rank_r: int = _DTYPE_RANK_MAP[rhs]
    if rank_l < rank_r:
        return Ordering.LT
    if rank_l > rank_r:
        return Ordering.GT
    return Ordering.EQ


def _emit_dtype_python_expr(dt: DType, module_prefix: str) -> str:
    """Emit a deterministic Python constructor expression for ``dt``.

    Args:
        dt (DType): Canonical ``DType`` enum member.
        module_prefix (str): Optional module qualifier prefix.

    Returns:
        str: Valid Python attribute expression referencing ``dt``.
    """
    if module_prefix:
        return f"{module_prefix}.DType.{dt.name}"
    return f"DType.{dt.name}"


def _decode_dtype_wire(wire: str) -> Result[CodecError, DType]:
    """Decode a wire string representation into a canonical ``DType``.

    Args:
        wire (str): Serialized ``DType`` string or alias.

    Returns:
        Result[CodecError, DType]: ``Ok(DType)`` or ``Err(CodecError)``.
    """
    parsed = parse_dtype_result(wire)
    if isinstance(parsed, Err):
        return Err(
            CodecError(
                path=("dtype",),
                expected="DType",
                actual_description=wire,
                message=str(parsed.error),
            )
        )
    return Ok(parsed.value)


COMPILER_DTYPE_EQ: Eq[DType] = DTYPE_EQ
COMPILER_DTYPE_HASH: HashableWitness[DType] = DTYPE_HASH
COMPILER_DTYPE_ORD: Ord[DType] = Ord(
    eq_witness=COMPILER_DTYPE_EQ,
    compare=_compare_dtypes,
)
COMPILER_DTYPE_PRETTY: Pretty[DType] = DTYPE_PRETTY
COMPILER_DTYPE_PYTHON_EMIT: PythonExprEmit[DType] = PythonExprEmit(emit_python=_emit_dtype_python_expr)
COMPILER_DTYPE_STR_CODEC: Codec[str, DType] = Codec(
    encode=lambda dt: dt.value,
    decode=_decode_dtype_wire,
)

__all__ = [
    "COMPILER_DTYPE_EQ",
    "COMPILER_DTYPE_HASH",
    "COMPILER_DTYPE_ORD",
    "COMPILER_DTYPE_PRETTY",
    "COMPILER_DTYPE_PYTHON_EMIT",
    "COMPILER_DTYPE_STR_CODEC",
    "DTYPE_COMPLEX_FLOATING",
    "DTYPE_EQ",
    "DTYPE_FLOATING",
    "DTYPE_GENERIC",
    "DTYPE_HASH",
    "DTYPE_INEXACT",
    "DTYPE_INTEGER",
    "DTYPE_NUMBER",
    "DTYPE_ORD",
    "DTYPE_PRETTY",
    "DTYPE_PYTHON_EMIT",
    "DTYPE_SIGNED_INTEGER",
    "DTYPE_STR_CODEC",
    "DTYPE_UNSIGNED_INTEGER",
    "DType",
    "DTypeValidationError",
    "QuantDType",
    "bfloat16",
    "bool_",
    "cdouble",
    "check_dtype_for_op",
    "complex_",
    "complexfloating",
    "csingle",
    "double",
    "float16",
    "float64",
    "float8_e4m3b11fnuz",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "float_",
    "floating",
    "generic",
    "inexact",
    "int16",
    "int4",
    "int8",
    "int_",
    "integer",
    "number",
    "object_",
    "parse_dtype_result",
    "signedinteger",
    "single",
    "uint16",
    "uint32",
    "uint64",
    "unsignedinteger",
    "validate_dtype_for_op",
]
