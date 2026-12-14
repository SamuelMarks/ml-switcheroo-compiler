"""Text and Categorical operations."""

from __future__ import annotations

import typing
import uuid

import pydantic

from ml_switcheroo_compiler.backends.registry import unpack_pair
from ml_switcheroo_compiler.core.shape import OpValue, extract_shape
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op

if typing.TYPE_CHECKING:
    pass

from ml_switcheroo_ir import AttributeValue, LogicalNode

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import config as global_config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node
from ml_switcheroo_compiler.tracing import ProxyTensor, global_tracing_state
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder


class AsStringConfig(pydantic.BaseModel):
    """AsString Config."""

    model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    precision: int | OpValue = -1
    scientific: bool | OpValue = False
    shortest: bool | OpValue = False
    width: int | OpValue = -1
    fill: str | OpValue = ""

    def __init__(self, *args: OpValue, **kwargs: OpValue) -> None:
        """Initialize AsStringConfig from positional or keyword arguments.

        Args:
            *args (OpValue): Positional field values.
            **kwargs (OpValue): Keyword field values.
        """
        pos_kw: dict[str, OpValue] = {k: args[i] for i, k in enumerate(type(self).model_fields.keys()) if i < len(args)}
        super().__init__(**{**pos_kw, **kwargs})


def string_to_hash(input_tensor: Tensor, num_buckets: int) -> OpValue:
    """Hashes string tensors to integer buckets.

    Args:
        input_tensor (Tensor): Input string tensor.
        num_buckets (int): Number of hash buckets.

    Returns:
        Tensor: Hashed integers.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "StringToHash", input_tensor.data, num_buckets=num_buckets)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.Int32, input_tensor.device),
        )
    return _emit_shape_node(
        "StringToHash",
        [input_tensor],
        {"num_buckets": num_buckets},
        input_tensor.shape,
        DType.Int32,
    )


def regex_replace(input_tensor: Tensor, pattern: str, rewrite: str) -> OpValue:
    """Replace matches of pattern in input_tensor with rewrite.

    Args:
        input_tensor (Tensor): Input string tensor.
        pattern (str): Regex pattern.
        rewrite (str): Rewrite string.

    Returns:
        Tensor: Replaced string tensor.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RegexReplace", input_tensor.data, pattern=pattern, rewrite=rewrite)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.String, input_tensor.device),
        )
    return _emit_shape_node(
        "RegexReplace",
        [input_tensor],
        {"pattern": pattern, "rewrite": rewrite},
        input_tensor.shape,
        DType.String,
    )


def regex_full_match(input_tensor: Tensor, pattern: str) -> OpValue:
    """Check if each string fully matches the regex pattern.

    Args:
        input_tensor (Tensor): Input string tensor.
        pattern (str): Regex pattern.

    Returns:
        Tensor: Boolean tensor of matches.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "RegexFullMatch", input_tensor.data, pattern=pattern)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.Bool, input_tensor.device),
        )
    return _emit_shape_node(
        "RegexFullMatch",
        [input_tensor],
        {"pattern": pattern},
        input_tensor.shape,
        DType.Bool,
    )


def string_join(inputs: list[Tensor], separator: str = "") -> OpValue:
    """Join strings in a list of tensors.

    Args:
        inputs (list[Tensor]): List of string tensors.
        separator (str): Separator to use.

    Returns:
        Tensor: Joined string tensor.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "StringJoin", [t.data for t in inputs], separator=separator)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.String, inputs[0].device),
        )
    return _emit_shape_node(
        "StringJoin",
        inputs,
        {"separator": separator},
        inputs[0].shape,
        DType.String,
    )


def string_length(input_tensor: Tensor) -> OpValue:
    """Compute the length of each string.

    Args:
        input_tensor (Tensor): Input string tensor.

    Returns:
        Tensor: Lengths (Int32).
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "StringLength", input_tensor.data)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.Int32, input_tensor.device),
        )
    return _emit_shape_node(
        "StringLength",
        [input_tensor],
        {},
        input_tensor.shape,
        DType.Int32,
    )


def string_substr(input_tensor: Tensor, pos: int, len: int) -> OpValue:
    """Return substrings.

    Args:
        input_tensor (Tensor): Input string tensor.
        pos (int): Starting position.
        len (int): Length of the substring.

    Returns:
        Tensor: Substrings.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "StringSubstr", input_tensor.data, pos=pos, len=len)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.String, input_tensor.device),
        )
    return _emit_shape_node(
        "StringSubstr",
        [input_tensor],
        {"pos": pos, "len": len},
        input_tensor.shape,
        DType.String,
    )


def _string_split_eager(input_tensor: Tensor, delimiter: str) -> OpValue:
    """Compute the string split eager tensor operation.

    Args:
        input_tensor (Tensor): Input `input_tensor` argument (input tensor).
        delimiter (str): Input `delimiter` argument (delimiter).

    Returns:
        tuple: Computed `tuple` output.
    """
    backend = get_active_backend()
    tokens, lengths = unpack_pair(
        execute_eager_backend_op(backend, "StringSplit", input_tensor.data, delimiter=delimiter)
    )
    tokens_arr = backend.array(tokens)
    lengths_arr = backend.array(lengths)
    return (
        Tensor(
            tokens_arr,
            TensorConfig(extract_shape(tokens_arr), DType.String, input_tensor.device),
        ),
        Tensor(
            lengths_arr,
            TensorConfig(extract_shape(lengths_arr), DType.Int32, input_tensor.device),
        ),
    )


def _string_split_trace(input_tensor: Tensor, delimiter: str) -> OpValue:
    """Compute the string split trace tensor operation.

    Args:
        input_tensor (Tensor): Input `input_tensor` argument (input tensor).
        delimiter (str): Input `delimiter` argument (delimiter).

    Returns:
        tuple: Computed `tuple` output.

    Raises:
        RuntimeError: If invalid inputs or unsupported runtime conditions trigger `RuntimeError`.
    """
    if not global_tracing_state.is_tracing:
        raise RuntimeError("Cannot emit StringSplit node outside of a tracing context.")

    out_id_tokens = str(uuid.uuid4())
    out_id_lengths = str(uuid.uuid4())

    raw_input_ids, _, _ = TracingNodeBuilder.extract_proxy_inputs((input_tensor,))
    input_ids: list[str] = [str(i) for i in raw_input_ids]

    attrs: dict[str, AttributeValue] = {"delimiter": delimiter, "secondary_id": out_id_lengths}
    node = LogicalNode(
        id=out_id_tokens,
        op_type="StringSplit",
        inputs=input_ids,
        attributes=attrs,
        shape_metadata=(),
    )
    global_tracing_state.add_node(node)

    proxy_tokens = ProxyTensor(id=out_id_tokens, shape=(), dtype="string")
    proxy_lengths = ProxyTensor(id=out_id_lengths, shape=(), dtype="int32")

    return (
        Tensor(proxy_tokens, TensorConfig((), DType.String, input_tensor.device)),
        Tensor(proxy_lengths, TensorConfig((), DType.Int32, input_tensor.device)),
    )


def string_split(input_tensor: Tensor, delimiter: str = " ") -> OpValue:
    """Split string tensors into tokens.

    Args:
        input_tensor (Tensor): Input string tensor.
        delimiter (str): The delimiter.

    Returns:
        tuple[Tensor, Tensor]: Tokens and their lengths.
    """
    if global_config.eager_mode:
        return _string_split_eager(input_tensor, delimiter)
    return _string_split_trace(input_tensor, delimiter)


def lookup(input_tensor: Tensor, vocabulary: Tensor) -> OpValue:
    """Map tensor values to integer indices using a vocabulary.

    Args:
        input_tensor (Tensor): Input tensor (string or int).
        vocabulary (Tensor): Vocabulary tensor.

    Returns:
        Tensor: Integer indices.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Lookup", input_tensor.data, vocabulary=vocabulary.data)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.Int32, input_tensor.device),
        )
    return _emit_shape_node(
        "Lookup",
        [input_tensor, vocabulary],
        {},
        input_tensor.shape,
        DType.Int32,
    )


def text_vectorization(input_tensor: Tensor, **kwargs: OpValue) -> OpValue:
    """Text vectorization.

    Args:
        input_tensor: Input tensor.
        **kwargs: Kwargs.

    Returns:
        Tensor.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "TextVectorization", input_tensor.data, **kwargs)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.Int32, input_tensor.device),
        )
    return _emit_shape_node(
        "TextVectorization",
        [input_tensor],
        kwargs,
        input_tensor.shape,
        DType.Int32,
    )


def string_to_number(input_tensor: Tensor, dtype: DType = DType.Float32) -> OpValue:
    """Parse numeric values from string tensors.

    Args:
        input_tensor (Tensor): Input string tensor.
        dtype (DType): Target numeric type.

    Returns:
        Tensor: Parsed numeric tensor.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "StringToNumber", input_tensor.data, dtype=dtype)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), dtype, input_tensor.device),
        )
    return _emit_shape_node(
        "StringToNumber",
        [input_tensor],
        {"dtype": dtype},
        input_tensor.shape,
        dtype,
    )


def string_lower(input_tensor: Tensor) -> OpValue:
    """Convert string tensors to lowercase.

    Args:
        input_tensor (Tensor): Input string tensor.

    Returns:
        Tensor: Lowercased string tensor.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "StringLower", input_tensor.data)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.String, input_tensor.device),
        )
    return _emit_shape_node(
        "StringLower",
        [input_tensor],
        {},
        input_tensor.shape,
        DType.String,
    )


def string_upper(input_tensor: Tensor) -> OpValue:
    """Convert string tensors to uppercase.

    Args:
        input_tensor (Tensor): Input string tensor.

    Returns:
        Tensor: Uppercased string tensor.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "StringUpper", input_tensor.data)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.String, input_tensor.device),
        )
    return _emit_shape_node(
        "StringUpper",
        [input_tensor],
        {},
        input_tensor.shape,
        DType.String,
    )


def edit_distance(hypothesis: Tensor, truth: Tensor, normalize: bool = True) -> OpValue:
    """Compute the Levenshtein distance between sequences.

    Args:
        hypothesis (Tensor): The hypothesis sequences.
        truth (Tensor): The truth sequences.
        normalize (bool): Whether to normalize the distance by truth length.

    Returns:
        Tensor: The edit distances.
    """
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "EditDistance", hypothesis.data, truth.data, normalize=normalize)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.Float32, hypothesis.device),
        )
    return _emit_shape_node(
        "EditDistance",
        [hypothesis, truth],
        {"normalize": normalize},
        hypothesis.shape,
        DType.Float32,
    )


def _as_string_config_to_dict(conf: AsStringConfig | None) -> dict[str, OpValue]:
    """Convert AsStringConfig to a dictionary.

    Args:
        conf (Optional[AsStringConfig]): Input `conf` argument (conf).

    Returns:
            dict[str, OpValue]: Computed `dict[str, OpValue]` output.
    """
    conf = conf if conf is not None else AsStringConfig()
    return {
        "precision": conf.precision,
        "scientific": conf.scientific,
        "shortest": conf.shortest,
        "width": conf.width,
        "fill": conf.fill,
    }


def as_string(
    input_tensor: Tensor,
    config: AsStringConfig | None = None,
) -> OpValue:
    """Convert a numeric tensor to a string tensor.

    Args:
        input_tensor (Tensor): A numeric tensor.
        config (Optional[AsStringConfig]): Formatting configuration.

    Returns:
        Tensor: A string tensor of the same shape.
    """
    kwargs = _as_string_config_to_dict(config)
    if global_config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "AsString", input_tensor.data, **kwargs)
        arr = backend.array(data)
        return Tensor(
            arr,
            TensorConfig(extract_shape(arr), DType.String, input_tensor.device),
        )
    return _emit_shape_node(
        "AsString",
        [input_tensor],
        kwargs,
        input_tensor.shape,
        DType.String,
    )
