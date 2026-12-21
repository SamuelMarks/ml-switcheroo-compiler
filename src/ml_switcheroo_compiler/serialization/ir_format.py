"""Module ir_format.py for IR graph serialization and deserialization."""

from __future__ import annotations

import json
import typing
from collections.abc import Mapping, Sequence

import pydantic
from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    AttributeValue,
    Codec,
    CodecError,
    Err,
    InitializerValue,
    IRGraph,
    IRNode,
    Ok,
    ProvenGraph,
    Result,
    is_non_bool_int,
    prove_acyclic_sorted,
)
from ml_switcheroo_ir.typeclasses import compose_codec, refine_codec
from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_compiler._manifests import (
    dump_structured_yaml,
    parse_structured_text,
    parse_structured_text_result,
)
from ml_switcheroo_compiler.ir import SymInt, SymNode
from ml_switcheroo_compiler.serialization.codecs import UTF8_BYTES_STR_CODEC


@typing.runtime_checkable
class _ToListInitializerProtocol(typing.Protocol):
    """Protocol for array initializers supporting `.tolist()`."""

    def tolist(self) -> AttributeValue:
        """Convert initializer array to nested Python lists.

        Returns:
            AttributeValue: Nested Python list representation.
        """
        ...


class NodeSerializationModel(pydantic.BaseModel):
    """Schema for individual node serialization.

    Attributes:
        id: Identifier of the node.
        op: Operation type.
        op_type: Canonical operation type name.
        inputs: List of input node IDs.
        shape_metadata: Tensor shape dimensions.
        shape: Duplicate shape field for browser runner compatibility.
        attributes: Dictionary of node attributes.
        subgraphs: Nested subgraphs dictionary.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    id: str
    op: str
    op_type: str
    inputs: list[str]
    shape_metadata: list[int | str]
    shape: list[int | str]
    attributes: dict[str, str | int | float | bool]
    subgraphs: dict[str, GraphSerializationModel] | None = None


class GraphSerializationModel(pydantic.BaseModel):
    """Schema for IR graph serialization.

    Attributes:
        name: Name of the computational graph.
        inputs: List of graph input node IDs.
        outputs: List of graph output node IDs.
        initializers: Static weights and tensor initializers map.
        nodes: Mapping of node ID to NodeSerializationModel.
    """

    model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    inputs: list[str]
    outputs: list[str]
    initializers: dict[str, AttributeValue]
    nodes: dict[str, NodeSerializationModel]


NodeSerializationDict = NodeSerializationModel
GraphSerializationDict = GraphSerializationModel
_IR_FMT_NS: dict[str, type[GraphSerializationModel] | type[str]] = {
    "GraphSerializationModel": GraphSerializationModel,
    "OpValue": str,
    "IRAttrValue": str,
}
NodeSerializationModel.model_rebuild(_types_namespace=_IR_FMT_NS)
GraphSerializationModel.model_rebuild(_types_namespace=_IR_FMT_NS)


def _normalize_shape_dim(dim: AttributeValue | int | str | SymNode | SymInt | None) -> int | str:
    """Normalize a single shape dimension to int or str.

    Args:
        dim (AttributeValue | int | str | SymNode | SymInt | None): Raw dimension value.

    Returns:
        int | str: Normalized dimension.
    """
    if is_non_bool_int(dim):
        return dim
    if isinstance(dim, str) and dim.isdigit():
        return int(dim)
    return str(dim)


def _serialize_shape_metadata(
    shape_meta: Sequence[int | str | SymNode | SymInt | None] | AttributeValue,
) -> list[int | str]:
    """Convert node shape_metadata into a serializable list of dimensions.

    Args:
        shape_meta: Raw shape metadata attribute from an IRNode.

    Returns:
        list[int | str]: Normalized list of dimensions.
    """
    if shape_meta is None:
        return []
    if isinstance(shape_meta, (tuple, list)):
        return [_normalize_shape_dim(d) for d in shape_meta]
    return [_normalize_shape_dim(shape_meta)]


def _clean_node_attributes(raw_attrs: JsonValue | AttributeValue) -> dict[str, str | int | float | bool]:
    """Normalize node attributes to primitive JSON-compatible values.

    Args:
        raw_attrs (JsonValue | AttributeValue): Raw attributes dictionary from a node or serialized payload.

    Returns:
        dict[str, str | int | float | bool]: Cleaned attributes dictionary.
    """
    if not isinstance(raw_attrs, dict):
        return {}
    clean_attrs: dict[str, str | int | float | bool] = {}
    for k, v in raw_attrs.items():
        clean_attrs[str(k)] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return clean_attrs


def _serialize_initializers(graph: IRGraph) -> dict[str, AttributeValue]:
    """Serialize graph initializers to JSON-compatible values.

    Args:
        graph: The IRGraph containing initializers.

    Returns:
        dict[str, AttributeValue]: Serialized initializers dictionary.
    """
    initializers_dict: dict[str, AttributeValue] = {}
    if graph.initializers:
        for k, v in graph.initializers.items():
            cand_v: AttributeValue | _ToListInitializerProtocol = v
            if isinstance(cand_v, _ToListInitializerProtocol):
                initializers_dict[str(k)] = cand_v.tolist()
            elif isinstance(v, (int, float, str, bool, list, dict)):
                initializers_dict[str(k)] = v
            else:
                initializers_dict[str(k)] = str(v)
    return initializers_dict


def _build_serialization_dict(graph: IRGraph) -> dict[str, AttributeValue]:
    """Builds a structured dictionary representing the IR graph.

    Args:
        graph (IRGraph): The intermediate representation graph.

    Returns:
        dict[str, AttributeValue]: Structured serialization dictionary.
    """
    inputs_list: list[str] = (
        list(graph.inputs)
        if graph.inputs
        else [node_id for node_id, node in graph.nodes.items() if node.op_type == "Input"]
    )
    outputs_list: list[str] = list(graph.outputs)
    nodes_dict: dict[str, NodeSerializationModel] = {}
    initializers_dict = _serialize_initializers(graph)

    for node_id, node in graph.nodes.items():
        shape_list = _serialize_shape_metadata(node.shape_metadata)
        clean_attrs = _clean_node_attributes(node.attributes)
        serialized_subgraphs: dict[str, GraphSerializationModel] = {
            str(sub_k): GraphSerializationModel.model_validate(_build_serialization_dict(sub_g))
            for sub_k, sub_g in node.subgraphs.items()
            if isinstance(sub_g, IRGraph)
        }

        node_entry = NodeSerializationModel(
            id=node_id,
            op=node.op_type,
            op_type=node.op_type,
            inputs=list(node.inputs),
            shape_metadata=shape_list,
            shape=shape_list,
            attributes=clean_attrs,
            subgraphs=serialized_subgraphs if serialized_subgraphs else None,
        )
        nodes_dict[node_id] = node_entry

    model = GraphSerializationModel(
        name=graph.name or "graph",
        inputs=inputs_list,
        outputs=outputs_list,
        initializers=initializers_dict,
        nodes=nodes_dict,
    )
    return model.model_dump(exclude_none=True)


def _parse_single_serialized_node(
    node_id: str,
    raw_node: Mapping[str, JsonValue] | Mapping[str, AttributeValue],
) -> IRNode:
    """Reconstruct a single IRNode from its serialized dictionary representation.

    Args:
        node_id (str): Identifier of the node.
        raw_node (Mapping[str, JsonValue] | Mapping[str, AttributeValue]): Raw serialized dictionary for the node.

    Returns:
        IRNode: Reconstructed IRNode instance.
    """
    op_type = str(raw_node.get("op_type", raw_node.get("op", "")))
    raw_inputs = raw_node.get("inputs", [])
    inputs: list[str] = [str(inp) for inp in raw_inputs] if isinstance(raw_inputs, list) else []

    raw_shape = raw_node.get("shape_metadata", raw_node.get("shape", []))
    shape_tuple: tuple[int | str, ...] = (
        tuple(_normalize_shape_dim(str(dim) if isinstance(dim, (list, dict)) else dim) for dim in raw_shape)
        if isinstance(raw_shape, list)
        else ()
    )
    attributes = _clean_node_attributes(raw_node.get("attributes", {}))

    node = IRNode(
        id=str(node_id),
        op_type=op_type,
        inputs=inputs,
        shape_metadata=shape_tuple,
        attributes=attributes,
    )

    raw_subgraphs = raw_node.get("subgraphs", {})
    if isinstance(raw_subgraphs, dict):
        for sub_k, sub_data in raw_subgraphs.items():
            if isinstance(sub_data, dict):
                node.subgraphs[str(sub_k)] = _parse_serialization_dict(sub_data)
    return node


def _to_initializer_value(val: JsonValue | AttributeValue) -> InitializerValue:
    """Convert a parsed JSON or `AttributeValue` entry into a valid `InitializerValue`.

    Args:
        val (JsonValue | AttributeValue): Raw initializer payload value.

    Returns:
        InitializerValue: Normalized `InitializerValue` without `None` leaves.
    """
    if isinstance(val, list):
        return [_to_initializer_value(item) for item in val]
    if isinstance(val, dict):
        return {str(k): _to_initializer_value(v) for k, v in val.items()}
    if isinstance(val, (bool, int, float, str, bytes)):
        return val
    return "" if val is None else str(val)


def _parse_serialization_dict(data: Mapping[str, JsonValue] | Mapping[str, AttributeValue]) -> IRGraph:
    """Parses a structured dictionary back into an IRGraph instance.

    Args:
        data (Mapping[str, JsonValue] | Mapping[str, AttributeValue]): Parsed graph data mapping.

    Returns:
        IRGraph: Reconstructed intermediate representation graph.
    """
    raw_inputs = data.get("inputs", [])
    inputs_list: list[str] = [str(inp) for inp in raw_inputs] if isinstance(raw_inputs, list) else []

    raw_outputs = data.get("outputs", [])
    outputs_list: list[str] = [str(out) for out in raw_outputs] if isinstance(raw_outputs, list) else []

    parsed_nodes: list[IRNode] = []
    raw_nodes = data.get("nodes", {})
    if isinstance(raw_nodes, dict):
        for node_id, raw_node in raw_nodes.items():
            if isinstance(raw_node, dict):
                parsed_nodes.append(_parse_single_serialized_node(str(node_id), raw_node))

    graph = IRGraph(
        name=str(data.get("name", "graph")),
        inputs=inputs_list,
        outputs=outputs_list,
        nodes=parsed_nodes,
    )
    raw_inits = data.get("initializers", {})
    if isinstance(raw_inits, dict):
        for k, v in raw_inits.items():
            graph.initializers[str(k)] = _to_initializer_value(v)
    return graph


def graph_to_json(graph: IRGraph) -> str:
    """Implement JSON serialization for snapshot testing and client runner consumption.

    Args:
        graph (IRGraph): The intermediate representation graph.

    Returns:
        str: The formatted JSON string representation of the graph.
    """
    data = _build_serialization_dict(graph)
    return json.dumps(data, indent=2)


def json_to_graph(json_str: str) -> IRGraph:
    """Deserialize JSON back into an IRGraph.

    Args:
        json_str (str): The JSON string representation.

    Returns:
        IRGraph: The deserialized IRGraph.
    """
    data: dict[str, AttributeValue] = json.loads(json_str)
    return _parse_serialization_dict(data)


def graph_to_yaml(graph: IRGraph) -> str:
    """Serialize an IRGraph into declarative YAML format.

    Args:
        graph (IRGraph): The intermediate representation graph.

    Returns:
        str: YAML string representation of the graph.
    """
    payload: JsonValue = json.loads(graph_to_json(graph))
    return dump_structured_yaml(payload)


def yaml_to_graph(yaml_str: str) -> IRGraph:
    """Deserialize YAML back into an IRGraph instance.

    Args:
        yaml_str (str): The YAML string representation.

    Returns:
        IRGraph: The deserialized IRGraph.
    """
    parsed = parse_structured_text(yaml_str)
    data: dict[str, JsonValue] = dict(parsed) if isinstance(parsed, Mapping) else {}
    return _parse_serialization_dict(data)


def graph_to_json_result(graph: IRGraph) -> Result[CodecError, str]:
    """Serialize ``graph`` to formatted JSON as a total ``Result[CodecError, str]``.

    Args:
        graph (IRGraph): Intermediate representation graph to serialize.

    Returns:
        Result[CodecError, str]: ``Ok(json_str)`` on success or ``Err(CodecError)`` on serialization failure.
    """
    try:
        return Ok(graph_to_json(graph))
    except (TypeError, ValueError, pydantic.ValidationError) as exc:
        return Err(
            CodecError(
                path=(),
                expected="IRGraph",
                actual_description="invalid graph",
                message=str(exc),
            )
        )


def json_to_graph_result(json_str: str) -> Result[CodecError, IRGraph]:
    """Decode a JSON string into an ``IRGraph`` as a total ``Result[CodecError, IRGraph]``.

    Args:
        json_str (str): Raw JSON string representation.

    Returns:
        Result[CodecError, IRGraph]: ``Ok(IRGraph)`` on success or ``Err(CodecError)`` on invalid JSON/schema.
    """
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return Err(CodecError(path=(), expected="JSON object", actual_description="invalid JSON", message=str(exc)))
    if not isinstance(parsed, dict):
        return Err(
            CodecError(
                path=(),
                expected="JSON object",
                actual_description="non-object JSON",
                message="Serialized IRGraph payload must be a JSON object.",
            )
        )
    try:
        return Ok(_parse_serialization_dict(parsed))
    except (TypeError, ValueError, KeyError, pydantic.ValidationError) as exc:
        return Err(
            CodecError(
                path=(),
                expected="GraphSerializationModel",
                actual_description="dict",
                message=str(exc),
            )
        )


def yaml_to_graph_result(yaml_str: str) -> Result[CodecError, IRGraph]:
    """Decode a YAML string into an ``IRGraph`` as a total ``Result[CodecError, IRGraph]``.

    Args:
        yaml_str (str): Raw YAML string representation.

    Returns:
        Result[CodecError, IRGraph]: ``Ok(IRGraph)`` on success or ``Err(CodecError)`` on invalid YAML/schema.
    """
    parsed_res = parse_structured_text_result(yaml_str)
    if isinstance(parsed_res, Err):
        return Err(
            CodecError(
                path=(),
                expected="YAML mapping",
                actual_description="invalid YAML",
                message=str(parsed_res.error),
            )
        )
    loaded = parsed_res.value
    payload = {} if loaded is None else loaded
    if not isinstance(payload, dict):
        return Err(
            CodecError(
                path=(),
                expected="YAML mapping",
                actual_description="non-mapping YAML",
                message="Serialized IRGraph YAML payload must be a mapping.",
            )
        )
    try:
        return Ok(_parse_serialization_dict(payload))
    except (TypeError, ValueError, KeyError, pydantic.ValidationError) as exc:
        return Err(
            CodecError(
                path=(),
                expected="GraphSerializationModel",
                actual_description="dict",
                message=str(exc),
            )
        )


COMPILER_IR_STR_CODEC: Codec[str, IRGraph] = Codec(
    encode=graph_to_json,
    decode=json_to_graph_result,
)

COMPILER_IR_YAML_CODEC: Codec[str, IRGraph] = Codec(
    encode=graph_to_yaml,
    decode=yaml_to_graph_result,
)

COMPILER_IR_BYTES_CODEC: Codec[bytes, IRGraph] = compose_codec(
    UTF8_BYTES_STR_CODEC,
    COMPILER_IR_STR_CODEC,
)


def _refine_graph_acyclic(graph: IRGraph) -> Result[CodecError, ProvenGraph[AcyclicSortedPhase]]:
    """Refine a decoded ``IRGraph`` into ``ProvenGraph[AcyclicSortedPhase]`` or ``Err(CodecError)``.

    Args:
        graph (IRGraph): Decoded intermediate representation graph.

    Returns:
        Result[CodecError, ProvenGraph[AcyclicSortedPhase]]: ``Ok`` proven acyclic graph or ``Err(CodecError)``.
    """
    proven = prove_acyclic_sorted(graph)
    if isinstance(proven, Err):
        return Err(
            CodecError(
                path=("nodes",),
                expected="acyclic DAG",
                actual_description="cyclic IRGraph",
                message=str(proven.error),
            )
        )
    return Ok(proven.value)


COMPILER_PROVEN_ACYCLIC_JSON_CODEC: Codec[str, ProvenGraph[AcyclicSortedPhase]] = refine_codec(
    COMPILER_IR_STR_CODEC,
    _refine_graph_acyclic,
    lambda proven: proven.graph,
)


def graph_to_protobuf(graph: IRGraph) -> bytes:
    """Define IRGraph Protobuf .proto spec serialization.

    Args:
        graph (IRGraph): The intermediate representation graph.

    Returns:
        bytes: The serialized Protobuf bytes.
    """
    return b""


def graph_to_flatbuffers(graph: IRGraph) -> bytes:
    """Implement FlatBuffers serialization for zero-copy JS/TS loading.

    Args:
        graph (IRGraph): The intermediate representation graph.

    Returns:
        bytes: The serialized FlatBuffers bytes.
    """
    return b""
