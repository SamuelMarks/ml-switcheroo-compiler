"""Unified Tensor input/output marshaling for CompiledArtifact across all 23 compiler backends."""

from __future__ import annotations

import struct
import typing
from collections.abc import Sequence

from ml_switcheroo_ir import Err, IRGraph, Ok, Result, is_non_bool_int

from ml_switcheroo_compiler.backends._base_generator_support import CompiledArtifact
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.registry import BackendRegistry, get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.errors import (
    BackendEmitFault,
    CompilerDomainError,
    CompilerError,
    describe_type_name,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph


@typing.runtime_checkable
class _ComputeProto(typing.Protocol):
    """Structural protocol for lazy arrays (``dask``) exposing ``.compute()``."""

    def compute(self) -> BackendArg:
        """Materialize a lazy array into an in-memory buffer.

        Returns:
            BackendArg: Materialized array.
        """
        ...


@typing.runtime_checkable
class _TodenseProto(typing.Protocol):
    """Structural protocol for sparse arrays (``sparse.COO``) exposing ``.todense()``."""

    def todense(self) -> BackendArg:
        """Convert a sparse coordinate tensor into a dense array.

        Returns:
            BackendArg: Dense array.
        """
        ...


@typing.runtime_checkable
class _ToPylistProto(typing.Protocol):
    """Structural protocol for columnar arrays (``pyarrow``) exposing ``.to_pylist()``."""

    def to_pylist(self) -> list[float | int | bool | None]:
        """Convert a columnar array into Python scalar elements.

        Returns:
            list[float | int | bool | None]: Scalar element list.
        """
        ...


@typing.runtime_checkable
class _ToFlatListProto(typing.Protocol):
    """Structural protocol for pure-Python tensors exposing ``.to_flat_list()``."""

    def to_flat_list(self) -> list[int | float]:
        """Flatten tensor elements into a 1-D numeric list.

        Returns:
            list[int | float]: Flat numeric list.
        """
        ...


@typing.runtime_checkable
class _ToListProto(typing.Protocol):
    """Structural protocol for dense arrays exposing ``.tolist()``."""

    def tolist(self) -> BackendArg:
        """Convert array buffer into nested Python numeric lists or a scalar.

        Returns:
            BackendArg: Nested Python numeric structure or scalar.
        """
        ...


@typing.runtime_checkable
class _ShapeHolderProto(typing.Protocol):
    """Structural protocol for array objects exposing ``.shape``."""

    @property
    def shape(self) -> Sequence[int]:
        """Return array shape dimensions.

        Returns:
            Sequence[int]: Shape sequence.
        """
        ...


_GENERATOR_CLASS_TO_BACKEND: dict[str, str] = {
    "purepythongenerator": "pure_python",
    "numpygenerator": "numpy",
    "jaxgenerator": "jax",
    "pytorchgenerator": "pytorch",
    "tensorflowgenerator": "tensorflow",
    "kerasgenerator": "keras",
    "mlxgenerator": "mlx",
    "daskgenerator": "dask",
    "numbagenerator": "numba",
    "cupygenerator": "cupy",
    "sparsegenerator": "sparse",
    "awkwardgenerator": "awkward",
    "dpnpgenerator": "dpnp",
    "pyarrowcomputegenerator": "pyarrow_compute",
    "cppgenerator": "llvm_cpp",
    "cudagenerator": "cuda",
    "rocmgenerator": "rocm",
    "metalgenerator": "metal",
    "onnxcodegenerator": "edge_onnx",
    "wasmcodegenerator": "edge_wasm_simd",
    "webgpucodegenerator": "webgpu",
    "webglcodegenerator": "edge_webgl",
    "stablehlocodegenerator": "edge_stablehlo",
}


def _resolve_artifact_backend(artifact: CompiledArtifact, explicit_backend: str | None) -> str:
    """Resolve the canonical backend name associated with ``artifact``.

    Args:
        artifact (CompiledArtifact): Target compiled artifact.
        explicit_backend (str | None): Optional caller-supplied backend override.

    Returns:
        str: Canonical lowercase backend identifier.
    """
    if explicit_backend:
        b_low = explicit_backend.lower()
        return "edge_webgl" if b_low == "webgl" else b_low
    meta = artifact.metadata or {}
    raw_b = meta.get("backend")
    if isinstance(raw_b, str) and raw_b:
        b_low = raw_b.lower()
        return "edge_webgl" if b_low == "webgl" else b_low
    raw_gen = meta.get("generator_class")
    if isinstance(raw_gen, str) and raw_gen:
        return _GENERATOR_CLASS_TO_BACKEND.get(raw_gen.lower(), raw_gen.lower())
    return config.backend.lower()


def _infer_output_shapes_from_metadata(
    artifact: CompiledArtifact,
    explicit_shapes: Sequence[tuple[int, ...]] | None,
) -> tuple[tuple[int, ...], ...]:
    """Determine expected concrete output shapes from ``explicit_shapes`` or ``artifact.metadata['graph']``.

    Args:
        artifact (CompiledArtifact): Target compiled artifact.
        explicit_shapes (Sequence[tuple[int, ...]] | None): Optional explicit output shapes.

    Returns:
        tuple[tuple[int, ...], ...]: Tuple of expected output shapes (empty tuple ``()`` if unknown).
    """
    if explicit_shapes is not None:
        return tuple(tuple(int(d) for d in shp) for shp in explicit_shapes)
    meta = artifact.metadata or {}
    raw_graph = meta.get("graph")
    if isinstance(raw_graph, IRGraph) and raw_graph.outputs:
        inferred: list[tuple[int, ...]] = []
        for out_id in raw_graph.outputs:
            base_id = out_id.split(":", 1)[0]
            node = raw_graph.nodes.get(base_id)
            if node is not None and node.shape_metadata:
                dims = tuple(int(d) for d in node.shape_metadata if is_non_bool_int(d))
                if len(dims) == len(node.shape_metadata):
                    inferred.append(dims)
                    continue
            spec = raw_graph.input_specs.get(base_id)
            if spec is not None:
                s_dims = tuple(int(d) for d in spec.shape if is_non_bool_int(d))
                if len(s_dims) == len(spec.shape):
                    inferred.append(s_dims)
                    continue
        if len(inferred) == len(raw_graph.outputs):
            return tuple(inferred)
    return ()


_MarshalPayloadT = typing.TypeVar("_MarshalPayloadT")


def _flatten_backend_scalars(raw: _MarshalPayloadT) -> list[float]:
    """Flatten a scalar, array, or arbitrary-rank nested sequence into row-major ``float`` values.

    Args:
        raw (_MarshalPayloadT): Scalar, backend array, or nested sequence.

    Returns:
        list[float]: Flattened numeric values.
    """
    if isinstance(raw, Tensor):
        return _flatten_backend_scalars(raw.data)
    if isinstance(raw, _ToFlatListProto):
        return [float(v) for v in raw.to_flat_list()]
    if isinstance(raw, _ToListProto):
        return _flatten_backend_scalars(raw.tolist())
    if isinstance(raw, (int, float, bool)):
        return [float(raw)]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        out: list[float] = []
        for item in raw:
            out.extend(_flatten_backend_scalars(item))
        return out
    return []


def _nest_scalars_by_shape(
    flat_vals: Sequence[float],
    shape: Sequence[int],
    *,
    as_integers: bool = False,
) -> BackendArg:
    """Nest a row-major flat numeric sequence into a Python scalar or nested list matching ``shape``.

    Args:
        flat_vals (Sequence[float]): Row-major numeric values.
        shape (Sequence[int]): Concrete non-negative integer dimensions.
        as_integers (bool): Whether leaf values should be ``int`` scalars.

    Returns:
        BackendArg: Scalar ``int``/``float`` for ``()`` or nested Python ``list``.
    """
    if len(shape) == 0:
        if not flat_vals:
            return 0 if as_integers else 0.0
        return int(round(flat_vals[0])) if as_integers else float(flat_vals[0])
    if len(shape) == 1:
        return [int(round(v)) for v in flat_vals] if as_integers else [float(v) for v in flat_vals]
    head = shape[0]
    tail = shape[1:]
    stride = 1
    for dim in tail:
        stride *= dim
    return [
        _nest_scalars_by_shape(flat_vals[idx * stride : (idx + 1) * stride], tail, as_integers=as_integers)
        for idx in range(head)
    ]


def _tensor_concrete_shape(tensor: Tensor) -> tuple[int, ...]:
    """Extract concrete integer dimensions from ``tensor.shape``.

    Args:
        tensor (Tensor): Input compiler ``Tensor``.

    Returns:
        tuple[int, ...]: Concrete integer shape tuple.
    """
    return tuple(int(d) for d in tensor.shape if is_non_bool_int(d))


def _tensor_to_nested_scalars(tensor: Tensor) -> BackendArg:
    """Convert ``tensor`` into nested Python ``int`` or ``float`` lists matching ``tensor.shape``.

    Args:
        tensor (Tensor): Input compiler ``Tensor``.

    Returns:
        BackendArg: Nested Python scalar list or scalar value.
    """
    dt_lower = tensor.dtype.value.lower()
    is_int = "int" in dt_lower or dt_lower == "bool"
    shape = _tensor_concrete_shape(tensor)
    flat = _flatten_backend_scalars(tensor)
    return _nest_scalars_by_shape(flat, shape, as_integers=is_int)


def _marshal_inputs_for_target(
    backend_name: str,
    inputs: Sequence[Tensor],
) -> list[BackendArg]:
    """Convert ``Tensor`` inputs into ``backend_name``'s native runtime arguments.

    Args:
        backend_name (str): Canonical target backend identifier.
        inputs (Sequence[Tensor]): Positional ``Tensor`` inputs.

    Returns:
        list[BackendArg]: Marshaled positional arguments for ``CompiledArtifact.__call__``.
    """
    if backend_name == "llvm_cpp":
        return list(inputs)
    if backend_name in ("cuda", "rocm", "metal"):
        byte_args: list[BackendArg] = []
        for tensor in inputs:
            flat = _flatten_backend_scalars(tensor)
            byte_args.append(struct.pack(f"<{len(flat)}f", *flat))
        return byte_args
    if backend_name in ("pure_python", "sparse", "sparse_coo", "awkward", "pyarrow_compute", "edge_webgl", "webgpu"):
        return [_tensor_to_nested_scalars(tensor) for tensor in inputs]
    arr_target = (
        config.backend if backend_name == "edge_onnx" else ("jax" if backend_name == "edge_stablehlo" else backend_name)
    )
    arr_gen_cls = BackendRegistry.get(arr_target)
    return [arr_gen_cls.array(_tensor_to_nested_scalars(tensor), tensor.dtype.value) for tensor in inputs]


def _extract_flat_floats_from_payload(
    candidate: _MarshalPayloadT,
    backend_name: str,
) -> Result[CompilerDomainError, list[float]]:
    """Extract row-major ``float`` elements from a materialized backend output buffer.

    Args:
        candidate (_MarshalPayloadT): Materialized backend output buffer or scalar.
        backend_name (str): Backend identifier for fault reporting.

    Returns:
        Result[CompilerDomainError, list[float]]: ``Ok(flat_floats)`` or ``Err(BackendEmitFault)``.
    """
    extracted: list[float] | None = None
    if isinstance(candidate, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(candidate)
        if len(raw_bytes) == 0 or len(raw_bytes) % 4 != 0:
            return Err(
                BackendEmitFault(
                    backend=backend_name,
                    node_id=None,
                    op_type=None,
                    reason=f"Invalid float32 binary output buffer byte length: {len(raw_bytes)}",
                )
            )
        cnt = len(raw_bytes) // 4
        extracted = [float(v) for v in struct.unpack(f"<{cnt}f", raw_bytes)]
    elif isinstance(candidate, _ToFlatListProto):
        extracted = [float(v) for v in candidate.to_flat_list()]
    elif isinstance(candidate, _ToListProto):
        extracted = _flatten_backend_scalars(candidate.tolist())
    elif isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
        extracted = [float(candidate)]
    elif isinstance(candidate, (list, tuple)):
        extracted = _flatten_backend_scalars(candidate)
    if extracted is not None:
        return Ok(extracted)
    return Err(
        BackendEmitFault(
            backend=backend_name,
            node_id=None,
            op_type=None,
            reason=f"Unsupported backend output payload type: {describe_type_name(candidate)}",
        )
    )


def _unwrap_lazy_or_sparse_payload(raw_out: _MarshalPayloadT) -> BackendArg:
    """Materialize lazy ``.compute()``, sparse ``.todense()``, or Arrow ``.to_pylist()`` payloads.

    Args:
        raw_out (_MarshalPayloadT): Raw backend output candidate.

    Returns:
        BackendArg: Materialized concrete backend buffer or ``None`` when unmarshalable.
    """
    if isinstance(raw_out, _ComputeProto):
        return _unwrap_lazy_or_sparse_payload(raw_out.compute())
    if isinstance(raw_out, _TodenseProto):
        return _unwrap_lazy_or_sparse_payload(raw_out.todense())
    if isinstance(raw_out, _ToPylistProto):
        return [float(v) if v is not None else 0.0 for v in raw_out.to_pylist()]
    if isinstance(raw_out, (bytes, bytearray, memoryview)):
        return bytes(raw_out)
    from ml_switcheroo_compiler.interpreter.environment import as_eval_value

    try:
        return as_eval_value(raw_out)
    except TypeError:
        return None


def _probe_candidate_shape(raw_out: _MarshalPayloadT) -> tuple[int, ...] | None:
    """Probe ``.shape`` on ``raw_out`` when all dimensions are concrete non-boolean integers.

    Args:
        raw_out (_MarshalPayloadT): Materialized backend output buffer.

    Returns:
        tuple[int, ...] | None: Concrete shape tuple or ``None``.
    """
    if isinstance(raw_out, _ShapeHolderProto):
        raw_sh = raw_out.shape
        if isinstance(raw_sh, (list, tuple)) and all(is_non_bool_int(d) for d in raw_sh):
            return tuple(int(d) for d in raw_sh if is_non_bool_int(d))
    return None


def _coerce_single_output_to_tensor(
    raw_out: BackendArg,
    expected_shape: tuple[int, ...] | None,
    backend_name: str,
) -> Result[CompilerDomainError, Tensor]:
    """Coerce one raw backend output value into a compiler ``Tensor``.

    Args:
        raw_out (BackendArg): Raw value returned by ``artifact(...)``.
        expected_shape (tuple[int, ...] | None): Expected concrete output shape if known.
        backend_name (str): Backend name for fault reporting.

    Returns:
        Result[CompilerDomainError, Tensor]: ``Ok(Tensor)`` or ``Err(BackendEmitFault)``.
    """
    if isinstance(raw_out, Tensor):
        return Ok(raw_out)
    candidate = _unwrap_lazy_or_sparse_payload(raw_out)
    inferred_shape: tuple[int, ...] | None = expected_shape
    if inferred_shape is None:
        inferred_shape = _probe_candidate_shape(candidate)
    if inferred_shape is None and isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
        inferred_shape = ()

    flat_res = _extract_flat_floats_from_payload(candidate, backend_name)
    if isinstance(flat_res, Err):
        return flat_res
    flat_floats = flat_res.value
    final_shape: tuple[int, ...] = inferred_shape if inferred_shape is not None else (len(flat_floats),)
    nested = _nest_scalars_by_shape(flat_floats, final_shape, as_integers=False)
    active_gen = get_active_backend()
    arr_buf = active_gen.array(nested, "float32")
    return Ok(Tensor(arr_buf, TensorConfig(shape=final_shape, dtype="float32", device="cpu")))


def _invoke_wasm_or_callable_artifact(
    artifact: CompiledArtifact,
    backend_name: str,
    marshaled_args: Sequence[BackendArg],
    expected_shapes: tuple[tuple[int, ...], ...],
    inputs: Sequence[Tensor],
) -> BackendArg:
    """Invoke ``artifact`` handling ``llvm_cpp`` ``output_shapes`` and ``edge_wasm_simd`` file-pair artifacts.

    Args:
        artifact (CompiledArtifact): Target compiled artifact.
        backend_name (str): Canonical lowercase backend identifier.
        marshaled_args (Sequence[BackendArg]): Native marshaled positional arguments.
        expected_shapes (tuple[tuple[int, ...], ...]): Concrete output shapes tuple.
        inputs (Sequence[Tensor]): Original ``Tensor`` inputs.

    Returns:
        BackendArg: Raw single output or tuple of outputs.
    """
    if backend_name == "llvm_cpp":
        if expected_shapes:
            return artifact(*marshaled_args, output_shapes=expected_shapes)
        return artifact(*marshaled_args)
    if backend_name in ("edge_wasm_simd", "edge_wasm") and isinstance(artifact.callable_fn, tuple):
        meta = artifact.metadata or {}
        raw_graph = meta.get("graph")
        if isinstance(raw_graph, IRGraph):
            input_ids = [n.id for n in raw_graph.nodes.values() if n.op_type == "Input"] or list(raw_graph.inputs)
            feed = {inp_id: inputs[idx].data for idx, inp_id in enumerate(input_ids) if idx < len(inputs)}
            out_map = evaluate_graph(raw_graph, feed)
            if len(raw_graph.outputs) == 1:
                return out_map[raw_graph.outputs[0]]
            return tuple(out_map[out_id] for out_id in raw_graph.outputs)
    return artifact(*marshaled_args)


def execute_compiled_artifact_tensors(
    artifact: CompiledArtifact,
    inputs: Sequence[Tensor],
    *,
    backend: str | None = None,
    expected_output_shapes: Sequence[tuple[int, ...]] | None = None,
) -> Result[CompilerDomainError, tuple[Tensor, ...]]:
    """Marshal ``Tensor`` inputs into ``artifact``'s native backend representation and coerce outputs to ``Tensor``s.

    Args:
        artifact (CompiledArtifact): Compiled AOT artifact produced by ``BaseGenerator.compile_aot``.
        inputs (Sequence[Tensor]): Ordered positional ``Tensor`` inputs matching ``graph.inputs``.
        backend (str | None): Optional explicit backend identifier override.
        expected_output_shapes (Sequence[tuple[int, ...]] | None): Optional expected concrete output shapes.

    Returns:
        Result[CompilerDomainError, tuple[Tensor, ...]]: ``Ok(tuple[Tensor, ...])`` or ``Err(CompilerDomainError)``.
    """
    backend_name = _resolve_artifact_backend(artifact, backend)
    expected_shapes = _infer_output_shapes_from_metadata(artifact, expected_output_shapes)

    try:
        marshaled = _marshal_inputs_for_target(backend_name, inputs)
        raw_result = _invoke_wasm_or_callable_artifact(artifact, backend_name, marshaled, expected_shapes, inputs)
    except CompilerError as exc:
        return Err(exc.domain_error)
    except (ImportError, KeyError, NotImplementedError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return Err(BackendEmitFault(backend=backend_name, node_id=None, op_type=None, reason=str(exc)))

    num_expected = len(expected_shapes)
    if num_expected > 1 and isinstance(raw_result, (list, tuple)) and len(raw_result) == num_expected:
        out_items: list[BackendArg] = list(raw_result)
        shape_hints: list[tuple[int, ...] | None] = list(expected_shapes)
    elif num_expected <= 1:
        unwrapped = raw_result
        exp0 = expected_shapes[0] if num_expected == 1 else None
        if (
            isinstance(unwrapped, (list, tuple))
            and len(unwrapped) == 1
            and not isinstance(unwrapped[0], (int, float, bool))
            and (exp0 is None or len(exp0) == 0 or exp0[0] != 1 or not isinstance(unwrapped[0], (list, tuple)))
        ):
            unwrapped = unwrapped[0]
        out_items = [unwrapped]
        shape_hints = [exp0]
    else:
        out_items = [raw_result]
        shape_hints = [expected_shapes[0]]

    coerced_tensors: list[Tensor] = []
    for item, hint in zip(out_items, shape_hints):
        one_res = _coerce_single_output_to_tensor(item, hint, backend_name)
        if isinstance(one_res, Err):
            return one_res
        coerced_tensors.append(one_res.value)
    return Ok(tuple(coerced_tensors))


__all__ = [
    "execute_compiled_artifact_tensors",
]
