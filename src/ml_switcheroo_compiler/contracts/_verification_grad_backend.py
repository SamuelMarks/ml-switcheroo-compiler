"""MSE loss appending, reverse-mode grad_proven + FD gradcheck, and 23-backend AOT verification."""

from __future__ import annotations

from collections.abc import Sequence

from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Err, FullyVerifiedPhase, LogicalNode, Ok, ProvenGraph, Result, TensorSpec

from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    lower_graph_for_backend,
    normalize_graph_input_nodes,
    sanitize_graph_node_identifiers,
)
from ml_switcheroo_compiler.backends.edge.artifact_validation import (
    EdgeArtifactValidationReport,
    validate_edge_artifact,
)
from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.contracts._verification_equivalence import (
    are_tensor_values_finite,
    build_float_tensor,
    check_tensor_equivalence,
    coerce_interpreter_value_to_tensor,
    extract_tensor_concrete_shape,
    extract_tensor_floats,
)
from ml_switcheroo_compiler.contracts._verification_models import (
    EQUIVALENCE_VERDICT_MONOID,
    BackendVerificationReport,
    EquivalenceVerdict,
    GradVerificationReport,
    VerifiedGraphBundle,
)
from ml_switcheroo_compiler.contracts._verification_pipeline import (
    _evaluate_proven_primary_output,
    upgrade_logical_graph_to_fully_verified,
)
from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.core.errors import (
    BackendNotSupportedError,
    CompilationError,
    CompilerDomainError,
    CompilerError,
    VerificationError,
    VerificationFailureKind,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.ir.core import unstash_attribute_subgraphs
from ml_switcheroo_compiler.transforms.autodiff import grad_proven

_EDGE_VALIDATED_BACKENDS: frozenset[str] = frozenset(
    {
        "edge_onnx",
        "onnx",
        "edge_stablehlo",
        "stablehlo",
        "edge_wasm_simd",
        "edge_wasm",
        "wasm",
        "webgpu",
        "edge_wgsl",
        "edge_webgl",
        "webgl",
    }
)


def append_mse_loss_to_proven_graph(
    bundle: VerifiedGraphBundle,
    target: Tensor,
) -> Result[CompilerDomainError, VerifiedGraphBundle]:
    """Append grounded ONNX ``Sub -> Mul -> ReduceSum -> Mul(1/N)`` scalar MSE loss nodes onto ``bundle``.

    Args:
        bundle (VerifiedGraphBundle): Certified forward ``VerifiedGraphBundle``.
        target (Tensor): Target ``Tensor`` matching the primary forward output shape.

    Returns:
        Result[CompilerDomainError, VerifiedGraphBundle]: Scalar-loss ``VerifiedGraphBundle`` or ``Err``.
    """
    pred_shape = extract_tensor_concrete_shape(bundle.aot_interpreted_output)
    target_shape = extract_tensor_concrete_shape(target)
    if pred_shape != target_shape:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SHAPE_RANK_MISMATCH,
                workload=bundle.workload,
                dialect_or_backend=bundle.dialect,
                reason=f"MSE target shape {target_shape} != forward output shape {pred_shape}.",
            )
        )
    elem_count = 1
    for dim in pred_shape:
        elem_count *= dim
    inv_n = 1.0 / float(max(elem_count, 1))

    loss_graph = bundle.proven_graph.thaw()
    pred_out_id = loss_graph.outputs[0]
    target_id = "target_0"
    if target_id not in loss_graph.inputs:
        loss_graph.inputs.append(target_id)
    loss_graph.input_specs[target_id] = TensorSpec(shape=pred_shape, dtype=IRDType(target.dtype.value))

    sfx = f"_{len(loss_graph.nodes)}" if "mse_diff_node" in loss_graph.nodes else ""
    diff_id = f"mse_diff_node{sfx}"
    sq_id = f"mse_sq_node{sfx}"
    inv_id = f"mse_inv_count{sfx}"
    sum_id = f"mse_sum_node{sfx}"
    loss_id = f"mse_loss_scalar{sfx}"

    loss_graph.nodes[diff_id] = LogicalNode(
        id=diff_id,
        op_type="Sub",
        domain="ai.onnx",
        inputs=[pred_out_id, target_id],
        outputs=[diff_id],
        attributes={},
        shape_metadata=pred_shape,
    )
    loss_graph.nodes[sq_id] = LogicalNode(
        id=sq_id,
        op_type="Mul",
        domain="ai.onnx",
        inputs=[diff_id, diff_id],
        outputs=[sq_id],
        attributes={},
        shape_metadata=pred_shape,
    )
    loss_graph.nodes[inv_id] = LogicalNode(
        id=inv_id,
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=[inv_id],
        attributes={"value": inv_n},
        shape_metadata=(),
    )
    loss_graph.nodes[sum_id] = LogicalNode(
        id=sum_id,
        op_type="ReduceSum",
        domain="ai.onnx",
        inputs=[sq_id],
        outputs=[sum_id],
        attributes={"keepdims": 0},
        shape_metadata=(),
    )
    loss_graph.nodes[loss_id] = LogicalNode(
        id=loss_id,
        op_type="Mul",
        domain="ai.onnx",
        inputs=[sum_id, inv_id],
        outputs=[loss_id],
        attributes={},
        shape_metadata=(),
    )
    loss_graph.outputs = [loss_id]

    proven_loss = upgrade_logical_graph_to_fully_verified(
        loss_graph,
        workload=f"{bundle.workload}_mse",
        dialect=bundle.dialect,
    )
    if isinstance(proven_loss, Err):
        return proven_loss
    loss_inputs = {**bundle.bound_inputs, target_id: target}
    loss_val = _evaluate_proven_primary_output(
        proven_loss.value,
        loss_inputs,
        (),
        workload=bundle.workload,
        dialect=bundle.dialect,
    )
    if isinstance(loss_val, Err):
        return loss_val
    hist = {**bundle.canonical_op_histogram}
    for added_op in ("Sub", "Mul", "Constant", "ReduceSum", "Mul"):
        hist[added_op] = hist.get(added_op, 0) + 1
    return Ok(
        VerifiedGraphBundle(
            workload=bundle.workload,
            dialect=bundle.dialect,
            spatial_layout=bundle.spatial_layout,
            proven_graph=proven_loss.value,
            bound_inputs=loss_inputs,
            trainable_param_ids=bundle.trainable_param_ids,
            eager_reference_output=loss_val.value,
            aot_interpreted_output=loss_val.value,
            canonical_op_histogram=hist,
            parity_verdict=bundle.parity_verdict,
        )
    )


def _prepare_scalar_objective_bundle(
    bundle: VerifiedGraphBundle,
    target: Tensor | None,
) -> Result[CompilerDomainError, VerifiedGraphBundle]:
    """Ensure ``bundle`` exposes a 0-D scalar objective for ``grad_proven`` and central FD gradcheck.

    Args:
        bundle (VerifiedGraphBundle): Forward or loss ``VerifiedGraphBundle``.
        target (Tensor | None): Optional MSE target tensor.

    Returns:
        Result[CompilerDomainError, VerifiedGraphBundle]: Scalar-output ``VerifiedGraphBundle`` or ``Err``.
    """
    if target is not None:
        return append_mse_loss_to_proven_graph(bundle, target)
    out_shape = extract_tensor_concrete_shape(bundle.aot_interpreted_output)
    if len(out_shape) == 0:
        return Ok(bundle)
    zero_vals = [0.0] * max(1, len(extract_tensor_floats(bundle.aot_interpreted_output)))
    zero_target = build_float_tensor(zero_vals, out_shape, dtype=bundle.aot_interpreted_output.dtype.value)
    return append_mse_loss_to_proven_graph(bundle, zero_target)


def _compute_central_fd_gradient(
    scalar_bundle: VerifiedGraphBundle,
    wrt_id: str,
    eps: float,
) -> Result[CompilerDomainError, Tensor]:
    """Compute central finite-difference gradient ``(L(p + eps) - L(p - eps)) / (2 * eps)`` for ``wrt_id``.

    Args:
        scalar_bundle (VerifiedGraphBundle): Scalar-loss ``VerifiedGraphBundle``.
        wrt_id (str): Parameter input ID to perturb.
        eps (float): Positive perturbation step size.

    Returns:
        Result[CompilerDomainError, Tensor]: Numerical gradient ``Tensor`` or ``Err``.
    """
    base_param = scalar_bundle.bound_inputs[wrt_id]
    param_shape = extract_tensor_concrete_shape(base_param)
    base_vals = list(extract_tensor_floats(base_param))
    fd_grads: list[float] = []
    loss_out_id = scalar_bundle.proven_graph.graph.outputs[0]

    with EagerExecutionScope(True):
        for idx, orig in enumerate(base_vals):
            plus_vals = list(base_vals)
            plus_vals[idx] = orig + eps
            minus_vals = list(base_vals)
            minus_vals[idx] = orig - eps
            p_plus = build_float_tensor(plus_vals, param_shape, dtype=base_param.dtype.value)
            p_minus = build_float_tensor(minus_vals, param_shape, dtype=base_param.dtype.value)
            out_plus = coerce_interpreter_value_to_tensor(
                evaluate_graph(scalar_bundle.proven_graph, {**scalar_bundle.bound_inputs, wrt_id: p_plus})[loss_out_id],
                (),
                workload=scalar_bundle.workload,
                target=scalar_bundle.dialect,
            )
            if isinstance(out_plus, Err):
                return out_plus
            out_minus = coerce_interpreter_value_to_tensor(
                evaluate_graph(scalar_bundle.proven_graph, {**scalar_bundle.bound_inputs, wrt_id: p_minus})[
                    loss_out_id
                ],
                (),
                workload=scalar_bundle.workload,
                target=scalar_bundle.dialect,
            )
            if isinstance(out_minus, Err):
                return out_minus
            val_p = extract_tensor_floats(out_plus.value)[0]
            val_m = extract_tensor_floats(out_minus.value)[0]
            fd_grads.append((val_p - val_m) / (2.0 * eps))
    return Ok(build_float_tensor(fd_grads, param_shape, dtype=base_param.dtype.value))


def verify_grad_graph(
    bundle: VerifiedGraphBundle,
    *,
    wrt: Sequence[str] | None = None,
    target: Tensor | None = None,
    eps: float = 1e-3,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> Result[CompilerDomainError, GradVerificationReport]:
    """Differentiate ``bundle`` via ``grad_proven``, prove backward grounding, and run central FD gradcheck.

    Args:
        bundle (VerifiedGraphBundle): Certified forward or loss ``VerifiedGraphBundle``.
        wrt (Sequence[str] | None): Parameter IDs to differentiate (defaults to ``bundle.trainable_param_ids``).
        target (Tensor | None): Optional target ``Tensor`` for MSE scalar loss wrapping.
        eps (float): Central finite-difference perturbation epsilon.
        rtol (float): Relative tolerance between analytic and numerical gradients.
        atol (float): Absolute tolerance between analytic and numerical gradients.

    Returns:
        Result[CompilerDomainError, GradVerificationReport]: Certified gradient report or ``Err``.
    """
    scalar_res = _prepare_scalar_objective_bundle(bundle, target)
    if isinstance(scalar_res, Err):
        return scalar_res
    scalar_bundle = scalar_res.value

    resolved_wrt = (
        tuple(wrt)
        if wrt is not None
        else (
            scalar_bundle.trainable_param_ids
            if scalar_bundle.trainable_param_ids
            else tuple(scalar_bundle.proven_graph.graph.inputs[:1])
        )
    )
    if not resolved_wrt:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.SEMANTIC_CONTRACT_VIOLATION,
                workload=bundle.workload,
                dialect_or_backend=bundle.dialect,
                reason="verify_grad_graph requires at least one 'wrt' input identifier.",
            )
        )

    loss_id = scalar_bundle.proven_graph.graph.outputs[0]
    grad_res = grad_proven(scalar_bundle.proven_graph.thaw(), list(resolved_wrt), loss_id)
    if isinstance(grad_res, Err):
        return grad_res

    unstashed = unstash_attribute_subgraphs(grad_res.value.thaw())
    verified_bwd = upgrade_logical_graph_to_fully_verified(
        unstashed,
        workload=f"{bundle.workload}_grad",
        dialect=bundle.dialect,
    )
    if isinstance(verified_bwd, Err):
        return verified_bwd
    return _compare_analytic_and_fd_grads(
        scalar_bundle,
        verified_bwd.value,
        resolved_wrt,
        eps=eps,
        rtol=rtol,
        atol=atol,
    )


def _compare_single_wrt_grad(
    scalar_bundle: VerifiedGraphBundle,
    raw_grad_val: Tensor,
    wrt_id: str,
    eps: float,
    rtol: float,
    atol: float,
) -> Result[CompilerDomainError, tuple[Tensor, Tensor, EquivalenceVerdict]]:
    """Verify finiteness and central finite-difference parity for one ``wrt_id`` parameter gradient.

    Args:
        scalar_bundle (VerifiedGraphBundle): Scalar-loss ``VerifiedGraphBundle``.
        raw_grad_val (Tensor): Coerced analytic gradient ``Tensor``.
        wrt_id (str): Parameter identifier.
        eps (float): Perturbation epsilon.
        rtol (float): Relative tolerance.
        atol (float): Absolute tolerance.

    Returns:
        Result[CompilerDomainError, tuple[Tensor, Tensor, EquivalenceVerdict]]:
            ``Ok((analytic, numerical, verdict))`` or ``Err``.
    """
    if not are_tensor_values_finite(raw_grad_val):
        return Err(
            VerificationError(
                kind=VerificationFailureKind.EAGER_NON_FINITE,
                workload=scalar_bundle.workload,
                dialect_or_backend=scalar_bundle.dialect,
                reason=f"Analytic gradient for {wrt_id!r} contained NaN or Inf.",
            )
        )
    fd_res = _compute_central_fd_gradient(scalar_bundle, wrt_id, eps)
    if isinstance(fd_res, Err):
        return fd_res
    eq_res = check_tensor_equivalence(
        raw_grad_val,
        fd_res.value,
        rtol=rtol,
        atol=atol,
        failure_kind=VerificationFailureKind.GRADIENT_FD_MISMATCH,
        workload=scalar_bundle.workload,
        target=f"{scalar_bundle.dialect}.{wrt_id}",
    )
    if isinstance(eq_res, Err):
        return eq_res
    return Ok((raw_grad_val, fd_res.value, eq_res.value))


def _compare_analytic_and_fd_grads(
    scalar_bundle: VerifiedGraphBundle,
    verified_bwd: ProvenGraph[FullyVerifiedPhase],
    resolved_wrt: tuple[str, ...],
    *,
    eps: float,
    rtol: float,
    atol: float,
) -> Result[CompilerDomainError, GradVerificationReport]:
    """Evaluate ``verified_bwd`` analytic gradients and compare against central finite differences.

    Args:
        scalar_bundle (VerifiedGraphBundle): Scalar-loss ``VerifiedGraphBundle``.
        verified_bwd (ProvenGraph[FullyVerifiedPhase]): Certified reverse-mode backward graph.
        resolved_wrt (tuple[str, ...]): Differentiated parameter IDs matching ``verified_bwd.graph.outputs``.
        eps (float): Perturbation epsilon for central finite differences.
        rtol (float): Relative tolerance.
        atol (float): Absolute tolerance.

    Returns:
        Result[CompilerDomainError, GradVerificationReport]: Certified gradient report or ``Err``.
    """
    try:
        with EagerExecutionScope(True):
            raw_grad_map = evaluate_graph(verified_bwd, scalar_bundle.bound_inputs)
    except CompilerError as exc:
        return Err(exc.domain_error)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.INTERPRETER_MISMATCH,
                workload=scalar_bundle.workload,
                dialect_or_backend=scalar_bundle.dialect,
                reason=f"Backward evaluate_graph failed: {exc}",
            )
        )

    analytic_map: dict[str, Tensor] = {}
    numerical_map: dict[str, Tensor] = {}
    verdicts: list[EquivalenceVerdict] = []
    for wrt_id, out_id in zip(resolved_wrt, verified_bwd.graph.outputs):
        p_shape = extract_tensor_concrete_shape(scalar_bundle.bound_inputs[wrt_id])
        ana_res = coerce_interpreter_value_to_tensor(
            raw_grad_map[out_id],
            p_shape,
            workload=scalar_bundle.workload,
            target=scalar_bundle.dialect,
        )
        if isinstance(ana_res, Err):
            return ana_res
        one_cmp = _compare_single_wrt_grad(scalar_bundle, ana_res.value, wrt_id, eps, rtol, atol)
        if isinstance(one_cmp, Err):
            return one_cmp
        analytic_map[wrt_id] = one_cmp.value[0]
        numerical_map[wrt_id] = one_cmp.value[1]
        verdicts.append(one_cmp.value[2])

    return Ok(
        GradVerificationReport(
            workload=scalar_bundle.workload,
            dialect=scalar_bundle.dialect,
            grad_proven_graph=verified_bwd,
            wrt_ids=resolved_wrt,
            analytic_gradients=analytic_map,
            numerical_gradients=numerical_map,
            verdict=EQUIVALENCE_VERDICT_MONOID.mconcat(verdicts),
        )
    )


def _preview_emitted_payload(payload: str | bytes) -> str:
    """Render a compact 240-character preview (or hex header for binary payloads).

    Args:
        payload (str | bytes): Emitted backend source code or wire binary bytes.

    Returns:
        str: Human-readable preview string.
    """
    if isinstance(payload, bytes):
        return f"bytes[{len(payload)}]:{payload[:32].hex()}"
    return payload[:240]


def _emit_backend_payload(
    bundle: VerifiedGraphBundle,
    backend: str,
) -> Result[CompilerDomainError, tuple[str | bytes, int]]:
    """Lower ``bundle.proven_graph`` to ``backend`` source text or binary wire bytes.

    Args:
        bundle (VerifiedGraphBundle): Certified workload bundle.
        backend (str): Target compiler backend name.

    Returns:
        Result[CompilerDomainError, tuple[str | bytes, int]]: ``Ok((payload, byte_length))`` or ``Err``.
    """
    try:
        sanitized = sanitize_graph_node_identifiers(bundle.proven_graph.thaw())
        lowered = normalize_graph_input_nodes(lower_graph_for_backend(sanitized, backend))
        gen_cls = BackendRegistry.get(backend)
        generator = gen_cls(lowered)
        if isinstance(generator, ONNXCodeGenerator):
            onnx_bytes = generator.serialize_model_to_bytes()
            payload: str | bytes = onnx_bytes
            byte_len = len(onnx_bytes)
        else:
            src_txt = generator.generate()
            payload = src_txt
            byte_len = len(src_txt.encode("utf-8"))
    except CompilerError as exc:
        return Err(exc.domain_error)
    except (
        BackendNotSupportedError,
        CompilationError,
        ImportError,
        KeyError,
        NotImplementedError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.BACKEND_AOT_MISMATCH,
                workload=bundle.workload,
                dialect_or_backend=backend,
                reason=f"Backend lowering failed: {exc}",
            )
        )
    if byte_len <= 0:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.BACKEND_AOT_MISMATCH,
                workload=bundle.workload,
                dialect_or_backend=backend,
                reason="Backend generator emitted an empty 0-byte artifact.",
            )
        )
    return Ok((payload, byte_len))


def lower_and_verify_backend(
    bundle: VerifiedGraphBundle,
    backend: str,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[CompilerDomainError, BackendVerificationReport]:
    """Lower ``bundle`` to ``backend``, validate edge artifacts, and execute AOT parity when available.

    Never invokes simulators, emulators, or virtual devices when physical GPUs or optional host
    runtimes are absent.

    Args:
        bundle (VerifiedGraphBundle): Certified ``VerifiedGraphBundle`` workload.
        backend (str): Target compiler backend identifier (one of the 23 registered targets).
        rtol (float): Relative tolerance for numerical parity.
        atol (float): Absolute tolerance for numerical parity.

    Returns:
        Result[CompilerDomainError, BackendVerificationReport]: Verification report or ``Err``.
    """
    avail = BackendRegistry.detect_runtime_availability(backend)
    if not avail.registered:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.BACKEND_AOT_MISMATCH,
                workload=bundle.workload,
                dialect_or_backend=backend,
                reason=avail.reason or f"Backend {backend!r} is not registered.",
            )
        )

    emitted_res = _emit_backend_payload(bundle, avail.backend)
    if isinstance(emitted_res, Err):
        return emitted_res
    payload, byte_len = emitted_res.value
    preview = _preview_emitted_payload(payload)

    edge_rep: EdgeArtifactValidationReport | None = None
    if avail.backend in _EDGE_VALIDATED_BACKENDS:
        val_res = validate_edge_artifact(avail.backend, payload)
        if isinstance(val_res, Err):
            return val_res
        edge_rep = val_res.value

    if not avail.native_execution_available:
        return Ok(
            BackendVerificationReport(
                workload=bundle.workload,
                source_dialect=bundle.dialect,
                backend=avail.backend,
                mode=avail.mode,
                generated_artifact_preview=preview,
                artifact_byte_length=byte_len,
                executed_aot=False,
                skip_reason=avail.reason,
                edge_validation=edge_rep,
                verdict=None,
            )
        )
    return _execute_and_verify_native_aot(bundle, avail.backend, preview, byte_len, edge_rep, (rtol, atol))


def _execute_and_verify_native_aot(
    bundle: VerifiedGraphBundle,
    backend: str,
    preview: str,
    byte_len: int,
    edge_rep: EdgeArtifactValidationReport | None,
    tols: tuple[float, float],
) -> Result[CompilerDomainError, BackendVerificationReport]:
    """Compile ``bundle.proven_graph`` via ``compile_aot``, run ``execute_tensors``, and check parity.

    Args:
        bundle (VerifiedGraphBundle): Certified workload bundle.
        backend (str): Canonical target backend name with available host execution.
        preview (str): Emitted artifact preview string.
        byte_len (int): Emitted artifact byte length.
        edge_rep (EdgeArtifactValidationReport | None): Optional edge artifact validation report.
        tols (tuple[float, float]): ``(rtol, atol)`` floating-point tolerances.

    Returns:
        Result[CompilerDomainError, BackendVerificationReport]: Verification report or ``Err``.
    """
    sanitized = sanitize_graph_node_identifiers(bundle.proven_graph.thaw())
    lowered = normalize_graph_input_nodes(lower_graph_for_backend(sanitized, backend))
    ordered_inputs = [bundle.bound_inputs[inp_id] for inp_id in lowered.inputs if inp_id in bundle.bound_inputs]
    exp_shape = extract_tensor_concrete_shape(bundle.eager_reference_output)

    try:
        gen_cls = BackendRegistry.get(backend)
        artifact = gen_cls(lowered).compile_aot(lowered)
    except CompilerError as exc:
        return Err(exc.domain_error)
    except (ImportError, KeyError, NotImplementedError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.BACKEND_AOT_MISMATCH,
                workload=bundle.workload,
                dialect_or_backend=backend,
                reason=f"compile_aot failed: {exc}",
            )
        )

    try:
        exec_res = artifact.execute_tensors(
            ordered_inputs,
            backend=backend,
            expected_output_shapes=(exp_shape,),
        )
    finally:
        artifact.cleanup()

    if isinstance(exec_res, Err):
        return exec_res
    eq_res = check_tensor_equivalence(
        exec_res.value[0],
        bundle.eager_reference_output,
        rtol=tols[0],
        atol=tols[1],
        failure_kind=VerificationFailureKind.BACKEND_AOT_MISMATCH,
        workload=bundle.workload,
        target=backend,
    )
    if isinstance(eq_res, Err):
        return eq_res
    return Ok(
        BackendVerificationReport(
            workload=bundle.workload,
            source_dialect=bundle.dialect,
            backend=backend,
            mode="native_execution",
            generated_artifact_preview=preview,
            artifact_byte_length=byte_len,
            executed_aot=True,
            skip_reason=None,
            edge_validation=edge_rep,
            verdict=eq_res.value,
        )
    )


__all__ = [
    "append_mse_loss_to_proven_graph",
    "lower_and_verify_backend",
    "verify_grad_graph",
]
