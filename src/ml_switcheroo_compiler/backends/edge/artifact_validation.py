"""Structural, binary, compiler, and optional headless runtime validation for edge artifacts."""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
import tempfile
import typing
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

from ml_switcheroo_ir import Err, Ok, Result

from ml_switcheroo_compiler.backends.eager_registry import BackendArg, BackendOperand
from ml_switcheroo_compiler.backends.edge._onnx_wire import validate_onnx_model_bytes
from ml_switcheroo_compiler.backends.edge.stablehlo import verify_stablehlo_mlir
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    VerificationError,
    VerificationFailureKind,
)


@typing.runtime_checkable
class _OnnxCheckerProtocol(typing.Protocol):
    """Structural protocol for the ``onnx.checker`` submodule."""

    def check_model(self, model: BackendOperand) -> BackendOperand:
        """Validate a deserialized ONNX ``ModelProto`` or raw model buffer.

        Args:
            model (BackendOperand): Deserialized ``ModelProto`` or wire bytes.

        Returns:
            BackendOperand: Validation outcome (typically ``None``).
        """
        ...


@typing.runtime_checkable
class _OnnxLoaderProtocol(typing.Protocol):
    """Structural protocol for the optional ``onnx`` Python package."""

    checker: _OnnxCheckerProtocol

    def load_from_string(self, raw_bytes: bytes) -> BackendOperand:
        """Deserialize ``raw_bytes`` into an ONNX ``ModelProto``.

        Args:
            raw_bytes (bytes): Serialized ONNX protobuf wire bytes.

        Returns:
            BackendOperand: Parsed ``ModelProto`` instance.
        """
        ...


@typing.runtime_checkable
class _OnnxRuntimeProtocol(typing.Protocol):
    """Structural protocol for the optional ``onnxruntime`` Python package."""

    def InferenceSession(
        self,
        raw_bytes: bytes,
        providers: list[str] | None = None,
    ) -> BackendOperand:
        """Construct an ONNX Runtime inference session over ``raw_bytes``.

        Args:
            raw_bytes (bytes): Serialized ONNX protobuf wire bytes.
            providers (list[str] | None): Execution provider names.

        Returns:
            BackendOperand: Constructed ``InferenceSession`` object.
        """
        ...


@dataclasses.dataclass(frozen=True)
class EdgeArtifactValidationReport:
    """Validation report for a lowered edge compiler artifact.

    Attributes:
        backend: Canonical edge backend identifier.
        signature_valid: Whether the wire/shader/MLIR structural signature passed.
        runtime_validated: Whether an external runtime/compiler (``onnx``, ``mlir-opt``, ``emcc``/``node``) ran.
        byte_length: Non-zero byte length of the validated payload.
        detail: Human-readable verification summary.
    """

    backend: str
    signature_valid: bool
    runtime_validated: bool
    byte_length: int
    detail: str


def _edge_invalid(backend: str, reason: str) -> Err[CompilerDomainError]:
    """Construct an ``Err(VerificationError(EDGE_ARTIFACT_INVALID, ...))`` value.

    Args:
        backend (str): Target edge backend identifier.
        reason (str): Failure explanation.

    Returns:
        Err[CompilerDomainError]: Algebraic verification failure wrapper.
    """
    return Err(
        VerificationError(
            kind=VerificationFailureKind.EDGE_ARTIFACT_INVALID,
            workload="edge_artifact",
            dialect_or_backend=backend,
            reason=reason,
        )
    )


def _extract_payload_bytes_and_text(
    payload: bytes | str | Mapping[str, str | bytes],
) -> tuple[bytes, str]:
    """Normalize ``payload`` into ``(raw_bytes, raw_text)``.

    Args:
        payload (bytes | str | Mapping[str, str | bytes]): Raw binary, text, or mapping container.

    Returns:
        tuple[bytes, str]: ``(raw_bytes, raw_text)`` pair.
    """
    if isinstance(payload, bytes):
        return (payload, payload.decode("utf-8", errors="ignore"))
    if isinstance(payload, str):
        return (payload.encode("utf-8"), payload)
    raw_bin = payload.get("binary_bytes", b"")
    raw_src = payload.get("source_code", payload.get("payload", ""))
    bin_bytes = raw_bin if isinstance(raw_bin, bytes) else str(raw_bin).encode("utf-8")
    src_text = raw_src.decode("utf-8", errors="ignore") if isinstance(raw_src, bytes) else str(raw_src)
    if not bin_bytes and src_text:
        bin_bytes = src_text.encode("utf-8")
    if not src_text and bin_bytes:
        src_text = bin_bytes.decode("utf-8", errors="ignore")
    return (bin_bytes, src_text)


def _validate_onnx_artifact(
    backend: str,
    raw_bytes: bytes,
) -> Result[CompilerDomainError, EdgeArtifactValidationReport]:
    """Validate an ``edge_onnx`` binary ``ModelProto`` payload structurally and via ``onnx``/``onnxruntime``.

    Args:
        backend (str): Backend identifier string.
        raw_bytes (bytes): Serialized ONNX protobuf wire bytes.

    Returns:
        Result[CompilerDomainError, EdgeArtifactValidationReport]: Validation report or ``Err``.
    """
    try:
        meta = validate_onnx_model_bytes(raw_bytes)
    except ValueError as exc:
        return _edge_invalid(backend, f"ONNX wire validation failed: {exc}")

    runtime_validated = False
    details: list[str] = [f"wire_ir_v{meta.get('ir_version', 0)}_opset_{meta.get('opset_version', 0)}"]
    onnx_mod: ModuleType | BackendArg | _OnnxLoaderProtocol | None = BackendRegistry.try_load_optional_module("onnx")
    if isinstance(onnx_mod, _OnnxLoaderProtocol):
        try:
            model_proto = onnx_mod.load_from_string(raw_bytes)
            onnx_mod.checker.check_model(model_proto)
            runtime_validated = True
            details.append("onnx.checker.check_model=ok")
        except (RuntimeError, ValueError, TypeError) as exc:
            return _edge_invalid(backend, f"onnx.checker.check_model rejected ModelProto: {exc}")

    ort_mod: ModuleType | BackendArg | _OnnxRuntimeProtocol | None = BackendRegistry.try_load_optional_module(
        "onnxruntime"
    )
    if isinstance(ort_mod, _OnnxRuntimeProtocol):
        try:
            _ = ort_mod.InferenceSession(raw_bytes, providers=["CPUExecutionProvider"])
            runtime_validated = True
            details.append("onnxruntime.InferenceSession=ok")
        except (RuntimeError, ValueError, TypeError) as exc:
            return _edge_invalid(backend, f"onnxruntime rejected ModelProto: {exc}")

    return Ok(
        EdgeArtifactValidationReport(
            backend=backend,
            signature_valid=True,
            runtime_validated=runtime_validated,
            byte_length=len(raw_bytes),
            detail=", ".join(details),
        )
    )


def _validate_stablehlo_artifact(
    backend: str,
    raw_text: str,
    byte_length: int,
) -> Result[CompilerDomainError, EdgeArtifactValidationReport]:
    """Validate an ``edge_stablehlo`` MLIR module payload structurally and via ``mlir-opt`` when available.

    Args:
        backend (str): Backend identifier string.
        raw_text (str): Emitted StableHLO MLIR module text.
        byte_length (int): UTF-8 byte length.

    Returns:
        Result[CompilerDomainError, EdgeArtifactValidationReport]: Validation report or ``Err``.
    """
    if "func.func" not in raw_text and "module" not in raw_text:
        return _edge_invalid(backend, "StableHLO payload missing required 'module' / 'func.func' declaration.")
    try:
        verify_stablehlo_mlir(raw_text)
    except ValueError as exc:
        return _edge_invalid(backend, f"StableHLO MLIR verification failed: {exc}")
    has_opt = shutil.which("mlir-opt") is not None
    return Ok(
        EdgeArtifactValidationReport(
            backend=backend,
            signature_valid=True,
            runtime_validated=has_opt,
            byte_length=byte_length,
            detail="mlir-opt verified" if has_opt else "structural StableHLO MLIR verified",
        )
    )


def _run_node_wasm_validate(node_bin: str, wasm_path: Path, backend: str) -> Result[CompilerDomainError, None]:
    """Invoke ``node`` ``WebAssembly.validate`` against ``wasm_path``.

    Args:
        node_bin (str): Resolved path to ``node`` executable.
        wasm_path (Path): Path to compiled ``.wasm`` binary file.
        backend (str): Backend identifier for error reporting.

    Returns:
        Result[CompilerDomainError, None]: ``Ok(None)`` when valid, else ``Err(VerificationError)``.
    """
    js_script = (
        "const fs = require('fs');"
        "const buf = fs.readFileSync(process.argv[1]);"
        "if (!WebAssembly.validate(buf)) { process.exit(2); }"
    )
    proc = subprocess.run([node_bin, "-e", js_script, str(wasm_path)], check=False, capture_output=True)
    if proc.returncode != 0:
        err_txt = proc.stderr.decode("utf-8", errors="replace")
        return _edge_invalid(backend, f"Node WebAssembly.validate failed (exit {proc.returncode}): {err_txt}")
    return Ok(None)


def _compile_and_validate_wasm_cpp_source(
    backend: str,
    raw_text: str,
    raw_byte_len: int,
    emcc_bin: str | None,
    node_bin: str | None,
) -> Result[CompilerDomainError, EdgeArtifactValidationReport]:
    """Validate C++ WASM SIMD128 kernel source and compile via ``emcc`` + ``node`` when available.

    Args:
        backend (str): Backend identifier string.
        raw_text (str): C++ SIMD128 kernel source text.
        raw_byte_len (int): UTF-8 byte length of ``raw_text``.
        emcc_bin (str | None): Resolved ``emcc`` executable path if installed.
        node_bin (str | None): Resolved ``node`` executable path if installed.

    Returns:
        Result[CompilerDomainError, EdgeArtifactValidationReport]: Validation report or ``Err``.
    """
    for required in ("wasm_simd128.h", "main_kernel"):
        if required not in raw_text:
            return _edge_invalid(backend, f"WASM SIMD C++ source missing required token {required!r}.")
    if emcc_bin is None or node_bin is None:
        return Ok(
            EdgeArtifactValidationReport(
                backend=backend,
                signature_valid=True,
                runtime_validated=False,
                byte_length=raw_byte_len,
                detail="C++ wasm_simd128.h kernel source signature verified",
            )
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        cpp_file = tmp_root / "kernel.cpp"
        wasm_file = tmp_root / "kernel.wasm"
        cpp_file.write_text(raw_text, encoding="utf-8")
        comp = subprocess.run(
            [
                emcc_bin,
                "-O2",
                "-msimd128",
                "--no-entry",
                "-s",
                "EXPORTED_FUNCTIONS=['_main_kernel']",
                "-s",
                "STANDALONE_WASM=1",
                str(cpp_file),
                "-o",
                str(wasm_file),
            ],
            check=False,
            capture_output=True,
        )
        if comp.returncode != 0 or not wasm_file.is_file():
            err_txt = comp.stderr.decode("utf-8", errors="replace")
            return _edge_invalid(backend, f"emcc compilation failed: {err_txt}")
        wasm_bin = wasm_file.read_bytes()
        if len(wasm_bin) < 8 or wasm_bin[:8] != b"\x00asm\x01\x00\x00\x00":
            return _edge_invalid(backend, "emcc output lacked valid '\\x00asm' v1 header.")
        val_res = _run_node_wasm_validate(node_bin, wasm_file, backend)
        if isinstance(val_res, Err):
            return val_res
        return Ok(
            EdgeArtifactValidationReport(
                backend=backend,
                signature_valid=True,
                runtime_validated=True,
                byte_length=len(wasm_bin),
                detail="emcc SIMD128 compiled + node WebAssembly.validate=ok",
            )
        )


def _validate_wasm_simd_artifact(
    backend: str,
    raw_bytes: bytes,
    raw_text: str,
) -> Result[CompilerDomainError, EdgeArtifactValidationReport]:
    r"""Validate an ``edge_wasm_simd`` binary ``\x00asm`` module or C++ SIMD128 kernel source.

    Args:
        backend (str): Backend identifier string.
        raw_bytes (bytes): Binary ``.wasm`` bytes or UTF-8 C++ source bytes.
        raw_text (str): Decoded C++ SIMD128 text when ``raw_bytes`` is textual.

    Returns:
        Result[CompilerDomainError, EdgeArtifactValidationReport]: Validation report or ``Err``.
    """
    node_bin = shutil.which("node")
    if not raw_bytes.startswith(b"\x00asm"):
        return _compile_and_validate_wasm_cpp_source(backend, raw_text, len(raw_bytes), shutil.which("emcc"), node_bin)
    if len(raw_bytes) < 8 or raw_bytes[:8] != b"\x00asm\x01\x00\x00\x00":
        return _edge_invalid(backend, "Malformed WebAssembly v1 binary header.")
    if node_bin is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            wasm_file = Path(tmpdir) / "artifact.wasm"
            wasm_file.write_bytes(raw_bytes)
            val_res = _run_node_wasm_validate(node_bin, wasm_file, backend)
            if isinstance(val_res, Err):
                return val_res
        return Ok(
            EdgeArtifactValidationReport(
                backend=backend,
                signature_valid=True,
                runtime_validated=True,
                byte_length=len(raw_bytes),
                detail="wasm binary magic + node WebAssembly.validate=ok",
            )
        )
    return Ok(
        EdgeArtifactValidationReport(
            backend=backend,
            signature_valid=True,
            runtime_validated=False,
            byte_length=len(raw_bytes),
            detail="wasm binary magic header verified",
        )
    )


def _validate_webgpu_or_webgl_artifact(
    backend: str,
    bname: str,
    raw_text: str,
    byte_length: int,
) -> Result[CompilerDomainError, EdgeArtifactValidationReport]:
    """Validate ``webgpu`` WGSL+JS or ``edge_webgl`` GLSL ES 3.00+JS payloads and JS syntax via ``node``.

    Args:
        backend (str): Original backend identifier string.
        bname (str): Lowercased backend identifier.
        raw_text (str): Emitted shader + JS orchestrator source text.
        byte_length (int): UTF-8 byte length.

    Returns:
        Result[CompilerDomainError, EdgeArtifactValidationReport]: Validation report or ``Err``.
    """
    required_tokens: tuple[str, ...] = (
        ("@compute", "@workgroup_size") if bname in ("webgpu", "edge_wgsl") else ("#version 300 es",)
    )
    for tok in required_tokens:
        if tok not in raw_text:
            return _edge_invalid(backend, f"Shader artifact for {backend!r} missing required token {tok!r}.")

    node_bin = shutil.which("node")
    has_js_wrapper = "const shaderCode =" in raw_text or "function evaluate_webgl" in raw_text
    if node_bin is not None and has_js_wrapper:
        with tempfile.TemporaryDirectory() as tmpdir:
            js_file = Path(tmpdir) / "orchestrator.js"
            js_file.write_text(raw_text, encoding="utf-8")
            proc = subprocess.run([node_bin, "--check", str(js_file)], check=False, capture_output=True)
            if proc.returncode != 0:
                err_txt = proc.stderr.decode("utf-8", errors="replace")
                return _edge_invalid(backend, f"Node JavaScript orchestrator syntax check failed: {err_txt}")
        return Ok(
            EdgeArtifactValidationReport(
                backend=backend,
                signature_valid=True,
                runtime_validated=True,
                byte_length=byte_length,
                detail="shader signature + node --check JS orchestrator=ok",
            )
        )

    return Ok(
        EdgeArtifactValidationReport(
            backend=backend,
            signature_valid=True,
            runtime_validated=False,
            byte_length=byte_length,
            detail="shader structural signature verified",
        )
    )


def validate_edge_artifact(
    backend: str,
    payload: bytes | str | Mapping[str, str | bytes],
) -> Result[CompilerDomainError, EdgeArtifactValidationReport]:
    """Validate an edge target artifact (ONNX, StableHLO, WASM SIMD128, WebGPU WGSL, or WebGL2 GLSL).

    Args:
        backend (str): Target edge backend identifier.
        payload (bytes | str | Mapping[str, str | bytes]): Raw binary wire bytes, source string, or artifact map.

    Returns:
        Result[CompilerDomainError, EdgeArtifactValidationReport]: ``Ok(report)`` or ``Err(VerificationError)``.
    """
    raw_bytes, raw_text = _extract_payload_bytes_and_text(payload)
    if len(raw_bytes) == 0:
        return _edge_invalid(backend, f"Empty 0-byte artifact payload for {backend!r}.")

    bname = backend.lower()
    if bname in ("edge_onnx", "onnx"):
        return _validate_onnx_artifact(backend, raw_bytes)
    if bname in ("edge_stablehlo", "stablehlo"):
        return _validate_stablehlo_artifact(backend, raw_text, len(raw_bytes))
    if bname in ("edge_wasm_simd", "edge_wasm", "wasm"):
        return _validate_wasm_simd_artifact(backend, raw_bytes, raw_text)
    if bname in ("webgpu", "edge_wgsl", "edge_webgl", "webgl"):
        return _validate_webgpu_or_webgl_artifact(backend, bname, raw_text, len(raw_bytes))
    return _edge_invalid(backend, f"Unsupported edge artifact backend {backend!r}.")


__all__ = [
    "EdgeArtifactValidationReport",
    "validate_edge_artifact",
]
