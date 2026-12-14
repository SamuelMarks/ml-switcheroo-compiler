# ML Switcheroo Compiler Roadmap

This document outlines the architectural milestones completed and future enhancements planned for `ml-switcheroo-compiler`.

## Completed Milestones

### Array Execution Backends Expansion
* **Status:** **Completed**
* **Summary:** Implemented specialized open-source array and hardware backends for JIT compilation, Intel SYCL acceleration, ragged/nested structures, columnar zero-copy execution, and sparse algebra.
* **Impact:** Transparently supports:
  - **Numba (`numba`)**: Near-C CPU/GPU execution speeds via JIT-compiled `@njit` kernels lowered from Unified IR.
  - **Data Parallel NumPy (`dpnp`)**: Hardware-accelerated linear algebra across Intel CPUs, GPUs, and FPGAs using SYCL.
  - **Awkward Array (`awkward`)**: Native support for nested, variable-sized (jagged) data structures without padding.
  - **Apache Arrow Compute (`pyarrow_compute`)**: Columnar data-to-ML execution directly on Arrow buffers.
  - **Sparse (`sparse` / `sparse_coo`)**: Multidimensional coordinate (COO) sparse arrays for Graph Neural Networks (GNNs) and scientific workloads.

### Stubs & Incomplete Features Resolution
* **Status:** **Completed**
* **Summary:** Remediated all operator stubs, incomplete transformations, and fallback placeholders across the compiler.
* **Impact:** Achieved 100% line, branch, and docstring coverage, strict `mypy --strict` typing without `Any` or `cast`, snapshot-grounded backend parameter validation, and foreign graph ingestion (`ingest_torch_fx`, `ingest_jaxpr`, `ForeignCall`).

### ODL Operations Ecosystem Expansion
* **Status:** **Completed**
* **Summary:** Migrated over 4,000 operation definitions (`4,026` entries in `OPS_REGISTRY` backed by `3,957` YAML specs in `ops/definitions/`) from the ODL metadata catalog into the `ml-switcheroo-compiler` ops registry with unified schema translation and code generators across dense, domain, hardware, and edge targets (`cupy`, `dask`, `numpy`, `llvm_cpp`, `edge_onnx`, `edge_stablehlo`, etc.).
* **Impact:** Comprehensive higher-order control flow (`cond`, `while_loop`, `scan`, `vmap`, `pmap`), linear algebra, signal/vision/audio primitives, and neural network operations across registered backends.

### Interactive Web Playground & Native Browser Execution
* **Status:** **Completed**
* **Summary:** Integrated an accessible (WCAG 2.1 AA), vanilla HTML/CSS/JS interactive playground (`.. ml-playground::`) into the Sphinx documentation site (`docs/`) backed by headless Node/browser verification (`tests_js/`).
* **Impact:** Enables client-side compilation via Pyodide alongside live in-browser execution on **WebGPU (`edge_wgsl` / `webgpu`)**, **WASM SIMD (`edge_wasm_simd`)**, and peer-to-peer **WebRTC** collective meshes.

### Tier-1 `ml-switcheroo-ir` Un-Vendoring & Zero-NumPy-Leak Isolation
* **Status:** **Completed**
* **Summary:** Removed vendored IR stubs in favor of direct Tier-1 `ml-switcheroo-ir` imports without runtime `model_config` mutation, and eliminated all global `numpy`/`scipy` dependencies outside `backends/numpy/`.
* **Impact:** Enforced strict single-backend third-party isolation (`scripts/lint_dependencies.py`, `scripts/lint_numpy_leak.py`, `scripts/lint_dynamic_numpy.py`) and guaranteed cross-repo `LogicalGraph`/`LogicalNode` class identity with zero framework lock-in.

### Haskell-Style Backend Typeclasses, Unified Dispatch & Connected `jit` / `eval_shape`
* **Status:** **Completed**
* **Summary:** Introduced generic capability protocols and dictionary-passing dispatch (`CoreEagerTypeclass`, `CapabilityKind.CORE_EAGER` vs `DOMAIN_EAGER`, `CodeEmitterTypeclass`, `AOTCompilerTypeclass`) verified statically via `scripts/verify_typeclasses.py`; unified eager/tracing op routing in `ops/dispatcher.py`; hardened `Config`, `TracingState`, and `callback_registry` with `ContextVar` isolation and `O(1)` weak live-tensor registries; and wired end-to-end `jit`, `disable_jit`, and zero-allocation symbolic `eval_shape`.
* **Impact:** Eliminated untyped reflection and `gc.get_objects()` heap scans in `backward()`, guaranteed dense eager prelude parity across all 8 `CORE_EAGER` backends (`numpy`, `pure_python`, `pytorch`, `jax`, `tensorflow`, `keras`, `mlx`, `dask`), and enabled composable PyTree `jit`/`grad` execution.

### Algebraic Witnesses, Open PyTree Traversals, Phase-Indexed Passes & Law Verification
* **Status:** **Completed**
* **Summary:** Extended Tier-1 `ml-switcheroo-ir` typeclass witnesses across the compiler: `BoundedLattice`/`Monoid` promotion, broadcast, and SPMD sharding lattices; open `PyTreeNodeTypeclass` registration with `Functor`/`Foldable`/`Traversable` (`Result` & `Validation`); cotangent `Monoid`s and `DifferentiableOpDictionary` Minimal Complete Definitions (`from_jvp_and_transpose`) with adjoint-law verification; phantom-typed Kleisli `TypedCompilerPass` composition, fixpoint `Endo` passes, and subgraph-aware `fold_logical_graph`/`rewrite_logical_graph_bottom_up`; `Fractional`-style `MinimalCoreEagerPrimitives` derivations and pure dictionary-passing `evaluate_graph_with_typeclass`; composable YAML/bytes/proven-DAG `Codec`s and applicative batch endpoint grounding; and executable QuickCheck-style algebraic law verifiers (`ir/law_verifiers.py`, `scripts/verify_typeclasses.py`).
* **Impact:** Statically and algebraically proves promotion/broadcast/sharding lattices, roundtrip wire codecs, JVP/VJP adjoint laws, and live `CoreEagerTypeclass` tensor witnesses without global `BackendRegistry` coupling.

### Algebraic Compiler Spine (`v0.0.4`), Ecosystem Dialect Contracts & Static Backend Protocols
* **Status:** **Completed**
* **Summary:** Upgraded Tier-1 dependencies to `ml-switcheroo-ir v0.0.9` and `ml-ecosystem-snapshots v0.0.9` and packaged `ml_switcheroo_compiler v0.0.4` with PEP 561 `py.typed` and 126 curated root exports. Introduced the closed 11-variant `CompilerDomainError` ADT (`core/errors.py`) with `assert_never` formatting and boundary projection, delegated symbolic Semiring/Polynomial shape algebra in `ir/shape_system.py` directly to `ml_switcheroo_ir.shapes`, and added `TracerSession` and `trace_callable_to_proven_graph`. Built the `contracts/` package (`CheckedIso`, parametric `FrontendDialectContract`, `BackendAlgebraBundle`, and N-to-M `convert_between_dialects` / `convert_tensor_between_dialects` with `NCHW` $\leftrightarrow$ `NHWC` layout adaptation), domain-factored GHC-style backend dictionaries with MCDs (`backends/algebra_{math,shape,linalg_nn}.py`), closed `CanonicalOp` sum-type ADTs (`backends/op_adt.py`), Reader-style `interpreter/typeclass_evaluator.py`, phase-indexed Kleisli `PassManager` execution over frozen `ProvenGraph` snapshots, and total `Result`-returning AD (`grad_proven`, `jvp_proven`, `hvp_proven`, `jvp_result`, `vjp_result`). Deleted all 63 sharded `adapter_bindings/` files and 6 God-protocol shards, replacing them with cohesive `<= 25`-member Array API protocols (`module_protocols.py`), `static_module_bindings.py`, 13 snapshot-grounded `_runtime_protocol.py` modules, 19 `__getattr__`-free / `object`-free `snapshot_stubs.pyi` stubs, and hardened `lint_typing.py` + `mypy --strict` enforcement.
* **Impact:** Eliminated ABC `.register(ModuleType)` laundering, God-protocols, catch-all `__getattr__` stubs, and in-place pass graph corruption; established law-verified $N$-to-$M$ dialect contracts for all `zero-*` frontends and backends with 100% line, branch, and docstring coverage.

### Eager-via-IR Routing (`v0.0.5`), AoT Tracing & Autodiff Completion, Capability-Driven Lowering & Pragma-Free Coverage
* **Status:** **Completed**
* **Summary:** Upgraded Tier-1 `ml-switcheroo-ir` to `v0.0.10`, released `ml_switcheroo_compiler v0.0.5`, externalized `requirements-{docs,build,binary}.txt` via `hatch-requirements-txt`, and added singular CI workflow & packaging verification (`tests/test_packaging_and_ci.py`). Built `interpreter/eager_ir.py` (`evaluate_eager_op_ir`, `evaluate_eager_submodule_ir`, `eager_ir_audit_scope`) routing 100% of eager execution (`EagerEvaluator`, `dispatch_backend_eager_op`, `dispatch_submodule_op`, and all formerly direct `eager_mode` shortcuts across `ops/`) through schema-verified `ProvenGraph[AcyclicAndSchemaPhase]` evaluations. Fixed core AoT tracing and dialect contract pathways: canonical `(domain, op_type)` resolution in `TracingNodeBuilder` without `node.domain` overwrites, N-D symbolic slicing/indexing (`core/_tensor_symbolic_indexing.py`), `FrontendLiftFault` boundary protection on `ProxyTensor.to_backend_array()`, layout-aware `ConvConfig` shape inference, multi-output `Split` tracing, `multi_head_attention` and `grouped_query_attention` ops, `trace_functionalized_module_to_proven_graph` (`ProvenGraph[FullyVerifiedPhase]`), and `compile_function(..., strict=True)` in `export/aot.py`. Added complete VJP/JVP rules across window pooling, indexing, convolutions, and composite NN blocks (`_custom_rules_common.py`, `_custom_rules_shape_window.py`, `_custom_rules_composite_nn.py`), introduced `CanonicalizeOpNamesPass` (with `NHWC`/`HWIO` $\leftrightarrow$ `NCHW`/`OIHW` transposition) and capability-driven `DecomposeCompositeNNOpsPass`, upgraded all 23 backends (`pure_python` N-D kernels and weight preservation, dense eager op-casing parity, `DOMAIN_EAGER` typed `BackendCapabilityFault` validation, and placeholder-free kernel/format lowering across `llvm_cpp`, `cuda`, `rocm`, `metal`, `webgpu`, `edge_wasm_simd`, `edge_webgl`, `edge_onnx` Opset 18, and `edge_stablehlo`), and removed every `# pragma: no cover` directive across `src/`, `scripts/`, and `tests/`.
* **Impact:** Guaranteed that zero eager or AoT operations bypass `ml-switcheroo-ir`, enabled end-to-end forward and `grad_proven` lowering of MLP, CNN (`NHWC` & `NCHW`), NanoGPT, Gemma 4, and Qwen 3 architectures across all 23 registered backends, and achieved true pragma-free 100% statement, branch, function, and docstring coverage.

## Proposed Future Enhancements

*(All currently planned core compiler architectures, dialect contracts, capability verifiers, and execution backends have been integrated. Future milestones will be tracked here as new ecosystem targets are proposed.)*
