# zero-* Engine Core

> **Note:** This repository serves as the core execution engine and abstract representation framework for the `zero-*` ecosystem.

# [ml-switcheroo-compiler](https://github.com/SamuelMarks/ml-switcheroo-compiler)

[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/SamuelMarks/ml-switcheroo-compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/ml-switcheroo-compiler/actions)
[![Test Coverage](https://img.shields.io/badge/test_coverage-100%25-brightgreen.svg)](#)
[![Doc Coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen.svg)](#)

The `ml-switcheroo-compiler` (`v0.0.7`, PEP 561 typed via `py.typed`) is the universal hub and core execution engine for the ML Switcheroo ecosystem. Built directly on Tier-0 [`ml-switcheroo-types`](https://github.com/SamuelMarks/ml-switcheroo-types) (`v0.0.2`), [`ml-ecosystem-snapshots`](https://github.com/SamuelMarks/ml-ecosystem-snapshots) (`v0.0.11`), and Tier-1 [`ml-switcheroo-ir`](https://github.com/SamuelMarks/ml-switcheroo-ir) (`v0.0.12`) with zero runtime framework or global `numpy` lock-in, it routes 100% of eager and traced operations through verified `ProvenGraph` witnesses (`interpreter/eager_ir.py`, `tracing/`), and provides parametric ecosystem dialect contracts (`contracts/`), end-to-end Eager/AoT/Grad/23-Backend verification pipelines (`verification/`), a closed 12-variant `CompilerDomainError` ADT, a direct Concrete Syntax Tree (CST) transpiler, composable `jit` and Automatic Differentiation (AD), domain-factored GHC-style backend capability typeclasses with Minimal Complete Definitions (MCDs) and closed `CanonicalOp` ADTs, and a phase-indexed Kleisli `TypedCompilerPass` / capability-driven lowering pipeline to translate machine learning models across Python frameworks and compile them directly for hardware, edge, and browser execution.

Crucially, this architecture empowers developers to run forward and backward passes directly in the browser for exact shape learning, coordinate peer-to-peer distributed browser training meshes over WebRTC, and empirically benchmark any ML syntax across isolated execution backends.

## Core Data Structures & Public API

Exported directly from the PEP 561 typed root namespace (`ml_switcheroo_compiler`), the compiler defines a unified tensor hierarchy alongside its curated algebraic spine:
- **`Tensor`**: The universal dense multidimensional array backing all frontend interfaces (e.g., `zero-pytorch`, `zero-jax`), tracked via an `O(1)` identity-keyed weak registry.
- **`RaggedTensor`**: First-class representation for non-uniform, nested tensor dimensions with ragged splits.
- **`SparseTensor`**: Memory-efficient coordinate list (COO) representation for sparse linear algebra.
- **`TensorArray`**: Dynamically indexable, growable, and writable sequences of tensors for dynamic control flow loops.
- **Algebraic Compiler Spine & Contracts**: Re-exports Tier-1 `ProvenGraph` phase witnesses, `Result`/`Validation`/`NonEmpty`/`Eq`/`Monoid`/`Codec`, the `contracts` package (`CheckedIso`, `FrontendDialectContract`, `BackendAlgebraBundle`, `convert_between_dialects`, `contracts.trace_functionalized_module_to_proven_graph`), the closed 11-variant `CompilerDomainError` ADT and boundary helpers (`raise_compiler_boundary`, `to_compiler_boundary_exception`), `TypedCompilerPass` Kleisli combinators, `DifferentiableOpDictionary` & tangent monoids, `CoreEagerTypeclass` / `BackendCapabilityBundle`, open `PyTreeNodeTypeclass` combinators, and round-trip-verified wire codecs (`COMPILER_IR_*_CODEC`, `FROZEN_TENSOR_ARCHIVE_CODEC`).

Complementing the root namespace, core pipeline, PyTree, initialization, and stochastic utilities are provided across dedicated compiler modules:
- **`Dataset` (`ml_switcheroo_compiler.core.dataset`)**: Functional data transformation pipelines and batched streaming iterators.
- **PyTrees, Initializers & Random (`tree_util`, `nn`, `random`)**: Open PyTree registration (`PyTreeNodeTypeclass`, `register_pytree_node`), monoidal folding (`tree_fold_map`, `tree_all`, `tree_any`), total `Result`/`Validation` traversals (`tree_map_result`, `tree_traverse_result`, `tree_traverse_validation`, `tree_unflatten_result`), stateless mathematical parameter initializers (`nn.initializers`), and 38 continuous/discrete probability distributions (`random`).

## Major Project Goals

1. **In-Browser Shape Learning & Transpilation:** Enhance the original [ML Switcheroo](https://samuelmarks.github.io/ml-switcheroo) project (focused on ML framework and SASS/RDNA transpilation) with the ability to learn precise tensor shapes by executing actual forward and backward passes directly in the browser.
2. **Cross-Backend Benchmarking:** Benchmark different execution backends independently of the frontend API (e.g., testing TensorFlow syntax running on the MLX backend) via `ml_switcheroo_compiler.benchmarks` (`BenchmarkOrchestrator`), with strict single-backend dependency isolation and zero cross-backend NumPy fallbacks.
3. **Decentralized Edge & Browser Mesh:** Enable distributed, serverless peer-to-peer collective execution (`AllReduce`, `AllGather`) directly across WebAssembly and WebGPU clients using built-in WebRTC signaling and data channels.

## Architectural Vision

The compiler resolves the impedance mismatch between machine learning paradigms, operating as a strictly decoupled, purely functional computational hub (Tier 2) with three primary targets:

1. **Source-to-Source (AST / CST) & Dialect Conversion:** Convert ML source code and modules between frameworks like PyTorch, Keras, TensorFlow, JAX, and MLX using `libcst` for direct syntax transformation (rewriting arguments, mapping modules, and lifting stateful OOP classes into pure PyTree parameter dictionaries), parametric `FrontendDialectContract` N-to-M conversion (`contracts/`), and the Unified IR (`ml-switcheroo-ir`) for semantic re-emission.
2. **Hardware Acceleration & Kernel Generation:** Lower computation graphs into native GPU and accelerator kernels targeting NVIDIA CUDA (`.cu`), AMD ROCm/HIP, Apple Silicon Metal Shading Language (MSL), Numba JIT, and LLVM/C++ vectorized CPU routines.
3. **Direct-to-Edge & Browser Compilation:** Bypass Python runtimes by lowering Unified IR graphs down to browser and edge executables powered by **WebGPU** (`webgpu` / `edge_wgsl`), **WebGL 2.0** (`edge_webgl`), and **WASM SIMD** (`edge_wasm` / `edge_wasm_simd`), or export to standardized exchange formats (**ONNX** via `edge_onnx`, **StableHLO** & MLIR bytecode via `edge_stablehlo`).

**Strict Decoupling Rule ("No Math in Frontends"):** The `ml-switcheroo-compiler` repository is exclusively responsible for all math, `jit` compilation, Automatic Differentiation (AD), and graph transformations. Frontend repositories (`zero-pytorch`, `zero-jax`, etc.) contain NO math implementations; they are purely Tier 3/4 lightweight API shells implementing `FrontendDialectContract` to route inputs and lift object-oriented state into this compiler. Likewise, this compiler strictly forbids any framework-specific API shells or global `numpy` leaks.

Please refer to [`ARCHITECTURE.md`](ARCHITECTURE.md) for an in-depth dive into the compiler's architecture, dialect contracts, algebraic error/op ADTs, intermediate representation, execution engine modes, typeclass verification, and transformation pipeline.

## Compilation Pipeline

### 1. Frontend Dispatch, Dialect Contracts, Tracing & Static Transpilation

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 24, 'rankSpacing': 32, 'wrappingWidth': 270, 'padding': 12}}}%%
flowchart TD
    SHELLS["<b>zero-* Frontend Shells</b><br/>PyTorch · JAX · Keras · MLX<br/>TensorFlow · Flax · Pax · Optax<br/>FrontendDialectContract · CheckedIso"]

    CST["<b>CST Transpiler (LibCST)</b><br/>Static AST &amp; kwarg rewriting<br/>OOP lift_state to PyTrees<br/>→ Python &amp; Array .py Source"]
    DISP["<b>Unified Dispatcher</b><br/>ops.dispatcher routing<br/>Static &lt;=25-member Protocols<br/>Verified CoreEager &amp; DomainEager"]

    EAGER["<b>Eager-via-IR Execution</b><br/>evaluate_eager_op_ir · ProvenGraph<br/>ContextVar Audit Telemetry<br/>Zero global NumPy lock-in"]
    TRACER["<b>Tracer, jit &amp; Autodiff</b><br/>ProxyTensor · TracerSession<br/>trace_callable_to_proven_graph<br/>jvp · vjp · grad · eval_shape"]

    FOREIGN["<b>Foreign Graph Ingest</b><br/>ingest_torch_fx (torch.fx)<br/>ingest_jaxpr (jaxpr)<br/>ForeignCall IR nodes"]
    IR["<b>Tier-1 Unified IR (ml-switcheroo-ir v0.0.12)</b><br/>LogicalGraph · ProvenGraph[PhaseT]<br/>ml_switcheroo_ir.shapes · PartitionSpec"]

    SHELLS -.->|"Static Source"| CST
    SHELLS -->|"Tensor / Proxy"| DISP
    DISP -->|"Eager Mode"| EAGER
    DISP -->|"Traced / @jit"| TRACER
    EAGER -->|"Mints ProvenGraph"| IR
    FOREIGN -->|"Lowers Graph"| IR
    TRACER -->|"Captures ProvenGraph"| IR

    style IR fill:#1e3a8a,color:#ffffff,stroke:#60a5fa,stroke-width:2.5px
```

### 2. Middle-End Optimization & Target Lowering

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 24, 'rankSpacing': 32, 'wrappingWidth': 285, 'padding': 12}}}%%
flowchart TD
    IR["<b>Tier-1 Unified IR (ml-switcheroo-ir v0.0.12)</b><br/>LogicalGraph · ProvenGraph[PhaseT]<br/>SymInt/Polynomial · PartitionSpec"]

    EVAL["<b>Graph Interpreters &amp; Op ADT</b><br/>evaluate_graph · typeclass_evaluator<br/>Reader EvalEnv · CanonicalOp ADT<br/>assert_never exhaustive dispatch"]
    S1["<b>PassManager (Kleisli) · Stage 1</b><br/>CanonicalizeOpNames · DecomposeNN<br/>Polyfill · Shape/DType · Cast/Broadcast<br/>lift_state · NHWC/NCHW Layout"]

    S2["<b>PassManager (Kleisli) · Stage 2</b><br/>Constant Folding · DCE · CSE<br/>Control-Flow Simplification<br/>BatchNorm Fold · Parallel Scan"]
    S3["<b>PassManager (Kleisli) · Stage 3 (O2–O3)</b><br/>Operator Fusion · Scheduling<br/>Buffer Alloc · INT8/INT4 Quant<br/>Loop Tile/SIMD · SPMD Sharding"]

    S2S["<b>Python &amp; Array Targets (14)</b><br/><b>CORE_EAGER (8):</b> pytorch (torch)<br/>jax · mlx · keras · tensorflow<br/>numpy · pure_python · dask<br/><b>DOMAIN_EAGER (6):</b> cupy · numba<br/>sparse (sparse_coo) · awkward<br/>dpnp · pyarrow_compute"]
    NATIVE["<b>Hardware &amp; Edge (9 + Mesh)</b><br/><b>Native Kernels:</b> cuda · rocm<br/>metal · llvm_cpp (C++17)<br/><b>Browser:</b> webgpu (edge_wgsl)<br/>edge_wasm (edge_wasm_simd) · edge_webgl<br/><b>Formats &amp; Mesh:</b> edge (edge_onnx)<br/>edge_stablehlo · WebRTC Mesh"]

    IR -->|"Direct / Reader Eval"| EVAL
    IR -->|"Optimize (O0–O3)"| S1
    EVAL ~~~ S2
    S1 --> S2
    S2 --> S3
    S3 -->|"AST / PyTree Codegen"| S2S
    S3 -->|"Kernel / Wire Lowering"| NATIVE

    style IR fill:#1e3a8a,color:#ffffff,stroke:#60a5fa,stroke-width:2.5px
    style S3 fill:#9a3412,color:#ffffff,stroke:#fb923c,stroke-width:2px
```

- **Tier-1 Unified IR (`ml-switcheroo-ir v0.0.12`):** A strict, framework-agnostic intermediate representation (`LogicalGraph`, `LogicalNode`, cumulative `ProvenGraph[PhaseT]` proof witnesses, `resolve_canonical_op_domain`, `prove_fully_verified`) and symbolic shape algebra (`ml_switcheroo_ir.shapes`: `SymInt`, `Polynomial`, `DIMENSION_SEMIRING`) bridged by compiler `ShapeTracker` and `SymbolicConstraintTracker`.
- **Phase-Indexed Middle-End Optimization:** `PassManager` executes staged `O0`–`O3` pipelines and capability-driven target lowerings as pure Kleisli `TypedCompilerPass` / `Endo[ProvenGraph[AcyclicSortedPhase]]` arrows over frozen `ProvenGraph` snapshots with oscillation rollback (`run_proven`, `run_checked`, `prove_grounded_pipeline`), covering op-name/layout canonicalization (`CanonicalizeOpNamesPass`), capability-driven composite NN decomposition (`DecomposeCompositeNNOpsPass`), polyfill lowering, shape/dtype inference, constant folding, CSE, DCE, control-flow simplification, parallel scan, operator fusion, buffer allocation, loop tiling/unrolling, vectorization, batch norm folding, mixed precision, quantization, and SPMD partitioning.
- **Python Emission & CST Transpilation:** Emits idiomatic source code for target frameworks or directly rewrites syntax trees across framework dialects.
- **Hardware & Edge Emission:** Translates computation graphs into CUDA `.cu`, ROCm HIP, Metal MSL, C++17, WGSL compute shaders, WASM SIMD kernels, ONNX models, and StableHLO/MLIR artifacts.

## Advanced Transformations and Distributed Support

The engine supports a comprehensive suite of algebraic contracts, optimizations, and parity features across backends:
- **Ecosystem Dialect Contracts (`ml_switcheroo_compiler.contracts`):** Parametric `FrontendDialectContract` (`SpatialLayout`, `StateParadigm`, `FunctionalizedModule`, `RNGDisciplineWitness`), fallible `CheckedIso[A, B]` witnesses, `BackendAlgebraBundle`, bidirectional N-to-M conversion (`convert_between_dialects`, `convert_tensor_between_dialects` with `NCHW` $\leftrightarrow$ `NHWC` spatial layout permutation), whole-module proven AoT tracing (`trace_functionalized_module_to_proven_graph` $\rightarrow$ `Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]`), and round-trip/commutativity law verifiers.
- **Closed Algebraic Errors & Canonical Op ADTs:** 11-variant `CompilerDomainError` sum type (`core/errors.py`) with `assert_never`-enforced formatting (`format_compiler_domain_error`) and imperative boundary projection (`to_compiler_boundary_exception`, `raise_compiler_boundary`), paired with the closed `CanonicalOp` ADT (`backends/op_adt.py`) and exhaustive `evaluate_canonical_op` dispatch.
- **`jit` Compilation, `disable_jit`, & Symbolic `eval_shape`:** PyTree-aware `jit` compilation with `(fun_id, static_args, treedef, input_specs, backend, device, keep_unused)` caching, `ContextVar`-scoped `disable_jit()`, inline `grad(jit(f))` / `jit(grad(f))` composition, and zero-allocation symbolic shape inference via `eval_shape` / `eval_shape_result` (`ml_switcheroo_compiler.grad`).
- **Domain-Factored Backend Typeclasses & Static Protocols:** Parameterized GHC-style capability protocols and Minimal Complete Definitions (`CoreEagerTypeclass`, `MinimalCoreEagerPrimitives`, `ComparisonAndLogicDictionary`, `ExtendedMathDictionary`, `ShapeAndIndexingDictionary`, `SpectralLinalgDictionary`, `NeuralNetKernelDictionary`, `CollectivesDictionary`, `CodeEmitterTypeclass`, `AOTCompilerTypeclass`), cohesive `<= 25`-member Array API protocols (`backends/module_protocols.py`, `backends/static_module_bindings.py`), 13 snapshot-grounded `backends/*/_runtime_protocol.py` live tables, and 19 `__getattr__`-free `snapshot_stubs.pyi` stubs verified with `NonEmpty[CompilerDomainError]` accumulation and executable algebraic law suites via `scripts/verify_typeclasses.py`.
- **Phase-Indexed Compiler Optimizations:** Kleisli `TypedCompilerPass` pipelines (`transforms/typeclasses.py`, `transforms/pass_manager.py`) covering `CanonicalizeOpNamesPass` (`NHWC`/`HWIO` $\leftrightarrow$ `NCHW`/`OIHW` layout adaptation), capability-driven `DecomposeCompositeNNOpsPass`, DCE, CSE, Constant Folding, Operator Fusion, Loop Tiling & Unrolling, Buffer Allocation & Graph Scheduling, Vectorization, Batch Normalization folding, Parallel Scan, Mixed Precision casting, Quantization passes (PTQ, QAT, and INT8/INT4 lowering), and SPMD partitioning (`PassManager`).
- **Foreign Graph Ingestion:** Ingest external framework computation graphs directly into `LogicalGraph` via `ingest_torch_fx` (PyTorch `torch.fx.GraphModule`), `ingest_jaxpr` (JAX `jaxpr`), and `ForeignCall` nodes without manual rewrites.
- **Model Serialization & Wire Codecs:** First-class model export, weight serialization, and round-trip-verified codecs supporting SafeTensors (`SafetensorsWeightFormat`), HDF5 (`h5py`), NumPy (`npz`), Python Pickle, `FrozenTensorArchive` (`serialization/codecs.py`), JSON/YAML/bytes IR codecs (`serialization/ir_format.py`), and TensorFlow SavedModel Protobuf (`export_api`).
- **Diagnostics, Profiling & Benchmarking Suite:** Integrated FLOP counter (`flop_counter`), peak memory profiler (`memory_profiler`), automated NaN/Inf numerical anomaly detection (`numerical_anomaly`), live shape debugging (`shape_debugger`), architectural layer inspection (`summary`), and declarative cross-backend workload benchmarking (`ml_switcheroo_compiler.benchmarks.BenchmarkOrchestrator`).
- **Automatic Differentiation:** Full support for `jvp` / `jvp_result` (Forward-Mode), `vjp` / `vjp_result` / `grad` / `backward` (Reverse-Mode), total proven-graph AD (`grad_proven`, `jvp_proven`, `hvp_proven`), higher-order derivatives (`hessian`, `hvp`, `jacfwd`, `jacrev`, `nth_order_grad`), `DifferentiableOpDictionary` MCDs (`from_jvp`, `from_vjp`, `from_jvp_and_transpose`, `from_graph_rules`) with cotangent monoids (`ScalarTangentElem`, `GraphCotangentElem`) and adjoint-law verification (`verify_jvp_vjp_adjoint_law`), end-to-end VJP/JVP rules across window pooling (`ReduceWindow`), indexing (`Take`/`Gather`, `TakeAlongAxis`, multi-output `Split`), convolutions (`ConvGeneralDilated`), and composite NN blocks (`RMSNorm`, `LayerNormalization`, `BatchNormalization`, `Silu`, `GeGLU`, `SwiGLU`, `RoPE`, `ScaledDotProductAttention`, `MultiHeadAttention`, `GroupedQueryAttention`), dynamic programming (Knapsack) memory-budgeted checkpointing, binomial rematerialization schedules, and scoped `custom_jvp` / `custom_vjp` hooks.
- **Distributed Topologies, Sharding Lattice & Edge Mesh:** Device meshes (`DeviceMesh`), layout maps (`LayoutMap`), `PartitionSpec` sharding and `BoundedLattice` sharding transitions (`distributed/sharding_lattice.py`), host collectives (`all_reduce`, `all_gather`, `reduce_scatter`, `broadcast` in `distributed/host_collectives.py` & `distributed/collectives.py`, plus `shard_tensor` in `ops/distributed_ops.py`), and browser-to-browser P2P WebRTC data channels.

## Core Execution Modes

The engine supports four distinct execution and translation paradigms:

- **Eager-via-IR Mode (Unified Proven Dispatch):** Immediate-execution path routed via `ml_switcheroo_compiler.ops.dispatcher` and `ml_switcheroo_compiler.interpreter.eager_ir` (`evaluate_eager_op_ir`, `evaluate_eager_submodule_ir`), minting a single-op `ProvenGraph[AcyclicAndSchemaPhase]` (with `ContextVar`-scoped audit telemetry via `eager_ir_audit_scope` and `get_eager_ir_step_count`) and evaluating it via `evaluate_graph` against the active backend's verified `StaticEagerBackendAdapter` / `CoreEagerDictionary` (`numpy`, `pure_python`, `pytorch`, `jax`, `tensorflow`, `keras`, `mlx`, `dask`, or domain-eager backends) backed by static `<= 25`-member protocols and pure-Python reference helpers in `ml_switcheroo_compiler.backends.eager` (with zero global NumPy dependency).
- **Graph Interpreter Mode (Direct & Reader-Style IR Evaluation):** Direct topological execution of `LogicalGraph` / `ProvenGraph` structures via `ml_switcheroo_compiler.interpreter.evaluator.evaluate_graph`, pure dictionary-passing Reader evaluation (`ml_switcheroo_compiler.interpreter.typeclass_evaluator`: `evaluate_graph_with_typeclass`, `evaluate_graph_with_env`, `evaluate_tensor_graph`), and closed `CanonicalOp` ADT evaluation (`backends/op_adt.py:evaluate_canonical_op`) without intermediate code generation.
- **Graph Mode (Traced & `jit`-Compiled):** Tracing execution path using `ProxyTensor`, `TracerSession`, `trace_callable_to_proven_graph`, and `ContextVar`-isolated `TracerTape` / `TracingState` (`ml_switcheroo_compiler.tracing`) plus `jit` / `eval_shape` / `eval_shape_result` (`ml_switcheroo_compiler.grad.jit`), optimizing the resulting `ProvenGraph` via Kleisli `TypedCompilerPass` stages in `PassManager` before lowering to target emitters.
- **CST Transpilation Mode (Direct Source-to-Source):** Static, whitespace-preserving syntax rewriting via `ml_switcheroo_compiler.backends.cst_transpiler.transpile_source` across framework dialects.

## Ecosystem Dependency Graph

### 1. Five-Tier Ecosystem Architecture

`zero-zoo` (Tier 5) validates float-for-float numerical equivalence across `zero-jax`, `zero-flax`, `zero-pax`, `zero-pytorch`, `zero-keras`, `zero-tensorflow`, and `zero-mlx`, and executes end-to-end data pipeline tests against `zero-grain`.

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 24, 'rankSpacing': 32, 'wrappingWidth': 285, 'padding': 12}}}%%
flowchart TD
    ZZ["<b>Tier 5 · zero-zoo (Model Zoo)</b><br/>Golden-seed training &amp; .allclose()<br/>float equivalence + pipeline tests"]

    JAX_FAM["<b>Tiers 3–4 · JAX &amp; Data Stack</b><br/>zero-jax · zero-flax · zero-pax<br/>zero-optax · zero-chex<br/>zero-orbax · zero-grain"]
    OOP_FAM["<b>Tiers 3–4 · OOP Framework Shells</b><br/>zero-pytorch · zero-keras<br/>zero-tensorflow · zero-mlx"]

    COMP["<b>Tier 2 · ml-switcheroo-compiler (v0.0.7)</b><br/>Tensor Hierarchy · Dialect Contracts<br/>Eager-via-IR · CompilerDomainError<br/>Tracer · jit · AD · Kleisli PassManager"]

    IR_SNAP["<b>Tiers 0–1 · Core Foundations</b><br/><b>ml-switcheroo-types (v0.0.2)</b><br/><b>ml-switcheroo-ir (v0.0.12)</b><br/>LogicalGraph · ProvenGraph · Shapes<br/><b>ml-ecosystem-snapshots (v0.0.11)</b><br/>Static API Schema &amp; Manifests"]
    BACKENDS["<b>Registered Internal Backends (23)</b><br/><b>Dense (8):</b> numpy · pure_python<br/>pytorch (torch) · jax · mlx<br/>keras · tensorflow · dask<br/><b>Domain (6):</b> cupy · numba<br/>sparse (sparse_coo) · awkward<br/>dpnp · pyarrow_compute<br/><b>Native &amp; Edge (9):</b> cuda · rocm<br/>metal · llvm_cpp · webgpu<br/>edge_wasm_simd · edge_webgl<br/>edge_onnx · edge_stablehlo"]

    ZZ -.->|"Parity &amp; Pipeline Tests"| JAX_FAM
    ZZ -.->|"Float Equivalence"| OOP_FAM
    JAX_FAM -->|"FrontendDialectContract"| COMP
    OOP_FAM -->|"State Lift &amp; Dispatch"| COMP
    COMP -->|"Depends On"| IR_SNAP
    COMP -->|"Isolated Backend Dispatch"| BACKENDS

    style ZZ fill:#14532d,color:#ffffff,stroke:#4ade80,stroke-width:2px
    style COMP fill:#9a3412,color:#ffffff,stroke:#fb923c,stroke-width:2.5px
    style IR_SNAP fill:#1e3a8a,color:#ffffff,stroke:#60a5fa,stroke-width:2px
```

### 2. JAX & Data Shell Package Dependencies

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 20, 'rankSpacing': 28, 'wrappingWidth': 230, 'padding': 10}}}%%
flowchart TD
    ZF["<b>zero-flax</b><br/>Neural networks"]
    ZPX["<b>zero-pax</b><br/>Large-scale training"]
    ZO["<b>zero-optax</b><br/>Gradient optimizers"]
    ZOB["<b>zero-orbax</b><br/>Checkpointing"]
    ZJ["<b>zero-jax</b><br/>jit · grad · vmap"]
    ZC["<b>zero-chex</b><br/>Assertions &amp; PyTrees"]
    ZG["<b>zero-grain</b><br/>Data pipelines"]
    COMP1["<b>ml-switcheroo-compiler</b><br/>Tier-2 Compilation Core"]

    ZF --> ZO & ZJ & ZOB
    ZPX --> ZJ
    ZPX ~~~ ZG
    ZO --> ZJ & ZC
    ZJ --> ZC & COMP1
    ZC & ZOB & ZG --> COMP1

    style COMP1 fill:#9a3412,color:#ffffff,stroke:#fb923c,stroke-width:2.5px
```

### 3. Stateful & OOP Shell Package Dependencies

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 20, 'rankSpacing': 28, 'wrappingWidth': 230, 'padding': 10}}}%%
flowchart TD
    ZT["<b>zero-tensorflow</b><br/>TensorFlow v2 API"]
    ZK["<b>zero-keras</b><br/>Keras 3 API"]
    ZP["<b>zero-pytorch</b><br/>torch &amp; nn.Module"]
    ZM["<b>zero-mlx</b><br/>Apple MLX API"]
    COMP2["<b>ml-switcheroo-compiler</b><br/>Tier-2 Compilation Core"]

    ZT --> ZK
    ZK & ZP & ZM --> COMP2

    style COMP2 fill:#9a3412,color:#ffffff,stroke:#fb923c,stroke-width:2.5px
```

## Internal Backends

Execution and code emission are delegated to 23 isolated backends registered dynamically via `BackendRegistry` (`@register_backend`):

### Dense `CORE_EAGER` & Source Backends
- **`numpy`**: Isolated NumPy & SciPy vectorized CPU execution and code generation backend.
- **`pure_python`**: Zero-dependency reference pure-Python execution and code generation backend.
- **`pytorch` (`torch`)**: PyTorch eager execution, `torch.fx` ingestion, and `torch.nn.Module` generation backend.
- **`jax`**: Functional JAX array execution, `jaxpr` ingestion, and code generation backend.
- **`mlx`**: Apple Silicon MLX execution and functional module generation backend.
- **`keras`**: Modern Keras 3 execution and model generation backend.
- **`tensorflow`**: TensorFlow execution and graph generation backend.
- **`dask`**: Lazy distributed Dask Array task graph backend.

### Domain-Specialized `DOMAIN_EAGER` Backends
- **`cupy`**: GPU-accelerated array computing backend for NVIDIA hardware.
- **`numba`**: JIT-compiled `@njit` kernel execution and generation backend.
- **`sparse` (`sparse_coo`)**: Coordinate-format (COO) multidimensional sparse tensor backend.
- **`awkward`**: Awkward Array backend for ragged, nested, and variable-sized structures.
- **`dpnp`**: Intel oneAPI Data Parallel NumPy (SYCL) CPU/GPU acceleration backend.
- **`pyarrow_compute`**: Apache Arrow Compute backend for columnar tensor operations.

### Hardware & Edge Native Backends
- **`llvm_cpp`**: Vectorized C++17 and LLVM CPU kernel code generation backend.
- **`cuda`**: Native NVIDIA CUDA (`.cu`) kernel code generation backend.
- **`rocm`**: Native AMD ROCm/HIP GPU kernel code generation backend.
- **`metal`**: Apple Silicon Metal Shading Language (MSL) compute shader backend.
- **`webgpu` (`edge_wgsl`)**: In-browser GPU compute shader (WGSL) and JS harness emitter.
- **`edge_wasm` (`edge_wasm_simd`)**: Standalone C++/WASM SIMD (`v128`) kernel emitter.
- **`edge_webgl`**: Fallback in-browser WebGL 2.0 fragment-shader compute emitter.
- **`edge` (`edge_onnx`)**: Dependency-free ONNX wire-format model serializer.
- **`edge_stablehlo`**: OpenXLA StableHLO text and MLIR bytecode emitter.

---

## Command-Line Interface (CLI)

The package installs the `ml-switcheroo-compiler` (and `ml_switcheroo_compiler`) CLI entrypoint:

```bash
# Display compiler version
ml-switcheroo-compiler --version

# List all registered backend identifiers
ml-switcheroo-compiler backends

# Transpile or compile a Python model file to a target framework or edge backend
ml-switcheroo-compiler compile model.py --target jax -o model_jax.py
ml-switcheroo-compiler compile model.py --target webgpu -o model.wgsl.js
ml-switcheroo-compiler compile model.py --target edge_wasm_simd -o model.cpp
```

---

## Development & Testing

This project enforces strict environment isolation for testing to prevent C++ symbol namespace and memory allocator collisions across machine learning frameworks (e.g., PyTorch, TensorFlow, JAX).

To run tests locally, use `tox` combined with `tox-uv` for fast virtual environment resolution:

```bash
pip install tox tox-uv
```

Execute the isolated `tox` test matrix (covering the 11 framework environments configured in `tox.ini`; 15 optional backend extras are available in `pyproject.toml`):

```bash
tox
```

To run specific isolated backend environments:

```bash
tox -e jax,torch
```

The repository enforces module-level isolation via `pytest-xdist` and requires true 100% statement, branch, function, and docstring coverage with zero `# pragma: no cover` exclusions. When running `pytest` directly, use load-file distribution:

```bash
pytest -n auto --dist loadfile
```

To run the headless JavaScript / WASM / WebGPU / Playground test suite:

```bash
node --test tests_js/*.js
```

---

## Related Projects

| Name | Description | CI Shields |
|---|---|---|
| [`ml-ecosystem-snapshots`](https://github.com/SamuelMarks/ml-ecosystem-snapshots) | Static API extraction and schema formalization for major ML frameworks. | [![CI](https://github.com/SamuelMarks/ml-ecosystem-snapshots/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/ml-ecosystem-snapshots/actions/workflows/ci.yml) |
| [`ml-switcheroo-ir`](https://github.com/SamuelMarks/ml-switcheroo-ir) | The core dependency-free IR for the ml-switcheroo model translation ecosystem. | [![CI](https://github.com/SamuelMarks/ml-switcheroo-ir/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/ml-switcheroo-ir/actions/workflows/ci.yml) |
| [`zero-chex`](https://github.com/SamuelMarks/zero-chex) | Chex is a library of utilities for helping to write reliable JAX code. | [![CI](https://github.com/SamuelMarks/zero-chex/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-chex/actions/workflows/ci.yml) |
| [`zero-flax`](https://github.com/SamuelMarks/zero-flax) | Flax is a neural network library for JAX that is designed for flexibility. | [![CI](https://github.com/SamuelMarks/zero-flax/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-flax/actions/workflows/ci.yml) |
| [`zero-grain`](https://github.com/SamuelMarks/zero-grain) | Library for reading and processing ML training data. | [![CI](https://github.com/SamuelMarks/zero-grain/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-grain/actions/workflows/ci.yml) |
| [`zero-jax`](https://github.com/SamuelMarks/zero-jax) | Composable transformations of Python+NumPy programs: differentiate, vectorize, JIT to GPU/TPU, and more | [![CI](https://github.com/SamuelMarks/zero-jax/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-jax/actions/workflows/ci.yml) |
| [`zero-keras`](https://github.com/SamuelMarks/zero-keras) | Deep Learning for humans | [![CI](https://github.com/SamuelMarks/zero-keras/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-keras/actions/workflows/ci.yml) |
| [`zero-mlx`](https://github.com/SamuelMarks/zero-mlx) | MLX: An array framework for Apple silicon | [![CI](https://github.com/SamuelMarks/zero-mlx/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-mlx/actions/workflows/ci.yml) |
| [`zero-optax`](https://github.com/SamuelMarks/zero-optax) | Optax is a gradient processing and optimization library for JAX. | [![CI](https://github.com/SamuelMarks/zero-optax/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-optax/actions/workflows/ci.yml) |
| [`zero-orbax`](https://github.com/SamuelMarks/zero-orbax) | Orbax provides common checkpointing and persistence utilities for JAX users | [![CI](https://github.com/SamuelMarks/zero-orbax/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-orbax/actions/workflows/ci.yml) |
| [`zero-pax`](https://github.com/SamuelMarks/zero-pax) | Pax is a Jax-based machine learning framework for training large scale models. Pax allows for advanced and fully configurable experimentation and parallelization, and has demonstrated industry leading model flop utilization rates. | [![CI](https://github.com/SamuelMarks/zero-pax/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-pax/actions/workflows/ci.yml) |
| [`zero-pytorch`](https://github.com/SamuelMarks/zero-pytorch) | Tensors and Dynamic neural networks in Python with strong GPU acceleration | [![CI](https://github.com/SamuelMarks/zero-pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-pytorch/actions/workflows/ci.yml) |
| [`zero-tensorflow`](https://github.com/SamuelMarks/zero-tensorflow) | An Open Source Machine Learning Framework for Everyone | [![CI](https://github.com/SamuelMarks/zero-tensorflow/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-tensorflow/actions/workflows/ci.yml) |
| [`zero-zoo`](https://github.com/SamuelMarks/zero-zoo) | Golden seed model zoo proving ground validating float-for-float equivalence across all frontends and backends. | [![CI](https://github.com/SamuelMarks/zero-zoo/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-zoo/actions/workflows/ci.yml) |

---

## License

Licensed under either of

- Apache License, Version 2.0 (LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0)
- MIT license (LICENSE-MIT or https://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
