**Current Repository Context:** You are viewing the unified architecture documentation from within the `ml-switcheroo-compiler` repository (`v0.0.7`).

# Abstract ML Machine Ecosystem Architecture

*Note: This architecture document is shared across all repositories in the `zero-*` and `ml-switcheroo-*` ecosystem to provide comprehensive technical context on how the frameworks interoperate.*

## The N-to-M Translation Problem

The Abstract ML Compiler ecosystem is designed to solve the $N \times M$ translation problem in Machine Learning. Instead of writing bespoke translators for every framework (JAX, PyTorch, Keras, TensorFlow, MLX) to every target (WASM, WebGPU, CUDA, ROCm, Metal, LLVM/C++, ONNX, StableHLO), we trace or parse $N$ frontends into a strictly defined Intermediate Representation (IR), which is then consumed by $M$ backends.

This achieves a source-to-source and source-to-browser compilation pipeline utilizing strictly controlled, lightweight core dependencies (`ml-switcheroo-types` `v0.0.2`, `ml-ecosystem-snapshots` `v0.0.11`, `ml-switcheroo-ir` `v0.0.12`, `libcst`, `pydantic`, and `h5py`, with zero runtime YAML/JSON data files, zero `pyyaml`, and zero runtime framework or global `numpy` lock-in; all array and hardware runtimes are optional and strictly isolated inside their respective backend packages).

## Ecosystem Repository Taxonomy

The ecosystem is strictly hierarchical. Circular dependencies are forbidden. The repositories are organized into tiers:

```mermaid
graph TD
    subgraph Tier 1: Core Definitions & Grounding
        IR[ml-switcheroo-ir]
        SNAP[ml-ecosystem-snapshots]
    end

    subgraph Tier 2: Algebraic Compiler, Tracing & AD Engine
        COMP[ml-switcheroo-compiler]
    end

    subgraph Tier 3: Functional & Data Foundations
        ZJ[zero-jax]
        ZC[zero-chex]
        ZG[zero-grain]
        ZOB[zero-orbax]
    end

    subgraph Tier 4: Neural Networks & Frontends
        ZF[zero-flax]
        ZP[zero-pytorch]
        ZK[zero-keras]
        ZT[zero-tensorflow]
        ZM[zero-mlx]
        ZPX[zero-pax]
        ZO[zero-optax]
    end

    subgraph Tier 5: Verification
        ZZ[zero-zoo]
    end

    COMP -->|Depends On| IR
    COMP -.->|Schema Grounding| SNAP

    ZJ -->|Depends On| COMP
    ZO -->|Depends On| ZJ
    ZC -->|Depends On| COMP
    ZG -->|Depends On| COMP
    ZOB -->|Depends On| COMP
    ZJ -->|Depends On| ZC
    ZO -->|Depends On| ZC

    ZF -->|Depends On| ZJ
    ZF -->|Depends On| ZO
    ZF -->|Depends On| ZOB
    ZP -->|Depends On| COMP
    ZK -->|Depends On| COMP
    ZT -->|Depends On| ZK
    ZM -->|Depends On| COMP
    ZPX -->|Depends On| ZJ

    ZZ -.->|Tests| ZJ
    ZZ -.->|Tests| ZF
    ZZ -.->|Tests| ZP
    ZZ -.->|Tests| ZK
    ZZ -.->|Tests| ZT
    ZZ -.->|Tests| ZM
    ZZ -.->|Tests| ZPX
    ZZ -.->|Tests| ZG
```

### 1. `ml-switcheroo-ir` & `ml-ecosystem-snapshots` (Tier 1)
- **`ml-switcheroo-types` (`v0.0.2`)**: Shared Tier-0 algebraic types, `DType`/`Device` primitives, PyTree typeclasses, partial isomorphisms, sharding lattices, and ODL schemas.
- **`ml-switcheroo-ir` (`v0.0.12`)**: The universal, canonical dialect. Defines `LogicalNode`, `LogicalGraph`, `TensorShape`, `TensorSpec`, `PartitionSpec`, `ZeroTangent`, `NoTangent`, `resolve_canonical_op_domain`, and `topological_sort`, alongside cumulative phantom-typed `ProvenGraph[PhaseT]` proofs (`AcyclicSortedPhase`, `SchemaValidPhase`, `ShardingValidPhase`, `GroundedPhase`, `AcyclicAndSchemaPhase`, `AcyclicSchemaShardingPhase`, `FullyVerifiedPhase`, `prove_acyclic_sorted`, `upgrade_to_schema_valid`, `prove_fully_verified`), algebraic typeclasses and total containers (`Result`/`Ok`/`Err`, `Validation`/`Valid`/`Invalid`, `NonEmpty`, `Eq`, `Ord`, `HashableWitness`, `Pretty`, `Semigroup`, `Monoid`, `Semiring`, `Ring`, `BoundedLattice`, `Endo`, `EndoRewrite`, `Codec`, `CodecError`), closed normal-form attribute projection (`AttrTerm`, `AttrMap`, `AttrSeq`, `AttrModel`), refined domain primitives (`NodeId`, `OpName`, `IrDomainError`), Tier-1 symbolic shape algebra (`ml_switcheroo_ir.shapes`: `SymNode`, `SymInt`, `SymVar`, `SymConst`, `Polynomial`, `DIMENSION_SEMIRING`, `SymbolicConstraintTracker`), and ONNX/MLIR/WGSL schema catalogs without heavyweight external dependencies.
- **`ml-ecosystem-snapshots` (`v0.0.11`)**: Static API extraction, consolidated `compiler_manifests` JSON catalogs, and versioned schema catalogs grounding backend mappings, stub generation, and parameter verification against real upstream frameworks.

### 2. `ml-switcheroo-compiler` (Tier 2)
The computational heart of the ecosystem (PEP 561 typed via `src/ml_switcheroo_compiler/py.typed`). See [Compiler Architecture Deep Dive](#compiler-architecture-deep-dive) below.

### 3. Frontends (`zero-*`) (Tiers 3 & 4)
**Crucial Architecture Note regarding `zero-*` repositories:** The `zero-*` codebases are independent, lightweight frontend API shells. Every `zero-*` repository depends directly or transitively on `ml-switcheroo-compiler` as its core execution and compilation backend and formalizes its dialect interface via `FrontendDialectContract` (`ml_switcheroo_compiler.contracts`).

**The "No Math in Frontends" Rule:** All mathematical implementations, array allocations, gradient tracking logic, and computation graph building inside the `zero-*` repos are forbidden and must delegate to the compiler. The `zero-*` repos purely handle framework-specific API routing, argument parsing (handling kwargs like `dim` vs `axis`), exception mimicry, and syntactic sugar.

* **`zero-jax`**: Mimics the JAX API (`jnp`, `lax`, `jit`, `grad`, `vmap`). Uses PyTree flattening (`StateParadigm.PURE_PYTREE`) to route state safely into the compiler tape.
* **`zero-pytorch`, `zero-keras`, `zero-tensorflow`, `zero-mlx`**: Mimic eager, object-oriented, or tree-module semantics (`STATEFUL_OOP` / `TREE_MODULE`). They dynamically lift mutable states (like `nn.Parameter` or `tf.Variable`) into purely functional graph inputs/outputs via `FunctionalizedModule` and the compiler's internal `lift_state` pass.

### 4. `zero-zoo` (Tier 5)
The proving grounds. Contains identical architectural definitions (MLP, CNN, NanoGPT, Gemma 4, Qwen 3) written across all frontends. Headless CI pipelines train these deterministically for 10 steps to assert `.allclose()` float-for-float equivalence ("Golden Seed" testing) across all simulated frameworks and final backend compilations.

---

# Compiler Architecture Deep Dive

The `ml-switcheroo-compiler` repository defines the core architecture mapping frontends to backends.

## 1. API Boundaries, Dialect Contracts & Core Structures

### The Universal Tensor Hierarchy & Curated Root Exports
Packaged as a PEP 561 typed library (`src/ml_switcheroo_compiler/py.typed`), the root namespace (`ml_switcheroo_compiler`) exports the unified tensor hierarchy alongside its curated algebraic spine (`contracts`, `ProvenGraph`, `Result`, `Validation`, `NonEmpty`, `CompilerDomainError`, `TypedCompilerPass`, `DifferentiableOpDictionary`, `CoreEagerTypeclass`, `PyTreeNodeTypeclass`, and wire `Codec`s):
- **`Tensor`**: Serves as the unified multidimensional backend array. Frontends wrap this class (e.g., `zero_torch.tensor.Tensor` holds `ml_switcheroo_compiler.Tensor` as `.data`, and `zero_jax.numpy.ndarray` wraps it). Implements `shape`, `dtype`, `device`, `requires_grad`, and full Python magic methods, and registers into an identity-keyed weak live-tensor table (`O(1)` eviction on garbage collection without `gc.get_objects()` heap scans).
- **`RaggedTensor`**: Represents non-uniform, nested tensor dimensions with ragged row splits.
- **`SparseTensor`**: Implements sparse tensor representations (coordinate list / COO) for memory-efficient sparse linear algebra.
- **`TensorArray`**: Supports dynamically indexable, growable, and writable sequences of tensors for loop execution and dynamic control flow.

Complementing the root tensor hierarchy, core data, type, PyTree, initialization, and stochastic abstractions live in dedicated compiler modules:
- **`Dataset` (`ml_switcheroo_compiler.core.dataset`)**: Core functional pipeline abstractions for batched tensor transforms and streaming data evaluation.
- **Core Algebraic Type & Device Witnesses (`core/dtype.py`, `core/type_promotion.py`, `core/device.py`)**: Total `parse_dtype_result`, `COMPILER_DTYPE_{EQ,ORD,STR_CODEC}`, `PromotionLatticeElem` / `COMPILER_DTYPE_PROMOTION_LATTICE` (`BoundedLattice` & `Monoid` with `BOTTOM` identity and `CONFLICT` top absorber), and `COMPILER_DEVICE_EQ`.
- **Open PyTree Utilities (`ml_switcheroo_compiler.tree_util`)**: Open `PyTreeNodeTypeclass` registry (`register_pytree_node`, `is_registered_pytree_node`), structural equality/hash/pretty witnesses (`TREE_DEF_EQ`, `TREE_DEF_HASH`, `TREE_DEF_PRETTY`), monoidal folding (`tree_fold_map`, `tree_all`, `tree_any`, `BOOL_ALL_MONOID`, `BOOL_ANY_MONOID`), and total traversals (`tree_map_result`, `tree_traverse_result`, `tree_traverse_validation`, `tree_unflatten_result`) backing `jit`, AD, and functional state lifting.
- **Stateless Initializers (`ml_switcheroo_compiler.nn`)**: Pure mathematical parameter initializers (`initializers.py`, e.g., `glorot_uniform`, `kaiming_normal`, `orthogonal`, `variance_scaling`) free of OOP layer state.
- **Stochastic Distributions & PRNG (`ml_switcheroo_compiler.random`)**: 28 continuous and 10 discrete probability distributions (`continuous/`, `distributions_discrete.py`), explicit PRNG state (`rng_uniform`), and `shuffle`.

### Ecosystem Dialect Contracts (`ml_switcheroo_compiler.contracts`)
Provides strictly parametric, frontend-blind algebraic witnesses for bidirectional $N$-to-$M$ framework interoperability without importing any `zero-*` package:
- **`CheckedIso[A, B]` (`contracts/iso.py`)**: Total fallible isomorphism (`to_target` / `from_target` returning `Result[CompilerDomainError, ...]`) with combinators (`identity_checked_iso`, `invert_checked_iso`, `compose_checked_iso`, `codec_to_checked_iso`) and round-trip law verifier (`verify_checked_iso_laws`).
- **`FrontendDialectContract[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]` (`contracts/frontend_dialect.py`)**: Complete 5-axis dialect contract declaring `SpatialLayout` (`NCHW` / `NHWC`), `StateParadigm` (`PURE_PYTREE` / `TREE_MODULE` / `STATEFUL_OOP`), `tensor_iso`, `dtype_codec`, `device_codec`, `functionalize_module` (`FunctionalizedModule` over `TensorTree`), and `RNGDisciplineWitness`, verified applicatively via `verify_frontend_dialect_laws`.
- **N-to-M Dialect Conversion & Proven Module Tracing (`contracts/conversion_pipeline.py`)**: `convert_tensor_between_dialects`, `convert_between_dialects` (`DialectConversionOutput`) with automatic 4D `NCHW` $\leftrightarrow$ `NHWC` spatial weight/activation permutation and target-aware `canonicalize_op_names_pass` + `decompose_composite_nn_ops_pass` lowering, `trace_functionalized_module_to_proven_graph` (`Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]`), and forward-equivalence verification (`verify_dialect_conversion_commutativity`).
- **`BackendAlgebraBundle[TensorT, DTypeT, DeviceT]` (`contracts/backend_algebra.py`)**: Unifies a backend's `CoreEagerTypeclass`, optional domain algebra dictionaries (`buffer`, `dtypes`, `comparison`, `math_ext`, `shape_idx`, `nn`, `linalg_spectral`, `collectives`), `code_emitter`, and `aot_compiler` with closed `CanonicalOp` dispatch (`evaluate_op`) and applicative law verification (`verify_backend_algebra_bundle`).

### Configuration & Context-Isolated State Management
The `ml_switcheroo_compiler.core.config.config` singleton controls execution flow (`eager_mode`, `backend`, `default_float_dtype`, `default_int_dtype`, `default_device`, `current_stream`, `seed`). Its backing `ConfigState` is stored in a `contextvars.ContextVar` with lazy per-thread initialization and copy-on-write property updates, ensuring spawned `threading.Thread` workers and concurrent `asyncio` tasks remain isolated. Environment variables (`SWITCHEROO_EAGER_MODE=1`, `SWITCHEROO_BACKEND=numpy`) configure defaults at startup.

### Closed Algebraic Error ADT & Boundary Exceptions (`ml_switcheroo_compiler.core.errors`)
Internal compiler pipelines communicate failures via total `Result[CompilerDomainError, T]` and `Validation[NonEmpty[CompilerDomainError], T]` values over a closed 11-variant algebraic sum type:
- **`FrontendOrIrFault`**: `IrUpstreamFault` (wrapping Tier-1 `IrDomainError`), `FrontendLiftFault`.
- **`MiddleEndFault`**: `PassExecutionFault`, `ShapeDTypeFault`, `AutodiffFault`.
- **`BackendOrRuntimeFault`**: `BackendCapabilityFault`, `BackendEmitFault`, `InterpreterEvalFault`, `DistributedTopologyFault`.
- **`InfraOrInvariantFault`**: `ArchiveCodecFault` (wrapping `CodecError`), `InvariantViolationFault`.
- **Exhaustive Formatting & Boundary Projection**: `format_compiler_domain_error`, `COMPILER_DOMAIN_ERROR_EQ`, and `COMPILER_DOMAIN_ERROR_PRETTY` enforce exhaustiveness via `assert_never`. At imperative Python boundaries, `to_compiler_boundary_exception` and `raise_compiler_boundary` project each variant into the structured `CompilerError` (`SwitcherooError`) exception hierarchy (`TracingError`, `CompilationError`, `EvaluationError`, `ShapeInferenceError`, `ShapeMismatchError`, `DTypePromotionError`, `DTypeValidationError`, `BackendNotSupportedError`, `UnimplementedMathError`, `AutodiffError`, `AutodiffLinkageError`, `SymbolicDifferentiationError`, `MissingJVPRuleError`, `FrontendBoundaryViolationError`, `BackendDecouplingError`, `DependencyViolationError`, `SnapshotGroundingError`), with every raised `CompilerError` carrying `.domain_error: CompilerDomainError`. The module also provides invariant narrowers (`require_invariant`, `require_not_none`, `require_instance`) and dunder-free introspectors (`describe_type_name`, `describe_module_name`, `describe_callable_name`).

## 2. Core Execution Engine Modes & Pathways

The compiler supports four primary execution and translation pathways:

```mermaid
flowchart TD
    FrontendCode["Python Frontend Code / FrontendDialectContract"] --> Choice{"Execution / Translation Pathway"}

    Choice -->|Direct Source Translation| CSTTranspiler["CST Transpiler / LibCST Engine"]
    CSTTranspiler --> OutputCode["Target Framework Code: PyTorch, JAX, MLX, etc."]

    Choice -->|Eager Mode Dispatch| Dispatcher["Unified Dispatcher & Eager-IR Bridge (evaluate_eager_op_ir)"]
    Dispatcher -->|"Mints ProvenGraph[AcyclicAndSchemaPhase]"| Evaluator
    Evaluator --> EagerOutputs["Backend-Native Eager Tensors"]

    Choice -->|Direct or Reader IR Eval| Evaluator["evaluate_graph / typeclass_evaluator / CanonicalOp ADT"]
    Evaluator --> InterpOutputs["Evaluated Concrete Tensors"]

    Choice -->|Graph Tracing / jit / eval_shape| Tracer["ProxyTensor & TracerSession (ContextVar Tape)"]
    Tracer --> IR["Tier-1 Unified IR: ProvenGraph[AcyclicSortedPhase]"]

    IR --> PassManager["Kleisli PassManager Pipeline (O0 - O3)"]
    PassManager --> OptimizedIR["Optimized ProvenGraph"]

    OptimizedIR --> BackendGenerators["Backend Generators / Hardware Compilers"]
    BackendGenerators --> TargetArtifacts["Python Source / WGSL / WASM / C++ / CUDA / ROCm / Metal / ONNX / StableHLO"]
```

### Unified Operation Dispatch & Eager-via-IR Mode
- **Unified Dispatcher (`ml_switcheroo_compiler.ops.dispatcher`)**: Centralizes execution-mode resolution (`is_eager_execution_active`) and single/multi-output routing (`dispatch_op`, `dispatch_multi_op`, `dispatch_backend_eager_op`, `dispatch_submodule_op`, `execute_eager_backend_op`) across eager execution and active graph tracing with zero direct `eager_mode` IR bypasses.
- **Eager-via-IR Lowering (`ml_switcheroo_compiler.interpreter.eager_ir`)**: Every eager operation constructs a 1-node `LogicalGraph(name="EagerStep")` with canonical `(domain, op_type)` resolved via `resolve_canonical_op_domain`, mints a `ProvenGraph[AcyclicAndSchemaPhase]` (`build_eager_proven_graph`), records `ContextVar`-isolated audit telemetry (`eager_ir_audit_scope`, `get_eager_ir_step_count`, `get_eager_ir_proven_graphs`, `reset_eager_ir_telemetry`), and evaluates through `evaluate_graph` (`evaluate_eager_op_ir`, `evaluate_eager_submodule_ir`) with re-entry protection (`_IN_EAGER_IR_EVAL`).
- **Static Eager Adapters & Reference Ops**: Eager operations execute through the active backend's verified `StaticEagerBackendAdapter` / `CoreEagerDictionary` (`numpy`, `pure_python`, `pytorch`, `jax`, `tensorflow`, `keras`, `mlx`, `dask`, or domain-eager backends) backed by cohesive `<= 25`-member Array API protocols (`backends/module_protocols.py`), reflection-free property resolution (`backends/static_module_bindings.py`), and 13 snapshot-grounded `backends/*/_runtime_protocol.py` tables, supplemented by pure-Python backend-agnostic reference kernels in `ml_switcheroo_compiler.backends.eager` (with zero global `numpy` or `scipy` imports outside `backends/numpy`).
- **Graph Interpreters (`interpreter/evaluator.py`, `interpreter/typeclass_evaluator.py`, `backends/op_adt.py`)**:
  - `evaluate_graph` traverses a `LogicalGraph` or `ProvenGraph` in topological order to evaluate operations on concrete inputs without intermediate code generation.
  - `evaluate_graph_with_typeclass`, `evaluate_graph_with_env` (`EvalEnv[TensorT]`), and `evaluate_tensor_graph` (`build_tensor_core_eager_dictionary`) evaluate `LogicalGraph` or `ProvenGraph[AcyclicSortedPhase]` in pure Reader/dictionary-passing style returning `Result[CompilerDomainError, dict[str, TensorT]]` with zero global `BackendRegistry` coupling.
  - `parse_node_to_canonical_op` and `evaluate_canonical_op` (`backends/op_adt.py`) decode IR nodes into a closed `CanonicalOp` sum type and dispatch exhaustively with `assert_never`.

### Graph Tracing Engine & `jit` / `eval_shape`
Constructs the Intermediate Representation by intercepting operations on proxy variables (`ml_switcheroo_compiler.tracing.ProxyTensor` / `OnDeviceTraceTensor`), resolving canonical `(domain, op_type)` pairs in `TracingNodeBuilder`, preserving symbolic N-D slicing/indexing (`core/_tensor_symbolic_indexing.py`, including `Ellipsis`, `None`/`Unsqueeze`, step slices, and traced `Gather`/`Take` indices) and multi-output `Split` nodes, and guarding `ProxyTensor.to_backend_array()` with `FrontendLiftFault`.
- **`ContextVar`-Isolated `TracerTape`, `TracerSession` & Proven Tracing**: Managed via `global_tracing_state` (`ml_switcheroo_compiler.tracing.state`), isolating `is_tracing`, `active_graph`, `graph_stack`, `constant_cache`, and `LoopOptions` across OS threads and `asyncio` tasks. `TracerSession` scopes deterministic traces, `trace_callable_to_proven_graph` traces callables into `Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]`, and `trace_functionalized_module_to_proven_graph` traces `FrontendDialectContract` modules directly into `Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]`.
- **`jit`, `disable_jit`, & Symbolic `eval_shape` (`ml_switcheroo_compiler.grad.jit`)**:
  - `jit` traces PyTree inputs once per `(fun_id, static_args, treedef, input_specs, backend, device, keep_unused)` cache key, runs `PassManager` optimizations (constant folding, CSE, DCE, and dead-input pruning), composes inline with nested `grad(jit(f))` / `jit(grad(f))`, and respects `ContextVar`-scoped `disable_jit()`.
  - `eval_shape` and total `eval_shape_result` perform zero-allocation symbolic shape/dtype propagation over `Tensor`, `TensorSpec`, or `TensorConfig` PyTrees using `ProxyTensor` without allocating concrete buffers.
- **Foreign Graph Ingestion**: External framework graphs ingest directly into `LogicalGraph` via `ingest_torch_fx` (`backends/pytorch/fx_ingest.py`), `ingest_jaxpr` (`backends/jax/jaxpr_ingest.py`), and `ForeignCall` IR nodes.

### Automatic Differentiation (AD)
Located in `ml_switcheroo_compiler.grad` and `ml_switcheroo_compiler.transforms.autodiff`:
- Reverse-mode (`grad`, `value_and_grad`, `backward`, `vjp`, `vjp_result`, `ir_grad`) and forward-mode (`jvp`, `jvp_result`, `jacfwd`) AD engines, total proven-graph AD entrypoints (`grad_proven`, `jvp_proven`, `hvp_proven`), and higher-order derivatives (`jacrev`, `hessian`, `hvp`, `nth_order_grad`).
- **Tangent Monoids, Differentiable Typeclasses & Complete Op Rules (`grad/typeclasses.py`, `transforms/autodiff_rules/`)**: `TangentKind`, `ScalarTangentElem` (`SCALAR_TANGENT_EQ`, `SCALAR_TANGENT_MONOID`), `GraphCotangentElem` (`build_graph_cotangent_monoid` eliding symbolic zero `Add` nodes), and `DifferentiableOpDictionary` Minimal Complete Definitions (`from_jvp`, `from_vjp`, `from_jvp_and_transpose`, `from_graph_rules`) with Hilbert-space adjoint verification (`verify_jvp_vjp_adjoint_law`), backed by declarative and custom VJP/JVP rules (`_custom_rules_common.py`, `_custom_rules_shape_window.py`, `_custom_rules_composite_nn.py`) covering zero-grad creation ops, `ReduceWindow`, `TakeAlongAxis`, `Take`/`Gather`, `BroadcastTo`/`BroadcastInDim`, `Repeat`, `Tile`, `Tril`/`Triu`, multi-output `Split`, `ConvGeneralDilated`, and composite NN blocks (`RMSNorm`, `LayerNormalization`, `BatchNormalization`, `Silu`, `GeGLU`, `SwiGLU`, `RoPE`, `ScaledDotProductAttention`, `MultiHeadAttention`, `GroupedQueryAttention`).
- Custom derivative hooks (`custom_jvp`, `custom_vjp`, `RegisterGradient`) backed by a bounded LRU and `ContextVar`-scoped callback registry (`ml_switcheroo_compiler.ir.callback_registry`).
- Memory-budgeted checkpointing (`checkpoint`, `remat`, `recompute_grad` in `grad/checkpointing.py`) implementing dynamic programming (Knapsack) and binomial rematerialization schedules.

### Higher-Order Control Flow
Implements universal cross-framework primitives (`cond`, `while_loop`, `scan`, `vmap`, `pmap`, `map_fn`, `associative_scan` under `ml_switcheroo_compiler.ops.control_flow`), lowering Python control flow into structured IR subgraphs without runtime loop-unrolling bloat.

### Concrete Syntax Tree (CST) Source-to-Source Transpiler
Located in `ml_switcheroo_compiler.backends.cst_transpiler`:
- Uses `libcst` (`transpile_source`, `ASTPatternMatcher`, `CSTTransformer`, `StateLiftingTransformer`) to perform whitespace- and comment-preserving static transpilation across frameworks without runtime graph tracing:
  - Framework import and symbol mapping (e.g., `torch.nn` $\leftrightarrow$ `jax.nn` $\leftrightarrow$ `mlx.nn`).
  - Rewriting positional/keyword differences (e.g., `dim` vs. `axis`, `keepdim` vs. `keepdims`).
  - Lifting stateful OOP classes into pure functional parameter PyTrees.

## 3. Unified Intermediate Representation (IR) Schema

### Tier-1 `ml-switcheroo-ir` (`v0.0.10`) Core Structures
All shared graph, node, proof-phase, and algebraic models are imported directly from `ml_switcheroo_ir` (never vendored or monkey-patched at runtime, preserving `model_config["extra"] == "forbid"`):
- **`LogicalGraph` (`IRGraph`) & `ProvenGraph[PhaseT]`**: Encapsulates module `inputs`, `outputs`, `input_specs`, `initializers`, `mesh`, `pipeline_topology`, `loop_options`, and `nodes: NodeDict` (`key == node.id` invariant). `ProvenGraph[PhaseT]` carries frozen, unforgeable phase proofs across `AcyclicSortedPhase` $\rightarrow$ `AcyclicAndSchemaPhase` $\rightarrow$ `AcyclicSchemaShardingPhase` $\rightarrow$ `FullyVerifiedPhase`.
- **`LogicalNode` (`IRNode`)**: Tracks individual operations with fields:
  - `id`: Unique node identifier.
  - `op_type`: Canonical operator string (e.g., `"Add"`, `"Conv"`, `"MatMul"`, `"ForeignCall"`).
  - `domain` / `version`: Operator domain namespace (e.g., `""`, `"ai.onnx"`) and opset version.
  - `inputs` / `outputs`: Ordered input and versioned output node IDs.
  - `attributes`: Validated `dict[str, AttributeValue]` (projected into closed `AttrTerm` normal forms for safe traversal and cloning).
  - `shape_metadata` / `shape`: Raw dimension tuple (`shape_metadata`) and `TensorShape` wrapper property (`shape`).
  - `dtype` / `output_specs`: Canonical `ml_switcheroo_ir.DType` and `list[TensorSpec]`.
  - `source_ast_ref`: Source file path, line number, and AST identifier for traceback localization (`backends/linker.py`).
  - `sharding`, `device`, `stream`: SPMD `PartitionSpec`, device placement, and execution stream metadata.
  - `subgraphs`: Scoped control-flow blocks (`dict[str, LogicalGraph]`, e.g., `"body"`, `"cond"`, `"then_branch"`, `"else_branch"`).
- **`ZeroTangent` / `NoTangent`**: Explicit IR representations for zero-gradient and non-differentiable execution paths.

### Compiler-Local IR Utilities (`ml_switcheroo_compiler.ir`)
- **Unified Shape System (`ir/shape_system.py`)**: Delegates `SymNode`, `SymInt`, `SymVar`, `SymConst`, `Polynomial`, `DIMENSION_SEMIRING`, and `SymbolicConstraintTracker` directly to Tier-1 `ml_switcheroo_ir.shapes`, extending them with `ShapeTracker`, `COMPILER_POLYNOMIAL_RING`, `COMPILER_BROADCAST_LATTICE`/`MONOID`, `COMPILER_SYM_NODE_REWRITE`, and total `Result`-returning shape transfers (`broadcast_shapes_result`, `broadcast_many_shapes_result`, `matmul_shape_result`, `normalize_axis_result`, `infer_compiler_op_specs_result`).
- **Narrowing, Cloning & Subgraph Stashing (`ir/core.py`)**: Type-safe helpers (`ensure_graph`, `ensure_graph_result`, `ensure_attrs`, `ensure_attr_val`, `ensure_attr_val_result`, `clone_logical_node`, `clone_logical_graph`) plus pure attribute-subgraph stashing (`stash_attribute_subgraphs`, `unstash_attribute_subgraphs`) and boundary synchronization (`sync_logical_graph_inplace`) for immutable `ProvenGraph` freezing.
- **State Mutation Functionalization (`ir/state.py`)**: `create_read_variable`, `create_assign_variable`, and `create_scatter_update` bridge OOP parameter mutations into pure functional dataflow.
- **Executable Algebraic Law Verifiers (`ir/law_verifiers.py`)**: QuickCheck-style witnesses (`verify_eq_laws`, `verify_ord_laws`, `verify_semigroup_laws`, `verify_monoid_laws`, `verify_semiring_laws`, `verify_ring_laws`, `verify_bounded_lattice_laws`, `verify_codec_roundtrip_laws`).

## 4. Middle-End Transformations (Kleisli Pass Manager)

Before lowering to source code or executable backends, `PassManager` (`ml_switcheroo_compiler.transforms.pass_manager`) and `transforms/typeclasses.py` execute optimization and inference passes as pure, phase-indexed Kleisli arrows `TypedCompilerPass[P1, P2]` (`ProvenGraph[P1] -> Result[CompilerDomainError, ProvenGraph[P2]]`) over frozen `ProvenGraph[AcyclicSortedPhase]` snapshots — avoiding in-place DAG corruption while validating invariants (`IRValidator`) and detecting cyclic oscillation for rollback (`run_until_converged`):

- **Kleisli & Monoid Combinators (`transforms/typeclasses.py`)**: `TypedCompilerPass`, `compose_typed_passes`, `lift_endo_to_acyclic_pass`, `lift_callable_to_typed_pass`, `typed_pass_to_proven_endo`, `fixpoint_endo_pass`, cumulative proof upgrades (`SCHEMA_PROOF_PASS`, `SHARDING_PROOF_PASS`, `build_grounding_proof_pass`, `prove_full_graph_pipeline`), and Tier-1 subgraph-aware recursion (`fold_logical_graph`, `rewrite_logical_graph_bottom_up`).
- **Frozen Pass Registries (`transforms/passes/__init__.py`)**: `REGISTERED_TYPED_PASSES` and `REGISTERED_PROVEN_ENDOS` back `PassManager.load_from_config()` for the staged `O0`–`O3` schedules in `transforms/passes/pass_pipeline.yaml`, with pure non-mutating execution (`run_proven`, `run_checked`, `to_typed_pass`, `to_proven_endo`, `to_fixpoint_endo`, `prove_grounded_pipeline`) and boundary-synced `run()`.

```mermaid
flowchart TD
    InputIR["ProvenGraph[AcyclicSortedPhase]"] --> Canonical["Stage 1: Frontend Canonicalization"]
    Canonical --> Algebraic["Stage 2: Algebraic Simplifications"]
    Algebraic --> LowLevel["Stage 3: Fusion, Scheduling & Distribution"]
    LowLevel --> OutputIR["Optimized ProvenGraph to Emitter"]

    subgraph Stage 1: Canonicalization & Inference Passes
        CN[canonicalize_op_names_pass / decompose_composite_nn_ops_pass]
        PL[polyfill_lowering_pass]
        SI[shape_inference_pass / dtype_inference_pass]
        TP[type_promotion_explicitizer_pass]
        BE[broadcast_explicitizer_pass]
        SL[lift_state_pass / StateLoweringPass]
        AT[axis_translation_pass]
        CN --> PL --> SI --> TP --> BE --> SL --> AT
    end

    subgraph Stage 2: Algebraic & Control-Flow Simplifications
        CF[constant_folding_pass]
        DCE[dead_code_elimination_pass]
        CSE[common_subexpression_elimination_pass]
        CFO[control_flow_optimization_pass]
        BNF[batch_norm_folding_pass]
        PS[parallel_scan_pass]
        CF --> DCE --> CSE --> CFO --> BNF --> PS
    end

    subgraph Stage 3: Low-Level, Distributed & Edge Passes
        OF[operator_fusion_pass]
        GS[GraphSchedulingPass]
        BA[BufferAllocationPass]
        SPMD[spmd_partitioning_pass]
        MP[mixed_precision_pass / quantization_pass]
        LT[loop_tiling_pass / loop_unrolling_pass]
        VEC[vectorization_pass]
        OF --> GS --> BA --> SPMD --> MP --> LT --> VEC
    end
```

### Canonicalization & Inference Passes (`transforms/passes/`)
- **`canonicalize_op_names_pass` (`CanonicalizeOpNamesPass`, `CANONICALIZE_OP_NAMES_TYPED_PASS`) & `decompose_composite_nn_ops_pass` (`DecomposeCompositeNNOpsPass`, `DECOMPOSE_COMPOSITE_NN_TYPED_PASS`)** *(target-aware lowering & dialect conversion)*: Normalizes operator aliases and domains via `resolve_canonical_op_domain`, lowers `ConvGeneralDilated -> Conv` (inserting `NHWC`/`HWIO` $\leftrightarrow$ `NCHW`/`OIHW` `Transpose` nodes for `NCHW`-only backends) and `ReduceWindow -> MaxPool` / `AveragePool`, and decomposes unsupported fused NN blocks (`RMSNorm`, `LayerNormalization`, `BatchNormalization`, `Gelu`, `Silu`, `GeGLU`, `SwiGLU`, `Softmax`, `LogSoftmax`, `RoPE`, `ScaledDotProductAttention`, `MultiHeadAttention`, `GroupedQueryAttention`, `OneHot`) into canonical array primitives driven by target backend capabilities.
- **`polyfill_lowering_pass`** *(pipeline `O0`–`O3`)*: Rewrites composite operations into canonical elementary primitives.
- **`type_promotion_explicitizer_pass` & `broadcast_explicitizer_pass`** *(pipeline `O0`–`O3`)*: Eliminates implicit casting and broadcasting by inserting explicit `Cast` and `BroadcastTo` nodes.
- **`shape_inference_pass` & `dtype_inference_pass`** *(standalone & post-mutation refresh in `run_until_converged`)*: Propagates static/symbolic dimensions and element types across nodes.
- **`lift_state_pass` / `StateLoweringPass` (`state_lowering_pass`)** *(standalone)*: Converts mutable state assignments into explicit functional graph inputs and outputs (and vice-versa).
- **`axis_translation_pass`** *(standalone)*: Injects `Transpose` nodes to reconcile differing tensor layouts (e.g., NCHW vs. NHWC).

### Target-Agnostic Optimizations
- **`constant_folding_pass` (`CONSTANT_FOLDING_TYPED_PASS`)** *(pipeline `O1`–`O3`)*: Pre-computes static subgraphs while guarding stateful and opaque custom-AD callback nodes.
- **`dead_code_elimination_pass` (`DCE_TYPED_PASS`)** *(pipeline `O1`–`O3`)*: Prunes unreferenced nodes from the IR graph.
- **`common_subexpression_elimination_pass` (`CSE_TYPED_PASS`)** *(pipeline `O2`–`O3`)*: Merges structurally identical operations via canonical hashing.
- **`control_flow_optimization_pass`** *(standalone)*: Simplifies constant branches and loop invariants.
- **`batch_norm_folding_pass`** *(standalone)*: Fuses batch normalization parameters into adjacent convolutional weights.
- **`parallel_scan_pass`** *(standalone)*: Rewrites associative prefix scans into logarithmic-depth parallel patterns.
- **`strip_offline_diagnostic_nodes_pass`** *(standalone)*: Strips offline diagnostic/inspection ops prior to deployment emission.

### Low-Level, Hardware & Distributed Passes
- **`operator_fusion_pass` (`HorizontalFusionPass`, `VerticalFusionPass`)** *(pipeline `O2`–`O3`)*: Fuses consecutive elementwise and reduction clusters using cost models.
- **`GraphSchedulingPass` (`graph_scheduling_pass`)** *(pipeline `O2`–`O3`)*: Computes memory-aware topological execution schedules.
- **`BufferAllocationPass` (`buffer_allocation_pass`)** *(pipeline `O2`–`O3`)*: Plans reuse-aware contiguous linear memory offsets for WebGPU and WASM runtimes.
- **`spmd_partitioning_pass` (`"spmd"`) & `inject_spmd_communication_pass`** *(pipeline `O3` / standalone)*: Partitions sharded graphs via `COMPILER_SHARDING_LATTICE` and injects collective operations (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`).
- **`mixed_precision_pass`** *(pipeline `O3`)*, **`quantization_pass` / `PTQPass` / `PTQCalibrationPass` / `QATFakeQuantizePass` / `IntegerQuantizationLoweringPass`** (`quantization.py`), **& `rematerialization_pass`** *(standalone)*: Handles FP16/BF16 casting, calibrated PTQ/QAT INT8/INT4 lowering (`QuantizationConfig`), and activation checkpointing.
- **`loop_tiling_pass` & `vectorization_pass`** *(pipeline `O3`)*, **& `loop_unrolling_pass`** *(standalone)*: Hardware-level transformations generating cache- and SIMD-friendly compute strides.

## 5. Distributed Runtime, Sharding Lattice & WebRTC Mesh

Located in `ml_switcheroo_compiler.distributed` and `ml_switcheroo_compiler.ops.distributed_ops`:

```mermaid
graph LR
    subgraph Host / Cloud Cluster
        DM[DeviceMesh] --> DP[DataParallel Strategy]
        DM --> MP[ModelParallel Strategy]
        DP --> Collectives["Host Collectives: all_reduce, all_gather"]
        MP --> Collectives
    end

    subgraph Edge & In-Browser Mesh
        PeerA["Browser / WASM Node A"] <-->|WebRTC DataChannels| PeerB["Browser / WASM Node B"]
        PeerB <-->|WebRTC DataChannels| PeerC["Browser / WebGPU Node C"]
        Signaling[WebRTC Signaling Server] -.-> PeerA
        Signaling -.-> PeerB
        Signaling -.-> PeerC
    end
```

- **Topologies & Sharding Lattice**: `DeviceMesh` organizes multi-dimensional hardware topologies; `DataParallel`, `ModelParallel`, `LayoutMap`, `ShardingSpec`, and `PartitionSpec` annotate tensors for SPMD partitioning, backed by the law-verified `BoundedLattice` in `distributed/sharding_lattice.py` (`ShardingLatticeElem`, `COMPILER_SHARDING_LATTICE`, `COMPILER_SHARDING_MONOID`, `infer_collective_transition`).
- **Distributed Collectives**: `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, and `broadcast` (`distributed/host_collectives.py` and `distributed/collectives.py`) alongside `shard_tensor` (`ops/distributed_ops.py`) and `distribute_tensor` (`distributed/__init__.py`) execute across host communicators or backend-native collectives.
- **WebRTC Edge Mesh**: Includes a WebRTC signaling protocol (`webrtc_signaling.py`) and browser collective layer (`backends/edge/distributed_webrtc/`), enabling peer-to-peer WebAssembly/WebGPU training without central parameter-server bottlenecks.

## 6. Emission Backends, Capability Typeclasses & Static Protocols

All 23 backends register dynamically via `@register_backend("name")` in `ml_switcheroo_compiler.backends.registry.BackendRegistry`.

### Domain-Factored GHC-Style Backend Typeclasses, MCDs & Closed `CanonicalOp` ADT
Defined across `backends/typeclasses.py`, `backends/algebra_{math,shape,linalg_nn}.py`, `backends/op_adt.py`, and `backends/hardware_compilers.py`, and enforced by `backends/typeclass_verifier.py` (`scripts/verify_typeclasses.py`):
- **`CapabilityKind`**: Closed backend capability traits (`CODE_EMIT`, `CORE_EAGER`, `DOMAIN_EAGER`, `AOT_COMPILE`, `HARDWARE_KERNEL`, `SERIALIZED_ARTIFACT`).
- **Core Eager Prelude & MCD (`backends/typeclasses.py`)**: `CoreEagerTypeclass[TensorT]` / `CoreEagerDictionary[TensorT]` (`Creation`, `ElementwiseUnary`, `ElementwiseBinary`, `LinearAlgebra`, `Reduction`) derivable from `MinimalCoreEagerPrimitives` via `derive_core_eager_dictionary`, alongside `CodeEmitterTypeclass`, `AOTCompilerTypeclass`, `BackendCapabilityBundle`, `verify_capability_bundle`, and `verify_core_eager_algebraic_laws`. Required across all 8 dense `CORE_EAGER` backends (`numpy`, `pure_python`, `pytorch`, `jax`, `tensorflow`, `keras`, `mlx`, `dask`), while specialized runtimes (`cupy`, `numba`, `sparse`, `dpnp`, `awkward`, `pyarrow_compute`) declare `DOMAIN_EAGER`.
- **Extended Domain Algebra Dictionaries & MCDs**:
  - `backends/algebra_math.py`: `BufferInteropDictionary`, `DTypeBijectionDictionary`, `ComparisonAndLogicDictionary` (derived from `MinimalComparisonPrimitives` via `derive_comparison_dictionary`), and `ExtendedMathDictionary` (derived from `MinimalExtendedMathPrimitives` via `derive_extended_math_dictionary`, verified by `verify_extended_math_laws`).
  - `backends/algebra_shape.py`: `ShapeAndIndexingDictionary` with structural involution/round-trip verification (`verify_shape_indexing_laws`).
  - `backends/algebra_linalg_nn.py`: `SpectralLinalgDictionary`, `NeuralNetKernelDictionary` (derived from `MinimalNNPrimitives` via `derive_nn_kernel_dictionary`, verified by `verify_nn_kernel_laws`), and `CollectivesDictionary`.
- **Closed `CanonicalOp` Sum-Type ADT (`backends/op_adt.py`)**: Partitioned algebraic op descriptors (`CreationOp`, `UnaryMathOp`, `BinaryMathOp`, `WhereSelectOp`, `ReductionOp`, `ReshapeOp`, `TransposeOp`, `FlipOp`, `ActivationOp`, `SoftmaxOp`) parsed via `parse_node_to_canonical_op` and evaluated exhaustively with `assert_never` via `evaluate_canonical_op` / `BaseGenerator.algebra_bundle()`.
- **Static Protocols, Runtime Symbol Tables & Catch-All-Free Stubs**: Replaces legacy generated `adapter_bindings/` and God-protocols with cohesive `<= 25`-member Array API protocols (`backends/module_protocols.py`, `backends/eager_registry/protocols.py`), reflection-free structural property readers (`backends/static_module_bindings.py`), 13 snapshot-grounded `backends/*/_runtime_protocol.py` live symbol tables (`numpy`, `pytorch`, `jax`, `mlx`, `keras`, `tensorflow`, `dask`, `numba`, `awkward`, `pyarrow_compute`, `sparse`, `cupy`, `dpnp`), and 19 `__getattr__`-free, `object`-free `snapshot_stubs.pyi` stubs generated by `scripts/generate_stubs.py`.
- **Applicative Verification & Algebraic Law Gate (`scripts/verify_typeclasses.py`)**: Runs `validate_all_typeclasses_checked` returning `Validation[NonEmpty[CompilerDomainError], ...]` across AST obligations, live `CoreEagerTypeclass` bundles, and curated `mappings/*.yaml` schemas, plus `verify_compiler_algebraic_laws()` proving `Ord`, `Codec`, `BoundedLattice`, `Monoid`, `Ring`, `CoreEager`, `BackendAlgebraBundle`, and `CheckedIso` laws.

### Python & Array Backends
- **PyTorch (`pytorch` / `torch`)**: Emits `torch.nn.Module` classes and functional scripts; supports `CORE_EAGER` execution and `ingest_torch_fx`.
- **JAX (`jax`)**: Emits functional JAX PyTree topologies (`jax.numpy`); supports `CORE_EAGER` execution and `ingest_jaxpr`.
- **MLX (`mlx`)**: Emits Apple Silicon MLX modules (`CORE_EAGER`).
- **Keras (`keras`) & TensorFlow (`tensorflow`)**: Emits Keras 3 and TensorFlow graph topologies (`CORE_EAGER`).
- **NumPy (`numpy`)**: Isolated NumPy/SciPy vectorized execution and code generation backend (`CORE_EAGER`).
- **Pure Python (`pure_python`)**: Zero-dependency reference code generator and `CORE_EAGER` execution backend.
- **CuPy (`cupy`)**: Emits CUDA-accelerated CuPy scripts (`DOMAIN_EAGER`).
- **Dask (`dask`)**: Emits lazy distributed Dask Array task graphs (`CORE_EAGER`).
- **Numba (`numba`)**: Emits JIT-compiled `@njit` kernels (`DOMAIN_EAGER`).
- **Sparse (`sparse` / `sparse_coo`)**: Emits coordinate (COO) sparse tensor code (`DOMAIN_EAGER`).
- **Data Parallel NumPy (`dpnp`)**: Emits SYCL-accelerated Intel CPU/GPU array code (`DOMAIN_EAGER`).
- **Awkward Array (`awkward`)**: Emits jagged/nested array operations (`DOMAIN_EAGER`).
- **PyArrow Compute (`pyarrow_compute`)**: Emits Apache Arrow columnar compute pipelines (`DOMAIN_EAGER`).

### Hardware Backends & Kernel Code Generation (`backends/hardware_compilers.py`)
Unified by `HardwareCompilerProtocol`, `HardwareCompilationResult`, and `BackendCapabilityBundle` drivers:
- **CPU (LLVM / C++) (`llvm_cpp`)**: Generates vectorized C++17 implementations with MLIR registry grounding (`clang++`).
- **CUDA / PTX (`cuda`)**: Generates native NVIDIA CUDA `.cu` source kernels (`nvcc`).
- **ROCm (`rocm`)**: Emits AMD HIP GPU kernels (`hipcc`).
- **Metal Shading Language (`metal`)**: Generates Apple Silicon MSL compute shaders (`xcrun metal`).

### Edge & Web Native Backends
- **WebGPU (`webgpu` / `edge_wgsl`)**: Translates IR graphs into WGSL compute shaders, buffer bindings, and JS orchestrator harnesses.
- **WebGL 2.0 (`edge_webgl`)**: Fallback browser compute backend mapping tensors to 2D fragment shaders.
- **WASM SIMD (`edge_wasm` / `edge_wasm_simd`)**: Emits C++ kernels using 128-bit SIMD intrinsics (`wasm_f32x4_*`) compilable to standalone WebAssembly modules.
- **ONNX (`edge` / `edge_onnx`)**: Serializes `LogicalGraph` directly into ONNX Opset 18 wire format (after `CanonicalizeOpNamesPass` + `DecomposeCompositeNNOpsPass`) without requiring the external `onnx` package at emission time.
- **StableHLO (`edge_stablehlo`)**: Emits MLIR-compliant StableHLO textual and bytecode (`mlir_bytecode.py`) representations for OpenXLA toolchains.

## 7. Diagnostics, Benchmarking, Serialization & Export

### Diagnostics & Anomaly Detection (`ml_switcheroo_compiler.diagnostics`)
- **`flop_counter`**: Computes theoretical FLOP and MAC counts across `LogicalGraph` nodes.
- **`memory_profiler`**: Estimates peak working-set memory and buffer lifetimes.
- **`numerical_anomaly` & `debugging`**: Detects NaNs, infinities, and vanishing/exploding gradients, and configures debug dump hooks (`enable_dump_debug_info`).
- **`shape_debugger` & `summary`**: Tracks symbolic dimension compatibility and prints structured model summaries.

### Cross-Backend Benchmarking (`ml_switcheroo_compiler.benchmarks`)
- **`BenchmarkOrchestrator` (`orchestrator.py`) & `metrics.py`**: Executes declarative workload plans (`BenchmarkSuite`, `BenchmarkPlan`, `ModelWorkload`) across isolated backends, evaluating latency thresholds, device constraints, and numerical precision targets (`BenchmarkRunResult`).

### Serialization, Wire Codecs & Ahead-Of-Time (AOT) Export (`serialization/` & `export/`)
- **Weight & Model Formats (`ml_switcheroo_compiler.serialization`)**: First-class loaders/savers for SafeTensors (`SafetensorsWeightFormat`), HDF5 (`h5py`), NumPy `.npz`, Pickle, model zip archives (`model_archive.py`), and SavedModel bundles (`saved_model.py`).
- **Round-Trip Verified Codecs (`serialization/codecs.py`, `serialization/ir_format.py`)**: Composable Tier-1 `Codec` instances for `FrozenTensorArchive` (`FROZEN_TENSOR_ARCHIVE_CODEC`, `TENSOR_MAP_JSON_CODEC`, `TENSOR_MAP_BYTES_CODEC`, `UTF8_BYTES_STR_CODEC`) and IR graphs (`COMPILER_IR_STR_CODEC`, `COMPILER_IR_YAML_CODEC`, `COMPILER_IR_BYTES_CODEC`, `COMPILER_PROVEN_ACYCLIC_JSON_CODEC`, plus `graph_to_json_result`, `json_to_graph_result`, `yaml_to_graph_result`).
- **AOT & SavedModel Export (`ml_switcheroo_compiler.export`)**: Packages pre-compiled deployment artifacts (`aot.py`, defaulting `compile_function(..., strict=True)` so tracing/backend failures raise `CompilationError` rather than silently falling back to eager mode) and TensorFlow SavedModel Protobuf exports (`export_api.py`, `pb_utils.py`).

---

## Compilation Pipeline & Data Flow

When a user executes code in any `zero-*` frontend, the frontend delegates math, tracing, `jit`, and AD to `ml-switcheroo-compiler`, lowering high-level calls into optimized target source code or native edge binaries.

```mermaid
sequenceDiagram
    participant User as zero-* Frontend API
    participant Compiler as ml-switcheroo-compiler
    participant IR as ml-switcheroo-ir
    participant Backend as Target Backend / Emitter

    User->>Compiler: Execute math (e.g., zero_torch.add)
    activate Compiler
    Compiler->>Compiler: Intercept via ProxyTensor / ops.dispatcher
    Compiler->>Compiler: Infer symbolic/static shapes (ml_switcheroo_ir.shapes)
    Compiler->>Compiler: Record to ContextVar TracerSession / TracerTape
    Compiler-->>User: Return new ProxyTensor
    deactivate Compiler

    User->>Compiler: Trigger Compilation (.backward() / @jit)
    activate Compiler
    Compiler->>Compiler: grad / vjp / jvp & lift_state
    Compiler->>IR: Mint ProvenGraph[AcyclicSortedPhase]
    Compiler->>Compiler: Kleisli TypedCompilerPass Pipeline (O0 - O3)
    deactivate Compiler

    IR->>Backend: Consume Optimized ProvenGraph
    activate Backend
    Backend->>Backend: Emit Target Code / Kernel (WGSL/WASM/PyTorch/JAX/CUDA/C++)
    Backend-->>User: Executable Artifact
    deactivate Backend
```

---

## 8. Architectural Boundaries & Decoupling Guarantees

The codebase enforces six non-negotiable architectural and static-verification invariants via automated pre-commit linters and CI boundary tests:
1. **Frontend Independence (The "No API Shell" Rule):** `ml-switcheroo-compiler` contains zero Tier 3/4 frontend API shells; core layers expose universal, backend-agnostic operations (`ml_switcheroo_compiler.ops`) and parametric dialect contracts (`ml_switcheroo_compiler.contracts`).
2. **N-to-M Universal Utility (`scripts/validate_rules.py`):** Every compiler operation and pass reduces to `ml-switcheroo-ir` and targets multiple backends, with opaque external operations represented via `ForeignCall`.
3. **Single-Backend Dependency Isolation (`scripts/lint_dependencies.py`):** Each `backends/<target>/` package imports at most one external framework root (`scipy` alongside `numpy` solely inside `backends/numpy/`), upward imports from `zero-*` or `zero-zoo` are strictly forbidden, and `eval()`/`exec()` plus non-literal dynamic imports outside `backends/registry.py` are banned.
4. **Zero Global NumPy & Backend-Import Leaks (`scripts/lint_numpy_leak.py` & `scripts/lint_dynamic_numpy.py`):** `numpy` and `scipy` are isolated exclusively inside `backends/numpy/`, cross-backend fallbacks are prohibited, and `core/`, `ir/`, `ops/`, and `transforms/` never import `ml_switcheroo_compiler.backends.*` outside `backends.registry` and `backends.linker`.
5. **Static Typeclass, Algebraic Law & Snapshot Grounding Verification (`scripts/verify_typeclasses.py`, `scripts/validate_backend_mappings.py`, `scripts/validate_parameters.py`, & `scripts/check_snapshot_drift.py`):** Every `@register_backend` class, live `CoreEagerTypeclass` bundle, curated YAML mapping file, and compiler algebraic witness (`Ord`, `Codec`, `BoundedLattice`, `Monoid`, `Ring`, `BackendAlgebraBundle`, `CheckedIso`) is verified statically with `NonEmpty[CompilerDomainError]` accumulation, zero hallucinated parameters, and upstream `ml-ecosystem-snapshots` parity.
6. **Strict Static Typing, Anti-Reflection & Coverage Gates (`mypy --strict`, `scripts/lint_any.py`, `scripts/lint_typing.py`, `scripts/lint_pass.py`, `interrogate`, & `scripts/check_docs.py`):**
   - Scans both `.py` and `.pyi` files: bans `typing.Any`, bare `object` (except `other: object` in `__eq__`/`__ne__`), kitchen-sink union aliases (`> 8` members), `typing.cast`, disguised casts, `types.FunctionType`, `operator.{attrgetter,itemgetter,methodcaller}`, dynamic reflection (`getattr`/`setattr`/`hasattr`/`delattr`/`vars`/`globals`/`locals`/`dir`/`eval`/`exec`/`compile`), direct dunder attribute/call access outside `super()`, `.register(ModuleType)` ABC reflection laundering, catch-all `def __getattr__`, empty Protocols, God-Protocols (`> 25` distinct members), `if TYPE_CHECKING: ... else: ...` type erasure, tautological `TypeGuard`/`TypeIs` returns, `# type: ignore` and `# pragma: no cover` everywhere, and `sys.modules`/bare `assert`/`# noqa` inside `src/`.
   - Enforces `mypy --strict` (`disallow_any_unimported`, `strict_equality`, `extra_checks`, `warn_unreachable`, `pydantic.mypy`), `ruff` complexity budgets, `radon cc` average `A`, `pylint` duplicate-code checks, substantive non-tautological tests (`lint_pass.py --check-zero-assertions`), true pragma-free 100% statement/branch/function test coverage, and 100% AST docstring parameter/return/raises type parity.
