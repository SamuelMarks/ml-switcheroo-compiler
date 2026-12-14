"""Define base generator for emitting backend code from IR."""

from __future__ import annotations

import typing
from collections.abc import Sequence
from types import ModuleType

from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    coerce_str,
)
from ml_switcheroo_compiler.core.shape import OpValue as OpValue
from ml_switcheroo_compiler.core.shape import TypedVariadicCallable

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.contracts.backend_algebra import BackendAlgebraBundle
    from ml_switcheroo_compiler.interpreter.evaluator import TensorLike

from ml_switcheroo_ir import IRGraph, IRNode, NonEmpty, ProvenGraph, Valid, Validation

from ml_switcheroo_compiler.backends._base_generator_runtime import (
    BaseGeneratorRuntimeMixin as BaseGeneratorRuntimeMixin,
)
from ml_switcheroo_compiler.backends._base_generator_runtime import (
    _CompileAOTMethodProtocol as _CompileAOTMethodProtocol,
)
from ml_switcheroo_compiler.backends._base_generator_runtime import (
    class_or_instance_method as class_or_instance_method,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    CleanableResourceProtocol as CleanableResourceProtocol,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    CompiledArtifact as CompiledArtifact,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    EmitUtilsMixin as EmitUtilsMixin,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    FormatterProxyMixin as FormatterProxyMixin,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    InputContext as InputContext,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    IRGraphWalker as IRGraphWalker,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    VisitorProtocol as VisitorProtocol,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    _extract_node_attributes as _extract_node_attributes,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    _GraphHolderProtocol as _GraphHolderProtocol,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    _NodeAttributesProtocol as _NodeAttributesProtocol,
)
from ml_switcheroo_compiler.backends._base_generator_support import (
    _resolve_visitor_method as _resolve_visitor_method,
)
from ml_switcheroo_compiler.backends._base_generator_templates import (
    BaseGeneratorTemplateMixin as BaseGeneratorTemplateMixin,
)
from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.backends.formatters import CodeFormatter
from ml_switcheroo_compiler.backends.typeclasses import (
    AOTCompilerDictionary,
    BackendCapabilityBundle,
    CapabilityKind,
    CodeEmitterDictionary,
    CoreEagerTypeclass,
    GraphInputType,
    unwrap_proven_graph,
    verify_capability_bundle,
    verify_core_eager_candidate,
)
from ml_switcheroo_compiler.backends.visitor import CodeGeneratorVisitor as CodeGeneratorVisitor
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_compiler.core.utils.graph_utils import topological_sort

from .generator_mixins import EagerExecutionMixin, GeneratorLifecycleMixin

_DOMAIN_EAGER_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "SparseGenerator",
        "AwkwardGenerator",
        "PyArrowComputeGenerator",
        "NumbaGenerator",
        "CupyGenerator",
        "DPNPGenerator",
    }
)


class BaseGenerator(
    BaseGeneratorTemplateMixin,
    BaseGeneratorRuntimeMixin,
    FormatterProxyMixin,
    EmitUtilsMixin,
    GeneratorLifecycleMixin,
    EagerExecutionMixin,
):
    """Abstract base class for backend code generation."""

    DECLARED_CAPABILITIES: typing.ClassVar[frozenset[CapabilityKind]] = frozenset(
        {
            CapabilityKind.CODE_EMIT,
            CapabilityKind.AOT_COMPILE,
        }
    )
    input_idx: int
    module: ModuleType
    get_numpy_rng: TypedVariadicCallable[TensorLike]
    numpy: TypedVariadicCallable[BackendArg]
    backend_name: str | None = None
    graph: IRGraph = IRGraph()
    visitors: list[VisitorProtocol] = []
    _aot_cache: dict[tuple[int, tuple[tuple[str, str], ...]], CompiledArtifact] | None = None
    _output_returns: list[str] | None = None
    _cholesky_vjp_imported: bool = False
    _lu_vjp_imported: bool = False
    _qr_vjp_imported: bool = False
    _svd_vjp_imported: bool = False

    if typing.TYPE_CHECKING:

        @classmethod
        def get_module(cls) -> ModuleType:
            """Return the underlying backend Python module.

            Returns:
                ModuleType: Backend module.
            """
            ...

        @classmethod
        def get_scipy_module(cls, submodule: str = "special") -> ModuleType:
            """Return the underlying SciPy module.

            Args:
                submodule (str): Submodule name.

            Returns:
                ModuleType: SciPy submodule.
            """
            ...

        @classmethod
        def load(
            cls,
            filepath: str,
            allow_pickle: bool = False,
            fix_imports: bool = True,
            encoding: str = "ASCII",
        ) -> BackendArg:
            """Load serialized array or checkpoint from filepath.

            Args:
                filepath (str): Path to file.
                allow_pickle (bool): Allow pickled objects.
                fix_imports (bool): Fix Python 2 imports.
                encoding (str): String encoding.

            Returns:
                BackendArg: Loaded array or dictionary.
            """
            ...

    def __init__(
        self,
        graph: GraphInputType,
        delegates: Sequence[VisitorProtocol] | Sequence[CodeGeneratorVisitor] | BackendArg = None,
    ) -> None:
        """Initialize the object.

        Args:
            graph (GraphInputType): The IRGraph or ProvenGraph to process.
            delegates (Sequence[VisitorProtocol] | Sequence[CodeGeneratorVisitor] | BackendArg): The visitor delegates.
        """
        self.graph = unwrap_proven_graph(graph)
        self.sorted_nodes = (
            list(graph.ordered_nodes) if isinstance(graph, ProvenGraph) else topological_sort(self.graph)
        )
        self.formatter = CodeFormatter()
        delegate_items: list[VisitorProtocol] = (
            [d for d in delegates if isinstance(d, VisitorProtocol)] if isinstance(delegates, (list, tuple)) else []
        )
        self.visitors: list[VisitorProtocol] = [self] + delegate_items

    @classmethod
    def declared_capabilities(cls) -> frozenset[CapabilityKind]:
        """Return the set of static `CapabilityKind` traits implemented by `cls`.

        Returns:
            frozenset[CapabilityKind]: Declared static capabilities (`CORE_EAGER` or `DOMAIN_EAGER` when overridden).
        """
        from ml_switcheroo_compiler.core.errors import describe_type_name

        caps = set(cls.DECLARED_CAPABILITIES)
        if not repr(cls.get_eager_adapter).startswith("<bound method EagerExecutionMixin.get_eager_adapter "):
            if describe_type_name(cls) in _DOMAIN_EAGER_CLASS_NAMES:
                caps.add(CapabilityKind.DOMAIN_EAGER)
            else:
                caps.add(CapabilityKind.CORE_EAGER)
        return frozenset(caps)

    def capability_bundle(self) -> BackendCapabilityBundle[BackendOperand]:
        """Construct the explicit ``BackendCapabilityBundle`` bound to ``self``.

        Returns:
            BackendCapabilityBundle[BackendOperand]: Composed code-emitter, AOT-compiler, and core-eager dictionaries.
        """
        from ml_switcheroo_compiler.core.errors import describe_type_name

        cls = type(self)
        caps = cls.declared_capabilities()
        name = self.backend_name or describe_type_name(cls)
        emitter = CodeEmitterDictionary(generate_fn=self.generate) if CapabilityKind.CODE_EMIT in caps else None
        aot = (
            AOTCompilerDictionary(compile_aot_fn=lambda: self.compile_aot())
            if CapabilityKind.AOT_COMPILE in caps
            else None
        )
        eager: CoreEagerTypeclass[BackendOperand] | None = None
        if CapabilityKind.CORE_EAGER in caps:
            try:
                adapter = cls.get_eager_adapter()
                from ml_switcheroo_compiler.backends.protocols import StaticEagerBackendAdapter

                if isinstance(adapter, StaticEagerBackendAdapter) and adapter.typeclass_dict is not None:
                    checked = verify_core_eager_candidate(adapter.typeclass_dict, backend_name=name)
                    if isinstance(checked, Valid):
                        eager = checked.value
            except (ImportError, ModuleNotFoundError, OSError, RuntimeError, ValueError):
                eager = None
        return BackendCapabilityBundle(
            backend_name=name,
            code_emitter=emitter,
            aot_compiler=aot,
            core_eager=eager,
        )

    @classmethod
    def build_capability_bundle(
        cls,
        graph: GraphInputType | None = None,
    ) -> BackendCapabilityBundle[BackendOperand]:
        """Instantiate ``cls`` against ``graph`` and return its ``BackendCapabilityBundle``.

        Args:
            graph (GraphInputType | None): Optional computation graph or proven graph.

        Returns:
            BackendCapabilityBundle[BackendOperand]: Composed backend capability bundle.
        """
        target_graph: GraphInputType = graph if graph is not None else IRGraph()
        return cls(target_graph).capability_bundle()

    @classmethod
    def verify_bundle(
        cls,
        graph: GraphInputType | None = None,
    ) -> Validation[NonEmpty[CompilerDomainError], BackendCapabilityBundle[BackendOperand]]:
        """Build and validate ``cls``'s ``BackendCapabilityBundle`` via ``verify_capability_bundle``.

        Args:
            graph (GraphInputType | None): Optional computation graph or proven graph.

        Returns:
            Validation[NonEmpty[CompilerDomainError], BackendCapabilityBundle[BackendOperand]]:
                ``Valid(bundle)`` or ``Invalid(NonEmpty[CompilerDomainError])``.
        """
        required = cls.declared_capabilities() & frozenset({CapabilityKind.CODE_EMIT, CapabilityKind.AOT_COMPILE})
        return verify_capability_bundle(cls.build_capability_bundle(graph), required_capabilities=required)

    def algebra_bundle(
        self,
    ) -> BackendAlgebraBundle[BackendOperand, BackendArg, BackendArg] | None:
        """Construct a `BackendAlgebraBundle` when `core_eager` is populated on this generator.

        Returns:
            BackendAlgebraBundle[BackendOperand, BackendArg, BackendArg] | None:
                Composed backend algebra bundle, or `None` for pure codegen/domain-only backends.
        """
        from ml_switcheroo_compiler.contracts.backend_algebra import BackendAlgebraBundle
        from ml_switcheroo_compiler.contracts.frontend_dialect import SpatialLayout

        cap = self.capability_bundle()
        if cap.core_eager is None:
            return None
        is_nchw = cap.backend_name.lower().startswith(("pytorch", "torch", "cupy"))
        layout = SpatialLayout.NCHW if is_nchw else SpatialLayout.NHWC
        return BackendAlgebraBundle(
            backend_name=cap.backend_name,
            spatial_layout=layout,
            core=cap.core_eager,
            code_emitter=cap.code_emitter,
            aot_compiler=cap.aot_compiler,
        )

    def get_language(self) -> str:
        """Get the target programming language for code emission.

        Returns:
            str: Target language string ('python').
        """
        return "python"

    def emit_constant(self, node: IRNode) -> str:
        """Emit code for the constant backend.

        Args:
            node (IRNode): The node to process.

        Returns:
            str: The computed result.
        """
        val = node.attributes.get("value")
        return repr(val)

    def visit_OpNode(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Generic visitor for IRNode driven by declarative mapping YAML templates.

        Args:
            node (IRNode): Target IRNode.
            input_vars (list[str]): Input variable names.
            **kwargs (BackendArg): Additional node attributes and context.

        Returns:
            str: Generated code line or expression.
        """
        backend_name = self.backend_name or self.get_fallback_prefix()
        op_name = node.op_type
        ast_template, kwarg_map, target_api = self._load_op_mapping_info(backend_name, op_name)

        all_attrs: dict[str, BackendArg] = dict(_extract_node_attributes(node))
        all_attrs.update(kwargs)
        translated_kwargs = self._translate_node_kwargs(all_attrs, kwarg_map)

        if ast_template:
            return self._format_ast_template(ast_template, node, input_vars, all_attrs, translated_kwargs)

        if target_api:
            call_args = list(input_vars)
            kw_pairs = [f"{k}={v}" for k, v in translated_kwargs.items() if not str(k).startswith("_")]
            call_str = ", ".join(call_args + kw_pairs)
            return f"{target_api}({call_str})"

        return self.generic_visit(node, input_vars, **translated_kwargs)

    def visit(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Visit a node and return the formatted code string for the operation.

        Args:
            node (IRNode): The node parameter for the operation.
            input_vars (list[str]): The input_vars parameter for the operation.
            **kwargs (BackendArg): Additional keyword arguments.

        Returns:
            str: The computed result.
        """
        from ml_switcheroo_compiler.backends.eager_registry import CANONICAL_OP_CASING_ALIASES

        candidate_ops = (node.op_type, *CANONICAL_OP_CASING_ALIASES.get(node.op_type, ()))
        for cand_op in candidate_ops:
            method_name = f"visit_{cand_op}"
            for visitor in self.visitors:
                method = _resolve_visitor_method(visitor, method_name)
                if method is not None:
                    return coerce_str(method(node, input_vars, **kwargs))
            self_method = _resolve_visitor_method(self, method_name) if method_name != "visit_OpNode" else None
            if self_method is not None:
                return coerce_str(self_method(node, input_vars, **kwargs))
        op_node_method = _resolve_visitor_method(self, "visit_OpNode")
        if op_node_method is not None:
            return coerce_str(op_node_method(node, input_vars, **kwargs))
        return self.generic_visit(node, input_vars, **kwargs)

    def _emit_input_assignment(self, var_name: str, node: IRNode, input_prefix: str, input_idx: int) -> None:
        """Override in subclasses to handle custom input logic (e.g. keras.Input).

        Args:
            var_name (str): The var_name parameter for the operation.
            node (IRNode): The node parameter for the operation.
            input_prefix (str): The input_prefix parameter for the operation.
            input_idx (int): The input_idx parameter for the operation.
        """
        self.add_line(f"{var_name} = {input_prefix}[{input_idx}]")

    def _emit_output_assignment(self, node: IRNode, input_vars: list[str], returns: str) -> None:
        """Override in subclasses to handle custom output logic.

        Args:
            node (IRNode): The node parameter for the operation.
            input_vars (list[str]): The input_vars parameter for the operation.
            returns (str): The returns parameter for the operation.
        """
        if self._output_returns is None:
            self._output_returns = []
        self._output_returns.append(returns)


class PythonStringGenerator(BaseGenerator):
    """Provide mixin for python string generators to avoid DRY issues in generate()."""

    _import_header: str | tuple[str, ...] = ""
    _func_name: str = "evaluate"

    def generate(self) -> str:
        """Generate the complete script.

        Returns:
            str: The generated script.
        """
        self.code = [self.header]
        if isinstance(self._import_header, str):
            self.add_line(self._import_header)
        elif isinstance(self._import_header, (tuple, list)):
            self.add_line("\n".join(self._import_header))
        self.add_line("")
        self.add_line(f"def {self._func_name}(args):")
        self.indent_level += 1
        self._generate_body("args")
        self.indent_level -= 1
        return "\n".join(self.code)


class ClassBasedGenerator(BaseGenerator):
    """Provide mixin for class-based string generators to avoid DRY issues in generate()."""

    _forward_method_name: str = "forward"
    _base_class_name: str = ""

    def _get_prefix_code(self) -> list[str]:
        """Return the code to be inserted before the class definition.

        Returns:
            list[str]: The prefix code lines.
        """
        return []

    def _emit_init_body(self) -> bool:
        """Emit initialization code.

        Returns:
            bool: True if params were emitted, False otherwise.
        """
        return False

    def generate(self) -> str:
        """Generate the complete script.

        Returns:
            str: The generated script.
        """
        self.code = [self.header]
        self.code.extend(self._get_prefix_code())
        base_class = f"({self._base_class_name})" if self._base_class_name else ""
        self.add_line(f"class CompiledModel{base_class}:")
        self.indent_level = 1
        self.add_line("def __init__(self, *args, **kwargs) -> None:")
        self.indent_level += 1
        if self._base_class_name:
            self.add_line("super().__init__()")
        has_params = self._emit_init_body()
        if not has_params:
            self.add_line("pass" if self.get_language() == "python" else "")
        self.add_line("")
        self.indent_level -= 1
        self.add_line(f"def {self._forward_method_name}(self, *args, **kwargs):")
        self.indent_level += 1
        self._generate_body()
        return "\n".join(self.code)
