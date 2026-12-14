"""Awkward Array code generator supporting ragged and nested dimension structures."""

from __future__ import annotations

from ml_switcheroo_ir import IRGraph, IRNode

from ml_switcheroo_compiler.backends.awkward.eager import execute_op as _ak_execute_op
from ml_switcheroo_compiler.backends.awkward.types import (
    array as _ak_array,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    asarray as _ak_asarray,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    broadcast_ragged as _ak_broadcast_ragged,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    flatten as _ak_flatten,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    from_iter as _ak_from_iter,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    from_numpy as _ak_from_numpy,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    from_regular as _ak_from_regular,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    get_layout as _ak_get_layout,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    is_ragged as _ak_is_ragged,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    item as _ak_item,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    ragged_array as _ak_ragged_array,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    ragged_shape as _ak_ragged_shape,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    record_array as _ak_record_array,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    to_list as _ak_to_list,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    to_numpy as _ak_to_numpy,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    to_regular as _ak_to_regular,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    unflatten as _ak_unflatten,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    unzip as _ak_unzip,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    with_field as _ak_with_field,
)
from ml_switcheroo_compiler.backends.awkward.types import (
    zeros as _ak_zeros,
)
from ml_switcheroo_compiler.backends.base_generator import PythonStringGenerator
from ml_switcheroo_compiler.backends.common.generator_mixins import get_shared_ast_visitors
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.protocols import EagerBackendAdapter, StaticEagerBackendAdapter
from ml_switcheroo_compiler.backends.registry import register_backend


@register_backend("awkward")
class AwkwardGenerator(PythonStringGenerator):
    """Generate Python/Awkward code operating on nested and ragged array structures."""

    def __init__(
        self,
        graph: IRGraph,
        ragged_mode: bool = True,
    ) -> None:
        """Initialize the Awkward code generator.

        Args:
            graph (IRGraph): The computation graph to compile.
            ragged_mode (bool): Whether to preserve ragged nested structures.
        """
        super().__init__(graph)
        self.ragged_mode: bool = ragged_mode
        self.visitors.extend([*get_shared_ast_visitors(generator=self)])

    def get_fallback_prefix(self) -> str:
        """Get the library prefix string used when emitting Awkward operations.

        Returns:
            str: The prefix 'ak'.
        """
        return "ak"

    def get_helper_functions(self) -> list[str]:
        """Get helper functions required for code emission.

        Returns:
            list[str]: Empty list of helper functions.
        """
        res: list[str] = []
        return res

    def get_ops_map(self, kwargs: dict[str, BackendArg] | None = None) -> dict[str, str]:
        """Retrieve operation formatting templates for Awkward operations.

        Args:
            kwargs (dict[str, BackendArg] | None): Keyword arguments passed to the visitor.

        Returns:
            dict[str, str]: Map from op_type to formatting template.
        """
        del kwargs
        return {
            # Jagged reductions
            "Sum": "ak.sum({0})",
            "Mean": "ak.mean({0})",
            "Min": "ak.min({0})",
            "Max": "ak.max({0})",
            "Prod": "ak.prod({0})",
            "All": "ak.all({0})",
            "Any": "ak.any({0})",
            "Std": "ak.std({0})",
            "Var": "ak.var({0})",
            "Count": "ak.count({0})",
            "Ptp": "ak.ptp({0})",
            "ArgMin": "ak.argmin({0})",
            "ArgMax": "ak.argmax({0})",
            # Variable-length flattening and structure
            "Flatten": "ak.flatten({0})",
            "Unflatten": "ak.unflatten({0}, {1})",
            "Num": "ak.num({0})",
            "PadNone": "ak.pad_none({0}, {1})",
            "FillNone": "ak.fill_none({0}, {1})",
            "DropNone": "ak.drop_none({0})",
            "Cartesian": "ak.cartesian({0})",
            "Combinations": "ak.combinations({0}, {1})",
            "Concatenate": "ak.concatenate({0})",
            "Where": "ak.where({0}, {1}, {2})",
            "BroadcastArrays": "ak.broadcast_arrays({0})",
            "BroadcastFields": "ak.broadcast_fields({0})",
            # Nested record transformations
            "Zip": "ak.zip({0})",
            "Unzip": "ak.unzip({0})",
            "WithField": "ak.with_field({0}, {1}, {2})",
            "WithoutField": "ak.without_field({0}, {1})",
            "Fields": "ak.fields({0})",
            "ToRegular": "ak.to_regular({0})",
            "FromRegular": "ak.from_regular({0})",
            # Elementwise operations
            "Add": "({0} + {1})",
            "Sub": "({0} - {1})",
            "Subtract": "({0} - {1})",
            "Mul": "({0} * {1})",
            "Multiply": "({0} * {1})",
            "Div": "({0} / {1})",
            "Divide": "({0} / {1})",
            "TrueDivide": "({0} / {1})",
            "Pow": "({0} ** {1})",
            "Power": "({0} ** {1})",
            "Neg": "(-{0})",
            "Abs": "abs({0})",
        }

    def generate(self) -> str:
        """Generate the complete Awkward script.

        Returns:
            str: Generated Python script using Awkward.
        """
        self.code = [self.header]
        self.add_line("import awkward as ak")
        if self.ragged_mode:
            self.add_line("# Native ragged layout mode enabled")
        self.add_line("")
        self.add_line(f"def {self._func_name}(args):")
        self.indent_level += 1
        self._generate_body("args")
        self.indent_level -= 1
        return "\n".join(self.code)

    def visit_Flatten(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward flatten operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.flatten({', '.join(input_vars)})"

    def visit_Unflatten(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward unflatten operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.unflatten({', '.join(input_vars)})"

    def visit_Num(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward num dimension count operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.num({', '.join(input_vars)})"

    def visit_PadNone(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward pad_none operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.pad_none({', '.join(input_vars)})"

    def visit_FillNone(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward fill_none operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.fill_none({', '.join(input_vars)})"

    def visit_DropNone(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward drop_none operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.drop_none({', '.join(input_vars)})"

    def visit_Zip(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward record zip operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.zip({', '.join(input_vars)})"

    def visit_Unzip(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward record unzip operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.unzip({', '.join(input_vars)})"

    def visit_WithField(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward with_field record update.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.with_field({', '.join(input_vars)})"

    def visit_Cartesian(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward cartesian product operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.cartesian({', '.join(input_vars)})"

    def visit_Combinations(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward combinations operation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.combinations({', '.join(input_vars)})"

    def visit_BroadcastArrays(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward ragged broadcasting transformation.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.broadcast_arrays({', '.join(input_vars)})"

    def visit_ToRegular(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward regular layout conversion.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.to_regular({', '.join(input_vars)})"

    def visit_FromRegular(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit native Awkward from_regular layout conversion.

        Args:
            node (IRNode): Target node.
            input_vars (list[str]): Input operand names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        del node, kwargs
        return f"ak.from_regular({', '.join(input_vars)})"

    def generic_visit(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Fallback for generic nodes emitting Awkward operations.

        Args:
            node (IRNode): The node to process.
            input_vars (list[str]): Input variable names.
            **kwargs (BackendArg): Extra attributes.

        Returns:
            str: Generated code string.
        """
        return super().generic_visit(node, input_vars, **kwargs)

    def _compile_aot_impl(self, graph: IRGraph, **kwargs: BackendArg) -> BackendArg:
        """Compile IRGraph into an executable callable supporting ragged Awkward arrays.

        Args:
            graph (IRGraph): Target computational graph.
            **kwargs (BackendArg): Optional compilation options.

        Returns:
            BackendArg: Execution callable.
        """
        from ml_switcheroo_compiler.backends.awkward.eager import is_supported_op
        from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
            bind_aot_positional_inputs,
            validate_domain_graph_ops,
        )
        from ml_switcheroo_compiler.core.tensor import Tensor
        from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph

        validate_domain_graph_ops(graph, "awkward", is_supported_op)
        generator_cls = type(self)

        def aot_awkward_runner(*w_args: BackendArg, **w_kw: BackendArg) -> BackendArg:
            """Execute graph with Awkward arrays.

            Args:
                *w_args (BackendArg): Input tensor values.
                **w_kw (BackendArg): Keyword inputs.

            Returns:
                BackendArg: Output results.
            """
            inputs = bind_aot_positional_inputs(
                graph,
                w_args,
                lambda val: val.data if isinstance(val, Tensor) else val,
            )
            inputs.update(w_kw)
            evaluated = evaluate_graph(graph, inputs=inputs, backend=generator_cls)
            if graph.outputs:
                if len(graph.outputs) == 1:
                    return evaluated.get(graph.outputs[0])
                return tuple(evaluated.get(out_id) for out_id in graph.outputs)
            return evaluated

        return aot_awkward_runner

    zeros = staticmethod(_ak_zeros)
    array = staticmethod(_ak_array)
    asarray = staticmethod(_ak_asarray)
    ragged_array = staticmethod(_ak_ragged_array)
    record_array = staticmethod(_ak_record_array)
    flatten = staticmethod(_ak_flatten)
    unflatten = staticmethod(_ak_unflatten)
    with_field = staticmethod(_ak_with_field)
    unzip = staticmethod(_ak_unzip)
    item = staticmethod(_ak_item)
    execute_op = staticmethod(_ak_execute_op)
    broadcast_ragged = staticmethod(_ak_broadcast_ragged)
    is_ragged = staticmethod(_ak_is_ragged)
    ragged_shape = staticmethod(_ak_ragged_shape)
    to_regular = staticmethod(_ak_to_regular)
    from_regular = staticmethod(_ak_from_regular)
    to_numpy = staticmethod(_ak_to_numpy)
    from_numpy = staticmethod(_ak_from_numpy)
    to_list = staticmethod(_ak_to_list)
    from_iter = staticmethod(_ak_from_iter)
    get_layout = staticmethod(_ak_get_layout)

    @classmethod
    def get_eager_adapter(cls) -> EagerBackendAdapter:
        """Return the explicitly bound `EagerBackendAdapter` for Awkward Array.

        Returns:
            EagerBackendAdapter: Concrete Awkward eager backend adapter.
        """
        import awkward as ak

        return StaticEagerBackendAdapter(
            backend_name="awkward",
            ops={
                "sum": ak.sum,
                "mean": ak.mean,
                "max": ak.max,
                "min": ak.min,
                "prod": ak.prod,
                "any": ak.any,
                "all": ak.all,
                "count": ak.count,
                "flatten": _ak_flatten,
                "unflatten": _ak_unflatten,
                "array": _ak_array,
                "asarray": _ak_asarray,
                "zeros": _ak_zeros,
            },
            module=ak,
        )
