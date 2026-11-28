"""Operations and utilities for `ml_switcheroo_compiler.backends.common.mixins.control_flow`."""

from __future__ import annotations

import typing

from ml_switcheroo_ir import IRNode

from ml_switcheroo_compiler.backends.eager_registry import BackendArg

from .common import CommonASTVisitor

if typing.TYPE_CHECKING:
    pass


class ControlFlowASTVisitor(CommonASTVisitor):
    # pylint: disable=abstract-method
    """Control flow AST generator mixin."""

    def _emit_sub_graph(self, sub_graph: BackendArg, input_prefix: str = "") -> None:
        """Emit body lines for a control-flow subgraph.

        Args:
            sub_graph (BackendArg): Subgraph to emit.
            input_prefix (str): Optional input argument prefix.
        """
        from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
        from ml_switcheroo_compiler.backends.generator_mixins import GeneratorLifecycleMixin
        from ml_switcheroo_compiler.backends.visitor import CodeGeneratorVisitor
        from ml_switcheroo_compiler.ir.core import ensure_graph

        sub_gen = type(self.generator)(ensure_graph(sub_graph))
        sub_gen.indent_level = self.generator.indent_level
        if isinstance(sub_gen, (BaseGenerator, GeneratorLifecycleMixin)):
            visitor = CodeGeneratorVisitor(sub_gen)
            visitor.generate_body(input_prefix)
        for line in sub_gen.code[1:]:
            self.generator.add_line(line)

    def visit_Scan(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the Scan operation.

        Args:
            node (IRNode): Input `node` argument (node).
            input_vars (list[str]): Input `input_vars` argument (input vars).
            **kwargs: Keyword args.

        Returns:
            str: Computed `str` output.
        """
        pfx: str = self.generator.get_fallback_prefix()
        # Natively, backends implement this as a specific scan.
        return f"{pfx}_scan({', '.join(input_vars)})"

    def visit_Switch(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the Switch operation.

        Args:
            node (IRNode): Input `node` argument (node).
            input_vars (list[str]): Input `input_vars` argument (input vars).
            **kwargs: Keyword args.

        Returns:
            str: Computed `str` output.
        """
        pfx: str = self.generator.get_fallback_prefix()
        # Fallback to a custom runner
        return f"{pfx}_switch({', '.join(input_vars)})"

    def visit_TimeDistributed(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the TimeDistributed operation.

        Args:
            node (IRNode): Input `node` argument (node).
            input_vars (list[str]): Input `input_vars` argument (input vars).
            **kwargs: Keyword args.

        Returns:
            str: Computed `str` output.
        """
        # Fallback implementation: we assume the frontend has provided a TimeDistributed node.
        # Natively, backends might want to generate a loop or a vmap.
        # For simplicity in this mixin, we return a function call to a backend-specific time_distributed utility.
        return (
            f"{self.generator.get_fallback_prefix()}_time_distributed({input_vars[0]}, "
            f"'{node.attributes.get('wrapped_op_name', '')}')"
        )

    def visit_Assert(self, node: IRNode, input_vars: list[str], **kwargs: list[str]) -> str:
        """Emit target backend code or IR transformation for the Assert operation.

        Args:
            node (IRNode): Input `node` argument (node).
            input_vars (list[str]): Input `input_vars` argument (input vars).
            **kwargs: Keyword args.

        Returns:
            str: Computed `str` output.
        """
        pfx: str = self.generator.get_fallback_prefix()
        data = kwargs.get("data", ["Assertion failed."])
        return f"{pfx}_assert({input_vars[0]}, data={data})"

    def visit_AssociativeScan(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the AssociativeScan operation.

        Args:
            node (IRNode): Input `node` argument (node).
            input_vars (list[str]): Input `input_vars` argument (input vars).
            **kwargs: Keyword args.

        Returns:
            str: Computed `str` output.
        """
        pfx: str = self.generator.get_fallback_prefix()
        return f"{pfx}_associative_scan({', '.join(input_vars)})"

    def visit_WhileLoop(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the WhileLoop operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): The input variables.
            **kwargs: Additional kwargs.

        Returns:
            str: Computed `str` output.
        """
        cond_graph = node.attributes.get("cond")
        body_graph = node.attributes.get("body")
        state_var: str = input_vars[0]

        # Cond Fn
        self.generator.add_line(f"def cond_fn_{node.id}(state):")
        self.generator.indent_level += 1
        self._emit_sub_graph(cond_graph, "state")
        self.generator.indent_level -= 1

        # Body Fn
        self.generator.add_line(f"def body_fn_{node.id}(state):")
        self.generator.indent_level += 1
        self._emit_sub_graph(body_graph, "state")
        self.generator.indent_level -= 1

        self.generator.add_line(f"loop_val_{node.id} = {state_var}")
        self.generator.add_line(f"while cond_fn_{node.id}(loop_val_{node.id}):")
        self.generator.indent_level += 1
        self.generator.add_line(f"loop_val_{node.id} = body_fn_{node.id}(loop_val_{node.id})")
        self.generator.indent_level -= 1

        return f"loop_val_{node.id}"

    def visit_Cond(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the Cond operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): The input variables.
            **kwargs: Additional kwargs.

        Returns:
            str: Computed `str` output.
        """
        cond_val: str = input_vars[0]
        true_graph = node.attributes.get("true_branch") or node.attributes.get("then_branch")
        false_graph = node.attributes.get("false_branch") or node.attributes.get("else_branch")

        # True Branch
        self.generator.add_line(f"def true_fn_{node.id}():")
        self.generator.indent_level += 1
        self._emit_sub_graph(true_graph)
        self.generator.indent_level -= 1

        # False Branch
        self.generator.add_line(f"def false_fn_{node.id}():")
        self.generator.indent_level += 1
        self._emit_sub_graph(false_graph)
        self.generator.indent_level -= 1

        return f"true_fn_{node.id}() if {cond_val} else false_fn_{node.id}()"

    def visit_ForiLoop(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the ForiLoop operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): The input variables.
            **kwargs: Additional kwargs.

        Returns:
            str: Computed `str` output.
        """
        lower_bound: str = input_vars[0]
        upper_bound: str = input_vars[1]
        init_val: str = input_vars[2]
        body_graph = node.attributes.get("body")

        # Body Fn
        self.generator.add_line(f"def body_fn_{node.id}(i, state):")
        self.generator.indent_level += 1
        self._emit_sub_graph(body_graph, "[i, state]")
        self.generator.indent_level -= 1

        self.generator.add_line(f"loop_val_{node.id} = {init_val}")
        self.generator.add_line(f"for i_{node.id} in range({lower_bound}, {upper_bound}):")
        self.generator.indent_level += 1
        self.generator.add_line(f"loop_val_{node.id} = body_fn_{node.id}(i_{node.id}, loop_val_{node.id})")
        self.generator.indent_level -= 1

        return f"loop_val_{node.id}"

    def visit_Map(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the Map operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): The input variables.
            **kwargs: Additional kwargs.

        Returns:
            str: Computed `str` output.
        """
        xs: str = input_vars[0]
        f_graph = node.attributes.get("f")

        self.generator.add_line(f"def map_fn_{node.id}(x):")
        self.generator.indent_level += 1
        self._emit_sub_graph(f_graph, "[x]")
        self.generator.indent_level -= 1

        pfx: str = self.generator.get_fallback_prefix()
        # map usually means array mapping over first dimension
        return f"{pfx}.stack([map_fn_{node.id}(x) for x in {xs}])"

    def visit_Fold(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the Fold operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): The input variables.
            **kwargs: Additional kwargs.

        Returns:
            str: Computed `str` output.
        """
        init: str = input_vars[0]
        xs: str = input_vars[1]
        f_graph = node.attributes.get("f")

        self.generator.add_line(f"def fold_fn_{node.id}(acc, x):")
        self.generator.indent_level += 1
        self._emit_sub_graph(f_graph, "[acc, x]")
        self.generator.indent_level -= 1

        self.generator.add_line(f"fold_val_{node.id} = {init}")
        self.generator.add_line(f"for x_{node.id} in {xs}:")
        self.generator.indent_level += 1
        self.generator.add_line(f"fold_val_{node.id} = fold_fn_{node.id}(fold_val_{node.id}, x_{node.id})")
        self.generator.indent_level -= 1

        return f"fold_val_{node.id}"

    def visit_Vmap(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the Vmap operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): The input variables.
            **kwargs: Additional kwargs.

        Returns:
            str: Computed `str` output.
        """
        pfx: str = self.generator.get_fallback_prefix()
        return f"{pfx}_vmap({', '.join(input_vars)})"

    def visit_Pmap(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Emit target backend code or IR transformation for the Pmap operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): The input variables.
            **kwargs: Additional kwargs.

        Returns:
            str: Computed `str` output.
        """
        pfx: str = self.generator.get_fallback_prefix()
        return f"{pfx}_pmap({', '.join(input_vars)})"
