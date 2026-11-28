"""Distributed AST Mixin."""

from __future__ import annotations

from ml_switcheroo_ir import IRNode

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.common.mixins.common import CommonASTVisitor
from ml_switcheroo_compiler.backends.eager_registry import BackendArg, coerce_int
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import extract_dtype


class DistributedASTVisitor(CommonASTVisitor):
    """Provide shared AST visitors for distributed pipeline primitives."""

    def __init__(self, generator: BaseGenerator) -> None:
        """Initialize the visitor.

        Args:
            generator: The generator instance.
        """
        super().__init__(generator=generator)

    def visit_Send(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Generate code for the Send operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): Input variable names.
            **kwargs: Extra arguments.

        Returns:
            str: Generated code.
        """
        target: int = int(coerce_int(node.attributes.get("target_stage", 0)))
        self.generator.code.append(f"    # Send tensor to pipeline stage {target}")
        gen_class_name = (
            describe_type_name(self.generator).replace("CodeGenerator", "").replace("Generator", "").lower()
        )
        if gen_class_name == "numpy":
            return f"_numpy_send({input_vars[0]}, target={target})"
        elif gen_class_name in ("pytorch", "torch"):
            return f"torch.distributed.isend({input_vars[0]}, dst={target})"
        elif gen_class_name == "jax":
            return f"jax.lax.send({input_vars[0]}, dst={target})"
        elif gen_class_name == "mlx":
            return f"mlx.core.distributed.send({input_vars[0]}, dst={target})"
        elif gen_class_name == "keras":
            return f"keras.distribution.send({input_vars[0]}, target={target})"
        return f"send({input_vars[0]}, target={target})"

    def visit_Recv(self, node: IRNode, input_vars: list[str], **kwargs: BackendArg) -> str:
        """Generate code for the Recv operation.

        Args:
            node (IRNode): The node.
            input_vars (list[str]): Input variable names.
            **kwargs: Extra arguments.

        Returns:
            str: Generated code.
        """
        source: int = int(coerce_int(node.attributes.get("source_stage", 0)))
        shape = node.shape_metadata
        dtype: str = str(extract_dtype(node, "float32"))
        self.generator.code.append(f"    # Recv tensor from pipeline stage {source}")

        gen_class_name = (
            describe_type_name(self.generator).replace("CodeGenerator", "").replace("Generator", "").lower()
        )
        if gen_class_name == "numpy":
            return f"_numpy_recv(source={source}, shape={shape}, dtype='{dtype}')"
        elif gen_class_name in ("pytorch", "torch"):
            return f"torch.distributed.irecv(src={source})"
        elif gen_class_name == "jax":
            return f"jax.lax.recv(src={source})"
        elif gen_class_name == "mlx":
            return f"mlx.core.distributed.recv(src={source})"
        elif gen_class_name == "keras":
            return f"keras.distribution.recv(source={source})"
        return f"recv(source={source})"
