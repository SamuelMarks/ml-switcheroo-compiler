"""Pure Python AST and string code generator."""

from __future__ import annotations

import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import AttributeValue, InitializerValue, IRGraph, IRNode

from ml_switcheroo_compiler.backends.base_generator import PythonStringGenerator
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.protocols import EagerBackendAdapter, StaticEagerBackendAdapter
from ml_switcheroo_compiler.backends.pure_python._ops_kernels import (
    pp_matmul,
    pp_reduce,
    pp_reshape,
    pp_transpose,
)
from ml_switcheroo_compiler.backends.pure_python.eager import execute_op
from ml_switcheroo_compiler.backends.pure_python.types import NestedList, PurePythonTensor
from ml_switcheroo_compiler.backends.registry import register_backend
from ml_switcheroo_compiler.backends.typeclasses import GraphInputType


@typing.runtime_checkable
class _ToListProtocol(typing.Protocol):
    """Structural protocol for host arrays convertible to nested Python lists."""

    def tolist(self) -> NestedList:
        """Convert array payload into nested Python numeric lists.

        Returns:
            NestedList: Nested Python numeric structure.
        """


if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.pure_python.eager import AttrScalar, Operand

    _ConstPayload = AttributeValue | InitializerValue | PurePythonTensor | NestedList | _ToListProtocol | BackendArg


def _coerce_const_seq(seq: Sequence[_ConstPayload]) -> NestedList:
    """Recursively convert nested constant sequences into ``NestedList``.

    Args:
        seq (Sequence[_ConstPayload]): Nested constant sequence.

    Returns:
        NestedList: Numeric nested list.
    """
    out_items: list[NestedList] = []
    for item in seq:
        if isinstance(item, (int, float)):
            out_items.append(float(item))
        elif isinstance(item, (list, tuple)):
            out_items.append(_coerce_const_seq(item))
        else:
            out_items.append(0.0)
    return out_items


def _materialize_const(raw_val: _ConstPayload) -> PurePythonTensor:
    """Materialize an IR ``Constant`` or initializer payload as a ``PurePythonTensor``.

    Args:
        raw_val (_ConstPayload): Constant scalar, nested list, array buffer, or tensor payload.

    Returns:
        PurePythonTensor: Concrete pure Python tensor.
    """
    if isinstance(raw_val, PurePythonTensor):
        return raw_val
    if isinstance(raw_val, _ToListProtocol):
        return PurePythonTensor(raw_val.tolist())
    if isinstance(raw_val, (int, float)):
        return PurePythonTensor(float(raw_val))
    if isinstance(raw_val, (list, tuple)):
        return PurePythonTensor(_coerce_const_seq(raw_val))
    return PurePythonTensor(0.0)


def _extract_attr_kwargs(attributes: Mapping[str, AttributeValue]) -> dict[str, AttrScalar]:
    """Narrow IR node attributes into pure Python ``AttrScalar`` keyword arguments.

    Args:
        attributes (Mapping[str, AttributeValue]): Raw IR node attributes.

    Returns:
        dict[str, AttrScalar]: Filtered attribute mapping for ``execute_op``.
    """
    out: dict[str, AttrScalar] = {}
    for k, v in attributes.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)):
            if all(isinstance(item, int) and not isinstance(item, bool) for item in v):
                out[k] = [int(item) for item in v if isinstance(item, int)]
            elif all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in v):
                out[k] = [float(item) for item in v if isinstance(item, (int, float))]
    return out


def _execute_lowered_aot_graph(lowered: IRGraph, call_args: tuple[PurePythonTensor, ...]) -> PurePythonTensor:
    """Execute a lowered pure Python IR graph against positional ``call_args``.

    Args:
        lowered (IRGraph): Canonicalized and decomposed IR graph.
        call_args (tuple[PurePythonTensor, ...]): Positional input tensors.

    Returns:
        PurePythonTensor: Final evaluated output tensor.
    """
    input_tensor = call_args[0] if call_args else PurePythonTensor(0.0)
    env: dict[str, PurePythonTensor] = {
        init_name: _materialize_const(init_val) for init_name, init_val in lowered.initializers.items()
    }
    for idx, inp_name in enumerate(lowered.inputs):
        if inp_name not in env:
            env[inp_name] = call_args[idx] if idx < len(call_args) else input_tensor

    last_res: PurePythonTensor = input_tensor
    inp_node_idx = 0
    for node in lowered.nodes.values():
        if node.op_type == "Input":
            env[node.id] = call_args[inp_node_idx] if inp_node_idx < len(call_args) else input_tensor
            inp_node_idx += 1
        elif node.op_type == "Output":
            return env[node.inputs[0]] if (node.inputs and node.inputs[0] in env) else last_res
        elif node.op_type in ("Parameter", "Constant"):
            if node.id not in env:
                env[node.id] = (
                    _materialize_const(node.attributes["value"])
                    if "value" in node.attributes
                    else PurePythonTensor(0.0)
                )
        else:
            node_args: list[Operand] = [env[inp] for inp in node.inputs if inp in env] or [input_tensor]
            node_kw = _extract_attr_kwargs(node.attributes)
            res: PurePythonTensor | float | int = execute_op(node.op_type, None, *node_args, **node_kw)
            tensor_res = res if isinstance(res, PurePythonTensor) else PurePythonTensor(res)
            env[node.id] = tensor_res
            for out_name in node.outputs:
                env[out_name] = tensor_res
            last_res = tensor_res
    if lowered.outputs and lowered.outputs[0] in env:
        return env[lowered.outputs[0]]
    return last_res


@register_backend("pure_python")
class PurePythonGenerator(PythonStringGenerator):
    """Generate pure Python standard library code without external framework dependencies."""

    def __init__(self, graph: GraphInputType) -> None:
        """Initialize PurePythonGenerator.

        Args:
            graph (GraphInputType): Target computation graph or ProvenGraph.
        """
        super().__init__(graph)

    def get_fallback_prefix(self) -> str:
        """Get the library prefix string used when emitting pure Python math operations.

        Returns:
            str: Module prefix string 'math'.
        """
        return "math"

    def get_helper_functions(self) -> list[str]:
        """Get pure Python helper functions for code generation.

        Returns:
            list[str]: Helper function strings list.
        """
        return []

    _import_header: str = "import math"
    _func_name: str = "evaluate"

    def generic_visit(
        self,
        node: IRNode,
        input_vars: list[str],
        **kwargs: BackendArg,
    ) -> str:
        """Generate default pure Python code for an IR node.

        Args:
            node (IRNode): Target IR node.
            input_vars (list[str]): Names of input variables.
            **kwargs (BackendArg): Keyword compiler arguments.

        Returns:
            str: Emitted Python expression string.
        """
        del kwargs
        op: str = node.op_type.lower()
        if len(input_vars) == 1:
            if op in ("exp", "log", "sqrt", "sin", "cos", "tanh"):
                return f"{node.id} = math.{op}({input_vars[0]})"
            if op in ("neg", "negative"):
                return f"{node.id} = -{input_vars[0]}"
            return f"{node.id} = {input_vars[0]}"
        if len(input_vars) == 2:
            op_map: dict[str, str] = {
                "add": "+",
                "plus": "+",
                "sub": "-",
                "subtract": "-",
                "mul": "*",
                "multiply": "*",
                "div": "/",
                "divide": "/",
                "truediv": "/",
            }
            sym: str = op_map.get(op, "+")
            return f"{node.id} = {input_vars[0]} {sym} {input_vars[1]}"
        return f"{node.id} = None"

    def _compile_aot_impl(
        self,
        graph: IRGraph,
        **kwargs: BackendArg,
    ) -> BackendArg:
        """Compile computation graph into an executable pure Python callable preserving constants and initializers.

        Args:
            graph (IRGraph): The IR computation graph.
            **kwargs (BackendArg): Compiler options.

        Returns:
            BackendArg: Executable pure Python wrapper.
        """
        del kwargs
        from ml_switcheroo_compiler.transforms.passes.decompose_composite_nn import (
            canonicalize_op_names_pass,
            decompose_composite_nn_ops_pass,
        )

        lowered = decompose_composite_nn_ops_pass(
            canonicalize_op_names_pass(graph, target_backend="pure_python"),
            capability_bundle="pure_python",
        )

        def _runner(*call_args: BackendArg, **call_kw: BackendArg) -> PurePythonTensor:
            """Execute compiled computation graph against one or more positional input tensors.

            Args:
                *call_args (BackendArg): Positional input tensor(s) or numeric payloads.
                **call_kw (BackendArg): Unused keyword arguments.

            Returns:
                PurePythonTensor: Final computed output tensor.
            """
            del call_kw
            tensors = tuple(_materialize_const(arg) for arg in call_args)
            return _execute_lowered_aot_graph(lowered, tensors)

        return _runner

    @classmethod
    def get_eager_adapter(cls) -> EagerBackendAdapter:
        """Return the explicitly bound `EagerBackendAdapter` for Pure Python.

        Returns:
            EagerBackendAdapter: Concrete Pure Python eager backend adapter.
        """
        import math

        from ml_switcheroo_compiler.backends.eager_registry import BackendOperand
        from ml_switcheroo_compiler.backends.typeclasses import (
            CoreEagerDictionary,
            CreationDictionary,
            ElementwiseBinaryDictionary,
            ElementwiseUnaryDictionary,
            LinearAlgebraDictionary,
            ReductionDictionary,
            require_core_eager_typeclass,
        )

        def _pp_fill(val: float, shape: tuple[int, ...], dtype: str | None = None) -> BackendOperand:
            """Allocate a `PurePythonTensor` of `shape` filled with scalar `val`.

            Args:
                val (float): Fill scalar value.
                shape (tuple[int, ...]): Target tensor dimensions.
                dtype (str | None): Optional dtype string.

            Returns:
                BackendOperand: Allocated pure-Python tensor.
            """
            count = 1
            for dim in shape:
                count *= max(dim, 0)
            payload = val if not shape else [val for _ in range(count)]
            res: BackendOperand = PurePythonTensor(payload, shape=shape, dtype=dtype or "float32")
            return res

        def _pp_ingest(data: BackendOperand, dtype: str | None = None) -> PurePythonTensor:
            """Convert host `data` into a `PurePythonTensor`.

            Args:
                data (BackendOperand): Host scalar, list, or `PurePythonTensor`.
                dtype (str | None): Optional dtype string.

            Returns:
                PurePythonTensor: Wrapped `PurePythonTensor`.
            """
            if isinstance(data, PurePythonTensor):
                return data
            if isinstance(data, (int, float)):
                return PurePythonTensor(data, dtype=dtype or "float32")
            if isinstance(data, (list, tuple)):
                flat_nums = [float(str(v)) for v in data]
                return PurePythonTensor(flat_nums, dtype=dtype or "float32")
            return PurePythonTensor(0.0, dtype=dtype or "float32")

        def _pp_bin(op_name: str, lhs: BackendOperand, rhs: BackendOperand) -> BackendOperand:
            """Execute binary PurePython op on `lhs` and `rhs`.

            Args:
                op_name (str): Operation name.
                lhs (BackendOperand): Left operand.
                rhs (BackendOperand): Right operand.

            Returns:
                BackendOperand: Evaluated `PurePythonTensor`.
            """
            a = _pp_ingest(lhs)
            b = _pp_ingest(rhs)
            res: BackendOperand = execute_op(op_name, None, a, b)
            return res

        def _pp_reduce_op(
            x: BackendOperand,
            op_name: str,
            axis: Sequence[int] | int | None,
            keepdims: bool,
        ) -> BackendOperand:
            """Reduce `x` via `sum` or `mean`, returning scalar `float` for full unkept reductions.

            Args:
                x (BackendOperand): Input `PurePythonTensor` or scalar operand.
                op_name (str): Reduction mode (`'sum'` or `'mean'`).
                axis (Sequence[int] | int | None): Optional reduction axis or axes.
                keepdims (bool): Whether to retain reduced dimensions.

            Returns:
                BackendOperand: Scalar `float` for full reductions without `keepdims`, else `PurePythonTensor`.
            """
            res = pp_reduce(_pp_ingest(x), op_name, axes=axis, keepdims=keepdims)
            if axis is None and not keepdims and not res.shape and isinstance(res.data, (int, float)):
                return float(res.data)
            return res

        tc_dict = require_core_eager_typeclass(
            CoreEagerDictionary[BackendOperand](
                creation=CreationDictionary[BackendOperand](
                    zeros_fn=lambda shape, dtype: _pp_fill(0.0, shape, dtype),
                    ones_fn=lambda shape, dtype: _pp_fill(1.0, shape, dtype),
                    array_fn=_pp_ingest,
                    asarray_fn=_pp_ingest,
                ),
                unary=ElementwiseUnaryDictionary[BackendOperand](
                    abs_fn=lambda x: (
                        x.apply_elementwise(abs) if isinstance(x, PurePythonTensor) else abs(float(str(x)))
                    ),
                    exp_fn=lambda x: x.exp() if isinstance(x, PurePythonTensor) else math.exp(float(str(x))),
                    log_fn=lambda x: x.log() if isinstance(x, PurePythonTensor) else math.log(float(str(x))),
                    sqrt_fn=lambda x: x.sqrt() if isinstance(x, PurePythonTensor) else math.sqrt(float(str(x))),
                    sin_fn=lambda x: x.sin() if isinstance(x, PurePythonTensor) else math.sin(float(str(x))),
                    cos_fn=lambda x: x.cos() if isinstance(x, PurePythonTensor) else math.cos(float(str(x))),
                    tanh_fn=lambda x: x.tanh() if isinstance(x, PurePythonTensor) else math.tanh(float(str(x))),
                ),
                binary=ElementwiseBinaryDictionary[BackendOperand](
                    add_fn=lambda lhs, rhs: _pp_bin("add", lhs, rhs),
                    subtract_fn=lambda lhs, rhs: _pp_bin("subtract", lhs, rhs),
                    multiply_fn=lambda lhs, rhs: _pp_bin("multiply", lhs, rhs),
                    divide_fn=lambda lhs, rhs: _pp_bin("divide", lhs, rhs),
                ),
                linalg=LinearAlgebraDictionary[BackendOperand](
                    matmul_fn=lambda lhs, rhs: pp_matmul(_pp_ingest(lhs), _pp_ingest(rhs)),
                    reshape_fn=lambda x, shape: pp_reshape(_pp_ingest(x), shape),
                    transpose_fn=lambda x, axes: (
                        x
                        if (not isinstance(x, PurePythonTensor) or (axes is None and len(x.shape) < 2))
                        else pp_transpose(x, axes)
                    ),
                ),
                reduction=ReductionDictionary[BackendOperand](
                    sum_fn=lambda x, axis, keepdims: _pp_reduce_op(x, "sum", axis, keepdims),
                    mean_fn=lambda x, axis, keepdims: _pp_reduce_op(x, "mean", axis, keepdims),
                ),
            )
        )

        return StaticEagerBackendAdapter(
            backend_name="pure_python",
            ops={
                "abs": abs,
                "sin": math.sin,
                "cos": math.cos,
                "tanh": math.tanh,
                "exp": math.exp,
                "log": math.log,
                "sqrt": math.sqrt,
                "array": cls.array,
                "asarray": cls.asarray,
                "zeros": cls.zeros,
            },
            module=math,
            typeclass_dict=tc_dict,
        )
