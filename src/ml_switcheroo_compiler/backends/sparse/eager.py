"""Dedicated eager execution handlers and dispatch for the Sparse COO backend."""

from __future__ import annotations

import logging
import typing
from types import ModuleType

from ml_switcheroo_compiler.backends import mapping_loader
from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    BackendOperand,
    global_eager_registry,
    require_callable,
)
from ml_switcheroo_compiler.backends.sparse import kernels, types
from ml_switcheroo_compiler.backends.sparse.types import (
    _SP_BACKEND,
    COOTensor,
    CSCTensor,
    CSRTensor,
)
from ml_switcheroo_compiler.backends.static_module_bindings import register_module_binding_extractor
from ml_switcheroo_compiler.core.errors import BackendNotSupportedError

_T = typing.TypeVar("_T")


def _make_sparse_coo_tensor(
    indices: BackendArg,
    values: BackendArg,
    shape: tuple[int, ...],
) -> COOTensor:
    """Construct a `COOTensor` from `indices`, `values`, and `shape`.

    Args:
        indices (BackendArg): Integer coordinate array of shape `(ndim, nnz)`.
        values (BackendArg): Non-zero values array of shape `(nnz,)`.
        shape (tuple[int, ...]): Full dense tensor shape.

    Returns:
        COOTensor: Constructed sparse COO tensor.
    """
    return COOTensor(indices=indices, values=values, shape=shape)


_DIRECT_OPS: dict[str, BackendOperand] = {
    "coo_fromdense": kernels.coo_fromdense,
    "coo_todense": kernels.coo_todense,
    "coo_matmat": kernels.coo_matmat,
    "coo_matvec": kernels.coo_matvec,
    "Add": kernels.coo_add,
    "add": kernels.coo_add,
    "Sub": kernels.coo_sub,
    "sub": kernels.coo_sub,
    "Subtract": kernels.coo_sub,
    "subtract": kernels.coo_sub,
    "Mul": kernels.coo_mul,
    "mul": kernels.coo_mul,
    "Multiply": kernels.coo_mul,
    "multiply": kernels.coo_mul,
    "Neg": kernels.coo_neg,
    "neg": kernels.coo_neg,
    "Abs": kernels.coo_abs,
    "abs": kernels.coo_abs,
    "Transpose": kernels.coo_transpose,
    "transpose": kernels.coo_transpose,
    "Sum": kernels.coo_sum,
    "sum": kernels.coo_sum,
    "Mean": kernels.coo_mean,
    "mean": kernels.coo_mean,
    "Relu": kernels.coo_relu,
    "relu": kernels.coo_relu,
    "Reshape": kernels.coo_reshape,
    "reshape": kernels.coo_reshape,
    "Dot": kernels.coo_dot,
    "dot": kernels.coo_dot,
    "MatMul": kernels.coo_matmat,
    "matmul": kernels.coo_matmat,
    "spmm": kernels.spmm,
    "spgemm": kernels.spgemm,
    "dense_spmm": kernels.dense_spmm,
    "csr_add": kernels.csr_add,
    "csc_add": kernels.csc_add,
    "csr_sub": kernels.csr_sub,
    "csc_sub": kernels.csc_sub,
    "sparse_mask": kernels.sparse_mask,
    "sparse_conv2d_mask": kernels.sparse_conv2d_mask,
    "sparse_softmax": kernels.sparse_softmax,
    "graph_norm_adjacency": kernels.graph_norm_adjacency,
    "gnn_spmm_attention": kernels.gnn_spmm_attention,
    "sparse_dropout": kernels.sparse_dropout,
    "coo_to_csr": types.coo_to_csr,
    "coo_to_csc": types.coo_to_csc,
    "csr_to_coo": types.csr_to_coo,
    "csr_to_csc": types.csr_to_csc,
    "csc_to_coo": types.csc_to_coo,
    "csc_to_csr": types.csc_to_csr,
    "SparseCooTensor": _make_sparse_coo_tensor,
}


def _dispatch_sparse_matmul(a: BackendArg, b: BackendArg) -> tuple[bool, BackendArg]:
    """Dispatch sparse matrix multiplication (SpMM, Dense-SpMM, and SpGEMM) by operand types.

    Args:
        a (BackendArg): Left matrix operand.
        b (BackendArg): Right matrix operand.

    Returns:
        tuple[bool, BackendArg]: Handled flag and computed matrix product.
    """
    if isinstance(a, (COOTensor, CSRTensor, CSCTensor)) and isinstance(b, _SP_BACKEND.ndarray):
        coo_a = a if isinstance(a, COOTensor) else a.to_coo()
        return True, kernels.spmm(coo_a, b)
    if isinstance(a, _SP_BACKEND.ndarray) and isinstance(b, (COOTensor, CSRTensor, CSCTensor)):
        coo_b = b if isinstance(b, COOTensor) else b.to_coo()
        return True, kernels.dense_spmm(a, coo_b)
    if isinstance(a, COOTensor) and isinstance(b, COOTensor):
        return True, kernels.spgemm(a, b).to_coo()
    if isinstance(a, CSRTensor) and isinstance(b, CSRTensor):
        return True, kernels.spgemm(a.to_coo(), b.to_coo())
    if isinstance(a, CSCTensor) and isinstance(b, CSCTensor):
        return True, kernels.spgemm(a.to_coo(), b.to_coo()).to_coo().to_csc()
    return False, None


def _dispatch_sparse_linalg(
    op_type: str,
    a: BackendArg,
    b: BackendArg,
) -> tuple[bool, BackendArg]:
    """Dispatch sparse linear algebra and arithmetic based on operand format types.

    Args:
        op_type (str): Name of the operation.
        a (BackendArg): First operand.
        b (BackendArg): Second operand.

    Returns:
        tuple[bool, BackendArg]: Handled flag and computed result.
    """
    if op_type in ("MatMul", "matmul", "Dot", "dot"):
        return _dispatch_sparse_matmul(a, b)

    if op_type in ("Add", "add"):
        if isinstance(a, CSRTensor) and isinstance(b, CSRTensor):
            return True, kernels.csr_add(a, b)
        if isinstance(a, CSCTensor) and isinstance(b, CSCTensor):
            return True, kernels.csc_add(a, b)

    if op_type in ("Sub", "sub"):
        if isinstance(a, CSRTensor) and isinstance(b, CSRTensor):
            return True, kernels.csr_sub(a, b)
        if isinstance(a, CSCTensor) and isinstance(b, CSCTensor):
            return True, kernels.csc_sub(a, b)

    return False, None


def is_supported_op(op_type: str) -> bool:
    """Return ``True`` when ``op_type`` is supported by the Sparse COO backend.

    Args:
        op_type (str): Canonical IR operation name.

    Returns:
        bool: ``True`` if handled natively, via sparse schema mappings, or eager registry.
    """
    if op_type in _DIRECT_OPS or op_type in ("MatMul", "matmul", "Matmul", "Dot", "dot", "Add", "add", "Sub", "sub"):
        return True
    schema = mapping_loader.load_backend_mappings("sparse")
    return op_type in schema.operations or global_eager_registry.get(op_type) is not None


def execute_op(
    cls: type[_T] | None,
    /,
    op_type: str,
    *args: BackendArg,
    **kwargs: BackendArg,
) -> BackendArg:
    """Execute operation eagerly on the Sparse COO backend.

    Args:
        cls (type | None): The caller class or context.
        op_type (str): The name of the operation.
        *args (BackendArg): Positional arguments for the op.
        **kwargs (BackendArg): Keyword arguments for the op.

    Returns:
        BackendArg: Result of sparse COO kernel evaluation.

    Raises:
        BackendNotSupportedError: If op is unmapped and not in eager registry.
    """
    del cls
    if len(args) >= 2:
        handled, linalg_res = _dispatch_sparse_linalg(op_type, args[0], args[1])
        if handled:
            return linalg_res

    if op_type in _DIRECT_OPS:
        handler = _DIRECT_OPS[op_type]
        return require_callable(handler)(*args, **kwargs)

    schema = mapping_loader.load_backend_mappings("sparse")
    if op_type in schema.operations:
        try:
            return mapping_loader.dispatch_eager_op(
                "sparse",
                op_type,
                list(args),
                dict(kwargs),
                backend_module=kernels,
            )
        except BackendNotSupportedError:
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

    func = global_eager_registry.get(op_type)
    if func is not None:
        processed_args: list[BackendArg] = []
        for a in args:
            if isinstance(a, (COOTensor, CSRTensor, CSCTensor)):
                processed_args.append(a.to_dense())
            else:
                processed_args.append(a)
        res = func(_SP_BACKEND, *processed_args, **kwargs)
        if isinstance(res, _SP_BACKEND.ndarray):
            return COOTensor.from_dense(res)
        return res

    from ml_switcheroo_compiler.backends.common.domain_eager_helpers import raise_backend_capability_fault

    msg = f"Operation '{op_type}' is not implemented for Sparse COO backend."
    raise_backend_capability_fault("sparse", op_type, msg)


def _extract_sparse_kernels_module_bindings(mod: ModuleType) -> dict[str, BackendOperand | ModuleType]:
    """Return static symbol bindings for `ml_switcheroo_compiler.backends.sparse.kernels`.

    Args:
        mod (ModuleType): Imported sparse kernels module.

    Returns:
        dict[str, BackendOperand | ModuleType]: Statically bound kernel symbol table.
    """
    del mod
    return {
        "coo_sum_duplicates": kernels.coo_sum_duplicates,
        "coo_fromdense": kernels.coo_fromdense,
        "coo_todense": kernels.coo_todense,
        "coo_matmat": kernels.coo_matmat,
        "coo_matvec": kernels.coo_matvec,
        "coo_transpose": kernels.coo_transpose,
        "coo_add": kernels.coo_add,
        "coo_neg": kernels.coo_neg,
        "coo_sub": kernels.coo_sub,
        "coo_mul": kernels.coo_mul,
        "coo_abs": kernels.coo_abs,
        "coo_relu": kernels.coo_relu,
        "coo_reshape": kernels.coo_reshape,
        "coo_sum": kernels.coo_sum,
        "coo_mean": kernels.coo_mean,
        "coo_dot": kernels.coo_dot,
        "spmm": kernels.spmm,
        "spgemm": kernels.spgemm,
        "spmm_grad": kernels.spmm_grad,
        "spgemm_grad": kernels.spgemm_grad,
        "dense_spmm": kernels.dense_spmm,
        "csr_add": kernels.csr_add,
        "csc_add": kernels.csc_add,
        "csr_sub": kernels.csr_sub,
        "csc_sub": kernels.csc_sub,
        "sparse_mask": kernels.sparse_mask,
        "sparse_conv2d_mask": kernels.sparse_conv2d_mask,
        "sparse_softmax": kernels.sparse_softmax,
        "graph_norm_adjacency": kernels.graph_norm_adjacency,
        "gnn_spmm_attention": kernels.gnn_spmm_attention,
        "sparse_dropout": kernels.sparse_dropout,
    }


def _extract_sparse_package_bindings(mod: ModuleType) -> dict[str, BackendOperand | ModuleType]:
    """Return static symbol bindings for `ml_switcheroo_compiler.backends.sparse`.

    Args:
        mod (ModuleType): Imported sparse backend package module.

    Returns:
        dict[str, BackendOperand | ModuleType]: Statically bound package export table.
    """
    del mod
    import ml_switcheroo_compiler.backends.sparse.eager as _eager_mod
    import ml_switcheroo_compiler.backends.sparse.generator as _gen_mod

    return {
        "COOTensor": COOTensor,
        "CSCTensor": CSCTensor,
        "CSRTensor": CSRTensor,
        "SparseGenerator": _gen_mod.SparseGenerator,
        "array": types.array,
        "asarray": types.asarray,
        "coo_to_csc": types.coo_to_csc,
        "coo_to_csr": types.coo_to_csr,
        "csc_add": kernels.csc_add,
        "csc_to_coo": types.csc_to_coo,
        "csc_to_csr": types.csc_to_csr,
        "csr_add": kernels.csr_add,
        "csr_to_coo": types.csr_to_coo,
        "csr_to_csc": types.csr_to_csc,
        "dense_spmm": kernels.dense_spmm,
        "eager": _eager_mod,
        "execute_op": execute_op,
        "generator": _gen_mod,
        "item": types.item,
        "kernels": kernels,
        "sparse_conv2d_mask": kernels.sparse_conv2d_mask,
        "sparse_mask": kernels.sparse_mask,
        "spgemm": kernels.spgemm,
        "spgemm_grad": kernels.spgemm_grad,
        "spmm": kernels.spmm,
        "spmm_grad": kernels.spmm_grad,
        "types": types,
        "zeros": types.zeros,
    }


register_module_binding_extractor(
    "ml_switcheroo_compiler.backends.sparse.kernels",
    _extract_sparse_kernels_module_bindings,
)
register_module_binding_extractor(
    "ml_switcheroo_compiler.backends.sparse",
    _extract_sparse_package_bindings,
)
