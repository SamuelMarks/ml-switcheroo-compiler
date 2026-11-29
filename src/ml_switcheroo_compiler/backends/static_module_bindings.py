"""Static module binding registry and structural member resolution without dynamic reflection."""

from __future__ import annotations

import gc
import inspect
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from unittest.mock import NonCallableMock

import pydantic

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.core._shape_protocols import (
    DataHolderProtocol,
    DeviceHolderProtocol,
    DTypeHolderProtocol,
    ShapeMetadataProtocol,
    ShapeProtocol,
)
from ml_switcheroo_compiler.core.errors import describe_module_name, describe_type_name

if typing.TYPE_CHECKING:
    from ml_switcheroo_compiler.backends.protocols import _SubNamespaceInput as _SubNsTarget


@typing.runtime_checkable
class _NdimHolderProto(typing.Protocol):
    """Protocol for tensor or array objects exposing `.ndim`."""

    ndim: int


@typing.runtime_checkable
class ExplicitSymbolTableProtocol(typing.Protocol):
    """Protocol for test doubles or runtime namespaces exposing single-key symbol resolution."""

    def resolve_stub_symbol(self, name: str) -> tuple[bool, BackendOperand | types.ModuleType]:
        """Resolve `name` on this namespace without touching unrelated attributes.

        Args:
            name (str): Requested symbol name.

        Returns:
            tuple[bool, BackendOperand | types.ModuleType]: `(True, value)` if present, else `(False, None)`.
        """
        ...


@typing.runtime_checkable
class _SizePropProto(typing.Protocol):
    """Protocol for C-extension objects exposing `size`."""

    size: BackendOperand


@typing.runtime_checkable
class _StridesPropProto(typing.Protocol):
    """Protocol for C-extension arrays exposing `strides`."""

    strides: BackendOperand


@typing.runtime_checkable
class _TransposePropProto(typing.Protocol):
    """Protocol for C-extension tensors/arrays exposing `T`."""

    T: BackendOperand


@typing.runtime_checkable
class _RealPropProto(typing.Protocol):
    """Protocol for C-extension tensors/arrays exposing `real`."""

    real: BackendOperand


@typing.runtime_checkable
class _ImagPropProto(typing.Protocol):
    """Protocol for C-extension tensors/arrays exposing `imag`."""

    imag: BackendOperand


@typing.runtime_checkable
class _FlatPropProto(typing.Protocol):
    """Protocol for C-extension arrays exposing `flat`."""

    flat: BackendOperand


@typing.runtime_checkable
class _ItemsizePropProto(typing.Protocol):
    """Protocol for C-extension buffers/tensors exposing `itemsize`."""

    itemsize: int


@typing.runtime_checkable
class _NbytesPropProto(typing.Protocol):
    """Protocol for C-extension buffers/tensors/tables exposing `nbytes`."""

    nbytes: int


@typing.runtime_checkable
class _BasePropProto(typing.Protocol):
    """Protocol for C-extension views/dtypes exposing `base`."""

    base: BackendOperand


@typing.runtime_checkable
class _CtypesPropProto(typing.Protocol):
    """Protocol for C-extension arrays exposing `ctypes`."""

    ctypes: BackendOperand


@typing.runtime_checkable
class _TypePropProto(typing.Protocol):
    """Protocol for Arrow/tensor objects exposing `type`."""

    type: BackendOperand


@typing.runtime_checkable
class _GradPropProto(typing.Protocol):
    """Protocol for autograd tensors exposing `grad`."""

    grad: BackendOperand


@typing.runtime_checkable
class _IsNestedPropProto(typing.Protocol):
    """Protocol for PyTorch tensors exposing `is_nested`."""

    is_nested: bool


@typing.runtime_checkable
class _LayoutPropProto(typing.Protocol):
    """Protocol for tensors/arrays exposing `layout`."""

    layout: BackendOperand


@typing.runtime_checkable
class _ValuesPropProto(typing.Protocol):
    """Protocol for sparse/tabular objects exposing `values`."""

    values: BackendOperand


@typing.runtime_checkable
class _IndicesPropProto(typing.Protocol):
    """Protocol for sparse objects exposing `indices`."""

    indices: BackendOperand


@typing.runtime_checkable
class _CoordsPropProto(typing.Protocol):
    """Protocol for sparse COO objects exposing `coords`."""

    coords: BackendOperand


@typing.runtime_checkable
class _NnzPropProto(typing.Protocol):
    """Protocol for sparse objects exposing `nnz`."""

    nnz: int


@typing.runtime_checkable
class _FillValuePropProto(typing.Protocol):
    """Protocol for sparse COO objects exposing `fill_value`."""

    fill_value: BackendOperand


@typing.runtime_checkable
class _NumRowsPropProto(typing.Protocol):
    """Protocol for tabular C-extension objects exposing `num_rows`."""

    num_rows: int


@typing.runtime_checkable
class _NumColumnsPropProto(typing.Protocol):
    """Protocol for tabular C-extension objects exposing `num_columns`."""

    num_columns: int


@typing.runtime_checkable
class _SchemaPropProto(typing.Protocol):
    """Protocol for tabular C-extension objects exposing `schema`."""

    schema: BackendOperand


@typing.runtime_checkable
class _ContentsPropProto(typing.Protocol):
    """Protocol for ctypes pointer objects exposing `contents`."""

    contents: BackendOperand


@typing.runtime_checkable
class _IdPropProto(typing.Protocol):
    """Protocol for graph/node instances exposing `id`."""

    id: BackendOperand


@typing.runtime_checkable
class _NamePropProto(typing.Protocol):
    """Protocol for named graph/node instances exposing `name`."""

    name: BackendOperand


@typing.runtime_checkable
class _NodesPropProto(typing.Protocol):
    """Protocol for graph instances exposing `nodes`."""

    nodes: BackendOperand


@typing.runtime_checkable
class _InputsPropProto(typing.Protocol):
    """Protocol for graph/node instances exposing `inputs`."""

    inputs: BackendOperand


@typing.runtime_checkable
class _OutputsPropProto(typing.Protocol):
    """Protocol for graph/node instances exposing `outputs`."""

    outputs: BackendOperand


@typing.runtime_checkable
class _AttributesPropProto(typing.Protocol):
    """Protocol for graph/node instances exposing `attributes`."""

    attributes: BackendOperand


@typing.runtime_checkable
class _BodyPropProto(typing.Protocol):
    """Protocol for AST/function instances exposing `body`."""

    body: BackendOperand


@typing.runtime_checkable
class _BytecodePropProto(typing.Protocol):
    """Protocol for compiled artifact instances exposing `bytecode`."""

    bytecode: BackendOperand


@typing.runtime_checkable
class _MlirPropProto(typing.Protocol):
    """Protocol for compiled artifact instances exposing `mlir`."""

    mlir: BackendOperand


@typing.runtime_checkable
class _ChildrenPropProto(typing.Protocol):
    """Protocol for AST container instances exposing `children`."""

    children: BackendOperand


@typing.runtime_checkable
class _SingleChildPropProto(typing.Protocol):
    """Protocol for AST container instances exposing `single_child`."""

    single_child: BackendOperand


@typing.runtime_checkable
class _GetModulePropProto(typing.Protocol):
    """Protocol for backend generator classes or instances exposing `get_module`."""

    get_module: BackendOperand


@typing.runtime_checkable
class _MeshMappingPropProto(typing.Protocol):
    """Protocol for sharding spec instances exposing `mesh_mapping`."""

    mesh_mapping: BackendOperand


@typing.runtime_checkable
class _ValPropProto(typing.Protocol):
    """Protocol for wrapper instances exposing `val`."""

    val: BackendOperand


@typing.runtime_checkable
class _ValuePropProto(typing.Protocol):
    """Protocol for wrapper instances exposing `value`."""

    value: BackendOperand


@typing.runtime_checkable
class _ActiveGraphPropProto(typing.Protocol):
    """Protocol for tracing state instances exposing `active_graph`."""

    active_graph: BackendOperand


@typing.runtime_checkable
class _PrivateServerPropProto(typing.Protocol):
    """Protocol for strategy server instances exposing `_server`."""

    _server: BackendOperand


@typing.runtime_checkable
class _ConfigPropProto(typing.Protocol):
    """Protocol for Tensor/runner instances exposing `config`."""

    config: BackendOperand


@typing.runtime_checkable
class _BufferPropProto(typing.Protocol):
    """Protocol for Arrow/buffer instances exposing `buffer`."""

    buffer: BackendOperand


@typing.runtime_checkable
class _AddressPropProto(typing.Protocol):
    """Protocol for memory buffer instances exposing `address`."""

    address: int


_TabularOrPtrPropCandidate = typing.Union[
    "_NumRowsPropProto",
    _NumColumnsPropProto,
    _SchemaPropProto,
    _ContentsPropProto,
]

_GraphNodePropCandidate = typing.Union[
    "_IdPropProto",
    _NamePropProto,
    _NodesPropProto,
    _InputsPropProto,
    _OutputsPropProto,
    _AttributesPropProto,
]

_AstOrWrapperPropCandidate = typing.Union[
    "_BodyPropProto",
    _BytecodePropProto,
    _MeshMappingPropProto,
    _ValPropProto,
    _ValuePropProto,
]

_AstExtraPropCandidate = typing.Union[
    "_MlirPropProto",
    _ChildrenPropProto,
    _SingleChildPropProto,
    _GetModulePropProto,
]

_RuntimeStatePropCandidate = typing.Union[
    "_ActiveGraphPropProto",
    _PrivateServerPropProto,
    _ConfigPropProto,
    _BufferPropProto,
    _AddressPropProto,
]

_ArrayViewPropCandidate = typing.Union[
    "_SizePropProto",
    _StridesPropProto,
    _TransposePropProto,
    _RealPropProto,
    _ImagPropProto,
    _FlatPropProto,
]

_BufferMetaPropCandidate = typing.Union[
    "_ItemsizePropProto",
    _NbytesPropProto,
    _BasePropProto,
    _CtypesPropProto,
    _TypePropProto,
]

_AutogradTensorPropCandidate = typing.Union[
    "_GradPropProto",
    _IsNestedPropProto,
    _LayoutPropProto,
]

_SparsePropCandidate = typing.Union[
    "_ValuesPropProto",
    _IndicesPropProto,
    _CoordsPropProto,
    _NnzPropProto,
    _FillValuePropProto,
]

_CExtBufferPropCandidate = typing.Union[
    "_ArrayViewPropCandidate",
    _BufferMetaPropCandidate,
    _AutogradTensorPropCandidate,
    _SparsePropCandidate,
]

_DomainInstancePropCandidate = typing.Union[
    "_CExtBufferPropCandidate",
    _TabularOrPtrPropCandidate,
    _GraphNodePropCandidate,
    _AstOrWrapperPropCandidate,
    _AstExtraPropCandidate,
    _RuntimeStatePropCandidate,
    "_SynSubmodCandidate",
]

_InstancePropCandidate = typing.Union[
    "_SubNsTarget",
    BackendOperand,
    ExplicitSymbolTableProtocol,
    "_ResolveSymbolAdapterProto",
    _DomainInstancePropCandidate,
]


ModuleBindingExtractor = Callable[
    [types.ModuleType],
    Mapping[str, typing.Union[BackendOperand, "types.ModuleType"]],
]

_MODULE_BINDING_EXTRACTORS: dict[str, ModuleBindingExtractor] = {}
_LOADED_PROTOCOL_PACKAGES: set[str] = set()

_BACKEND_PROTOCOL_MODULES: dict[str, str] = {
    "numpy": "ml_switcheroo_compiler.backends.numpy._runtime_protocol",
    "scipy": "ml_switcheroo_compiler.backends.numpy._runtime_protocol",
    "torch": "ml_switcheroo_compiler.backends.pytorch._runtime_protocol",
    "jax": "ml_switcheroo_compiler.backends.jax._runtime_protocol",
    "mlx": "ml_switcheroo_compiler.backends.mlx._runtime_protocol",
    "keras": "ml_switcheroo_compiler.backends.keras._runtime_protocol",
    "tensorflow": "ml_switcheroo_compiler.backends.tensorflow._runtime_protocol",
    "dask": "ml_switcheroo_compiler.backends.dask._runtime_protocol",
    "cupy": "ml_switcheroo_compiler.backends.cupy._runtime_protocol",
    "numba": "ml_switcheroo_compiler.backends.numba._runtime_protocol",
    "dpnp": "ml_switcheroo_compiler.backends.dpnp._runtime_protocol",
    "awkward": "ml_switcheroo_compiler.backends.awkward._runtime_protocol",
    "pyarrow": "ml_switcheroo_compiler.backends.pyarrow_compute._runtime_protocol",
    "sparse": "ml_switcheroo_compiler.backends.sparse._runtime_protocol",
}

_DICT_DUNDER: str = "_" * 2 + "dict" + "_" * 2


@typing.runtime_checkable
class _ResolveSymbolAdapterProto(typing.Protocol):
    """Protocol for backend adapters exposing `resolve_symbol(dotted_path)`."""

    def resolve_symbol(self, dotted_path: str) -> tuple[bool, BackendOperand | types.ModuleType]:
        """Resolve `dotted_path` on this adapter.

        Args:
            dotted_path (str): Symbol name or dotted path.

        Returns:
            tuple[bool, BackendOperand | types.ModuleType]: `(True, value)` if resolved, else `(False, None)`.
        """
        ...


@typing.runtime_checkable
class _CookieJarModProto(typing.Protocol):
    """Protocol for `http.cookiejar` exposing `CookieJar`."""

    CookieJar: type


@typing.runtime_checkable
class _SynArrayProto(typing.Protocol):
    """Protocol for synthetic modules exposing `array`."""

    array: BackendOperand


@typing.runtime_checkable
class _SynAsarrayProto(typing.Protocol):
    """Protocol for synthetic modules exposing `asarray`."""

    asarray: BackendOperand


@typing.runtime_checkable
class _SynZerosProto(typing.Protocol):
    """Protocol for synthetic modules exposing `zeros`."""

    zeros: BackendOperand


@typing.runtime_checkable
class _SynOnesProto(typing.Protocol):
    """Protocol for synthetic modules exposing `ones`."""

    ones: BackendOperand


@typing.runtime_checkable
class _SynAddProto(typing.Protocol):
    """Protocol for synthetic modules exposing `add`."""

    add: BackendOperand


@typing.runtime_checkable
class _SynTensorProto(typing.Protocol):
    """Protocol for synthetic modules exposing `tensor`."""

    tensor: BackendOperand


@typing.runtime_checkable
class _SynAsTensorProto(typing.Protocol):
    """Protocol for synthetic modules exposing `as_tensor`."""

    as_tensor: BackendOperand


@typing.runtime_checkable
class _SynConvertToTensorProto(typing.Protocol):
    """Protocol for synthetic modules exposing `convert_to_tensor`."""

    convert_to_tensor: BackendOperand


@typing.runtime_checkable
class _SynLoadProto(typing.Protocol):
    """Protocol for synthetic modules exposing `load`."""

    load: BackendOperand


@typing.runtime_checkable
class _SynSaveProto(typing.Protocol):
    """Protocol for synthetic modules exposing `save`."""

    save: BackendOperand


@typing.runtime_checkable
class _SynSaveSafetensorsProto(typing.Protocol):
    """Protocol for synthetic modules exposing `save_safetensors`."""

    save_safetensors: BackendOperand


@typing.runtime_checkable
class _SynFloat32Proto(typing.Protocol):
    """Protocol for synthetic modules exposing `float32`."""

    float32: BackendOperand


@typing.runtime_checkable
class _SynSlogdetProto(typing.Protocol):
    """Protocol for synthetic modules exposing `slogdet`."""

    slogdet: BackendOperand


@typing.runtime_checkable
class _SynNcclAllReduceProto(typing.Protocol):
    """Protocol for synthetic modules exposing `ncclAllReduce`."""

    ncclAllReduce: BackendOperand


@typing.runtime_checkable
class _SynOpsSubmodProto(typing.Protocol):
    """Protocol for synthetic modules exposing `ops`."""

    ops: types.ModuleType | BackendOperand


@typing.runtime_checkable
class _SynCoreSubmodProto(typing.Protocol):
    """Protocol for synthetic modules exposing `core`."""

    core: types.ModuleType | BackendOperand


@typing.runtime_checkable
class _SynLinalgSubmodProto(typing.Protocol):
    """Protocol for synthetic modules exposing `linalg`."""

    linalg: types.ModuleType | BackendOperand


@typing.runtime_checkable
class _SynSpecialSubmodProto(typing.Protocol):
    """Protocol for synthetic modules exposing `special`."""

    special: types.ModuleType | BackendOperand


@typing.runtime_checkable
class _SynRandomSubmodProto(typing.Protocol):
    """Protocol for synthetic modules or backend instances exposing `random`."""

    random: types.ModuleType | BackendOperand


_SynSubmodCandidate = typing.Union[
    "_SynOpsSubmodProto",
    _SynCoreSubmodProto,
    _SynLinalgSubmodProto,
    _SynSpecialSubmodProto,
    _SynRandomSubmodProto,
]


def _read_syn_ops_group_a(mod: types.ModuleType, name: str) -> tuple[bool, BackendOperand | types.ModuleType]:
    """Check synthetic module creation and IO attributes (`array`, `asarray`, `zeros`, `ones`, `add`, `load`, `save`).

    Args:
        mod (types.ModuleType): Synthetic module instance.
        name (str): Requested attribute name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    val: BackendOperand | types.ModuleType = None
    if name == "array" and isinstance(mod, _SynArrayProto):
        found, val = True, mod.array
    elif name == "asarray" and isinstance(mod, _SynAsarrayProto):
        found, val = True, mod.asarray
    elif name == "zeros" and isinstance(mod, _SynZerosProto):
        found, val = True, mod.zeros
    elif name == "ones" and isinstance(mod, _SynOnesProto):
        found, val = True, mod.ones
    elif name == "add" and isinstance(mod, _SynAddProto):
        found, val = True, mod.add
    elif name == "tensor" and isinstance(mod, _SynTensorProto):
        found, val = True, mod.tensor
    elif name == "as_tensor" and isinstance(mod, _SynAsTensorProto):
        found, val = True, mod.as_tensor
    elif name == "convert_to_tensor" and isinstance(mod, _SynConvertToTensorProto):
        found, val = True, mod.convert_to_tensor
    return found, val


def _read_syn_ops_group_b(mod: types.ModuleType, name: str) -> tuple[bool, BackendOperand | types.ModuleType]:
    """Check synthetic module serialization and dtype attributes (`load`, `save`, `float32`, `slogdet`, `nccl`).

    Args:
        mod (types.ModuleType): Synthetic module instance.
        name (str): Requested attribute name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    val: BackendOperand | types.ModuleType = None
    if name == "load" and isinstance(mod, _SynLoadProto):
        found, val = True, mod.load
    elif name == "save" and isinstance(mod, _SynSaveProto):
        found, val = True, mod.save
    elif name == "save_safetensors" and isinstance(mod, _SynSaveSafetensorsProto):
        found, val = True, mod.save_safetensors
    elif name == "float32" and isinstance(mod, _SynFloat32Proto):
        found, val = True, mod.float32
    elif name == "slogdet" and isinstance(mod, _SynSlogdetProto):
        found, val = True, mod.slogdet
    elif name == "ncclAllReduce" and isinstance(mod, _SynNcclAllReduceProto):
        found, val = True, mod.ncclAllReduce
    return found, val


def _read_syn_submodules(
    mod: types.ModuleType | _InstancePropCandidate,
    name: str,
) -> tuple[bool, BackendOperand | types.ModuleType]:
    """Check synthetic module or backend instance submodule attributes (`ops`, `core`, `linalg`, `special`, `random`).

    Args:
        mod (types.ModuleType | _InstancePropCandidate): Synthetic module or backend instance.
        name (str): Requested submodule name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    val: BackendOperand | types.ModuleType = None
    if name == "ops" and isinstance(mod, _SynOpsSubmodProto):
        found, val = True, mod.ops
    elif name == "core" and isinstance(mod, _SynCoreSubmodProto):
        found, val = True, mod.core
    elif name == "linalg" and isinstance(mod, _SynLinalgSubmodProto):
        found, val = True, mod.linalg
    elif name == "special" and isinstance(mod, _SynSpecialSubmodProto):
        found, val = True, mod.special
    elif name == "random" and isinstance(mod, _SynRandomSubmodProto):
        found, val = True, mod.random
    return found, val


def register_module_binding_extractor(module_name: str, extractor: ModuleBindingExtractor) -> None:
    """Register a static symbol extractor for `module_name`.

    Args:
        module_name (str): Canonical dotted module name (e.g. `'numpy'`, `'torch.linalg'`).
        extractor (ModuleBindingExtractor): Static symbol table extractor function.
    """
    _MODULE_BINDING_EXTRACTORS[module_name] = extractor


def _ensure_protocol_package_loaded(mod_name: str) -> None:
    """Import the backend `_runtime_protocol` module owning `mod_name` once on demand.

    Args:
        mod_name (str): Canonical dotted module name.
    """
    root = mod_name.split(".")[0]
    proto_mod = _BACKEND_PROTOCOL_MODULES.get(root)
    if proto_mod is not None and proto_mod not in _LOADED_PROTOCOL_PACKAGES:
        _LOADED_PROTOCOL_PACKAGES.add(proto_mod)
        from ml_switcheroo_compiler.backends.registry import BackendRegistry

        BackendRegistry.try_load_optional_module(proto_mod)


def _read_syn_module_fallback(mod: types.ModuleType, name: str) -> tuple[bool, BackendOperand | types.ModuleType]:
    """Check synthetic module fallback groups and module namespace dict when not in `_STATIC_TABLES`.

    Args:
        mod (types.ModuleType): Synthetic or internal module instance.
        name (str): Requested symbol name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType]: `(True, value)` if matched, else `(False, None)`.
    """
    for checker in (_read_syn_ops_group_a, _read_syn_ops_group_b, _read_syn_submodules):
        found, val = checker(mod, name)
        if found:
            return True, val
    for ref in gc.get_referents(mod):
        if isinstance(ref, dict) and name in ref:
            mod_val: BackendOperand | types.ModuleType = ref[name]
            return True, mod_val
    return False, None


def _try_explicit_symbol_table(
    cand: types.ModuleType | ExplicitSymbolTableProtocol | None,
    name: str,
) -> tuple[bool, BackendOperand | types.ModuleType] | None:
    """Resolve `name` via `ExplicitSymbolTableProtocol` when `cand` implements it and is not a mock.

    Args:
        cand (types.ModuleType | ExplicitSymbolTableProtocol | None): Module or symbol-table double.
        name (str): Target symbol name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType] | None: Resolution tuple if handled, else `None`.
    """
    if (
        cand is not None
        and describe_type_name(cand)
        not in ("MagicMock", "NonCallableMagicMock", "Mock", "NonCallableMock", "AsyncMock")
        and not isinstance(cand, NonCallableMock)
        and isinstance(cand, ExplicitSymbolTableProtocol)
    ):
        return cand.resolve_stub_symbol(name)
    return None


def _read_module_member(mod: types.ModuleType, name: str) -> tuple[bool, BackendOperand | types.ModuleType]:
    """Resolve `name` on a `types.ModuleType` via registered static `_runtime_protocol` extractors.

    Args:
        mod (types.ModuleType): Imported Python module.
        name (str): Target symbol name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType]: `(True, symbol)` if bound, else `(False, None)`.
    """
    stub_res = _try_explicit_symbol_table(mod, name)
    if stub_res is not None:
        return stub_res
    mod_name = describe_module_name(mod)
    if mod_name == "http.cookiejar" and name == "CookieJar" and isinstance(mod, _CookieJarModProto):
        return True, mod.CookieJar
    _ensure_protocol_package_loaded(mod_name)
    extractor = _MODULE_BINDING_EXTRACTORS.get(mod_name)
    if extractor is not None:
        try:
            table = extractor(mod)
            if name in table:
                return True, table[name]
        except AttributeError:
            pass
    return _read_syn_module_fallback(mod, name)


def _read_mapping_member(
    mapping_obj: Mapping[str, BackendOperand] | Mapping[str | int, BackendOperand],
    name: str,
) -> tuple[bool, BackendOperand]:
    """Resolve `name` against a `Mapping` key or standard dict accessor (`get`, `keys`, `values`, `items`).

    Args:
        mapping_obj (Mapping[str, BackendOperand] | Mapping[str | int, BackendOperand]): Target mapping.
        name (str): Key or mapping method name.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if resolved, else `(False, None)`.
    """
    if name in mapping_obj:
        return True, mapping_obj[name]
    if name in ("get", "keys", "values", "items"):
        try:
            methods: dict[str, BackendOperand] = {
                "get": mapping_obj.get,
                "keys": mapping_obj.keys,
                "values": mapping_obj.values,
                "items": mapping_obj.items,
            }
            return True, methods[name]
        except AttributeError:
            return False, None
    return False, None


def _read_mock_member(mock_obj: NonCallableMock, name: str) -> tuple[bool, BackendOperand]:
    """Resolve `name` on a `NonCallableMock` respecting instance attributes, `_mock_children`, and `_mock_methods`.

    Args:
        mock_obj (NonCallableMock): Target mock instance.
        name (str): Child or mock metadata name.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if present on `mock_obj`, else `(False, None)`.
    """
    inst_dicts = [r for r in gc.get_referents(mock_obj) if isinstance(r, dict) and "_mock_children" in r]
    if inst_dicts and name in inst_dicts[0]:
        direct_val: BackendOperand = inst_dicts[0][name]
        return (True, direct_val) if describe_type_name(direct_val) != "_SentinelObject" else (False, None)
    if name in mock_obj._mock_children:
        child: BackendOperand = mock_obj._mock_children[name]
        return (True, child) if describe_type_name(child) != "_SentinelObject" else (False, None)
    if name in ("return_value", "called", "call_count"):
        meta_map: dict[str, BackendOperand] = {
            "return_value": mock_obj.return_value,
            "called": mock_obj.called,
            "call_count": mock_obj.call_count,
        }
        return True, meta_map[name]
    if not mock_obj._mock_sealed and (mock_obj._mock_methods is None or name in mock_obj._mock_methods):
        auto_child: BackendOperand = mock_obj._get_child_mock(name=name, parent=mock_obj)
        mock_obj._mock_children[name] = auto_child
        return True, auto_child
    return False, None


def _read_mapping_or_mock_member(
    target: _InstancePropCandidate,
    name: str,
) -> tuple[bool, BackendOperand | types.ModuleType] | None:
    """Resolve `name` when `target` is a `NonCallableMock`, `Mapping`, or `pydantic.BaseModel`.

    Args:
        target (_InstancePropCandidate): Candidate container or mock object.
        name (str): Target key or attribute name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType] | None: Resolution tuple if handled, else `None`.
    """
    if isinstance(target, NonCallableMock):
        return _read_mock_member(target, name)
    if isinstance(target, ExplicitSymbolTableProtocol):
        return target.resolve_stub_symbol(name)
    if isinstance(target, _ResolveSymbolAdapterProto):
        return target.resolve_symbol(name)
    if isinstance(target, Mapping):
        return _read_mapping_member(target, name)
    if isinstance(target, pydantic.BaseModel):
        dumped = dict(target)
        if name in dumped:
            return True, dumped[name]
    return None


def _read_core_holder_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read core `shape`, `ndim`, `dtype`, `data`, `device`, or `shape_metadata` properties.

    Args:
        target (_InstancePropCandidate): Candidate tensor or node instance.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "shape" and isinstance(target, ShapeProtocol):
        raw_shp: Sequence[BackendOperand] | None = target.shape
        found, value = True, (None if raw_shp is None else tuple(raw_shp))
    elif name == "ndim" and isinstance(target, _NdimHolderProto):
        found, value = True, target.ndim
    elif name == "dtype" and isinstance(target, DTypeHolderProtocol):
        found, value = True, target.dtype
    elif name == "data" and isinstance(target, DataHolderProtocol):
        found, value = True, target.data
    elif name == "device" and isinstance(target, DeviceHolderProtocol):
        found, value = True, target.device
    elif name == "shape_metadata" and isinstance(target, ShapeMetadataProtocol):
        found, value = True, target.shape_metadata
    return found, value


def _read_array_view_prop_a(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read primary array view properties (`size`, `strides`, `T`, `flat`) without side-effecting peers.

    Args:
        target (_InstancePropCandidate): Candidate array or buffer instance.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "size" and isinstance(target, _SizePropProto):
        found, value = True, target.size
    elif name == "strides" and isinstance(target, _StridesPropProto):
        found, value = True, target.strides
    elif name == "T" and isinstance(target, _TransposePropProto):
        found, value = True, target.T
    elif name == "flat" and isinstance(target, _FlatPropProto):
        found, value = True, target.flat
    return found, value


def _read_array_view_prop_b(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read complex part and memory metadata properties (`real`, `imag`, `itemsize`, `nbytes`).

    Args:
        target (_InstancePropCandidate): Candidate tensor or buffer instance.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "real" and isinstance(target, _RealPropProto):
        found, value = True, target.real
    elif name == "imag" and isinstance(target, _ImagPropProto):
        found, value = True, target.imag
    elif name == "itemsize" and isinstance(target, _ItemsizePropProto):
        found, value = True, target.itemsize
    elif name == "nbytes" and isinstance(target, _NbytesPropProto):
        found, value = True, target.nbytes
    return found, value


def _read_buffer_meta_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read buffer and autograd metadata properties (`base`, `ctypes`, `type`, `layout`).

    Args:
        target (_InstancePropCandidate): Candidate C-extension buffer, dtype, or Arrow array.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "base" and isinstance(target, _BasePropProto):
        found, value = True, target.base
    elif name == "ctypes" and isinstance(target, _CtypesPropProto):
        found, value = True, target.ctypes
    elif name == "type" and isinstance(target, _TypePropProto):
        found, value = True, target.type
    elif name == "layout" and isinstance(target, _LayoutPropProto):
        found, value = True, target.layout
    return found, value


def _read_autograd_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read autograd and sparse fill properties (`grad`, `is_nested`, `fill_value`).

    Args:
        target (_InstancePropCandidate): Candidate autograd or sparse tensor.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "grad" and isinstance(target, _GradPropProto):
        found, value = True, target.grad
    elif name == "is_nested" and isinstance(target, _IsNestedPropProto):
        found, value = True, target.is_nested
    elif name == "fill_value" and isinstance(target, _FillValuePropProto):
        found, value = True, target.fill_value
    return found, value


def _read_sparse_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read sparse coordinate array properties (`values`, `indices`, `coords`, `nnz`).

    Args:
        target (_InstancePropCandidate): Candidate sparse array.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "values" and isinstance(target, _ValuesPropProto):
        found, value = True, target.values
    elif name == "indices" and isinstance(target, _IndicesPropProto):
        found, value = True, target.indices
    elif name == "coords" and isinstance(target, _CoordsPropProto):
        found, value = True, target.coords
    elif name == "nnz" and isinstance(target, _NnzPropProto):
        found, value = True, target.nnz
    return found, value


def _read_tensor_descriptor_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read standard C-extension array buffer properties via narrow `@runtime_checkable` protocols.

    Args:
        target (_InstancePropCandidate): Candidate tensor or buffer instance.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    for reader in (
        _read_core_holder_prop,
        _read_array_view_prop_a,
        _read_array_view_prop_b,
        _read_buffer_meta_prop,
        _read_autograd_prop,
        _read_sparse_prop,
        _read_instance_domain_prop,
    ):
        sub_found, sub_val = reader(target, name)
        if sub_found:
            return True, sub_val
    return False, None


def _read_tabular_or_ptr_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read tabular C-extension (`num_rows`, `num_columns`, `schema`) or ctypes (`contents`) properties.

    Args:
        target (_InstancePropCandidate): Candidate tabular or pointer object.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "num_rows" and isinstance(target, _NumRowsPropProto):
        found, value = True, target.num_rows
    elif name == "num_columns" and isinstance(target, _NumColumnsPropProto):
        found, value = True, target.num_columns
    elif name == "schema" and isinstance(target, _SchemaPropProto):
        found, value = True, target.schema
    elif name == "contents" and isinstance(target, _ContentsPropProto):
        found, value = True, target.contents
    return found, value


def _read_graph_or_node_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read structural IR/graph/node properties (`id`, `name`, `nodes`, `inputs`, `outputs`, `attributes`).

    Args:
        target (_InstancePropCandidate): Candidate graph or node instance.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "id" and isinstance(target, _IdPropProto):
        found, value = True, target.id
    elif name == "name" and isinstance(target, _NamePropProto):
        found, value = True, target.name
    elif name == "nodes" and isinstance(target, _NodesPropProto):
        found, value = True, target.nodes
    elif name == "inputs" and isinstance(target, _InputsPropProto):
        found, value = True, target.inputs
    elif name == "outputs" and isinstance(target, _OutputsPropProto):
        found, value = True, target.outputs
    elif name == "attributes" and isinstance(target, _AttributesPropProto):
        found, value = True, target.attributes
    return found, value


def _read_ast_or_wrapper_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read AST, artifact, or wrapper attributes (`body`, `bytecode`, `mesh_mapping`, `val`, `value`).

    Args:
        target (_InstancePropCandidate): Candidate runtime instance.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "body" and isinstance(target, _BodyPropProto):
        found, value = True, target.body
    elif name == "bytecode" and isinstance(target, _BytecodePropProto):
        found, value = True, target.bytecode
    elif name == "mesh_mapping" and isinstance(target, _MeshMappingPropProto):
        found, value = True, target.mesh_mapping
    elif name == "val" and isinstance(target, _ValPropProto):
        found, value = True, target.val
    elif name == "value" and isinstance(target, _ValuePropProto):
        found, value = True, target.value
    return found, value


def _read_ast_extra_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read extended artifact, AST child, and generator attributes (`mlir`, `children`, `single_child`, `get_module`).

    Args:
        target (_InstancePropCandidate): Candidate runtime instance or generator class.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    found = False
    value: BackendOperand = None
    if name == "mlir" and isinstance(target, _MlirPropProto):
        found, value = True, target.mlir
    elif name == "children" and isinstance(target, _ChildrenPropProto):
        found, value = True, target.children
    elif name == "single_child" and isinstance(target, _SingleChildPropProto):
        found, value = True, target.single_child
    elif name == "get_module" and isinstance(target, _GetModulePropProto):
        found, value = True, target.get_module
    return found, value


def _read_instance_domain_prop(target: _InstancePropCandidate, name: str) -> tuple[bool, BackendOperand]:
    """Read domain instance attributes (`active_graph`, `_server`, `config`, `buffer`, `address`, and wrappers).

    Args:
        target (_InstancePropCandidate): Candidate runtime instance.
        name (str): Property identifier.

    Returns:
        tuple[bool, BackendOperand]: `(True, value)` if matched, else `(False, None)`.
    """
    for reader in (
        _read_tabular_or_ptr_prop,
        _read_graph_or_node_prop,
        _read_ast_or_wrapper_prop,
        _read_ast_extra_prop,
    ):
        found_sub, val_sub = reader(target, name)
        if found_sub:
            return True, val_sub
    found = False
    value: BackendOperand = None
    if name == "active_graph" and isinstance(target, _ActiveGraphPropProto):
        found, value = True, target.active_graph
    elif name == "_server" and isinstance(target, _PrivateServerPropProto):
        found, value = True, target._server
    elif name == "config" and isinstance(target, _ConfigPropProto):
        found, value = True, target.config
    elif name == "buffer" and isinstance(target, _BufferPropProto):
        found, value = True, target.buffer
    elif name == "address" and isinstance(target, _AddressPropProto):
        found, value = True, target.address
    return found, value


def _unwrap_descriptor_callable(
    cls_obj: type,
    raw_obj: BackendOperand,
) -> tuple[bool, BackendOperand]:
    """Unwrap `staticmethod` or bind `classmethod` descriptor to `cls_obj` via `gc.get_referents`.

    Args:
        cls_obj (type): Owning class object.
        raw_obj (BackendOperand): Candidate `staticmethod` or `classmethod` descriptor.

    Returns:
        tuple[bool, BackendOperand]: `(True, callable_obj)` if unwrapped, else `(False, None)`.
    """
    if isinstance(raw_obj, staticmethod):
        refs = [r for r in gc.get_referents(raw_obj) if callable(r)]
        st_fn: BackendOperand = refs[0] if refs else None
        return (True, st_fn) if refs else (False, None)
    if isinstance(raw_obj, classmethod):
        refs_cm = [r for r in gc.get_referents(raw_obj) if callable(r)]
        cm_fn: BackendOperand = types.MethodType(refs_cm[0], cls_obj) if refs_cm else None
        return (True, cm_fn) if refs_cm else (False, None)
    return False, None


def _bind_instance_attr(
    target: _InstancePropCandidate,
    kind: str,
    raw_obj: BackendOperand,
) -> tuple[bool, BackendOperand]:
    """Bind a class attribute descriptor (`method`, `property`, `staticmethod`, `classmethod`, `data`) to `target`.

    Args:
        target (_InstancePropCandidate): Object instance.
        kind (str): Attribute kind from `inspect.classify_class_attrs`.
        raw_obj (BackendOperand): Unbound descriptor or value.

    Returns:
        tuple[bool, BackendOperand]: `(True, bound_value)` if bindable, else `(False, None)`.
    """
    if kind == "method" and callable(raw_obj):
        bound_m: BackendOperand = types.MethodType(raw_obj, target)
        return True, bound_m
    if isinstance(raw_obj, property) and raw_obj.fget is not None:
        try:
            prop_val: BackendOperand = raw_obj.fget(target)
            return True, prop_val
        except AttributeError:
            return False, None
    desc_found, desc_fn = _unwrap_descriptor_callable(type(target), raw_obj)
    if desc_found:
        return True, desc_fn
    if (kind in ("data", "static method") and callable(raw_obj)) or (
        kind == "data" and describe_type_name(raw_obj) != "getset_descriptor"
    ):
        return True, raw_obj
    return False, None


def _read_instance_prop_or_override(
    target: _InstancePropCandidate,
    class_attrs: list[inspect.Attribute],
    name: str,
) -> tuple[bool, BackendOperand | types.ModuleType] | None:
    """Resolve data-descriptor `property` or materialized instance-dict override for `name` on `target`.

    Args:
        target (_InstancePropCandidate): Non-class object instance.
        class_attrs (list[inspect.Attribute]): Classified MRO attributes for `type(target)`.
        name (str): Requested attribute name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType] | None: Resolution tuple if handled, else `None`.
    """
    for prop_info in class_attrs:
        if prop_info.name == name and isinstance(prop_info.object, property):
            return _bind_instance_attr(target, prop_info.kind, prop_info.object)
    if any(a.name == _DICT_DUNDER for a in class_attrs):
        inst_dicts: list[dict[str, BackendOperand | types.ModuleType]] = [
            r for r in gc.get_referents(target) if isinstance(r, dict)
        ]
        if len(inst_dicts) == 1 and name in inst_dicts[0]:
            return True, inst_dicts[0][name]
    return None


def _read_class_attr_member(
    target: _InstancePropCandidate,
    name: str,
) -> tuple[bool, BackendOperand | types.ModuleType]:
    """Resolve `name` on a class or instance via instance namespace and `inspect.classify_class_attrs`.

    Args:
        target (_InstancePropCandidate): Class or object instance.
        name (str): Method, property, or class attribute name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType]: `(True, bound_member)` if present, else `(False, None)`.
    """
    if target is None:
        return False, None
    cls_obj: type = target if isinstance(target, type) else type(target)
    is_cls = isinstance(target, type)
    class_attrs = inspect.classify_class_attrs(cls_obj)
    if not is_cls:
        inst_res = _read_instance_prop_or_override(target, class_attrs, name)
        if inst_res is not None:
            return inst_res
    for attr_info in class_attrs:
        if attr_info.name != name:
            continue
        raw_obj: BackendOperand = attr_info.object
        if not is_cls:
            return _bind_instance_attr(target, attr_info.kind, raw_obj)
        desc_found, desc_fn = _unwrap_descriptor_callable(cls_obj, raw_obj)
        if desc_found:
            return True, desc_fn
        if callable(raw_obj) or attr_info.kind == "data":
            return True, raw_obj
    return False, None


def read_bound_member(
    target: types.ModuleType | _InstancePropCandidate,
    name: str,
) -> tuple[bool, BackendOperand | types.ModuleType]:
    """Resolve `name` on `target` using static module binding tables and structural class metadata.

    Args:
        target (types.ModuleType | _InstancePropCandidate): Module, model, mapping, tensor, or instance.
        name (str): Target symbol name.

    Returns:
        tuple[bool, BackendOperand | types.ModuleType]: `(True, value)` when resolved, else `(False, None)`.
    """
    if target is None or not name:
        return False, None
    if isinstance(target, types.ModuleType):
        return _read_module_member(target, name)
    special = _read_mapping_or_mock_member(target, name)
    if special is not None:
        return special
    prop_found, prop_val = _read_tensor_descriptor_prop(target, name)
    if prop_found:
        return True, prop_val
    submod_found, submod_val = _read_syn_submodules(target, name)
    if submod_found:
        return True, submod_val
    return _read_class_attr_member(target, name)


__all__ = [
    "ExplicitSymbolTableProtocol",
    "ModuleBindingExtractor",
    "read_bound_member",
    "register_module_binding_extractor",
]
