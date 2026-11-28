"""Exhaustive unit and algebraic law tests for `ml_switcheroo_compiler.contracts`."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
import pytest
from ml_switcheroo_ir import Codec, CodecError, Eq, Err, Invalid, NonEmpty, Ok, Result, Valid

import ml_switcheroo_compiler.contracts as contracts_pkg
import ml_switcheroo_compiler.contracts.backend_algebra as backend_algebra_mod
from ml_switcheroo_compiler.backends.algebra_linalg_nn import (
    MinimalNNPrimitives,
    derive_nn_kernel_dictionary,
)
from ml_switcheroo_compiler.backends.algebra_math import (
    MinimalExtendedMathPrimitives,
    derive_extended_math_dictionary,
)
from ml_switcheroo_compiler.backends.algebra_shape import ShapeAndIndexingDictionary
from ml_switcheroo_compiler.backends.op_adt import BinaryMathKind, BinaryMathOp
from ml_switcheroo_compiler.backends.typeclasses import (
    CodeEmitterDictionary,
    CoreEagerTypeclass,
    MinimalCoreEagerPrimitives,
    derive_core_eager_dictionary,
)
from ml_switcheroo_compiler.contracts import (
    BackendAlgebraBundle,
    CheckedIso,
    DialectConversionOutput,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    codec_to_checked_iso,
    compose_checked_iso,
    convert_between_dialects,
    convert_tensor_between_dialects,
    identity_checked_iso,
    invert_checked_iso,
    tensor_tree_leaves,
    tensor_tree_map,
    verify_backend_algebra_bundle,
    verify_checked_iso_laws,
    verify_dialect_conversion_commutativity,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import COMPILER_DTYPE_EQ, COMPILER_DTYPE_STR_CODEC, DType
from ml_switcheroo_compiler.core.errors import CompilerDomainError, InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig


@dataclasses.dataclass(frozen=True)
class _MockDialectTensor:
    """Lightweight immutable tensor representation for reference frontend dialect contracts."""

    tag: str
    values: tuple[float, ...]
    shape: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class _MockLinearModule:
    """Lightweight frontend linear module holding weight and bias compiler `Tensor`s."""

    dialect: str
    weight: Tensor
    running_mean: Tensor


def _flat_tensor_floats(t: Tensor) -> tuple[float, ...]:
    """Extract flattened Python `float` values from a compiler `Tensor`.

    Args:
        t (Tensor): Input compiler tensor.

    Returns:
        tuple[float, ...]: Flattened float elements.
    """
    arr = np.asarray(t.data, dtype=np.float64).reshape(-1)
    return tuple(float(arr[i]) for i in range(int(arr.shape[0])))


def _tensor_eq_witness() -> Eq[Tensor]:
    """Construct an approximate `Eq[Tensor]` witness over compiler `Tensor`s.

    Returns:
        Eq[Tensor]: Equality witness comparing shapes and flat float values.
    """
    return Eq(
        eq=lambda a, b: (
            tuple(a.shape) == tuple(b.shape)
            and all(
                math.isclose(u, v, abs_tol=1e-6, rel_tol=1e-6)
                for u, v in zip(_flat_tensor_floats(a), _flat_tensor_floats(b))
            )
        )
    )


def _make_dialect_contract(
    name: str,
    layout: SpatialLayout,
    paradigm: StateParadigm,
) -> FrontendDialectContract[_MockDialectTensor, str, str, _MockLinearModule, int]:
    """Build a law-abiding `FrontendDialectContract` for `jax`, `pytorch`, `mlx`, or `keras`.

    Args:
        name (str): Dialect identifier.
        layout (SpatialLayout): Spatial layout convention.
        paradigm (StateParadigm): State management paradigm.

    Returns:
        FrontendDialectContract[_MockDialectTensor, str, str, _MockLinearModule, int]: Verified contract.
    """

    def _to_compiler(ft: _MockDialectTensor) -> Result[CompilerDomainError, Tensor]:
        """Lift `_MockDialectTensor` into canonical `Tensor`.

        Args:
            ft (_MockDialectTensor): Frontend tensor.

        Returns:
            Result[CompilerDomainError, Tensor]: Canonical `Ok(Tensor)`.
        """
        arr = np.asarray(ft.values, dtype=np.float32).reshape(ft.shape)
        return Ok(Tensor(arr, TensorConfig(shape=ft.shape, dtype="float32", device="cpu")))

    def _from_compiler(ct: Tensor) -> Result[CompilerDomainError, _MockDialectTensor]:
        """Project canonical `Tensor` into `_MockDialectTensor`.

        Args:
            ct (Tensor): Canonical compiler tensor.

        Returns:
            Result[CompilerDomainError, _MockDialectTensor]: Wrapped `_MockDialectTensor`.
        """
        vals = _flat_tensor_floats(ct)
        shp = tuple(d if isinstance(d, int) else 0 for d in ct.shape)
        return Ok(_MockDialectTensor(tag=name, values=vals, shape=shp))

    dtype_codec: Codec[DType, str] = Codec(
        encode=lambda s: DType(s),
        decode=lambda dt: Ok(dt.value),
    )
    device_codec: Codec[Device, str] = Codec(
        encode=lambda s: Device(s),
        decode=lambda dev: Ok(dev.type),
    )

    def _functionalize(mod: _MockLinearModule) -> Result[CompilerDomainError, FunctionalizedModule[_MockLinearModule]]:
        """Decompose `_MockLinearModule` into pure functional state and forward pass.

        Args:
            mod (_MockLinearModule): Frontend module instance.

        Returns:
            Result[CompilerDomainError, FunctionalizedModule[_MockLinearModule]]: Functionalized module record.
        """

        def _pure_fwd(
            params: TensorTree,
            buffers: TensorTree,
            inputs: tuple[Tensor, ...],
        ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
            """Evaluate `x + w - mean` purely over `TensorTree` leaves.

            Args:
                params (TensorTree): Trainable parameter tree.
                buffers (TensorTree): Non-trainable buffer tree.
                inputs (tuple[Tensor, ...]): Input tensors.

            Returns:
                Result[CompilerDomainError, tuple[TensorTree, TensorTree]]: Output and updated buffer trees.
            """
            w_leaf = tensor_tree_leaves(params)[0]
            b_leaf = tensor_tree_leaves(buffers)[0]
            x_in = inputs[0]
            with EagerMode():
                out_t = (x_in + w_leaf) - b_leaf
            return Ok((out_t, {"running_mean": b_leaf}))

        def _reconstruct(
            params: TensorTree,
            buffers: TensorTree,
        ) -> Result[CompilerDomainError, _MockLinearModule]:
            """Rebuild `_MockLinearModule` from `params` and `buffers`.

            Args:
                params (TensorTree): Trainable parameter tree.
                buffers (TensorTree): Non-trainable buffer tree.

            Returns:
                Result[CompilerDomainError, _MockLinearModule]: Reconstructed module.
            """
            return Ok(
                _MockLinearModule(
                    dialect=name,
                    weight=tensor_tree_leaves(params)[0],
                    running_mean=tensor_tree_leaves(buffers)[0],
                )
            )

        return Ok(
            FunctionalizedModule(
                trainable_params={"weight": mod.weight},
                non_trainable_buffers={"running_mean": mod.running_mean},
                pure_forward=_pure_fwd,
                reconstruct=_reconstruct,
            )
        )

    rng = RNGDisciplineWitness[int](
        split_key=lambda k, num: Ok(tuple(k + i + 1 for i in range(num))),
        to_canonical_seed=lambda k: Ok(Tensor([float(k)], TensorConfig(shape=(1,), dtype="float32", device="cpu"))),
        from_canonical_seed=lambda t: Ok(int(round(_flat_tensor_floats(t)[0]))),
    )
    return FrontendDialectContract(
        dialect_name=name,
        spatial_layout=layout,
        state_paradigm=paradigm,
        tensor_iso=CheckedIso(to_target=_to_compiler, from_target=_from_compiler),
        dtype_codec=dtype_codec,
        device_codec=device_codec,
        functionalize_module=_functionalize,
        rng_discipline=rng,
    )


def test_checked_iso_combinators_and_all_law_branches() -> None:
    """Cover `CheckedIso` identity, invert, compose, codec lifting, and all law error branches."""
    assert contracts_pkg.CheckedIso is CheckedIso
    id_iso: CheckedIso[int, int] = identity_checked_iso()
    int_eq: Eq[int] = Eq(eq=lambda a, b: a == b)
    str_eq: Eq[str] = Eq(eq=lambda a, b: a == b)
    assert isinstance(verify_checked_iso_laws(id_iso, int_eq, int_eq, (1, 2), (3, 4)), Valid)

    plus_one: CheckedIso[int, int] = CheckedIso(to_target=lambda x: Ok(x + 1), from_target=lambda y: Ok(y - 1))
    times_two: CheckedIso[int, int] = CheckedIso(to_target=lambda x: Ok(x * 2), from_target=lambda y: Ok(y // 2))
    comp = compose_checked_iso(plus_one, times_two)
    assert comp.to_target(3) == Ok(8)
    assert comp.from_target(8) == Ok(3)
    assert invert_checked_iso(comp).to_target(8) == Ok(3)

    fault = InvariantViolationFault(subsystem="iso", invariant="fail", context="bad")
    fail_first: CheckedIso[int, int] = CheckedIso(to_target=lambda _x: Err(fault), from_target=lambda _y: Err(fault))
    fail_second: CheckedIso[int, int] = CheckedIso(to_target=lambda _x: Err(fault), from_target=lambda _y: Err(fault))

    assert isinstance(compose_checked_iso(fail_first, times_two).to_target(1), Err)
    assert isinstance(compose_checked_iso(plus_one, fail_second).to_target(1), Err)
    assert isinstance(compose_checked_iso(plus_one, fail_second).from_target(2), Err)
    assert isinstance(compose_checked_iso(fail_first, times_two).from_target(2), Err)

    dt_iso = codec_to_checked_iso(COMPILER_DTYPE_STR_CODEC)
    assert dt_iso.to_target(DType.Float32) == Ok("float32")
    assert dt_iso.from_target("float32") == Ok(DType.Float32)
    assert isinstance(dt_iso.from_target("nonexistent_dtype_xyz"), Err)
    assert isinstance(
        verify_checked_iso_laws(dt_iso, COMPILER_DTYPE_EQ, str_eq, (DType.Float32,), ("float32",)),
        Valid,
    )

    bad_fwd = CheckedIso[int, int](to_target=lambda _x: Err(fault), from_target=lambda y: Ok(y))
    bad_bwd = CheckedIso[int, int](to_target=lambda x: Ok(x), from_target=lambda _y: Err(fault))
    bad_eq = CheckedIso[int, int](to_target=lambda x: Ok(x + 1), from_target=lambda y: Ok(y))
    assert isinstance(verify_checked_iso_laws(bad_fwd, int_eq, int_eq, (1,), (1,)), Invalid)
    assert isinstance(verify_checked_iso_laws(bad_bwd, int_eq, int_eq, (1,), (1,)), Invalid)
    assert isinstance(verify_checked_iso_laws(bad_eq, int_eq, int_eq, (1,), (1,)), Invalid)


def test_frontend_dialect_laws_and_all_fault_paths() -> None:
    """Verify `FrontendDialectContract` across 4 reference dialects and every validation failure branch."""
    t_eq = _tensor_eq_witness()
    t1 = Tensor([1.0, 2.0], TensorConfig(shape=(2,), dtype="float32", device="cpu"))
    t2 = Tensor([0.5, 0.5], TensorConfig(shape=(2,), dtype="float32", device="cpu"))

    nested_tree: TensorTree = {"a": (t1, [t2])}
    assert len(tensor_tree_leaves(nested_tree)) == 2
    with EagerMode():
        doubled = tensor_tree_map(lambda x: x + x, nested_tree)
    assert len(tensor_tree_leaves(doubled)) == 2

    dialects = (
        ("jax", SpatialLayout.NHWC, StateParadigm.PURE_PYTREE),
        ("pytorch", SpatialLayout.NCHW, StateParadigm.STATEFUL_OOP),
        ("mlx", SpatialLayout.NHWC, StateParadigm.TREE_MODULE),
        ("keras", SpatialLayout.NHWC, StateParadigm.STATEFUL_OOP),
    )
    for d_name, d_layout, d_state in dialects:
        contract = _make_dialect_contract(d_name, d_layout, d_state)
        witnesses: DialectEqualityWitnesses[_MockDialectTensor, str, str, int] = DialectEqualityWitnesses(
            frontend_tensor_eq=Eq(eq=lambda a, b: a == b),
            compiler_tensor_eq=t_eq,
            dtype_eq=Eq(eq=lambda a, b: a == b),
            device_eq=Eq(eq=lambda a, b: a == b),
            rng_eq=Eq(eq=lambda a, b: a == b),
        )
        samples = DialectLawSamples(
            frontend_tensors=(_MockDialectTensor(tag=d_name, values=(1.0, 2.0), shape=(2,)),),
            compiler_tensors=(t1,),
            frontend_dtypes=("float32", "int64"),
            compiler_dtypes=(DType.Float32, DType.Int64),
            frontend_devices=("cpu",),
            compiler_devices=(Device("cpu"),),
            sample_modules=(_MockLinearModule(dialect=d_name, weight=t1, running_mean=t2),),
            sample_inputs=(t1,),
            sample_rngs=(7, 13),
        )
        assert isinstance(verify_frontend_dialect_laws(contract, witnesses, samples), Valid)

    fault = InvariantViolationFault(subsystem="dialect", invariant="broken", context="test")
    base_c = _make_dialect_contract("jax", SpatialLayout.NHWC, StateParadigm.PURE_PYTREE)
    base_w: DialectEqualityWitnesses[_MockDialectTensor, str, str, int] = DialectEqualityWitnesses(
        frontend_tensor_eq=Eq(eq=lambda a, b: a == b),
        compiler_tensor_eq=t_eq,
        dtype_eq=Eq(eq=lambda a, b: a == b),
        device_eq=Eq(eq=lambda a, b: a == b),
        rng_eq=Eq(eq=lambda a, b: a == b),
    )
    base_s = DialectLawSamples(
        frontend_tensors=(_MockDialectTensor(tag="jax", values=(1.0, 2.0), shape=(2,)),),
        compiler_tensors=(t1,),
        frontend_dtypes=("float32",),
        compiler_dtypes=(DType.Float32,),
        frontend_devices=("cpu",),
        compiler_devices=(Device("cpu"),),
        sample_modules=(_MockLinearModule(dialect="jax", weight=t1, running_mean=t2),),
        sample_inputs=(t1,),
        sample_rngs=(1,),
    )

    bad_rng_split_err = dataclasses.replace(
        base_c,
        dtype_codec=Codec(
            encode=lambda _s: DType.Float32,
            decode=lambda _d: Err(CodecError(path=(), expected="DType", actual_description="bad", message="bad")),
        ),
        rng_discipline=RNGDisciplineWitness[int](
            split_key=lambda _k, _n: Err(fault),
            to_canonical_seed=lambda _k: Err(fault),
            from_canonical_seed=lambda _t: Err(fault),
        ),
        functionalize_module=lambda _m: Err(fault),
    )
    assert isinstance(verify_frontend_dialect_laws(bad_rng_split_err, base_w, base_s), Invalid)

    bad_rng_arity_and_fwd = dataclasses.replace(
        base_c,
        rng_discipline=RNGDisciplineWitness[int](
            split_key=lambda k, _n: Ok((k,)),
            to_canonical_seed=base_c.rng_discipline.to_canonical_seed,
            from_canonical_seed=base_c.rng_discipline.from_canonical_seed,
        ),
        functionalize_module=lambda mod: Ok(
            FunctionalizedModule(
                trainable_params=mod.weight,
                non_trainable_buffers=mod.running_mean,
                pure_forward=lambda _p, _b, _i: Err(fault),
                reconstruct=lambda _p, _b: Err(fault),
            )
        ),
    )
    assert isinstance(verify_frontend_dialect_laws(bad_rng_arity_and_fwd, base_w, base_s), Invalid)

    bad_reconstruct = dataclasses.replace(
        base_c,
        functionalize_module=lambda mod: Ok(
            FunctionalizedModule(
                trainable_params=mod.weight,
                non_trainable_buffers=mod.running_mean,
                pure_forward=lambda p, b, _i: Ok((p, b)),
                reconstruct=lambda _p, _b: Err(fault),
            )
        ),
    )
    assert isinstance(verify_frontend_dialect_laws(bad_reconstruct, base_w, base_s), Invalid)

    call_counter: list[int] = []

    def _flaky_functionalize(
        mod: _MockLinearModule,
    ) -> Result[CompilerDomainError, FunctionalizedModule[_MockLinearModule]]:
        """Fail on second functionalization call to cover `pass2` `Err` branch.

        Args:
            mod (_MockLinearModule): Module under test.

        Returns:
            Result[CompilerDomainError, FunctionalizedModule[_MockLinearModule]]: Ok first, Err second.
        """
        call_counter.append(1)
        if len(call_counter) == 2:
            return Err(fault)
        return Ok(
            FunctionalizedModule(
                trainable_params=mod.weight,
                non_trainable_buffers=mod.running_mean,
                pure_forward=lambda p, b, _i: Ok((p, b)),
                reconstruct=lambda _p, _b: Ok(mod),
            )
        )

    assert isinstance(
        verify_frontend_dialect_laws(
            dataclasses.replace(base_c, functionalize_module=_flaky_functionalize),
            base_w,
            base_s,
        ),
        Invalid,
    )

    diverging_counter: list[int] = []

    def _diverging_functionalize(
        mod: _MockLinearModule,
    ) -> Result[CompilerDomainError, FunctionalizedModule[_MockLinearModule]]:
        """Return different leaf counts on second forward pass to cover `_pytree_tensors_equal` mismatch.

        Args:
            mod (_MockLinearModule): Module under test.

        Returns:
            Result[CompilerDomainError, FunctionalizedModule[_MockLinearModule]]: Diverging functionalized module.
        """
        diverging_counter.append(1)
        extra = len(diverging_counter) == 2
        return Ok(
            FunctionalizedModule(
                trainable_params=mod.weight,
                non_trainable_buffers=mod.running_mean,
                pure_forward=lambda p, b, _i: Ok(((p, b) if extra else p, b)),
                reconstruct=lambda _p, _b: Ok(mod),
            )
        )

    assert isinstance(
        verify_frontend_dialect_laws(
            dataclasses.replace(base_c, functionalize_module=_diverging_functionalize),
            base_w,
            base_s,
        ),
        Invalid,
    )


def test_conversion_pipeline_all_paths_and_commutativity() -> None:
    """Verify tensor/model dialect conversions, NCHW <-> NHWC layout permutations, and error branches."""
    t_eq = _tensor_eq_witness()
    jax_c = _make_dialect_contract("jax", SpatialLayout.NHWC, StateParadigm.PURE_PYTREE)
    pt_c = _make_dialect_contract("pytorch", SpatialLayout.NCHW, StateParadigm.STATEFUL_OOP)
    mlx_c = _make_dialect_contract("mlx", SpatialLayout.NHWC, StateParadigm.TREE_MODULE)
    keras_c = _make_dialect_contract("keras", SpatialLayout.NHWC, StateParadigm.STATEFUL_OOP)

    t1 = Tensor([1.0, 2.0], TensorConfig(shape=(2,), dtype="float32", device="cpu"))
    t2 = Tensor([0.25, 0.75], TensorConfig(shape=(2,), dtype="float32", device="cpu"))

    src_ft = _MockDialectTensor(tag="pytorch", values=tuple(float(i) for i in range(12)), shape=(1, 3, 2, 2))
    no_perm = convert_tensor_between_dialects(pt_c, jax_c, src_ft, adapt_spatial_layout=False)
    assert isinstance(no_perm, Ok) and no_perm.value.shape == (1, 3, 2, 2)

    to_nhwc = convert_tensor_between_dialects(pt_c, jax_c, src_ft, adapt_spatial_layout=True)
    assert isinstance(to_nhwc, Ok) and to_nhwc.value.shape == (1, 2, 2, 3)

    back_nchw = convert_tensor_between_dialects(jax_c, pt_c, to_nhwc.value, adapt_spatial_layout=True)
    assert isinstance(back_nchw, Ok) and back_nchw.value == src_ft

    same_layout = convert_tensor_between_dialects(jax_c, mlx_c, to_nhwc.value, adapt_spatial_layout=True)
    assert isinstance(same_layout, Ok) and same_layout.value.shape == (1, 2, 2, 3)

    fault = InvariantViolationFault(subsystem="conv", invariant="err", context="test")
    broken_src = dataclasses.replace(
        pt_c,
        tensor_iso=CheckedIso(to_target=lambda _x: Err(fault), from_target=pt_c.tensor_iso.from_target),
    )
    assert isinstance(convert_tensor_between_dialects(broken_src, jax_c, src_ft, adapt_spatial_layout=True), Err)

    w_4d = Tensor(
        [[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]], [[9.0, 10.0], [11.0, 12.0]]]],
        TensorConfig(shape=(1, 3, 2, 2), dtype="float32", device="cpu"),
    )
    mod_pt_4d = _MockLinearModule(dialect="pytorch", weight=w_4d, running_mean=t2)
    emitter = CodeEmitterDictionary(generate_fn=lambda: "def forward(x): return x")
    conv_4d = convert_between_dialects(
        pt_c,
        jax_c,
        mod_pt_4d,
        dst_reconstruct=lambda p, b: Ok(
            _MockLinearModule(dialect="jax", weight=tensor_tree_leaves(p)[0], running_mean=tensor_tree_leaves(b)[0])
        ),
        adapt_spatial_weights=True,
        code_emitter=emitter,
    )
    assert isinstance(conv_4d, Ok)
    out_bundle: DialectConversionOutput[_MockLinearModule] = conv_4d.value
    assert out_bundle.layout_transposed is True
    assert out_bundle.emitted_source == "def forward(x): return x"
    assert tuple(out_bundle.target_module.weight.shape) == (1, 2, 2, 3)

    for src_d, dst_d in ((jax_c, pt_c), (pt_c, mlx_c), (mlx_c, keras_c), (keras_c, jax_c)):
        m_src = _MockLinearModule(dialect=src_d.dialect_name, weight=t1, running_mean=t2)
        dst_tag = dst_d.dialect_name

        def _make_dst_mod(
            p: TensorTree,
            b: TensorTree,
            _tag: str = dst_tag,
        ) -> Result[CompilerDomainError, _MockLinearModule]:
            """Construct target `_MockLinearModule` from `p` and `b`.

            Args:
                p (TensorTree): Trainable parameter tree.
                b (TensorTree): Non-trainable buffer tree.
                _tag (str): Target dialect name.

            Returns:
                Result[CompilerDomainError, _MockLinearModule]: Reconstructed target module.
            """
            return Ok(
                _MockLinearModule(dialect=_tag, weight=tensor_tree_leaves(p)[0], running_mean=tensor_tree_leaves(b)[0])
            )

        comm = verify_dialect_conversion_commutativity(
            src_d,
            dst_d,
            m_src,
            dst_reconstruct=_make_dst_mod,
            sample_inputs=(t1,),
            tensor_eq=t_eq,
        )
        assert isinstance(comm, Valid)

    bad_func_c = dataclasses.replace(jax_c, functionalize_module=lambda _m: Err(fault))
    m_jax = _MockLinearModule(dialect="jax", weight=t1, running_mean=t2)
    assert isinstance(convert_between_dialects(bad_func_c, pt_c, m_jax, lambda _p, _b: Err(fault)), Err)
    assert isinstance(
        convert_between_dialects(jax_c, pt_c, m_jax, lambda _p, _b: Err(fault)),
        Err,
    )
    assert isinstance(
        verify_dialect_conversion_commutativity(bad_func_c, pt_c, m_jax, lambda _p, _b: Err(fault), (t1,), t_eq),
        Invalid,
    )

    bad_fwd_c = dataclasses.replace(
        pt_c,
        functionalize_module=lambda mod: Ok(
            FunctionalizedModule(
                trainable_params=mod.weight,
                non_trainable_buffers=mod.running_mean,
                pure_forward=lambda _p, _b, _i: Err(fault),
                reconstruct=lambda _p, _b: Ok(mod),
            )
        ),
    )
    assert isinstance(
        verify_dialect_conversion_commutativity(
            jax_c,
            bad_fwd_c,
            m_jax,
            lambda p, b: Ok(
                _MockLinearModule(dialect="pt", weight=tensor_tree_leaves(p)[0], running_mean=tensor_tree_leaves(b)[0])
            ),
            (t1,),
            t_eq,
        ),
        Invalid,
    )
    assert isinstance(
        verify_dialect_conversion_commutativity(jax_c, pt_c, m_jax, lambda _p, _b: Err(fault), (t1,), t_eq),
        Invalid,
    )
    with EagerMode():
        doubled_t1 = t1 + t1
    assert isinstance(
        verify_dialect_conversion_commutativity(
            jax_c,
            pt_c,
            m_jax,
            lambda _p, b: Ok(
                _MockLinearModule(
                    dialect="pt",
                    weight=doubled_t1,
                    running_mean=tensor_tree_leaves(b)[0],
                )
            ),
            (t1,),
            t_eq,
        ),
        Invalid,
    )


def test_backend_algebra_bundle_valid_and_all_invalid_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover `BackendAlgebraBundle` methods and every `verify_backend_algebra_bundle` branch.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    RefT = tuple[tuple[int, ...], tuple[float, ...]]

    def _bcast(fn_op: str, a: RefT, b: RefT) -> RefT:
        """Broadcast binary float op over `RefT`.

        Args:
            fn_op (str): Operator code (`'+'`, `'*'`, `'pow'`, `'atan2'`, `'<'`).
            a (RefT): Left operand.
            b (RefT): Right operand.

        Returns:
            RefT: Result shaped buffer.
        """
        s_out = b[0] if len(a[1]) == 1 else a[0]
        n = max(len(a[1]), len(b[1]))
        out: list[float] = []
        for idx in range(n):
            u = a[1][0 if len(a[1]) == 1 else idx]
            v = b[1][0 if len(b[1]) == 1 else idx]
            if fn_op == "+":
                out.append(u + v)
            elif fn_op == "*":
                out.append(u * v)
            elif fn_op == "pow":
                out.append(math.pow(u, v))
            elif fn_op == "atan2":
                out.append(math.atan2(u, v))
            else:
                out.append(1.0 if u < v else 0.0)
        return (s_out, tuple(out))

    core = derive_core_eager_dictionary(
        MinimalCoreEagerPrimitives[RefT](
            zeros_fn=lambda shp, _dt: (shp, (0.0,) * math.prod(shp)),
            ones_fn=lambda shp, _dt: (shp, (1.0,) * math.prod(shp)),
            array_fn=lambda d, _dt: (
                ((1,), (float(d),))
                if isinstance(d, (int, float))
                else ((len(d),), tuple(float(v) for v in d if isinstance(v, (int, float))))
                if isinstance(d, Sequence)
                else ((0,), ())
            ),
            exp_fn=lambda x: (x[0], tuple(math.exp(v) for v in x[1])),
            log_fn=lambda x: (x[0], tuple(math.log(v) for v in x[1])),
            sin_fn=lambda x: (x[0], tuple(math.sin(v) for v in x[1])),
            cos_fn=lambda x: (x[0], tuple(math.cos(v) for v in x[1])),
            add_fn=lambda a, b: _bcast("+", a, b),
            multiply_fn=lambda a, b: _bcast("*", a, b),
            reciprocal_fn=lambda x: (x[0], tuple(1.0 / v for v in x[1])),
            matmul_fn=lambda a, b: (
                (a[0][0], b[0][1]),
                tuple(
                    sum(a[1][i * a[0][1] + p] * b[1][p * b[0][1] + j] for p in range(a[0][1]))
                    for i in range(a[0][0])
                    for j in range(b[0][1])
                ),
            ),
            reshape_fn=lambda x, shp: (shp, x[1]),
            transpose_fn=lambda x, _ax: (
                (x[0][1], x[0][0]),
                tuple(x[1][r * x[0][1] + c] for c in range(x[0][1]) for r in range(x[0][0])),
            ),
            sum_fn=lambda x, _ax, _kd: ((1,), (sum(x[1]),)),
        )
    )
    approx_eq: Eq[RefT] = Eq(
        eq=lambda a, b: (
            a[0] == b[0]
            and len(a[1]) == len(b[1])
            and all(math.isclose(u, v, abs_tol=1e-9, rel_tol=1e-9) for u, v in zip(a[1], b[1]))
        )
    )

    minimal_bundle = BackendAlgebraBundle[RefT, str, str](
        backend_name="min_ref",
        spatial_layout=SpatialLayout.NHWC,
        core=core,
    )
    assert isinstance(verify_backend_algebra_bundle(minimal_bundle, approx_eq), Valid)
    eval_res = minimal_bundle.evaluate_op(
        BinaryMathOp(kind=BinaryMathKind.ADD),
        [((2,), (1.0, 2.0)), ((2,), (3.0, 4.0))],
    )
    assert eval_res == Ok(((2,), (4.0, 6.0)))

    ext = derive_extended_math_dictionary(
        MinimalExtendedMathPrimitives[RefT](
            core=core,
            power_fn=lambda a, b: _bcast("pow", a, b),
            atan2_fn=lambda a, b: _bcast("atan2", a, b),
            floor_fn=lambda x: (x[0], tuple(float(math.floor(v)) for v in x[1])),
            ceil_fn=lambda x: (x[0], tuple(float(math.ceil(v)) for v in x[1])),
            sign_fn=lambda x: (x[0], tuple(1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0) for v in x[1])),
            erf_fn=lambda x: (x[0], tuple(math.erf(v) for v in x[1])),
            where_fn=lambda c_t, x_t, y_t: (
                x_t[0],
                tuple(
                    x_t[1][0 if len(x_t[1]) == 1 else i]
                    if c_t[1][0 if len(c_t[1]) == 1 else i] != 0.0
                    else y_t[1][0 if len(y_t[1]) == 1 else i]
                    for i in range(max(len(x_t[1]), len(y_t[1])))
                ),
            ),
            less_fn=lambda a, b: _bcast("<", a, b),
        )
    )
    shp = ShapeAndIndexingDictionary[RefT](
        concat_fn=lambda seq, _ax: ((sum(t[0][0] for t in seq), *seq[0][0][1:]), tuple(v for t in seq for v in t[1])),
        stack_fn=lambda seq, _ax: ((len(seq), *seq[0][0]), tuple(v for t in seq for v in t[1])),
        split_fn=lambda x, n_s, _ax: tuple(
            ((1, x[0][1]), x[1][r * x[0][1] : (r + 1) * x[0][1]])
            for r in range(n_s if isinstance(n_s, int) else len(n_s))
        ),
        squeeze_fn=lambda x, _ax: (tuple(d for idx, d in enumerate(x[0]) if idx != 0 or d != 1), x[1]),
        expand_dims_fn=lambda x, _ax: ((1, *x[0]), x[1]),
        broadcast_to_fn=lambda x, s: (s, x[1]),
        pad_fn=lambda x, _p, _v: x,
        gather_fn=lambda x, _i, _a: x,
        scatter_update_fn=lambda x, _i, _u: x,
        scatter_add_fn=lambda x, _i, _u: x,
        argsort_fn=lambda x, _a, _d: x,
        flip_fn=lambda x, _a: (
            x[0],
            tuple(v for r in reversed(range(x[0][0])) for v in x[1][r * x[0][1] : (r + 1) * x[0][1]]),
        ),
    )
    nn = derive_nn_kernel_dictionary(MinimalNNPrimitives[RefT](core=core, ext_math=ext))

    full_bundle = BackendAlgebraBundle[RefT, str, str](
        backend_name="full_ref",
        spatial_layout=SpatialLayout.NCHW,
        core=core,
        math_ext=ext,
        shape_idx=shp,
        nn=nn,
    )
    assert isinstance(verify_backend_algebra_bundle(full_bundle, approx_eq), Valid)

    false_eq: Eq[RefT] = Eq(eq=lambda _a, _b: False)
    assert isinstance(verify_backend_algebra_bundle(full_bundle, false_eq), Invalid)

    struct_fault = InvariantViolationFault(subsystem="core", invariant="struct", context="bad")
    monkeypatch.setattr(
        backend_algebra_mod,
        "verify_core_eager_typeclass",
        lambda _c, backend_name="": Invalid(NonEmpty(head=struct_fault, tail=())),
    )
    assert isinstance(verify_backend_algebra_bundle(minimal_bundle, approx_eq), Invalid)
    _ = CoreEagerTypeclass
