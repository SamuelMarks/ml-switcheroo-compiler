"""Pure Python stdlib N-D tensor kernels (matmul, transpose, reshape, conv, gather, where, concat, slice, reduce)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

from ml_switcheroo_compiler.backends.pure_python.types import NestedList, PurePythonTensor


@dataclass(frozen=True)
class _Conv2DParams:
    """Immutable spatial parameters for a single NCHW 2-D convolution pixel evaluation."""

    c_in: int
    h_in: int
    w_in: int
    kh: int
    kw: int
    sh: int
    sw: int
    pad_top: int
    pad_left: int


def _numel(shape: tuple[int, ...]) -> int:
    """Compute total element count for ``shape``.

    Args:
        shape (tuple[int, ...]): Tensor shape tuple.

    Returns:
        int: Product of dimensions (``1`` for 0-D scalar shape).
    """
    n = 1
    for d in shape:
        n *= d
    return n


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Compute row-major C-contiguous strides for ``shape``.

    Args:
        shape (tuple[int, ...]): Tensor shape tuple.

    Returns:
        tuple[int, ...]: Per-axis strides.
    """
    if not shape:
        return ()
    out = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        out[idx] = out[idx + 1] * shape[idx + 1]
    return tuple(out)


def _nest_from_flat(flat: Sequence[float], shape: tuple[int, ...]) -> NestedList:
    """Pack a 1-D float sequence into a nested Python list matching ``shape``.

    Args:
        flat (Sequence[float]): Row-major flat float elements.
        shape (tuple[int, ...]): Target tensor dimensions.

    Returns:
        NestedList: Scalar (when ``shape == ()``) or nested ``list`` structure.
    """
    if not shape:
        return float(flat[0]) if flat else 0.0
    if len(shape) == 1:
        return [float(v) for v in flat[: shape[0]]]
    sub_size = _numel(shape[1:])
    return [_nest_from_flat(flat[i * sub_size : (i + 1) * sub_size], shape[1:]) for i in range(shape[0])]


def _flat_floats(t: PurePythonTensor) -> list[float]:
    """Return ``t``'s elements as a flat ``list[float]``.

    Args:
        t (PurePythonTensor): Source tensor.

    Returns:
        list[float]: Flat list of float elements.
    """
    return [float(v) for v in t.to_flat_list()]


def _broadcast_shapes_pp(sa: tuple[int, ...], sb: tuple[int, ...]) -> tuple[int, ...]:
    """Compute NumPy-compatible broadcast shape for ``sa`` and ``sb``.

    Args:
        sa (tuple[int, ...]): Left shape.
        sb (tuple[int, ...]): Right shape.

    Returns:
        tuple[int, ...]: Broadcasted output shape.

    Raises:
        ValueError: If dimensions are not broadcast-compatible.
    """
    rank = max(len(sa), len(sb))
    pa = (1,) * (rank - len(sa)) + sa
    pb = (1,) * (rank - len(sb)) + sb
    out: list[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            msg = f"Incompatible broadcast shapes {sa} and {sb}."
            raise ValueError(msg)
    return tuple(out)


def _broadcast_flat_idx(coord: tuple[int, ...], src_shape: tuple[int, ...], src_strides: tuple[int, ...]) -> int:
    """Map an output coordinate into a source flat index with broadcast clamping.

    Args:
        coord (tuple[int, ...]): Output multi-index.
        src_shape (tuple[int, ...]): Source tensor shape.
        src_strides (tuple[int, ...]): Source tensor strides.

    Returns:
        int: Flat source index.
    """
    offset = len(coord) - len(src_shape)
    flat_i = 0
    for ax, (dim, st) in enumerate(zip(src_shape, src_strides)):
        c = coord[offset + ax] if dim != 1 else 0
        flat_i += c * st
    return flat_i


def pp_reshape(x: PurePythonTensor, target_shape: Sequence[int]) -> PurePythonTensor:
    """Reshape ``x`` to ``target_shape`` (supporting one inferred ``-1`` axis).

    Args:
        x (PurePythonTensor): Input tensor.
        target_shape (Sequence[int]): Target shape dimensions.

    Returns:
        PurePythonTensor: Reshaped tensor with matching nested list layout.
    """
    flat = _flat_floats(x)
    total = len(flat)
    dims = list(target_shape)
    if -1 in dims:
        known = 1
        for d in dims:
            if d != -1:
                known *= max(1, d)
        dims[dims.index(-1)] = total // max(1, known)
    out_shape = tuple(int(d) for d in dims)
    return PurePythonTensor(_nest_from_flat(flat, out_shape), shape=out_shape, dtype=x.dtype)


def pp_transpose(x: PurePythonTensor, axes: Sequence[int] | None = None) -> PurePythonTensor:
    """Perform true N-D data permutation of ``x`` along ``axes`` (reversing axes by default).

    Args:
        x (PurePythonTensor): Input tensor.
        axes (Sequence[int] | None): Optional permutation tuple.

    Returns:
        PurePythonTensor: Transposed tensor with reordered elements and shape.
    """
    rank = len(x.shape)
    if rank <= 1:
        return PurePythonTensor(x.data, shape=x.shape, dtype=x.dtype)
    perm = tuple(int(a) % rank for a in axes) if axes is not None else tuple(reversed(range(rank)))
    out_shape = tuple(x.shape[p] for p in perm)
    in_flat = _flat_floats(x)
    in_st = _strides(x.shape)
    out_flat: list[float] = []
    for out_coord in itertools.product(*(range(d) for d in out_shape)):
        in_idx = 0
        for out_ax, src_ax in enumerate(perm):
            in_idx += out_coord[out_ax] * in_st[src_ax]
        out_flat.append(in_flat[in_idx])
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=x.dtype)


def pp_matmul(a: PurePythonTensor, b: PurePythonTensor) -> PurePythonTensor:
    """Perform exact 1-D dot, 2-D matrix multiply, or N-D batched matrix multiplication in pure Python.

    Args:
        a (PurePythonTensor): Left tensor ``(..., M, K)`` or ``(K,)``.
        b (PurePythonTensor): Right tensor ``(..., K, N)`` or ``(K,)``.

    Returns:
        PurePythonTensor: Matrix product tensor.

    Raises:
        ValueError: If inner contraction dimensions do not match.
    """
    fa = _flat_floats(a)
    fb = _flat_floats(b)
    sa, sb = a.shape, b.shape
    if len(sa) == 1 and len(sb) == 1:
        if sa[0] != sb[0]:
            msg = f"MatMul inner dim mismatch: {sa} vs {sb}."
            raise ValueError(msg)
        return PurePythonTensor(sum(x * y for x, y in zip(fa, fb)), shape=(), dtype=a.dtype)

    a_was_1d = len(sa) == 1
    b_was_1d = len(sb) == 1
    sa_eff = (1, sa[0]) if a_was_1d else sa
    sb_eff = (sb[0], 1) if b_was_1d else sb
    m, k_a = sa_eff[-2], sa_eff[-1]
    k_b, n = sb_eff[-2], sb_eff[-1]
    if k_a != k_b:
        msg = f"MatMul contraction dimension mismatch: {k_a} != {k_b}."
        raise ValueError(msg)

    batch_shape = _broadcast_shapes_pp(sa_eff[:-2], sb_eff[:-2])
    a_batch_st = _strides(sa_eff[:-2])
    b_batch_st = _strides(sb_eff[:-2])
    mat_a_sz = m * k_a
    mat_b_sz = k_b * n
    out_flat: list[float] = []

    for b_coord in itertools.product(*(range(d) for d in batch_shape)):
        a_off = _broadcast_flat_idx(b_coord, sa_eff[:-2], a_batch_st) * mat_a_sz
        b_off = _broadcast_flat_idx(b_coord, sb_eff[:-2], b_batch_st) * mat_b_sz
        for i in range(m):
            row_a = a_off + i * k_a
            for j in range(n):
                acc = 0.0
                for p in range(k_a):
                    acc += fa[row_a + p] * fb[b_off + p * n + j]
                out_flat.append(acc)

    out_shape = batch_shape + (() if a_was_1d else (m,)) + (() if b_was_1d else (n,))
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=a.dtype)


def _conv2d_spatial_pixel(
    fx: Sequence[float],
    fw: Sequence[float],
    sx: tuple[int, ...],
    sw: tuple[int, ...],
    coords: tuple[int, int, int, int],
    params: _Conv2DParams,
) -> float:
    """Compute one output pixel ``(n, co, oh, ow)`` of an NCHW 2-D convolution.

    Args:
        fx (Sequence[float]): Flat input tensor buffer.
        fw (Sequence[float]): Flat filter tensor buffer.
        sx (tuple[int, ...]): Input NCHW strides.
        sw (tuple[int, ...]): Filter OIHW strides.
        coords (tuple[int, int, int, int]): Output indices ``(n, co, oh, ow)``.
        params (_Conv2DParams): Spatial geometry, strides, and top/left padding.

    Returns:
        float: Accumulated output pixel value.
    """
    n, co, oh, ow = coords
    acc = 0.0
    for ci in range(params.c_in):
        for r in range(params.kh):
            ih = oh * params.sh + r - params.pad_top
            if 0 <= ih < params.h_in:
                for c in range(params.kw):
                    iw = ow * params.sw + c - params.pad_left
                    if 0 <= iw < params.w_in:
                        x_idx = n * sx[0] + ci * sx[1] + ih * sx[2] + iw * sx[3]
                        w_idx = co * sw[0] + ci * sw[1] + r * sw[2] + c * sw[3]
                        acc += fx[x_idx] * fw[w_idx]
    return acc


def pp_conv2d(
    x: PurePythonTensor,
    w: PurePythonTensor,
    *,
    strides: Sequence[int] = (1, 1),
    pads: Sequence[int] = (0, 0, 0, 0),
) -> PurePythonTensor:
    """Execute exact NCHW x OIHW 2-D cross-correlation in pure Python.

    Args:
        x (PurePythonTensor): Input tensor of shape ``(N, C_in, H, W)``.
        w (PurePythonTensor): Filter tensor of shape ``(C_out, C_in, kH, kW)``.
        strides (Sequence[int]): Spatial strides ``(sH, sW)``.
        pads (Sequence[int]): Explicit padding ``(pad_top, pad_left, pad_bottom, pad_right)``.

    Returns:
        PurePythonTensor: Output tensor of shape ``(N, C_out, H_out, W_out)``.
    """
    n_b, c_in, h_in, w_in = x.shape
    c_out, _, kh, kw = w.shape
    sh = int(strides[0]) if len(strides) > 0 else 1
    sw_s = int(strides[1]) if len(strides) > 1 else sh
    p_top = int(pads[0]) if len(pads) > 0 else 0
    p_left = int(pads[1]) if len(pads) > 1 else p_top
    p_bot = int(pads[2]) if len(pads) > 2 else p_top
    p_right = int(pads[3]) if len(pads) > 3 else p_left
    h_out = max(0, (h_in + p_top + p_bot - kh) // sh + 1)
    w_out = max(0, (w_in + p_left + p_right - kw) // sw_s + 1)
    fx, fw = _flat_floats(x), _flat_floats(w)
    sx, sw = _strides(x.shape), _strides(w.shape)
    packed_params = _Conv2DParams(c_in, h_in, w_in, kh, kw, sh, sw_s, p_top, p_left)
    out_flat: list[float] = [
        _conv2d_spatial_pixel(fx, fw, sx, sw, (n, co, oh, ow), packed_params)
        for n in range(n_b)
        for co in range(c_out)
        for oh in range(h_out)
        for ow in range(w_out)
    ]
    out_shape = (n_b, c_out, h_out, w_out)
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=x.dtype)


def pp_gather(data: PurePythonTensor, indices: PurePythonTensor, axis: int = 0) -> PurePythonTensor:
    """Execute exact N-D ``Gather`` / ``Take`` along ``axis`` in pure Python.

    Args:
        data (PurePythonTensor): Source data tensor.
        indices (PurePythonTensor): Integer index tensor.
        axis (int): Axis along which to gather slices.

    Returns:
        PurePythonTensor: Gathered tensor of shape ``data.shape[:ax] + indices.shape + data.shape[ax+1:]``.
    """
    rank = len(data.shape)
    ax = axis if axis >= 0 else axis + rank
    f_data = _flat_floats(data)
    f_idx = [int(v) for v in _flat_floats(indices)]
    d_st = _strides(data.shape)
    idx_st = _strides(indices.shape)
    out_shape = data.shape[:ax] + indices.shape + data.shape[ax + 1 :]
    idx_rank = len(indices.shape)
    out_flat: list[float] = []
    for coord in itertools.product(*(range(d) for d in out_shape)):
        prefix = coord[:ax]
        mid = coord[ax : ax + idx_rank]
        suffix = coord[ax + idx_rank :]
        flat_i = sum(c * s for c, s in zip(mid, idx_st))
        sel = f_idx[flat_i]
        if sel < 0:
            sel += data.shape[ax]
        src_coord = (*prefix, sel, *suffix)
        out_flat.append(f_data[sum(c * s for c, s in zip(src_coord, d_st))])
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=data.dtype)


def pp_where(cond: PurePythonTensor, x: PurePythonTensor, y: PurePythonTensor) -> PurePythonTensor:
    """Execute broadcast-aware elementwise ``Where(cond, x, y)`` in pure Python.

    Args:
        cond (PurePythonTensor): Condition tensor (nonzero selects ``x``).
        x (PurePythonTensor): True-branch tensor.
        y (PurePythonTensor): False-branch tensor.

    Returns:
        PurePythonTensor: Elementwise selected tensor.
    """
    out_shape = _broadcast_shapes_pp(_broadcast_shapes_pp(cond.shape, x.shape), y.shape)
    fc, fx, fy = _flat_floats(cond), _flat_floats(x), _flat_floats(y)
    sc, sx, sy = _strides(cond.shape), _strides(x.shape), _strides(y.shape)
    out_flat = [
        fx[_broadcast_flat_idx(c, x.shape, sx)]
        if fc[_broadcast_flat_idx(c, cond.shape, sc)] != 0.0
        else fy[_broadcast_flat_idx(c, y.shape, sy)]
        for c in itertools.product(*(range(d) for d in out_shape))
    ]
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=x.dtype)


def pp_binary_broadcast(
    a: PurePythonTensor,
    b: PurePythonTensor,
    mode: str,
) -> PurePythonTensor:
    """Execute broadcast-aware elementwise binary ops (``add``, ``sub``, ``mul``, ``div``, ``pow``, ``max``, ``eq``).

    Args:
        a (PurePythonTensor): Left tensor.
        b (PurePythonTensor): Right tensor.
        mode (str): Binary op mnemonic.

    Returns:
        PurePythonTensor: Broadcasted binary result tensor.
    """
    out_shape = _broadcast_shapes_pp(a.shape, b.shape)
    fa, fb = _flat_floats(a), _flat_floats(b)
    sa, sb = _strides(a.shape), _strides(b.shape)
    out_flat: list[float] = []
    for coord in itertools.product(*(range(d) for d in out_shape)):
        va = fa[_broadcast_flat_idx(coord, a.shape, sa)]
        vb = fb[_broadcast_flat_idx(coord, b.shape, sb)]
        if mode == "add":
            out_flat.append(va + vb)
        elif mode == "sub":
            out_flat.append(va - vb)
        elif mode == "mul":
            out_flat.append(va * vb)
        elif mode == "div":
            out_flat.append(va / vb)
        elif mode == "pow":
            out_flat.append(va**vb)
        elif mode == "max":
            out_flat.append(va if va >= vb else vb)
        else:
            out_flat.append(1.0 if va == vb else 0.0)
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=a.dtype)


def pp_concat(tensors: Sequence[PurePythonTensor], axis: int = 0) -> PurePythonTensor:
    """Concatenate a sequence of tensors along ``axis`` in pure Python.

    Args:
        tensors (Sequence[PurePythonTensor]): Non-empty sequence of tensors sharing all non-concat dims.
        axis (int): Concatenation axis (supports negative indexing).

    Returns:
        PurePythonTensor: Concatenated tensor.
    """
    first = tensors[0]
    rank = len(first.shape)
    ax = axis if axis >= 0 else axis + rank
    total_ax = sum(t.shape[ax] for t in tensors)
    out_shape = (*first.shape[:ax], total_ax, *first.shape[ax + 1 :])
    flats = [_flat_floats(t) for t in tensors]
    st_list = [_strides(t.shape) for t in tensors]
    offsets: list[int] = []
    running = 0
    for t in tensors:
        offsets.append(running)
        running += t.shape[ax]
    out_flat: list[float] = []
    for coord in itertools.product(*(range(d) for d in out_shape)):
        pos = coord[ax]
        t_idx = 0
        for idx, off in enumerate(offsets):
            if pos >= off:
                t_idx = idx
        local_coord = (*coord[:ax], pos - offsets[t_idx], *coord[ax + 1 :])
        out_flat.append(flats[t_idx][sum(c * s for c, s in zip(local_coord, st_list[t_idx]))])
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=first.dtype)


def pp_slice(
    x: PurePythonTensor,
    starts: Sequence[int],
    ends: Sequence[int],
    axes: Sequence[int] | None = None,
    steps: Sequence[int] | None = None,
) -> PurePythonTensor:
    """Execute N-D ``Slice`` on ``x`` in pure Python.

    Args:
        x (PurePythonTensor): Source tensor.
        starts (Sequence[int]): Slice start offsets.
        ends (Sequence[int]): Slice exclusive end offsets.
        axes (Sequence[int] | None): Optional axes corresponding to ``starts``/``ends``.
        steps (Sequence[int] | None): Optional step strides.

    Returns:
        PurePythonTensor: Sliced tensor.
    """
    rank = len(x.shape)
    ax_list = [int(a) % rank for a in axes] if axes is not None else list(range(len(starts)))
    st_list = [int(s) for s in steps] if steps is not None else [1] * len(starts)
    per_axis: list[list[int]] = [list(range(d)) for d in x.shape]
    for ax, st_v, en_v, step_v in zip(ax_list, starts, ends, st_list):
        dim = x.shape[ax]
        end_opt: int | None = None if en_v >= 2147483647 else int(en_v)
        per_axis[ax] = list(range(*slice(int(st_v), end_opt, int(step_v)).indices(dim)))
    out_shape = tuple(len(r) for r in per_axis)
    fx = _flat_floats(x)
    sx = _strides(x.shape)
    out_flat = [fx[sum(c * s for c, s in zip(src_coord, sx))] for src_coord in itertools.product(*per_axis)]
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=x.dtype)


def pp_reduce(
    x: PurePythonTensor,
    mode: str,
    axes: Sequence[int] | int | None = None,
    keepdims: bool = False,
) -> PurePythonTensor:
    """Execute ``sum``, ``mean``, or ``max`` reduction over ``axes`` (or all elements) in pure Python.

    Args:
        x (PurePythonTensor): Input tensor.
        mode (str): Reduction mode (``'sum'``, ``'mean'``, or ``'max'``).
        axes (Sequence[int] | int | None): Axis or axes to reduce; ``None`` reduces all axes.
        keepdims (bool): Whether to retain reduced dimensions as size ``1``.

    Returns:
        PurePythonTensor: Reduced tensor.
    """
    rank = len(x.shape)
    if axes is None:
        red_axes = set(range(rank))
    elif isinstance(axes, int):
        red_axes = {axes % rank} if rank > 0 else set()
    else:
        red_axes = {int(a) % rank for a in axes} if rank > 0 else set()

    out_shape = (
        tuple((1 if i in red_axes else d) for i, d in enumerate(x.shape))
        if keepdims
        else tuple(d for i, d in enumerate(x.shape) if i not in red_axes)
    )
    fx = _flat_floats(x)
    sx = _strides(x.shape)
    red_list = sorted(red_axes)
    keep_axes = [i for i in range(rank) if i not in red_axes]
    red_ranges = [range(x.shape[i]) for i in red_list]
    keep_ranges = [range(x.shape[i]) for i in keep_axes]

    out_flat: list[float] = []
    for k_coord in itertools.product(*keep_ranges):
        vals: list[float] = []
        for r_coord in itertools.product(*red_ranges):
            full = [0] * rank
            for ax, val in zip(keep_axes, k_coord):
                full[ax] = val
            for ax, val in zip(red_list, r_coord):
                full[ax] = val
            vals.append(fx[sum(c * s for c, s in zip(full, sx))])
        if mode == "max":
            out_flat.append(max(vals))
        elif mode == "mean":
            out_flat.append(sum(vals) / max(len(vals), 1))
        else:
            out_flat.append(sum(vals))
    return PurePythonTensor(_nest_from_flat(out_flat, out_shape), shape=out_shape, dtype=x.dtype)


__all__ = [
    "pp_binary_broadcast",
    "pp_concat",
    "pp_conv2d",
    "pp_gather",
    "pp_matmul",
    "pp_reduce",
    "pp_reshape",
    "pp_slice",
    "pp_transpose",
    "pp_where",
]
