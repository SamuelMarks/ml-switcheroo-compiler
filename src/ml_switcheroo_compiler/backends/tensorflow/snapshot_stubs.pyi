"""Auto-generated high-fidelity type stubs for tensorflow from ml-ecosystem-snapshots."""

from __future__ import annotations

import builtins
from collections.abc import Sequence

StubIntOrFloat = builtins.int | builtins.float | builtins.bool
StubScalar = StubIntOrFloat | builtins.str | builtins.bytes | builtins.complex | None
StubSlice = builtins.slice[builtins.int | None, builtins.int | None, builtins.int | None]

class Tensor:
    shape: builtins.tuple[builtins.int, ...]
    dtype: builtins.str
    device: builtins.str
    ndim: builtins.int
    size: builtins.int
    def __init__(
        self,
        data: StubScalar | Sequence[StubScalar] | Sequence[Sequence[StubScalar]] | Tensor = ...,
        shape: Sequence[builtins.int] | None = ...,
        dtype: builtins.str | None = ...,
    ) -> None: ...
    def __len__(self) -> builtins.int: ...
    def __getitem__(
        self,
        item: builtins.int | StubSlice | Tensor | None | builtins.tuple[builtins.int | StubSlice | Tensor | None, ...],
    ) -> Tensor: ...
    def __add__(self, other: Tensor | builtins.float | builtins.int) -> Tensor: ...
    def __sub__(self, other: Tensor | builtins.float | builtins.int) -> Tensor: ...
    def __mul__(self, other: Tensor | builtins.float | builtins.int) -> Tensor: ...
    def __truediv__(self, other: Tensor | builtins.float | builtins.int) -> Tensor: ...
    def __neg__(self) -> Tensor: ...
    def numpy(self) -> Tensor: ...
    def to(self, device: builtins.str) -> Tensor: ...
    def reshape(self, shape: Sequence[builtins.int]) -> Tensor: ...
    def transpose(self, axes: Sequence[builtins.int] | None = ...) -> Tensor: ...

StubInitData = StubScalar | Sequence[StubScalar] | Sequence[Sequence[StubScalar]] | Tensor
StubSliceElem = builtins.int | StubSlice | Tensor | None
StubSliceKey = StubSliceElem | builtins.tuple[StubSliceElem, ...]

def elu(features: Tensor, name: Tensor = ...) -> Tensor: ...
def leaky_relu(features: Tensor, alpha: float = ..., name: Tensor = ...) -> Tensor: ...
def relu(features: Tensor, name: Tensor = ...) -> Tensor: ...
def selu(features: Tensor, name: Tensor = ...) -> Tensor: ...
def sigmoid(x: Tensor, name: Tensor = ...) -> Tensor: ...
def softmax_v2(logits: Tensor, axis: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def tanh(x: Tensor, name: Tensor = ...) -> Tensor: ...
def Assert(condition: Tensor, data: bool, summarize: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def HessiansV2(
    ys: Tensor,
    xs: Tensor,
    gate_gradients: bool = ...,
    aggregation_method: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def MakeNdarray(tensor: Tensor) -> Tensor: ...
def abort(error_msg: str = ..., exit_without_error: bool = ..., name: Tensor = ...) -> Tensor: ...
def abs(x: Tensor, name: Tensor = ...) -> Tensor: ...
def accumulate_n(inputs: Tensor, shape: Tensor = ..., tensor_dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def accumulate_nv2(inputs: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def accumulator_apply_gradient(handle: Tensor, local_step: Tensor, gradient: Tensor, name: Tensor = ...) -> Tensor: ...
def accumulator_num_accumulated(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def accumulator_set_global_step(handle: Tensor, new_global_step: Tensor, name: Tensor = ...) -> Tensor: ...
def accumulator_take_gradient(handle: Tensor, num_required: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def acos(x: Tensor, name: Tensor = ...) -> Tensor: ...
def acosh(x: Tensor, name: Tensor = ...) -> Tensor: ...
def add(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def add_many_sparse_to_tensors_map(
    sparse_indices: Tensor,
    sparse_values: Tensor,
    sparse_shape: Tensor,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def add_n(inputs: Tensor, name: Tensor = ...) -> Tensor: ...
def add_sparse_to_tensors_map(
    sparse_indices: Tensor,
    sparse_values: Tensor,
    sparse_shape: Tensor,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def add_v2(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def adjoint(matrix: Tensor, name: Tensor = ...) -> Tensor: ...
def adjust_brightness(image: Tensor, delta: Tensor) -> Tensor: ...
def adjust_contrast(images: Tensor, contrast_factor: float) -> Tensor: ...
def adjust_contrastv2(images: Tensor, contrast_factor: Tensor, name: Tensor = ...) -> Tensor: ...
def adjust_gamma(image: Tensor, gamma: int = ..., gain: int = ...) -> Tensor: ...
def adjust_hue(image: Tensor, delta: float, name: Tensor = ...) -> Tensor: ...
def adjust_jpeg_quality(image: Tensor, jpeg_quality: Tensor, dct_method: str = ..., name: Tensor = ...) -> Tensor: ...
def adjust_saturation(image: Tensor, saturation_factor: float, name: Tensor = ...) -> Tensor: ...
def all_candidate_sampler(
    true_classes: Tensor,
    num_true: Tensor,
    num_sampled: Tensor,
    unique: Tensor,
    seed: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def all_to_all(
    input: Tensor,
    group_assignment: Tensor,
    concat_dimension: int,
    split_dimension: int,
    split_count: int,
    name: Tensor = ...,
) -> Tensor: ...
def angle(input: Tensor, name: Tensor = ...) -> Tensor: ...
def anonymous_hash_table(key_dtype: Tensor, value_dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def anonymous_iterator(output_types: Tensor, output_shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def anonymous_iterator_v2(output_types: Tensor, output_shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def anonymous_iterator_v3(output_types: Tensor, output_shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def anonymous_memory_cache(name: Tensor = ...) -> Tensor: ...
def anonymous_multi_device_iterator(
    devices: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def anonymous_multi_device_iterator_v3(
    devices: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def anonymous_mutable_dense_hash_table(
    empty_key: Tensor,
    deleted_key: Tensor,
    value_dtype: Tensor,
    value_shape: str = ...,
    initial_num_buckets: int = ...,
    max_load_factor: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def anonymous_mutable_hash_table(key_dtype: Tensor, value_dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def anonymous_mutable_hash_table_of_tensors(
    key_dtype: Tensor,
    value_dtype: Tensor,
    value_shape: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def anonymous_random_seed_generator(seed: Tensor, seed2: Tensor, name: Tensor = ...) -> Tensor: ...
def anonymous_seed_generator(seed: Tensor, seed2: Tensor, reshuffle: Tensor, name: Tensor = ...) -> Tensor: ...
def apply_ada_max(
    var: Tensor,
    m: Tensor,
    v: Tensor,
    beta1_power: Tensor,
    lr: Tensor,
    beta1: Tensor,
    beta2: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_adadelta(
    var: Tensor,
    accum: Tensor,
    accum_update: Tensor,
    lr: Tensor,
    rho: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_adagrad(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    update_slots: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_adagrad_da(
    var: Tensor,
    gradient_accumulator: Tensor,
    gradient_squared_accumulator: Tensor,
    grad: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    global_step: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_adagrad_v2(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    update_slots: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_adam(
    var: Tensor,
    m: Tensor,
    v: Tensor,
    beta1_power: Tensor,
    beta2_power: Tensor,
    lr: Tensor,
    beta1: Tensor,
    beta2: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    use_nesterov: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_add_sign(
    var: Tensor,
    m: Tensor,
    lr: Tensor,
    alpha: Tensor,
    sign_decay: Tensor,
    beta: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_centered_rms_prop(
    var: Tensor,
    mg: Tensor,
    ms: Tensor,
    mom: Tensor,
    lr: Tensor,
    rho: Tensor,
    momentum: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_ftrl(
    var: Tensor,
    accum: Tensor,
    linear: Tensor,
    grad: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    lr_power: Tensor,
    use_locking: bool = ...,
    multiply_linear_by_lr: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_ftrl_v2(
    var: Tensor,
    accum: Tensor,
    linear: Tensor,
    grad: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    l2_shrinkage: Tensor,
    lr_power: Tensor,
    use_locking: bool = ...,
    multiply_linear_by_lr: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_gradient_descent(
    var: Tensor,
    alpha: Tensor,
    delta: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_momentum(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    momentum: Tensor,
    use_locking: bool = ...,
    use_nesterov: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_power_sign(
    var: Tensor,
    m: Tensor,
    lr: Tensor,
    logbase: Tensor,
    sign_decay: Tensor,
    beta: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_proximal_adagrad(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_proximal_gradient_descent(
    var: Tensor,
    alpha: Tensor,
    l1: Tensor,
    l2: Tensor,
    delta: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def apply_rms_prop(
    var: Tensor,
    ms: Tensor,
    mom: Tensor,
    lr: Tensor,
    rho: Tensor,
    momentum: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def approx_max_k(
    operand: int,
    k: Tensor,
    reduction_dimension: float = ...,
    recall_target: float = ...,
    reduction_input_size_override: bool = ...,
    aggregate_to_topk: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def approx_min_k(
    operand: int,
    k: Tensor,
    reduction_dimension: float = ...,
    recall_target: float = ...,
    reduction_input_size_override: bool = ...,
    aggregate_to_topk: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def approx_top_k(
    input: Tensor,
    k: int,
    reduction_dimension: float = ...,
    recall_target: float = ...,
    is_max_k: bool = ...,
    reduction_input_size_override: bool = ...,
    aggregate_to_topk: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def approximate_equal(x: Tensor, y: Tensor, tolerance: float = ..., name: Tensor = ...) -> Tensor: ...
def arg_max(input: Tensor, dimension: Tensor, output_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def arg_min(input: Tensor, dimension: Tensor, output_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def argmax_v2(input: Tensor, axis: int = ..., output_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def argmin_v2(input: Tensor, axis: Tensor = ..., output_type: str = ..., name: Tensor = ...) -> Tensor: ...
def argsort(
    values: Tensor,
    axis: int = ...,
    direction: Tensor = ...,
    stable: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def as_dtype(type_value: Tensor) -> Tensor: ...
def as_string(
    input: Tensor,
    precision: float = ...,
    scientific: float = ...,
    shortest: float = ...,
    width: int = ...,
    fill: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def asin(x: Tensor, name: Tensor = ...) -> Tensor: ...
def asinh(x: Tensor, name: Tensor = ...) -> Tensor: ...
def assert_cardinality_dataset(
    input_dataset: Tensor,
    cardinality: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def assert_equal_v2(x: Tensor, y: Tensor, message: str = ..., summarize: Tensor = ..., name: str = ...) -> Tensor: ...
def assert_greater_v2(x: Tensor, y: Tensor, message: str = ..., summarize: Tensor = ..., name: str = ...) -> Tensor: ...
def assert_less_v2(x: Tensor, y: Tensor, message: str = ..., summarize: Tensor = ..., name: str = ...) -> Tensor: ...
def assert_next_dataset(
    input_dataset: Tensor,
    transformations: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def assert_prev_dataset(
    input_dataset: Tensor,
    transformations: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def assert_rank_v2(x: Tensor, rank: int, message: str = ..., name: str = ...) -> Tensor: ...
def assign(
    ref: Tensor,
    value: Tensor,
    validate_shape: bool = ...,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def assign_add(ref: Tensor, value: Tensor, use_locking: bool = ..., name: Tensor = ...) -> Tensor: ...
def assign_add_variable_op(resource: Tensor, value: Tensor, name: Tensor = ...) -> Tensor: ...
def assign_sub(ref: Tensor, value: Tensor, use_locking: bool = ..., name: Tensor = ...) -> Tensor: ...
def assign_sub_variable_op(resource: Tensor, value: Tensor, name: Tensor = ...) -> Tensor: ...
def assign_variable_op(resource: Tensor, value: Tensor, validate_shape: bool = ..., name: Tensor = ...) -> Tensor: ...
def assign_variable_xla_concat_nd(
    resource: Tensor,
    inputs: Tensor,
    num_concats: Tensor,
    paddings: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def atan(x: Tensor, name: Tensor = ...) -> Tensor: ...
def atan2(y: Tensor, x: Tensor, name: Tensor = ...) -> Tensor: ...
def atanh(x: Tensor, name: Tensor = ...) -> Tensor: ...
def atrous_conv2d(value: Tensor, filters: Tensor, rate: Tensor, padding: Tensor, name: Tensor = ...) -> Tensor: ...
def atrous_conv2d_transpose(
    value: Tensor,
    filters: Tensor,
    output_shape: Tensor,
    rate: Tensor,
    padding: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def audio_spectrogram(
    input: Tensor,
    window_size: int,
    stride: int,
    magnitude_squared: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def audio_summary(
    tag: Tensor,
    tensor: Tensor,
    sample_rate: float,
    max_outputs: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def audio_summary_v2(
    tag: Tensor,
    tensor: Tensor,
    sample_rate: Tensor,
    max_outputs: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def auto_shard_dataset(
    input_dataset: Tensor,
    num_workers: Tensor,
    index: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    auto_shard_policy: int = ...,
    num_replicas: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def avg_pool(
    value: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def avg_pool1d(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def avg_pool2d(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def avg_pool3d(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def avg_pool3d_grad(
    orig_input_shape: Tensor,
    grad: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def avg_pool_grad(
    orig_input_shape: Tensor,
    grad: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def avg_pool_v2(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def banded_triangular_solve(
    bands: Tensor,
    rhs: Tensor,
    lower: bool = ...,
    adjoint: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def barrier(
    component_types: Tensor,
    shapes: str = ...,
    capacity: float = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def barrier_close(handle: Tensor, cancel_pending_enqueues: bool = ..., name: Tensor = ...) -> Tensor: ...
def barrier_incomplete_size(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def barrier_insert_many(
    handle: Tensor,
    keys: Tensor,
    values: Tensor,
    component_index: int,
    name: Tensor = ...,
) -> Tensor: ...
def barrier_ready_size(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def barrier_take_many(
    handle: Tensor,
    num_elements: Tensor,
    component_types: Tensor,
    allow_small_batch: bool = ...,
    wait_for_incomplete: bool = ...,
    timeout_ms: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch(
    in_tensors: Tensor,
    num_batch_threads: int,
    max_batch_size: int,
    batch_timeout_micros: int,
    grad_timeout_micros: int,
    max_enqueued_batches: int = ...,
    allowed_batch_sizes: str = ...,
    container: str = ...,
    shared_name: str = ...,
    batching_queue: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch_cholesky(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_cholesky_grad(l: Tensor, grad: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_dataset(
    input_dataset: Tensor,
    batch_size: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch_dataset_v2(
    input_dataset: Tensor,
    batch_size: Tensor,
    drop_remainder: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    parallel_copy: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch_fft(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_fft2d(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_fft3d(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_function(
    num_batch_threads: int,
    max_batch_size: Tensor,
    batch_timeout_micros: Tensor,
    allowed_batch_sizes: Tensor = ...,
    max_enqueued_batches: int = ...,
    autograph: bool = ...,
    enable_large_batch_splitting: bool = ...,
) -> Tensor: ...
def batch_ifft(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_ifft2d(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_ifft3d(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_mat_mul(
    x: Tensor,
    y: Tensor,
    adj_x: bool = ...,
    adj_y: bool = ...,
    grad_x: bool = ...,
    grad_y: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch_mat_mul_v2(
    x: Tensor,
    y: Tensor,
    adj_x: bool = ...,
    adj_y: bool = ...,
    grad_x: bool = ...,
    grad_y: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch_mat_mul_v3(
    x: Tensor,
    y: Tensor,
    Tout: Tensor,
    adj_x: bool = ...,
    adj_y: bool = ...,
    grad_x: bool = ...,
    grad_y: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch_matrix_band_part(input: Tensor, num_lower: Tensor, num_upper: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_matrix_determinant(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_matrix_diag(diagonal: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_matrix_diag_part(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_matrix_inverse(input: Tensor, adjoint: bool = ..., name: Tensor = ...) -> Tensor: ...
def batch_matrix_set_diag(input: Tensor, diagonal: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_matrix_solve(matrix: Tensor, rhs: Tensor, adjoint: bool = ..., name: Tensor = ...) -> Tensor: ...
def batch_matrix_solve_ls(
    matrix: Tensor,
    rhs: Tensor,
    l2_regularizer: Tensor,
    fast: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch_matrix_triangular_solve(
    matrix: Tensor,
    rhs: Tensor,
    lower: bool = ...,
    adjoint: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def batch_norm_with_global_normalization_grad(
    t: Tensor,
    m: Tensor,
    v: Tensor,
    gamma: bool,
    backprop: Tensor,
    variance_epsilon: float,
    scale_after_normalization: bool,
    name: Tensor = ...,
) -> Tensor: ...
def batch_norm_with_global_normalization_v2(
    input: Tensor,
    mean: Tensor,
    variance: Tensor,
    beta: Tensor,
    gamma: bool,
    variance_epsilon: float,
    scale_after_normalization: bool,
    name: Tensor = ...,
) -> Tensor: ...
def batch_normalization(
    x: Tensor,
    mean: Tensor,
    variance: Tensor,
    offset: Tensor,
    scale: Tensor,
    variance_epsilon: float,
    name: Tensor = ...,
) -> Tensor: ...
def batch_self_adjoint_eig(input: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_self_adjoint_eig_v2(input: Tensor, compute_v: bool = ..., name: Tensor = ...) -> Tensor: ...
def batch_svd(input: Tensor, compute_uv: bool = ..., full_matrices: bool = ..., name: Tensor = ...) -> Tensor: ...
def batch_to_space(input: Tensor, crops: Tensor, block_size: int, name: Tensor = ...) -> Tensor: ...
def batch_to_space_nd(input: Tensor, block_shape: Tensor, crops: Tensor, name: Tensor = ...) -> Tensor: ...
def batch_to_space_v2(input: Tensor, block_shape: Tensor, crops: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_i0(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_i0e(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_i1(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_i1e(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_j0(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_j1(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_k0(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_k0e(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_k1(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_k1e(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_y0(x: Tensor, name: Tensor = ...) -> Tensor: ...
def bessel_y1(x: Tensor, name: Tensor = ...) -> Tensor: ...
def betainc(a: Tensor, b: Tensor, x: Tensor, name: Tensor = ...) -> Tensor: ...
def bias_add(value: Tensor, bias: Tensor, data_format: str = ..., name: Tensor = ...) -> Tensor: ...
def bias_add_grad(out_backprop: Tensor, data_format: str = ..., name: Tensor = ...) -> Tensor: ...
def bias_add_v1(value: Tensor, bias: Tensor, name: Tensor = ...) -> Tensor: ...
def bincount(
    arr: Tensor,
    weights: Tensor = ...,
    minlength: Tensor = ...,
    maxlength: Tensor = ...,
    dtype: Tensor = ...,
    name: Tensor = ...,
    axis: Tensor = ...,
    binary_output: int = ...,
) -> Tensor: ...
def bitcast(input: Tensor, type: Tensor, name: Tensor = ...) -> Tensor: ...
def bitwise_and(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def bitwise_or(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def bitwise_xor(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def block_lstm(
    seq_len_max: Tensor,
    x: Tensor,
    cs_prev: Tensor,
    h_prev: Tensor,
    w: Tensor,
    wci: Tensor,
    wcf: Tensor,
    wco: Tensor,
    b: Tensor,
    forget_bias: int = ...,
    cell_clip: int = ...,
    use_peephole: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def block_lstm_grad(
    seq_len_max: Tensor,
    x: Tensor,
    cs_prev: Tensor,
    h_prev: Tensor,
    w: Tensor,
    wci: Tensor,
    wcf: Tensor,
    wco: Tensor,
    b: Tensor,
    i: Tensor,
    cs: Tensor,
    f: Tensor,
    o: Tensor,
    ci: Tensor,
    co: Tensor,
    h: Tensor,
    cs_grad: Tensor,
    h_grad: Tensor,
    use_peephole: bool,
    name: Tensor = ...,
) -> Tensor: ...
def block_lstm_grad_v2(
    seq_len_max: Tensor,
    x: Tensor,
    cs_prev: Tensor,
    h_prev: Tensor,
    w: Tensor,
    wci: Tensor,
    wcf: Tensor,
    wco: Tensor,
    b: Tensor,
    i: Tensor,
    cs: Tensor,
    f: Tensor,
    o: Tensor,
    ci: Tensor,
    co: Tensor,
    h: Tensor,
    cs_grad: Tensor,
    h_grad: Tensor,
    use_peephole: bool,
    name: Tensor = ...,
) -> Tensor: ...
def block_lstmv2(
    seq_len_max: Tensor,
    x: Tensor,
    cs_prev: Tensor,
    h_prev: Tensor,
    w: Tensor,
    wci: Tensor,
    wcf: Tensor,
    wco: Tensor,
    b: Tensor,
    cell_clip: int = ...,
    use_peephole: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def boolean_mask_v2(tensor: Tensor, mask: bool, axis: Tensor = ..., name: str = ...) -> Tensor: ...
def boosted_trees_aggregate_stats(
    node_ids: Tensor,
    gradients: Tensor,
    hessians: Tensor,
    feature: Tensor,
    max_splits: int,
    num_buckets: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_bucketize(float_values: Tensor, bucket_boundaries: Tensor, name: Tensor = ...) -> Tensor: ...
def boosted_trees_calculate_best_feature_split(
    node_id_range: Tensor,
    stats_summary: Tensor,
    l1: Tensor,
    l2: Tensor,
    tree_complexity: Tensor,
    min_node_weight: Tensor,
    logits_dimension: int,
    split_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_calculate_best_feature_split_v2(
    node_id_range: Tensor,
    stats_summaries_list: Tensor,
    split_types: Tensor,
    candidate_feature_ids: Tensor,
    l1: Tensor,
    l2: Tensor,
    tree_complexity: Tensor,
    min_node_weight: Tensor,
    logits_dimension: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_calculate_best_gains_per_feature(
    node_id_range: Tensor,
    stats_summary_list: Tensor,
    l1: Tensor,
    l2: Tensor,
    tree_complexity: Tensor,
    min_node_weight: Tensor,
    max_splits: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_center_bias(
    tree_ensemble_handle: Tensor,
    mean_gradients: Tensor,
    mean_hessians: Tensor,
    l1: Tensor,
    l2: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_create_ensemble(
    tree_ensemble_handle: Tensor,
    stamp_token: Tensor,
    tree_ensemble_serialized: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_create_quantile_stream_resource(
    quantile_stream_resource_handle: Tensor,
    epsilon: Tensor,
    num_streams: Tensor,
    max_elements: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_deserialize_ensemble(
    tree_ensemble_handle: Tensor,
    stamp_token: Tensor,
    tree_ensemble_serialized: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_ensemble_resource_handle_op(
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_example_debug_outputs(
    tree_ensemble_handle: Tensor,
    bucketized_features: Tensor,
    logits_dimension: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_flush_quantile_summaries(
    quantile_stream_resource_handle: Tensor,
    num_features: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_get_ensemble_states(tree_ensemble_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def boosted_trees_make_quantile_summaries(
    float_values: Tensor,
    example_weights: Tensor,
    epsilon: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_make_stats_summary(
    node_ids: Tensor,
    gradients: Tensor,
    hessians: Tensor,
    bucketized_features_list: Tensor,
    max_splits: int,
    num_buckets: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_predict(
    tree_ensemble_handle: Tensor,
    bucketized_features: Tensor,
    logits_dimension: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_quantile_stream_resource_add_summaries(
    quantile_stream_resource_handle: Tensor,
    summaries: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_quantile_stream_resource_deserialize(
    quantile_stream_resource_handle: Tensor,
    bucket_boundaries: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_quantile_stream_resource_flush(
    quantile_stream_resource_handle: Tensor,
    num_buckets: Tensor,
    generate_quantiles: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_quantile_stream_resource_get_bucket_boundaries(
    quantile_stream_resource_handle: Tensor,
    num_features: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_quantile_stream_resource_handle_op(
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_serialize_ensemble(tree_ensemble_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def boosted_trees_sparse_aggregate_stats(
    node_ids: Tensor,
    gradients: Tensor,
    hessians: Tensor,
    feature_indices: Tensor,
    feature_values: Tensor,
    feature_shape: Tensor,
    max_splits: int,
    num_buckets: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_sparse_calculate_best_feature_split(
    node_id_range: Tensor,
    stats_summary_indices: Tensor,
    stats_summary_values: Tensor,
    stats_summary_shape: Tensor,
    l1: Tensor,
    l2: Tensor,
    tree_complexity: Tensor,
    min_node_weight: Tensor,
    logits_dimension: int,
    split_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_training_predict(
    tree_ensemble_handle: Tensor,
    cached_tree_ids: Tensor,
    cached_node_ids: Tensor,
    bucketized_features: Tensor,
    logits_dimension: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_update_ensemble(
    tree_ensemble_handle: Tensor,
    feature_ids: Tensor,
    node_ids: Tensor,
    gains: Tensor,
    thresholds: Tensor,
    left_node_contribs: Tensor,
    right_node_contribs: Tensor,
    max_depth: Tensor,
    learning_rate: Tensor,
    pruning_mode: int,
    name: Tensor = ...,
) -> Tensor: ...
def boosted_trees_update_ensemble_v2(
    tree_ensemble_handle: Tensor,
    feature_ids: Tensor,
    dimension_ids: Tensor,
    node_ids: Tensor,
    gains: Tensor,
    thresholds: Tensor,
    left_node_contribs: Tensor,
    right_node_contribs: Tensor,
    split_types: Tensor,
    max_depth: Tensor,
    learning_rate: Tensor,
    pruning_mode: Tensor,
    logits_dimension: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def broadcast_args(s0: Tensor, s1: Tensor, name: Tensor = ...) -> Tensor: ...
def broadcast_dynamic_shape(shape_x: Tensor, shape_y: Tensor) -> Tensor: ...
def broadcast_gradient_args(s0: Tensor, s1: Tensor, name: Tensor = ...) -> Tensor: ...
def broadcast_static_shape(shape_x: Tensor, shape_y: Tensor) -> Tensor: ...
def broadcast_to(input: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def bucketize(input: Tensor, boundaries: Tensor, name: Tensor = ...) -> Tensor: ...
def bytes_produced_stats_dataset(
    input_dataset: Tensor,
    tag: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def cache_dataset(
    input_dataset: Tensor,
    filename: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cache_dataset_v2(
    input_dataset: Tensor,
    filename: Tensor,
    cache: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def case(
    branch_index: Tensor,
    input: Tensor,
    Tout: Tensor,
    branches: Tensor,
    output_shapes: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def case_v2(
    pred_fn_pairs: Tensor,
    default: Tensor = ...,
    exclusive: bool = ...,
    strict: bool = ...,
    name: str = ...,
) -> Tensor: ...
def cast(x: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def ceil(x: Tensor, name: Tensor = ...) -> Tensor: ...
def central_crop(image: Tensor, central_fraction: float) -> Tensor: ...
def check_numerics(tensor: Tensor, message: str, name: Tensor = ...) -> Tensor: ...
def check_numerics_v2(tensor: Tensor, message: str, name: Tensor = ...) -> Tensor: ...
def check_pinned(tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def cholesky(input: Tensor, name: Tensor = ...) -> Tensor: ...
def cholesky_grad(l: Tensor, grad: Tensor, name: Tensor = ...) -> Tensor: ...
def cholesky_solve(chol: Tensor, rhs: Tensor, name: str = ...) -> Tensor: ...
def choose_fastest_branch_dataset(
    input_dataset: Tensor,
    ratio_numerator: Tensor,
    ratio_denominator: Tensor,
    other_arguments: Tensor,
    num_elements_per_branch: int,
    branches: Tensor,
    other_arguments_lengths: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def choose_fastest_dataset(
    input_datasets: Tensor,
    num_experiments: int,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def clip_by_global_norm(t_list: Tensor, clip_norm: Tensor, use_norm: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def clip_by_norm(t: Tensor, clip_norm: float, axes: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def clip_by_value(t: Tensor, clip_value_min: Tensor, clip_value_max: Tensor, name: Tensor = ...) -> Tensor: ...
def close_summary_writer(writer: Tensor, name: Tensor = ...) -> Tensor: ...
def collapse_repeated(labels: Tensor, seq_length: Tensor, name: str = ...) -> Tensor: ...
def collective_all_to_all_v2(
    input: Tensor,
    group_size: Tensor,
    group_key: Tensor,
    instance_key: Tensor,
    ordering_token: Tensor,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    is_stateless: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_all_to_all_v3(
    input: Tensor,
    communicator: Tensor,
    group_assignment: Tensor,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_assign_group_v2(
    group_assignment: Tensor,
    device_index: Tensor,
    base_key: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def collective_bcast_recv(
    T: Tensor,
    group_size: int,
    group_key: int,
    instance_key: int,
    shape: Tensor,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_bcast_recv_v2(
    group_size: Tensor,
    group_key: Tensor,
    instance_key: Tensor,
    shape: Tensor,
    T: Tensor,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_bcast_send(
    input: Tensor,
    group_size: int,
    group_key: int,
    instance_key: int,
    shape: Tensor,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_bcast_send_v2(
    input: Tensor,
    group_size: Tensor,
    group_key: Tensor,
    instance_key: Tensor,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_gather(
    input: Tensor,
    group_size: int,
    group_key: int,
    instance_key: int,
    shape: Tensor,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_gather_v2(
    input: Tensor,
    group_size: Tensor,
    group_key: Tensor,
    instance_key: Tensor,
    ordering_token: Tensor,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    is_stateless: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_initialize_communicator(
    group_key: Tensor,
    rank: Tensor,
    group_size: Tensor,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_permute(input: Tensor, source_target_pairs: Tensor, name: Tensor = ...) -> Tensor: ...
def collective_reduce(
    input: Tensor,
    group_size: int,
    group_key: int,
    instance_key: int,
    merge_op: str,
    final_op: str,
    subdiv_offsets: Tensor,
    wait_for: str = ...,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_reduce_scatter_v2(
    input: Tensor,
    group_size: Tensor,
    group_key: Tensor,
    instance_key: Tensor,
    ordering_token: Tensor,
    merge_op: str,
    final_op: str,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    is_stateless: bool = ...,
    max_subdivs_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_reduce_v2(
    input: Tensor,
    group_size: Tensor,
    group_key: Tensor,
    instance_key: Tensor,
    ordering_token: Tensor,
    merge_op: str,
    final_op: str,
    communication_hint: str = ...,
    timeout_seconds: int = ...,
    is_stateless: bool = ...,
    max_subdivs_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def collective_reduce_v3(
    input: Tensor,
    communicator: Tensor,
    group_assignment: Tensor,
    reduction: str,
    timeout_seconds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def combined_non_max_suppression(
    boxes: float,
    scores: Tensor,
    max_output_size_per_class: Tensor,
    max_total_size: Tensor,
    iou_threshold: float = ...,
    score_threshold: float = ...,
    pad_per_class: bool = ...,
    clip_boxes: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def complex(real: Tensor, imag: Tensor, name: Tensor = ...) -> Tensor: ...
def complex_abs(x: Tensor, Tout: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def composite_tensor_variant_from_components(components: Tensor, metadata: str, name: Tensor = ...) -> Tensor: ...
def composite_tensor_variant_to_components(
    encoded: Tensor,
    metadata: str,
    Tcomponents: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def compress_element(components: Tensor, name: Tensor = ...) -> Tensor: ...
def compute_accidental_hits(
    true_classes: Tensor,
    sampled_candidates: Tensor,
    num_true: Tensor,
    seed: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def compute_average_loss(
    per_example_loss: Tensor,
    sample_weight: Tensor = ...,
    global_batch_size: Tensor = ...,
) -> Tensor: ...
def compute_batch_size(input_dataset: Tensor, name: Tensor = ...) -> Tensor: ...
def concat(values: Tensor, axis: Tensor, name: str = ...) -> Tensor: ...
def concat_offset(concat_dim: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def concat_v2(values: Tensor, axis: Tensor, name: Tensor = ...) -> Tensor: ...
def concatenate_dataset(
    input_dataset: Tensor,
    another_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cond_for_tf_v2(pred: Tensor, true_fn: bool = ..., false_fn: bool = ..., name: Tensor = ...) -> Tensor: ...
def conditional_accumulator(
    dtype: Tensor,
    shape: Tensor,
    container: str = ...,
    shared_name: str = ...,
    reduction_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def configure_distributed_tpu(
    embedding_config: str = ...,
    tpu_embedding_config: str = ...,
    is_global_init: bool = ...,
    enable_whole_mesh_compilations: bool = ...,
    compilation_failure_closes_chips: bool = ...,
    tpu_cancellation_closes_chips: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def configure_tpu_embedding(config: str, name: Tensor = ...) -> Tensor: ...
def confusion_matrix(
    labels: Tensor,
    predictions: Tensor,
    num_classes: Tensor = ...,
    weights: Tensor = ...,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conj(x: Tensor, name: Tensor = ...) -> Tensor: ...
def conjugate_transpose(x: Tensor, perm: Tensor, name: Tensor = ...) -> Tensor: ...
def const(value: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def constant(value: Tensor, dtype: Tensor = ..., shape: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def constant_value(tensor: Tensor, partial: bool = ...) -> Tensor: ...
def consume_mutex_lock(mutex_lock: Tensor, name: Tensor = ...) -> Tensor: ...
def control_dependencies(control_inputs: Tensor) -> Tensor: ...
def control_trigger(name: Tensor = ...) -> Tensor: ...
def conv(
    input: Tensor = ...,
    filter: Tensor = ...,
    strides: Tensor = ...,
    padding: Tensor = ...,
    explicit_paddings: str = ...,
    data_format: str = ...,
    dilations: str = ...,
    batch_dims: int = ...,
    groups: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv1d_transpose(
    input: Tensor,
    filters: Tensor,
    output_shape: Tensor,
    strides: Tensor,
    padding: Tensor = ...,
    data_format: str = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv1d_v2(
    input: Tensor,
    filters: Tensor,
    stride: Tensor,
    padding: Tensor,
    data_format: str = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv2d(
    input: Tensor,
    filter: Tensor,
    strides: Tensor,
    padding: str,
    use_cudnn_on_gpu: bool = ...,
    explicit_paddings: str = ...,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv2d_backprop_filter(
    input: Tensor,
    filter_sizes: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: str,
    use_cudnn_on_gpu: bool = ...,
    explicit_paddings: str = ...,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv2d_backprop_filter_v2(
    input: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: str,
    use_cudnn_on_gpu: bool = ...,
    explicit_paddings: str = ...,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv2d_backprop_input(
    input_sizes: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: str,
    use_cudnn_on_gpu: bool = ...,
    explicit_paddings: str = ...,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv2d_backprop_input_v2(
    input: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: str,
    use_cudnn_on_gpu: bool = ...,
    explicit_paddings: str = ...,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv2d_transpose_v2(
    input: Tensor,
    filters: Tensor,
    output_shape: Tensor,
    strides: Tensor,
    padding: Tensor = ...,
    data_format: str = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv2d_v2(
    input: Tensor,
    filters: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv3d(
    input: Tensor,
    filter: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv3d_backprop_filter(
    input: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: str,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv3d_backprop_filter_v2(
    input: Tensor,
    filter_sizes: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv3d_backprop_input(
    input: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: str,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv3d_backprop_input_v2(
    input_sizes: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv3d_transpose_v2(
    input: Tensor,
    filters: Tensor,
    output_shape: Tensor,
    strides: Tensor,
    padding: Tensor = ...,
    data_format: str = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv3d_v2(
    input: Tensor,
    filters: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def conv_transpose(
    input: Tensor,
    filters: Tensor,
    output_shape: Tensor,
    strides: Tensor,
    padding: Tensor = ...,
    data_format: Tensor = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def convert_image_dtype(image: Tensor, dtype: Tensor, saturate: bool = ..., name: Tensor = ...) -> Tensor: ...
def convert_to_coo_tensor(
    indices_or_row_splits: Tensor,
    values: Tensor,
    weights: Tensor,
    sample_count: int,
    combiner: str,
    name: Tensor = ...,
) -> Tensor: ...
def convert_to_list_of_sparse_core_coo_tensors(
    indices_or_row_splits: Tensor,
    values: Tensor,
    weights: Tensor,
    sample_count: int,
    num_sc_per_chip: int,
    row_offset: int,
    col_offset: int,
    col_shift: int,
    num_sc_shards: int,
    stacked_table_sample_count: int,
    combiner: str,
    name: Tensor = ...,
) -> Tensor: ...
def convert_to_sparse_core_csr_wrapped_coo_tensor(
    sorted_row_ids_list: Tensor,
    sorted_col_ids_list: Tensor,
    sorted_gains_list: Tensor,
    id_counts_list: Tensor,
    splits: Tensor,
    sample_count_per_sc: int,
    num_replica: int,
    max_minibatches_per_sc: int,
    max_ids_per_chip_per_sample: int,
    table_vocab_size: int,
    feature_width: int,
    table_name: str,
    allow_id_dropping: bool,
    name: Tensor = ...,
) -> Tensor: ...
def convert_to_tensor_v2_with_dispatch(
    value: Tensor,
    dtype: Tensor = ...,
    dtype_hint: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def convolution_v2(
    input: Tensor,
    filters: Tensor,
    strides: Tensor = ...,
    padding: str = ...,
    data_format: Tensor = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def copy(input: Tensor, tensor_name: str = ..., debug_ops_spec: str = ..., name: Tensor = ...) -> Tensor: ...
def copy_host(input: Tensor, tensor_name: str = ..., debug_ops_spec: str = ..., name: Tensor = ...) -> Tensor: ...
def cos(x: Tensor, name: Tensor = ...) -> Tensor: ...
def cosh(x: Tensor, name: Tensor = ...) -> Tensor: ...
def count_nonzero_v2(
    input: Tensor,
    axis: Tensor = ...,
    keepdims: bool = ...,
    dtype: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def count_up_to(ref: Tensor, limit: int, name: Tensor = ...) -> Tensor: ...
def create_summary_db_writer(
    writer: Tensor,
    db_uri: Tensor,
    experiment_name: Tensor,
    run_name: Tensor,
    user_name: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def create_summary_file_writer(
    writer: Tensor,
    logdir: Tensor,
    max_queue: Tensor,
    flush_millis: Tensor,
    filename_suffix: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def crelu_v2(features: Tensor, axis: int = ..., name: Tensor = ...) -> Tensor: ...
def crop_and_resize(
    image: Tensor,
    boxes: Tensor,
    box_ind: Tensor,
    crop_size: Tensor,
    method: str = ...,
    extrapolation_value: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def crop_and_resize_grad_boxes(
    grads: Tensor,
    image: Tensor,
    boxes: Tensor,
    box_ind: Tensor,
    method: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def crop_and_resize_grad_image(
    grads: Tensor,
    boxes: Tensor,
    box_ind: Tensor,
    image_size: Tensor,
    T: Tensor,
    method: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def crop_and_resize_v2(
    image: Tensor,
    boxes: Tensor,
    box_indices: Tensor,
    crop_size: Tensor,
    method: str = ...,
    extrapolation_value: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def crop_to_bounding_box(
    image: Tensor,
    offset_height: Tensor,
    offset_width: Tensor,
    target_height: Tensor,
    target_width: Tensor,
) -> Tensor: ...
def cross(a: Tensor, b: Tensor, name: Tensor = ...) -> Tensor: ...
def cross_replica_sum(input: Tensor, group_assignment: Tensor, name: Tensor = ...) -> Tensor: ...
def csr_sparse_matrix_components(
    csr_sparse_matrix: Tensor,
    index: Tensor,
    type: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def csr_sparse_matrix_to_dense(sparse_input: Tensor, type: Tensor, name: Tensor = ...) -> Tensor: ...
def csr_sparse_matrix_to_sparse_tensor(sparse_matrix: Tensor, type: Tensor, name: Tensor = ...) -> Tensor: ...
def csv_dataset(
    filenames: Tensor,
    compression_type: Tensor,
    buffer_size: Tensor,
    header: Tensor,
    field_delim: Tensor,
    use_quote_delim: Tensor,
    na_value: Tensor,
    select_cols: Tensor,
    record_defaults: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def csv_dataset_v2(
    filenames: Tensor,
    compression_type: Tensor,
    buffer_size: Tensor,
    header: Tensor,
    field_delim: Tensor,
    use_quote_delim: Tensor,
    na_value: Tensor,
    select_cols: Tensor,
    record_defaults: Tensor,
    exclude_cols: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def ctc_beam_search_decoder(
    inputs: Tensor,
    sequence_length: Tensor,
    beam_width: int,
    top_paths: int,
    merge_repeated: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ctc_beam_search_decoder_v2(
    inputs: Tensor,
    sequence_length: Tensor,
    beam_width: int = ...,
    top_paths: int = ...,
) -> Tensor: ...
def ctc_greedy_decoder(
    inputs: Tensor,
    sequence_length: Tensor,
    merge_repeated: bool = ...,
    blank_index: Tensor = ...,
) -> Tensor: ...
def ctc_loss(
    inputs: Tensor,
    labels_indices: Tensor,
    labels_values: Tensor,
    sequence_length: Tensor,
    preprocess_collapse_repeated: bool = ...,
    ctc_merge_repeated: bool = ...,
    ignore_longer_outputs_than_inputs: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ctc_loss_v2(
    inputs: Tensor,
    labels_indices: Tensor,
    labels_values: Tensor,
    sequence_length: Tensor,
    preprocess_collapse_repeated: bool = ...,
    ctc_merge_repeated: bool = ...,
    ignore_longer_outputs_than_inputs: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ctc_loss_v3(
    labels: Tensor,
    logits: Tensor,
    label_length: Tensor,
    logit_length: Tensor,
    logits_time_major: bool = ...,
    unique: Tensor = ...,
    blank_index: Tensor = ...,
    name: str = ...,
) -> Tensor: ...
def ctc_unique_labels(labels: Tensor, name: str = ...) -> Tensor: ...
def cudnn_rnn(
    input: Tensor,
    input_h: Tensor,
    input_c: Tensor,
    params: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    is_training: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnn_backprop(
    input: Tensor,
    input_h: Tensor,
    input_c: Tensor,
    params: Tensor,
    output: Tensor,
    output_h: Tensor,
    output_c: Tensor,
    output_backprop: Tensor,
    output_h_backprop: Tensor,
    output_c_backprop: Tensor,
    reserve_space: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnn_backprop_v2(
    input: Tensor,
    input_h: Tensor,
    input_c: Tensor,
    params: Tensor,
    output: Tensor,
    output_h: Tensor,
    output_c: Tensor,
    output_backprop: Tensor,
    output_h_backprop: Tensor,
    output_c_backprop: Tensor,
    reserve_space: Tensor,
    host_reserved: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnn_backprop_v3(
    input: Tensor,
    input_h: Tensor,
    input_c: Tensor,
    params: Tensor,
    sequence_lengths: Tensor,
    output: Tensor,
    output_h: Tensor,
    output_c: Tensor,
    output_backprop: Tensor,
    output_h_backprop: Tensor,
    output_c_backprop: Tensor,
    reserve_space: Tensor,
    host_reserved: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    num_proj: int = ...,
    time_major: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnn_canonical_to_params(
    num_layers: Tensor,
    num_units: Tensor,
    input_size: Tensor,
    weights: Tensor,
    biases: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnn_canonical_to_params_v2(
    num_layers: Tensor,
    num_units: Tensor,
    input_size: Tensor,
    weights: Tensor,
    biases: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    num_proj: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnn_params_size(
    num_layers: Tensor,
    num_units: Tensor,
    input_size: Tensor,
    T: Tensor,
    S: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    num_proj: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnn_params_to_canonical(
    num_layers: Tensor,
    num_units: Tensor,
    input_size: Tensor,
    params: Tensor,
    num_params: int,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnn_params_to_canonical_v2(
    num_layers: Tensor,
    num_units: Tensor,
    input_size: Tensor,
    params: Tensor,
    num_params_weights: int,
    num_params_biases: int,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    num_proj: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnnv2(
    input: Tensor,
    input_h: Tensor,
    input_c: Tensor,
    params: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    is_training: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cudnn_rnnv3(
    input: Tensor,
    input_h: Tensor,
    input_c: Tensor,
    params: Tensor,
    sequence_lengths: Tensor,
    rnn_mode: str = ...,
    input_mode: str = ...,
    direction: str = ...,
    dropout: int = ...,
    seed: int = ...,
    seed2: int = ...,
    num_proj: int = ...,
    is_training: bool = ...,
    time_major: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def cumprod(x: Tensor, axis: str = ..., exclusive: bool = ..., reverse: bool = ..., name: Tensor = ...) -> Tensor: ...
def cumsum(x: Tensor, axis: str = ..., exclusive: bool = ..., reverse: bool = ..., name: Tensor = ...) -> Tensor: ...
def cumulative_logsumexp(
    x: Tensor,
    axis: str = ...,
    exclusive: bool = ...,
    reverse: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def custom_gradient(f: Tensor = ...) -> Tensor: ...
def data_format_dim_map(x: Tensor, src_format: str = ..., dst_format: str = ..., name: Tensor = ...) -> Tensor: ...
def data_format_vec_permute(x: Tensor, src_format: str = ..., dst_format: str = ..., name: Tensor = ...) -> Tensor: ...
def data_service_dataset(
    dataset_id: Tensor,
    processing_mode: Tensor,
    address: Tensor,
    protocol: Tensor,
    job_name: Tensor,
    max_outstanding_requests: Tensor,
    iteration_counter: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    task_refresh_interval_hint_ms: float = ...,
    data_transfer_protocol: str = ...,
    target_workers: str = ...,
    cross_trainer_cache_options: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def data_service_dataset_v2(
    dataset_id: Tensor,
    processing_mode: Tensor,
    address: Tensor,
    protocol: Tensor,
    job_name: Tensor,
    consumer_index: Tensor,
    num_consumers: Tensor,
    max_outstanding_requests: Tensor,
    iteration_counter: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    task_refresh_interval_hint_ms: float = ...,
    data_transfer_protocol: str = ...,
    target_workers: str = ...,
    cross_trainer_cache_options: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def data_service_dataset_v3(
    dataset_id: Tensor,
    processing_mode: Tensor,
    address: Tensor,
    protocol: Tensor,
    job_name: Tensor,
    consumer_index: Tensor,
    num_consumers: Tensor,
    max_outstanding_requests: Tensor,
    iteration_counter: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    uncompress_fn: Tensor,
    task_refresh_interval_hint_ms: float = ...,
    data_transfer_protocol: str = ...,
    target_workers: str = ...,
    uncompress: bool = ...,
    cross_trainer_cache_options: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def data_service_dataset_v4(
    dataset_id: Tensor,
    processing_mode: Tensor,
    address: Tensor,
    protocol: Tensor,
    job_name: Tensor,
    consumer_index: Tensor,
    num_consumers: Tensor,
    max_outstanding_requests: Tensor,
    iteration_counter: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    uncompress_fn: Tensor,
    task_refresh_interval_hint_ms: float = ...,
    data_transfer_protocol: str = ...,
    target_workers: str = ...,
    uncompress: bool = ...,
    cross_trainer_cache_options: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dataset_cardinality(input_dataset: Tensor, cardinality_options: str = ..., name: Tensor = ...) -> Tensor: ...
def dataset_fingerprint(input_dataset: Tensor, name: Tensor = ...) -> Tensor: ...
def dataset_from_graph(graph_def: Tensor, name: Tensor = ...) -> Tensor: ...
def dataset_to_graph(
    input_dataset: Tensor,
    stateful_whitelist: str = ...,
    allow_stateful: bool = ...,
    strip_device_assignment: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dataset_to_graph_v2(
    input_dataset: Tensor,
    external_state_policy: int = ...,
    strip_device_assignment: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dataset_to_single_element(
    dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dataset_to_tf_record(
    input_dataset: Tensor,
    filename: Tensor,
    compression_type: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def dawsn(x: Tensor, name: Tensor = ...) -> Tensor: ...
def debug_gradient_identity(input: Tensor, name: Tensor = ...) -> Tensor: ...
def debug_gradient_ref_identity(input: Tensor, name: Tensor = ...) -> Tensor: ...
def debug_identity(
    input: Tensor,
    device_name: str = ...,
    tensor_name: str = ...,
    debug_urls: str = ...,
    gated_grpc: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def debug_identity_v2(
    input: Tensor,
    tfdbg_context_id: str = ...,
    op_name: str = ...,
    output_slot: float = ...,
    tensor_debug_mode: float = ...,
    debug_urls: str = ...,
    circular_buffer_size: int = ...,
    tfdbg_run_id: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def debug_identity_v3(
    input: Tensor,
    device_name: str = ...,
    tensor_name: str = ...,
    io_of_node: str = ...,
    is_input: bool = ...,
    io_index: float = ...,
    debug_urls: str = ...,
    gated_grpc: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def debug_nan_count(
    input: Tensor,
    device_name: str = ...,
    tensor_name: str = ...,
    debug_urls: str = ...,
    gated_grpc: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def debug_numeric_summary(
    input: Tensor,
    device_name: str = ...,
    tensor_name: str = ...,
    debug_urls: str = ...,
    lower_bound: float = ...,
    upper_bound: float = ...,
    mute_if_healthy: bool = ...,
    gated_grpc: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def debug_numeric_summary_v2(
    input: Tensor,
    output_dtype: Tensor = ...,
    tensor_debug_mode: float = ...,
    name: Tensor = ...,
    tensor_id: int = ...,
) -> Tensor: ...
def decode_and_crop_jpeg(
    contents: Tensor,
    crop_window: Tensor,
    channels: int = ...,
    ratio: int = ...,
    fancy_upscaling: bool = ...,
    try_recover_truncated: bool = ...,
    acceptable_fraction: int = ...,
    dct_method: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def decode_base64(input: Tensor, name: Tensor = ...) -> Tensor: ...
def decode_bmp(contents: Tensor, channels: int = ..., name: Tensor = ...) -> Tensor: ...
def decode_compressed(bytes: Tensor, compression_type: str = ..., name: Tensor = ...) -> Tensor: ...
def decode_csv(
    records: Tensor,
    record_defaults: Tensor,
    field_delim: str = ...,
    use_quote_delim: bool = ...,
    na_value: str = ...,
    select_cols: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def decode_gif(contents: Tensor, name: Tensor = ...) -> Tensor: ...
def decode_image(
    contents: Tensor,
    channels: int = ...,
    dtype: Tensor = ...,
    name: Tensor = ...,
    expand_animations: bool = ...,
) -> Tensor: ...
def decode_jpeg(
    contents: Tensor,
    channels: int = ...,
    ratio: int = ...,
    fancy_upscaling: bool = ...,
    try_recover_truncated: bool = ...,
    acceptable_fraction: int = ...,
    dct_method: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def decode_json_example(json_examples: Tensor, name: Tensor = ...) -> Tensor: ...
def decode_jxl(contents: Tensor, channels: int = ..., dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def decode_padded_raw(
    input_bytes: Tensor,
    fixed_length: Tensor,
    out_type: Tensor,
    little_endian: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def decode_png(contents: Tensor, channels: int = ..., dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def decode_proto_v2(
    bytes: Tensor,
    message_type: str,
    field_names: Tensor,
    output_types: Tensor,
    descriptor_source: str = ...,
    message_format: str = ...,
    sanitize: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def decode_raw(bytes: Tensor, out_type: Tensor, little_endian: bool = ..., name: Tensor = ...) -> Tensor: ...
def decode_wav(
    contents: Tensor,
    desired_channels: float = ...,
    desired_samples: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def decode_web_p(contents: Tensor, channels: int = ..., dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def deep_copy(x: Tensor, name: Tensor = ...) -> Tensor: ...
def delete_iterator(handle: Tensor, deleter: Tensor, name: Tensor = ...) -> Tensor: ...
def delete_memory_cache(handle: Tensor, deleter: Tensor, name: Tensor = ...) -> Tensor: ...
def delete_multi_device_iterator(
    multi_device_iterator: Tensor,
    iterators: Tensor,
    deleter: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def delete_random_seed_generator(handle: Tensor, deleter: Tensor, name: Tensor = ...) -> Tensor: ...
def delete_seed_generator(handle: Tensor, deleter: Tensor, name: Tensor = ...) -> Tensor: ...
def delete_session_tensor(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def dense_bincount(
    input: Tensor,
    size: Tensor,
    weights: Tensor,
    binary_output: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dense_count_sparse_output(
    values: Tensor,
    weights: Tensor,
    binary_output: int,
    minlength: float = ...,
    maxlength: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dense_to_csr_sparse_matrix(dense_input: Tensor, indices: Tensor, name: Tensor = ...) -> Tensor: ...
def dense_to_dense_set_operation(
    set1: Tensor,
    set2: Tensor,
    set_operation: str,
    validate_indices: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dense_to_sparse_batch_dataset(
    input_dataset: Tensor,
    batch_size: Tensor,
    row_shape: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def dense_to_sparse_set_operation(
    set1: Tensor,
    set2_indices: Tensor,
    set2_values: Tensor,
    set2_shape: Tensor,
    set_operation: str,
    validate_indices: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def depth_to_space(input: Tensor, block_size: int, data_format: str = ..., name: Tensor = ...) -> Tensor: ...
def depth_to_space_v2(input: Tensor, block_size: Tensor, data_format: str = ..., name: Tensor = ...) -> Tensor: ...
def depthwise_conv2d_native(
    input: Tensor,
    filter: Tensor,
    strides: Tensor,
    padding: str,
    explicit_paddings: str = ...,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def depthwise_conv2d_native_backprop_filter(
    input: Tensor,
    filter_sizes: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def depthwise_conv2d_native_backprop_input(
    input_sizes: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def depthwise_conv2d_v2(
    input: Tensor,
    filter: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: Tensor = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dequantize(
    input: Tensor,
    min_range: Tensor,
    max_range: Tensor,
    mode: str = ...,
    narrow_range: bool = ...,
    axis: float = ...,
    dtype: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def deserialize_iterator(resource_handle: Tensor, serialized: Tensor, name: Tensor = ...) -> Tensor: ...
def deserialize_many_sparse(serialized_sparse: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def deserialize_sparse(serialized_sparse: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def destroy_resource_op(resource: Tensor, ignore_lookup_error: bool = ..., name: Tensor = ...) -> Tensor: ...
def destroy_temporary_variable(ref: Tensor, var_name: str, name: Tensor = ...) -> Tensor: ...
def device_index(device_names: Tensor, name: Tensor = ...) -> Tensor: ...
def device_v2(device_name: Tensor) -> Tensor: ...
def diag(diagonal: Tensor, name: Tensor = ...) -> Tensor: ...
def diag_part(input: Tensor, name: Tensor = ...) -> Tensor: ...
def digamma(x: Tensor, name: Tensor = ...) -> Tensor: ...
def dilation2d(
    input: Tensor,
    filter: Tensor,
    strides: Tensor,
    rates: Tensor,
    padding: str,
    name: Tensor = ...,
) -> Tensor: ...
def dilation2d_backprop_filter(
    input: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    rates: Tensor,
    padding: str,
    name: Tensor = ...,
) -> Tensor: ...
def dilation2d_backprop_input(
    input: Tensor,
    filter: Tensor,
    out_backprop: Tensor,
    strides: Tensor,
    rates: Tensor,
    padding: str,
    name: Tensor = ...,
) -> Tensor: ...
def dilation2d_v2(
    input: Tensor,
    filters: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: Tensor,
    dilations: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def directed_interleave_dataset(
    selector_input_dataset: Tensor,
    data_input_datasets: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    stop_on_empty_dataset: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def disable_copy_on_read(resource: Tensor, name: Tensor = ...) -> Tensor: ...
def distributed_save(
    dataset: Tensor,
    directory: Tensor,
    address: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def div(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def div_no_nan(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def divide(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def draw_bounding_boxes(images: Tensor, boxes: Tensor, name: Tensor = ...) -> Tensor: ...
def draw_bounding_boxes_v2(images: Tensor, boxes: Tensor, colors: Tensor, name: Tensor = ...) -> Tensor: ...
def dropout_v2(x: float, rate: Tensor, noise_shape: int = ..., seed: int = ..., name: Tensor = ...) -> Tensor: ...
def dummy_iteration_counter(name: Tensor = ...) -> Tensor: ...
def dummy_memory_cache(name: Tensor = ...) -> Tensor: ...
def dummy_seed_generator(name: Tensor = ...) -> Tensor: ...
def dynamic_enqueue_tpu_embedding_arbitrary_tensor_batch(
    sample_indices_or_row_splits: Tensor,
    mode_override: Tensor,
    aggregation_weights: Tensor,
    device_ordinal: Tensor,
    embedding_indices: Tensor,
    combiners: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dynamic_enqueue_tpu_embedding_ragged_tensor_batch(
    sample_splits: Tensor,
    embedding_indices: Tensor,
    aggregation_weights: Tensor,
    mode_override: Tensor,
    device_ordinal: Tensor,
    table_ids: Tensor,
    combiners: str = ...,
    max_sequence_lengths: str = ...,
    num_features: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def dynamic_partition(data: Tensor, partitions: Tensor, num_partitions: int, name: Tensor = ...) -> Tensor: ...
def dynamic_stitch(indices: Tensor, data: Tensor, name: Tensor = ...) -> Tensor: ...
def eager_py_func(func: Tensor = ..., inp: Tensor = ..., Tout: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def edit_distance(hypothesis: Tensor, truth: Tensor, normalize: bool = ..., name: str = ...) -> Tensor: ...
def eig(tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def eigh_tridiagonal(
    alpha: Tensor,
    beta: Tensor,
    eigvals_only: bool = ...,
    select: Tensor = ...,
    select_range: Tensor = ...,
    tol: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def eigvals(tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def einsum(equation: Tensor, *inputs: Tensor, **kwargs: Tensor) -> Tensor: ...
def elu_grad(gradients: Tensor, outputs: Tensor, name: Tensor = ...) -> Tensor: ...
def embedding_lookup_sparse_v2(
    params: Tensor,
    sp_ids: int,
    sparse_weights: float,
    sp_weights: Tensor,
    combiner: str = ...,
    max_norm: Tensor = ...,
    name: Tensor = ...,
    allow_fast_lookup: bool = ...,
) -> Tensor: ...
def embedding_lookup_v2(params: Tensor, ids: Tensor, max_norm: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def empty(shape: Tensor, dtype: Tensor, init: bool = ..., name: Tensor = ...) -> Tensor: ...
def empty_tensor_list(
    element_shape: Tensor,
    max_num_elements: Tensor,
    element_dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def empty_tensor_map(name: Tensor = ...) -> Tensor: ...
def encode_base64(input: Tensor, pad: bool = ..., name: Tensor = ...) -> Tensor: ...
def encode_jpeg(
    image: Tensor,
    format: str = ...,
    quality: int = ...,
    progressive: bool = ...,
    optimize_size: bool = ...,
    chroma_downsampling: bool = ...,
    density_unit: str = ...,
    x_density: int = ...,
    y_density: int = ...,
    xmp_metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def encode_jpeg_variable_quality(images: Tensor, quality: Tensor, name: Tensor = ...) -> Tensor: ...
def encode_png(image: Tensor, compression: float = ..., name: Tensor = ...) -> Tensor: ...
def encode_proto(
    sizes: Tensor,
    values: Tensor,
    field_names: Tensor,
    message_type: str,
    descriptor_source: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def encode_wav(audio: Tensor, sample_rate: Tensor, name: Tensor = ...) -> Tensor: ...
def enqueue_tpu_embedding_arbitrary_tensor_batch(
    sample_indices_or_row_splits: Tensor,
    mode_override: Tensor,
    aggregation_weights: Tensor,
    embedding_indices: Tensor,
    combiners: Tensor = ...,
    device_ordinal: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def enqueue_tpu_embedding_integer_batch(
    batch: Tensor,
    mode_override: Tensor,
    device_ordinal: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def enqueue_tpu_embedding_ragged_tensor_batch(
    sample_splits: Tensor,
    embedding_indices: Tensor,
    aggregation_weights: Tensor,
    mode_override: Tensor,
    table_ids: Tensor,
    device_ordinal: int = ...,
    combiners: str = ...,
    max_sequence_lengths: str = ...,
    num_features: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def enqueue_tpu_embedding_sparse_batch(
    sample_indices: Tensor,
    embedding_indices: Tensor,
    aggregation_weights: Tensor,
    mode_override: Tensor,
    device_ordinal: int = ...,
    combiners: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def enqueue_tpu_embedding_sparse_tensor_batch(
    sample_indices: Tensor,
    embedding_indices: Tensor,
    aggregation_weights: Tensor,
    mode_override: Tensor,
    table_ids: Tensor,
    device_ordinal: int = ...,
    combiners: str = ...,
    max_sequence_lengths: str = ...,
    num_features: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ensure_shape(x: Tensor, shape: Tensor, name: str = ...) -> Tensor: ...
def enter(
    data: Tensor,
    frame_name: str,
    is_constant: bool = ...,
    parallel_iterations: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def equal(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def erf(x: Tensor, name: Tensor = ...) -> Tensor: ...
def erfc(x: Tensor, name: Tensor = ...) -> Tensor: ...
def erfcinv(x: Tensor, name: Tensor = ...) -> Tensor: ...
def erfinv(x: Tensor, name: Tensor = ...) -> Tensor: ...
def erosion2d_v2(
    value: Tensor,
    filters: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: Tensor,
    dilations: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def euclidean_norm(input: Tensor, axis: Tensor, keep_dims: bool = ..., name: Tensor = ...) -> Tensor: ...
def executing_eagerly(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def exp(x: Tensor, name: Tensor = ...) -> Tensor: ...
def expand_dims(input: Tensor, axis: Tensor, name: Tensor = ...) -> Tensor: ...
def expand_dims_v2(input: Tensor, axis: Tensor, name: Tensor = ...) -> Tensor: ...
def experimental_assert_next_dataset(
    input_dataset: Tensor,
    transformations: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_auto_shard_dataset(
    input_dataset: Tensor,
    num_workers: Tensor,
    index: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    auto_shard_policy: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_bytes_produced_stats_dataset(
    input_dataset: Tensor,
    tag: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_choose_fastest_dataset(
    input_datasets: Tensor,
    num_experiments: int,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_csv_dataset(
    filenames: Tensor,
    compression_type: Tensor,
    buffer_size: Tensor,
    header: Tensor,
    field_delim: Tensor,
    use_quote_delim: Tensor,
    na_value: Tensor,
    select_cols: Tensor,
    record_defaults: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_dataset_cardinality(input_dataset: Tensor, name: Tensor = ...) -> Tensor: ...
def experimental_dataset_to_tf_record(
    input_dataset: Tensor,
    filename: Tensor,
    compression_type: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_dense_to_sparse_batch_dataset(
    input_dataset: Tensor,
    batch_size: Tensor,
    row_shape: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_directed_interleave_dataset(
    selector_input_dataset: Tensor,
    data_input_datasets: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_group_by_reducer_dataset(
    input_dataset: Tensor,
    key_func_other_arguments: Tensor,
    init_func_other_arguments: Tensor,
    reduce_func_other_arguments: Tensor,
    finalize_func_other_arguments: Tensor,
    key_func: Tensor,
    init_func: Tensor,
    reduce_func: Tensor,
    finalize_func: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_group_by_window_dataset(
    input_dataset: Tensor,
    key_func_other_arguments: Tensor,
    reduce_func_other_arguments: Tensor,
    window_size_func_other_arguments: Tensor,
    key_func: Tensor,
    reduce_func: Tensor,
    window_size_func: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_ignore_errors_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    log_warning: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_iterator_get_device(resource: Tensor, name: Tensor = ...) -> Tensor: ...
def experimental_latency_stats_dataset(
    input_dataset: Tensor,
    tag: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_lmdb_dataset(
    filenames: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_map_and_batch_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    batch_size: Tensor,
    num_parallel_calls: Tensor,
    drop_remainder: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    preserve_cardinality: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_map_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    use_inter_op_parallelism: bool = ...,
    preserve_cardinality: bool = ...,
    force_synchronous: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_matching_files_dataset(patterns: Tensor, name: Tensor = ...) -> Tensor: ...
def experimental_max_intra_op_parallelism_dataset(
    input_dataset: Tensor,
    max_intra_op_parallelism: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_non_serializable_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_parallel_interleave_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    cycle_length: Tensor,
    block_length: Tensor,
    sloppy: Tensor,
    buffer_output_elements: Tensor,
    prefetch_input_elements: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_parse_example_dataset(
    input_dataset: Tensor,
    num_parallel_calls: Tensor,
    dense_defaults: Tensor,
    sparse_keys: Tensor,
    dense_keys: Tensor,
    sparse_types: Tensor,
    dense_shapes: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    sloppy: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_private_thread_pool_dataset(
    input_dataset: Tensor,
    num_threads: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_random_dataset(
    seed: Tensor,
    seed2: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_rebatch_dataset(
    input_dataset: Tensor,
    num_replicas: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    use_fallback: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_scan_dataset(
    input_dataset: Tensor,
    initial_state: Tensor,
    other_arguments: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    preserve_cardinality: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_set_stats_aggregator_dataset(
    input_dataset: Tensor,
    stats_aggregator: Tensor,
    tag: Tensor,
    counter_prefix: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_sleep_dataset(
    input_dataset: Tensor,
    sleep_microseconds: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_sliding_window_dataset(
    input_dataset: Tensor,
    window_size: Tensor,
    window_shift: Tensor,
    window_stride: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_sql_dataset(
    driver_name: Tensor,
    data_source_name: Tensor,
    query: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_stats_aggregator_handle(
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_stats_aggregator_summary(iterator: Tensor, name: Tensor = ...) -> Tensor: ...
def experimental_take_while_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    predicate: bool,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_thread_pool_dataset(
    input_dataset: Tensor,
    thread_pool: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_thread_pool_handle(
    num_threads: int,
    display_name: str,
    max_intra_op_parallelism: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_unbatch_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def experimental_unique_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def expint(x: Tensor, name: Tensor = ...) -> Tensor: ...
def expm1(x: Tensor, name: Tensor = ...) -> Tensor: ...
def extract_glimpse(
    input: Tensor,
    size: Tensor,
    offsets: Tensor,
    centered: bool = ...,
    normalized: bool = ...,
    uniform_noise: bool = ...,
    noise: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def extract_glimpse_v2(
    input: Tensor,
    size: Tensor,
    offsets: Tensor,
    centered: bool = ...,
    normalized: bool = ...,
    noise: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def extract_image_patches(
    images: Tensor,
    ksizes: Tensor,
    strides: Tensor,
    rates: Tensor,
    padding: str,
    name: Tensor = ...,
) -> Tensor: ...
def extract_image_patches_v2(
    images: Tensor,
    sizes: Tensor,
    strides: Tensor,
    rates: Tensor,
    padding: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def extract_jpeg_shape(contents: Tensor, output_type: int = ..., name: Tensor = ...) -> Tensor: ...
def extract_volume_patches(
    input: Tensor,
    ksizes: Tensor,
    strides: Tensor,
    padding: str,
    name: Tensor = ...,
) -> Tensor: ...
def eye(
    num_rows: Tensor,
    num_columns: Tensor = ...,
    batch_shape: Tensor = ...,
    dtype: Tensor = ...,
    name: str = ...,
) -> Tensor: ...
def fact(name: Tensor = ...) -> Tensor: ...
def fake_param(dtype: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def fake_quant_with_min_max_args(
    inputs: Tensor,
    min: float = ...,
    max: int = ...,
    num_bits: int = ...,
    narrow_range: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fake_quant_with_min_max_args_gradient(
    gradients: Tensor,
    inputs: Tensor,
    min: float = ...,
    max: int = ...,
    num_bits: int = ...,
    narrow_range: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fake_quant_with_min_max_vars(
    inputs: Tensor,
    min: Tensor,
    max: Tensor,
    num_bits: int = ...,
    narrow_range: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fake_quant_with_min_max_vars_gradient(
    gradients: Tensor,
    inputs: Tensor,
    min: Tensor,
    max: Tensor,
    num_bits: int = ...,
    narrow_range: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fake_quant_with_min_max_vars_per_channel(
    inputs: Tensor,
    min: Tensor,
    max: Tensor,
    num_bits: int = ...,
    narrow_range: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fake_quant_with_min_max_vars_per_channel_gradient(
    gradients: Tensor,
    inputs: Tensor,
    min: Tensor,
    max: Tensor,
    num_bits: int = ...,
    narrow_range: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fake_queue(resource: Tensor, name: Tensor = ...) -> Tensor: ...
def fft(input: Tensor, name: Tensor = ...) -> Tensor: ...
def fft2d(input: Tensor, name: Tensor = ...) -> Tensor: ...
def fft3d(input: Tensor, name: Tensor = ...) -> Tensor: ...
def fftnd(input: Tensor, fft_length: Tensor, axes: Tensor, name: Tensor = ...) -> Tensor: ...
def fifo_queue(
    component_types: Tensor,
    shapes: str = ...,
    capacity: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fifo_queue_v2(
    component_types: Tensor,
    shapes: str = ...,
    capacity: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def file_system_set_configuration(scheme: Tensor, key: Tensor, value: Tensor, name: Tensor = ...) -> Tensor: ...
def fill(dims: Tensor, value: Tensor, name: Tensor = ..., layout: Tensor = ...) -> Tensor: ...
def filter_by_last_component_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def filter_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    predicate: bool,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def finalize_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    has_captured_ref: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fingerprint(data: Tensor, method: str = ..., name: Tensor = ...) -> Tensor: ...
def fixed_length_record_dataset(
    filenames: Tensor,
    header_bytes: Tensor,
    record_bytes: Tensor,
    footer_bytes: Tensor,
    buffer_size: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fixed_length_record_dataset_v2(
    filenames: Tensor,
    header_bytes: Tensor,
    record_bytes: Tensor,
    footer_bytes: Tensor,
    buffer_size: Tensor,
    compression_type: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fixed_length_record_reader(
    record_bytes: int,
    header_bytes: int = ...,
    footer_bytes: int = ...,
    hop_bytes: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fixed_length_record_reader_v2(
    record_bytes: int,
    header_bytes: int = ...,
    footer_bytes: int = ...,
    hop_bytes: int = ...,
    container: str = ...,
    shared_name: str = ...,
    encoding: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fixed_unigram_candidate_sampler(
    true_classes: Tensor,
    num_true: Tensor,
    num_sampled: Tensor,
    unique: bool,
    range_max: Tensor,
    vocab_file: str = ...,
    distortion: float = ...,
    num_reserved_ids: Tensor = ...,
    num_shards: int = ...,
    shard: int = ...,
    unigrams: Tensor = ...,
    seed: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def flat_map_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def flip_left_right(image: Tensor) -> Tensor: ...
def flip_up_down(image: Tensor) -> Tensor: ...
def floor(x: Tensor, name: Tensor = ...) -> Tensor: ...
def floor_div(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def floor_mod(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def floordiv(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def flush_summary_writer(writer: Tensor, name: Tensor = ...) -> Tensor: ...
def foldl_v2(
    fn: Tensor,
    elems: Tensor,
    initializer: Tensor = ...,
    parallel_iterations: int = ...,
    back_prop: bool = ...,
    swap_memory: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def foldr_v2(
    fn: Tensor,
    elems: Tensor,
    initializer: Tensor = ...,
    parallel_iterations: int = ...,
    back_prop: bool = ...,
    swap_memory: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fractional_avg_pool(
    value: Tensor,
    pooling_ratio: Tensor,
    pseudo_random: bool = ...,
    overlapping: bool = ...,
    seed2: int = ...,
    name: Tensor = ...,
    deterministic: bool = ...,
    seed: int = ...,
) -> Tensor: ...
def fractional_avg_pool_grad(
    orig_input_tensor_shape: Tensor,
    out_backprop: Tensor,
    row_pooling_sequence: Tensor,
    col_pooling_sequence: Tensor,
    overlapping: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fractional_avg_pool_v2(
    value: Tensor,
    pooling_ratio: Tensor,
    pseudo_random: bool = ...,
    overlapping: bool = ...,
    seed: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fractional_max_pool(
    value: Tensor,
    pooling_ratio: Tensor,
    pseudo_random: bool = ...,
    overlapping: bool = ...,
    seed2: int = ...,
    name: Tensor = ...,
    deterministic: bool = ...,
    seed: int = ...,
) -> Tensor: ...
def fractional_max_pool_grad(
    orig_input: Tensor,
    orig_output: Tensor,
    out_backprop: Tensor,
    row_pooling_sequence: Tensor,
    col_pooling_sequence: Tensor,
    overlapping: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fractional_max_pool_v2(
    value: Tensor,
    pooling_ratio: Tensor,
    pseudo_random: bool = ...,
    overlapping: bool = ...,
    seed: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fresnel_cos(x: Tensor, name: Tensor = ...) -> Tensor: ...
def fresnel_sin(x: Tensor, name: Tensor = ...) -> Tensor: ...
def function(
    func: Tensor = ...,
    input_signature: Tensor = ...,
    autograph: bool = ...,
    jit_compile: str = ...,
    reduce_retracing: bool = ...,
    experimental_implements: Tensor = ...,
    experimental_autograph_options: Tensor = ...,
    experimental_attributes: Tensor = ...,
    experimental_relax_shapes: Tensor = ...,
    experimental_compile: Tensor = ...,
    experimental_follow_type_hints: Tensor = ...,
) -> Tensor: ...
def fused_batch_norm_grad(
    y_backprop: Tensor,
    x: Tensor,
    scale: Tensor,
    reserve_space_1: Tensor,
    reserve_space_2: Tensor,
    epsilon: float = ...,
    data_format: str = ...,
    is_training: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fused_batch_norm_grad_v2(
    y_backprop: Tensor,
    x: Tensor,
    scale: Tensor,
    reserve_space_1: Tensor,
    reserve_space_2: Tensor,
    epsilon: float = ...,
    data_format: str = ...,
    is_training: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fused_batch_norm_grad_v3(
    y_backprop: Tensor,
    x: Tensor,
    scale: Tensor,
    reserve_space_1: Tensor,
    reserve_space_2: Tensor,
    reserve_space_3: Tensor,
    epsilon: float = ...,
    data_format: str = ...,
    is_training: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fused_batch_norm_v2(
    x: Tensor,
    scale: Tensor,
    offset: Tensor,
    mean: Tensor,
    variance: Tensor,
    epsilon: float = ...,
    exponential_avg_factor: int = ...,
    data_format: str = ...,
    is_training: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fused_batch_norm_v3(
    x: Tensor,
    scale: Tensor,
    offset: Tensor,
    mean: Tensor,
    variance: Tensor,
    epsilon: float = ...,
    exponential_avg_factor: int = ...,
    data_format: str = ...,
    is_training: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def fused_pad_conv2d(
    input: Tensor,
    paddings: Tensor,
    filter: Tensor,
    mode: str,
    strides: Tensor,
    padding: str,
    name: Tensor = ...,
) -> Tensor: ...
def fused_resize_and_pad_conv2d(
    input: Tensor,
    size: Tensor,
    paddings: Tensor,
    filter: Tensor,
    mode: str,
    strides: Tensor,
    padding: str,
    resize_align_corners: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def gather(params: Tensor, indices: Tensor, validate_indices: bool = ..., name: Tensor = ...) -> Tensor: ...
def gather_nd(params: Tensor, indices: Tensor, bad_indices_policy: str = ..., name: Tensor = ...) -> Tensor: ...
def gather_nd_v2(
    params: Tensor,
    indices: Tensor,
    batch_dims: int = ...,
    name: Tensor = ...,
    bad_indices_policy: str = ...,
) -> Tensor: ...
def gather_v2(
    params: Tensor,
    indices: Tensor,
    validate_indices: Tensor = ...,
    axis: Tensor = ...,
    batch_dims: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def gelu(features: Tensor, approximate: bool = ..., name: Tensor = ...) -> Tensor: ...
def generate_bounding_box_proposals(
    scores: Tensor,
    bbox_deltas: float,
    image_info: float,
    anchors: float,
    nms_threshold: float = ...,
    pre_nms_topn: int = ...,
    min_size: float = ...,
    post_nms_topn: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def generate_vocab_remapping(
    new_vocab_file: Tensor,
    old_vocab_file: Tensor,
    new_vocab_offset: int,
    num_new_vocab: int,
    old_vocab_size: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def generator_dataset(
    init_func_other_args: Tensor,
    next_func_other_args: Tensor,
    finalize_func_other_args: Tensor,
    init_func: Tensor,
    next_func: Tensor,
    finalize_func: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def get_current_name_scope(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def get_element_at_index(
    dataset: Tensor,
    index: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def get_logger(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def get_minibatch_splits_with_physical_replica(
    program_key: Tensor,
    row_ids: Tensor,
    col_ids: Tensor,
    gains: Tensor,
    sample_count: int,
    num_replica: int,
    table_vocab_size: int,
    feature_width: int,
    num_sc_per_chip: int,
    table_name: str,
    mini_batch_splits: str,
    name: Tensor = ...,
) -> Tensor: ...
def get_minibatches_in_csr_with_physical_replica(
    program_key: Tensor,
    row_ids: Tensor,
    col_ids: Tensor,
    gains: Tensor,
    splits: Tensor,
    id_counts: Tensor,
    sample_count: int,
    num_replica: int,
    max_minibatches_per_sc: int,
    max_ids_per_chip_per_sample: int,
    table_vocab_size: int,
    feature_width: int,
    num_sc_per_chip: int,
    table_name: str,
    mini_batch_in_csr: str,
    name: Tensor = ...,
) -> Tensor: ...
def get_options(input_dataset: Tensor, name: Tensor = ...) -> Tensor: ...
def get_session_handle(value: Tensor, name: Tensor = ...) -> Tensor: ...
def get_session_handle_v2(value: Tensor, name: Tensor = ...) -> Tensor: ...
def get_session_tensor(handle: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def get_stats_from_list_of_sparse_core_coo_tensors(
    row_ids_list: Tensor,
    col_ids_list: Tensor,
    gains_list: Tensor,
    sample_count_list: Tensor,
    col_offset_list: Tensor,
    num_replica: int,
    table_vocab_size: int,
    feature_width: int,
    num_sc_per_chip: int,
    table_name: str,
    name: Tensor = ...,
) -> Tensor: ...
def global_iter_id(name: Tensor = ...) -> Tensor: ...
def global_norm(t_list: Tensor, name: Tensor = ...) -> Tensor: ...
def global_shuffle_dataset(
    input_dataset: Tensor,
    seed: Tensor,
    seed2: Tensor,
    seed_generator: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    reshuffle_each_iteration: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def grad_pass_through(f: Tensor) -> Tensor: ...
def gradients_v2(
    ys: Tensor,
    xs: Tensor,
    grad_ys: Tensor = ...,
    name: Tensor = ...,
    gate_gradients: Tensor = ...,
    aggregation_method: Tensor = ...,
    stop_gradients: Tensor = ...,
    unconnected_gradients: Tensor = ...,
) -> Tensor: ...
def grayscale_to_rgb(images: Tensor, name: Tensor = ...) -> Tensor: ...
def greater(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def greater_equal(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def group(name: Tensor, *inputs: Tensor, **kwargs: Tensor) -> Tensor: ...
def group_by_reducer_dataset(
    input_dataset: Tensor,
    key_func_other_arguments: Tensor,
    init_func_other_arguments: Tensor,
    reduce_func_other_arguments: Tensor,
    finalize_func_other_arguments: Tensor,
    key_func: Tensor,
    init_func: Tensor,
    reduce_func: Tensor,
    finalize_func: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def group_by_window_dataset(
    input_dataset: Tensor,
    key_func_other_arguments: Tensor,
    reduce_func_other_arguments: Tensor,
    window_size_func_other_arguments: Tensor,
    key_func: Tensor,
    reduce_func: Tensor,
    window_size_func: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def gru_block_cell(
    x: Tensor,
    h_prev: Tensor,
    w_ru: Tensor,
    w_c: Tensor,
    b_ru: Tensor,
    b_c: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def gru_block_cell_grad(
    x: Tensor,
    h_prev: Tensor,
    w_ru: Tensor,
    w_c: Tensor,
    b_ru: Tensor,
    b_c: Tensor,
    r: Tensor,
    u: Tensor,
    c: Tensor,
    d_h: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def guarantee_const(input: Tensor, name: Tensor = ...) -> Tensor: ...
def hash_table(
    key_dtype: Tensor,
    value_dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    use_node_name_sharing: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def hash_table_v2(
    key_dtype: Tensor,
    value_dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    use_node_name_sharing: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def histogram_fixed_width(
    values: Tensor,
    value_range: Tensor,
    nbins: int = ...,
    dtype: Tensor = ...,
    name: str = ...,
) -> Tensor: ...
def histogram_fixed_width_bins(
    values: Tensor,
    value_range: Tensor,
    nbins: int = ...,
    dtype: Tensor = ...,
    name: str = ...,
) -> Tensor: ...
def histogram_summary(tag: Tensor, values: Tensor, name: Tensor = ...) -> Tensor: ...
def hsv_to_rgb(images: Tensor, name: Tensor = ...) -> Tensor: ...
def identity(input: Tensor, name: Tensor = ...) -> Tensor: ...
def identity_n(input: Tensor, name: Tensor = ...) -> Tensor: ...
def identity_reader(container: str = ..., shared_name: str = ..., name: Tensor = ...) -> Tensor: ...
def identity_reader_v2(container: str = ..., shared_name: str = ..., name: Tensor = ...) -> Tensor: ...
def ifft(input: Tensor, name: Tensor = ...) -> Tensor: ...
def ifft2d(input: Tensor, name: Tensor = ...) -> Tensor: ...
def ifft3d(input: Tensor, name: Tensor = ...) -> Tensor: ...
def ifftnd(input: Tensor, fft_length: Tensor, axes: Tensor, name: Tensor = ...) -> Tensor: ...
def igamma(a: Tensor, x: Tensor, name: Tensor = ...) -> Tensor: ...
def igamma_grad_a(a: Tensor, x: Tensor, name: Tensor = ...) -> Tensor: ...
def igammac(a: Tensor, x: Tensor, name: Tensor = ...) -> Tensor: ...
def ignore_errors_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    log_warning: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def imag(input: Tensor, name: Tensor = ...) -> Tensor: ...
def image_gradients(image: Tensor) -> Tensor: ...
def image_projective_transform_v2(
    images: Tensor,
    transforms: Tensor,
    output_shape: Tensor,
    interpolation: str,
    fill_mode: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def image_projective_transform_v3(
    images: Tensor,
    transforms: Tensor,
    output_shape: Tensor,
    fill_value: Tensor,
    interpolation: str,
    fill_mode: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def image_summary(
    tag: Tensor,
    tensor: Tensor,
    max_images: int = ...,
    bad_color: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def immutable_const(dtype: Tensor, shape: Tensor, memory_region_name: str, name: Tensor = ...) -> Tensor: ...
def import_event(writer: Tensor, event: Tensor, name: Tensor = ...) -> Tensor: ...
def import_graph_def(
    graph_def: Tensor,
    input_map: Tensor = ...,
    return_elements: Tensor = ...,
    name: str = ...,
    op_dict: Tensor = ...,
    producer_op_list: Tensor = ...,
) -> Tensor: ...
def in_top_k(predictions: Tensor, targets: Tensor, k: int, name: Tensor = ...) -> Tensor: ...
def in_top_k_v2(targets: Tensor, predictions: Tensor, k: Tensor, name: Tensor = ...) -> Tensor: ...
def in_top_kv2(predictions: Tensor, targets: Tensor, k: Tensor, name: Tensor = ...) -> Tensor: ...
def index_flat_map_dataset(
    input_dataset: Tensor,
    map_func_other_args: Tensor,
    index_map_func_other_args: Tensor,
    output_cardinality: Tensor,
    map_func: Tensor,
    index_map_func: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def infeed_dequeue(dtype: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def infeed_dequeue_tuple(dtypes: Tensor, shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def infeed_enqueue(
    input: Tensor,
    shape: str = ...,
    layout: str = ...,
    device_ordinal: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def infeed_enqueue_prelinearized_buffer(input: Tensor, device_ordinal: float = ..., name: Tensor = ...) -> Tensor: ...
def infeed_enqueue_tuple(
    inputs: Tensor,
    shapes: Tensor,
    layouts: str = ...,
    device_ordinal: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def init_scope(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def initialize_table(table_handle: Tensor, keys: Tensor, values: Tensor, name: Tensor = ...) -> Tensor: ...
def initialize_table_from_dataset(table_handle: Tensor, dataset: Tensor, name: Tensor = ...) -> Tensor: ...
def initialize_table_from_text_file(
    table_handle: Tensor,
    filename: Tensor,
    key_index: int,
    value_index: int,
    vocab_size: float = ...,
    delimiter: str = ...,
    offset: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def initialize_table_from_text_file_v2(
    table_handle: Tensor,
    filename: Tensor,
    key_index: int,
    value_index: int,
    vocab_size: float = ...,
    delimiter: str = ...,
    offset: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def initialize_table_v2(table_handle: Tensor, keys: Tensor, values: Tensor, name: Tensor = ...) -> Tensor: ...
def inplace_add(x: Tensor, i: Tensor, v: Tensor, name: Tensor = ...) -> Tensor: ...
def inplace_sub(x: Tensor, i: Tensor, v: Tensor, name: Tensor = ...) -> Tensor: ...
def inplace_update(x: Tensor, i: Tensor, v: Tensor, name: Tensor = ...) -> Tensor: ...
def inside_function(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def interleave_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    cycle_length: Tensor,
    block_length: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def inv(x: Tensor, name: Tensor = ...) -> Tensor: ...
def inv_grad(y: Tensor, dy: Tensor, name: Tensor = ...) -> Tensor: ...
def invert(x: Tensor, name: Tensor = ...) -> Tensor: ...
def invert_permutation(x: Tensor, name: Tensor = ...) -> Tensor: ...
def irfft(input: Tensor, fft_length: Tensor, Treal: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def irfft2d(input: Tensor, fft_length: Tensor, Treal: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def irfft3d(input: Tensor, fft_length: Tensor, Treal: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def irfftnd(input: Tensor, fft_length: Tensor, axes: Tensor, Treal: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def is_boosted_trees_ensemble_initialized(tree_ensemble_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def is_boosted_trees_quantile_stream_resource_initialized(
    quantile_stream_resource_handle: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def is_finite(x: Tensor, name: Tensor = ...) -> Tensor: ...
def is_inf(x: Tensor, name: Tensor = ...) -> Tensor: ...
def is_jpeg(contents: Tensor, name: Tensor = ...) -> Tensor: ...
def is_nan(x: Tensor, name: Tensor = ...) -> Tensor: ...
def is_non_decreasing(x: Tensor, name: str = ...) -> Tensor: ...
def is_strictly_increasing(x: Tensor, name: str = ...) -> Tensor: ...
def is_symbolic_tensor(tensor: Tensor) -> Tensor: ...
def is_tf_type(x: Tensor) -> Tensor: ...
def is_tpu_embedding_initialized(config: str = ..., name: Tensor = ...) -> Tensor: ...
def is_variable_initialized(ref: Tensor, name: Tensor = ...) -> Tensor: ...
def isotonic_regression(inputs: Tensor, decreasing: bool = ..., axis: int = ...) -> Tensor: ...
def iterator(
    shared_name: str,
    container: str,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def iterator_from_string_handle(
    string_handle: Tensor,
    output_types: str = ...,
    output_shapes: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def iterator_from_string_handle_v2(
    string_handle: Tensor,
    output_types: str = ...,
    output_shapes: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def iterator_get_device(resource: Tensor, name: Tensor = ...) -> Tensor: ...
def iterator_get_model_proto(iterator: Tensor, name: Tensor = ...) -> Tensor: ...
def iterator_get_next(iterator: Tensor, output_types: Tensor, output_shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def iterator_get_next_as_optional(
    iterator: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def iterator_get_next_sync(
    iterator: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def iterator_to_string_handle(resource_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def iterator_v2(
    shared_name: str,
    container: str,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def kmc2_chain_initialization(distances: Tensor, seed: Tensor, name: Tensor = ...) -> Tensor: ...
def kmeans_plus_plus_initialization(
    points: Tensor,
    num_to_sample: Tensor,
    seed: Tensor,
    num_retries_per_sample: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def l2_loss(t: Tensor, name: Tensor = ...) -> Tensor: ...
def l2_normalize(
    x: Tensor,
    axis: Tensor = ...,
    epsilon: float = ...,
    name: Tensor = ...,
    dim: Tensor = ...,
) -> Tensor: ...
def latency_stats_dataset(
    input_dataset: Tensor,
    tag: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def lbeta(x: Tensor, name: Tensor = ...) -> Tensor: ...
def leaky_relu_grad(gradients: Tensor, features: Tensor, alpha: float = ..., name: Tensor = ...) -> Tensor: ...
def learned_unigram_candidate_sampler(
    true_classes: Tensor,
    num_true: Tensor,
    num_sampled: Tensor,
    unique: bool,
    range_max: Tensor,
    seed: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def left_shift(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def legacy_parallel_interleave_dataset_v2(
    input_dataset: Tensor,
    other_arguments: Tensor,
    cycle_length: Tensor,
    block_length: Tensor,
    buffer_output_elements: Tensor,
    prefetch_input_elements: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    deterministic: str = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def less(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def less_equal(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def lgamma(x: Tensor, name: Tensor = ...) -> Tensor: ...
def lin_space(start: Tensor, stop: Tensor, num: Tensor, name: Tensor = ...) -> Tensor: ...
def linspace_nd(start: Tensor, stop: Tensor, num: Tensor, name: Tensor = ..., axis: int = ...) -> Tensor: ...
def list_dataset(
    tensors: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def list_diff(x: Tensor, y: Tensor, out_idx: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def list_snapshot_chunks_dataset(
    snapshot_path: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def lmdb_dataset(filenames: Tensor, output_types: Tensor, output_shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def lmdb_reader(container: str = ..., shared_name: str = ..., name: Tensor = ...) -> Tensor: ...
def load_and_remap_matrix(
    ckpt_path: Tensor,
    old_tensor_name: Tensor,
    row_remapping: Tensor,
    col_remapping: Tensor,
    initializing_values: Tensor,
    num_rows: int,
    num_cols: int,
    max_rows_in_memory: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_dataset(
    path: Tensor,
    reader_func_other_args: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    reader_func: Tensor,
    compression: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_library(library_location: Tensor) -> Tensor: ...
def load_op_library(library_filename: Tensor) -> Tensor: ...
def load_tpu_embedding_adadelta_parameters(
    parameters: Tensor,
    accumulators: Tensor,
    updates: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_adagrad_momentum_parameters(
    parameters: Tensor,
    accumulators: Tensor,
    momenta: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_adagrad_parameters(
    parameters: Tensor,
    accumulators: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_adam_parameters(
    parameters: Tensor,
    momenta: Tensor,
    velocities: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_centered_rms_prop_parameters(
    parameters: Tensor,
    ms: Tensor,
    mom: Tensor,
    mg: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_frequency_estimator_parameters(
    parameters: Tensor,
    last_hit_step: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_ftrl_parameters(
    parameters: Tensor,
    accumulators: Tensor,
    linears: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_mdl_adagrad_light_parameters(
    parameters: Tensor,
    accumulators: Tensor,
    weights: Tensor,
    benefits: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_momentum_parameters(
    parameters: Tensor,
    momenta: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_proximal_adagrad_parameters(
    parameters: Tensor,
    accumulators: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_proximal_yogi_parameters(
    parameters: Tensor,
    v: Tensor,
    m: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_rms_prop_parameters(
    parameters: Tensor,
    ms: Tensor,
    mom: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def load_tpu_embedding_stochastic_gradient_descent_parameters(
    parameters: Tensor,
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def log(x: Tensor, name: Tensor = ...) -> Tensor: ...
def log1p(x: Tensor, name: Tensor = ...) -> Tensor: ...
def log_matrix_determinant(input: Tensor, name: Tensor = ...) -> Tensor: ...
def log_poisson_loss(
    targets: Tensor,
    log_input: Tensor,
    compute_full_loss: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def log_sigmoid(x: Tensor, name: Tensor = ...) -> Tensor: ...
def log_softmax(logits: Tensor, name: Tensor = ...) -> Tensor: ...
def log_softmax_v2(logits: Tensor, axis: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def log_uniform_candidate_sampler(
    true_classes: Tensor,
    num_true: int,
    num_sampled: int,
    unique: bool,
    range_max: int,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def logdet(matrix: Tensor, name: str = ...) -> Tensor: ...
def logical_and(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def logical_not(x: Tensor, name: Tensor = ...) -> Tensor: ...
def logical_or(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def logical_xor(x: bool, y: Tensor, name: str = ...) -> Tensor: ...
def lookup_table_export(table_handle: Tensor, Tkeys: Tensor, Tvalues: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_export_v2(table_handle: Tensor, Tkeys: Tensor, Tvalues: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_find(table_handle: Tensor, keys: Tensor, default_value: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_find_v2(table_handle: Tensor, keys: Tensor, default_value: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_import(table_handle: Tensor, keys: Tensor, values: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_import_v2(table_handle: Tensor, keys: Tensor, values: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_insert(table_handle: Tensor, keys: Tensor, values: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_insert_v2(table_handle: Tensor, keys: Tensor, values: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_remove_v2(table_handle: Tensor, keys: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_size(table_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def lookup_table_size_v2(table_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def loop_cond(input: Tensor, name: Tensor = ...) -> Tensor: ...
def lower_bound(sorted_inputs: Tensor, values: Tensor, out_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def lrn(
    input: Tensor,
    depth_radius: int = ...,
    bias: int = ...,
    alpha: int = ...,
    beta: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def lrn_grad(
    input_grads: Tensor,
    input_image: Tensor,
    output_image: Tensor,
    depth_radius: int = ...,
    bias: int = ...,
    alpha: int = ...,
    beta: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def lstm_block_cell(
    x: Tensor,
    cs_prev: Tensor,
    h_prev: Tensor,
    w: Tensor,
    wci: Tensor,
    wcf: Tensor,
    wco: Tensor,
    b: Tensor,
    forget_bias: int = ...,
    cell_clip: int = ...,
    use_peephole: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def lstm_block_cell_grad(
    x: Tensor,
    cs_prev: Tensor,
    h_prev: Tensor,
    w: Tensor,
    wci: Tensor,
    wcf: Tensor,
    wco: Tensor,
    b: Tensor,
    i: Tensor,
    cs: Tensor,
    f: Tensor,
    o: Tensor,
    ci: Tensor,
    co: Tensor,
    cs_grad: Tensor,
    h_grad: Tensor,
    use_peephole: bool,
    name: Tensor = ...,
) -> Tensor: ...
def lu(input: Tensor, output_idx_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def lu_matrix_inverse(lower_upper: Tensor, perm: Tensor, validate_args: bool = ..., name: Tensor = ...) -> Tensor: ...
def lu_reconstruct(lower_upper: Tensor, perm: Tensor, validate_args: bool = ..., name: Tensor = ...) -> Tensor: ...
def lu_solve(
    lower_upper: Tensor,
    perm: Tensor,
    rhs: float,
    validate_args: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def make_iterator(dataset: Tensor, iterator: Tensor, name: Tensor = ...) -> Tensor: ...
def make_tensor_proto(
    values: Tensor,
    dtype: Tensor = ...,
    shape: Tensor = ...,
    verify_shape: bool = ...,
    allow_broadcast: bool = ...,
) -> Tensor: ...
def map_and_batch_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    batch_size: Tensor,
    num_parallel_calls: Tensor,
    drop_remainder: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    preserve_cardinality: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_clear(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    use_inter_op_parallelism: bool = ...,
    preserve_cardinality: bool = ...,
    force_synchronous: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_defun(
    arguments: Tensor,
    captured_inputs: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    f: Tensor,
    max_intra_op_parallelism: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_fn_v2(
    fn: Tensor,
    elems: Tensor,
    dtype: Tensor = ...,
    parallel_iterations: Tensor = ...,
    back_prop: bool = ...,
    swap_memory: bool = ...,
    infer_shape: bool = ...,
    name: Tensor = ...,
    fn_output_signature: Tensor = ...,
) -> Tensor: ...
def map_incomplete_size(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_peek(
    key: Tensor,
    indices: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_size(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_stage(
    key: Tensor,
    indices: Tensor,
    values: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_unstage(
    key: Tensor,
    indices: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def map_unstage_no_key(
    indices: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def mat_mul(
    a: Tensor,
    b: Tensor,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    grad_a: bool = ...,
    grad_b: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def matching_files(pattern: Tensor, name: Tensor = ...) -> Tensor: ...
def matching_files_dataset(patterns: Tensor, name: Tensor = ...) -> Tensor: ...
def matmul(
    a: Tensor,
    b: Tensor,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    adjoint_a: bool = ...,
    adjoint_b: bool = ...,
    a_is_sparse: bool = ...,
    b_is_sparse: bool = ...,
    output_type: str = ...,
    grad_a: bool = ...,
    grad_b: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def matrix_band_part(input: Tensor, num_lower: Tensor, num_upper: Tensor, name: Tensor = ...) -> Tensor: ...
def matrix_determinant(input: Tensor, name: Tensor = ...) -> Tensor: ...
def matrix_diag(
    diagonal: Tensor,
    name: str = ...,
    k: int = ...,
    num_rows: int = ...,
    num_cols: int = ...,
    padding_value: int = ...,
    align: str = ...,
) -> Tensor: ...
def matrix_diag_part(
    input: Tensor,
    name: str = ...,
    k: int = ...,
    padding_value: int = ...,
    align: str = ...,
) -> Tensor: ...
def matrix_diag_part_v2(input: Tensor, k: Tensor, padding_value: Tensor, name: Tensor = ...) -> Tensor: ...
def matrix_diag_part_v3(
    input: Tensor,
    k: Tensor,
    padding_value: Tensor,
    align: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def matrix_diag_v2(
    diagonal: Tensor,
    k: Tensor,
    num_rows: Tensor,
    num_cols: Tensor,
    padding_value: int,
    name: Tensor = ...,
) -> Tensor: ...
def matrix_diag_v3(
    diagonal: Tensor,
    k: Tensor,
    num_rows: Tensor,
    num_cols: Tensor,
    padding_value: int,
    align: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def matrix_exponential(input: Tensor, name: Tensor = ...) -> Tensor: ...
def matrix_inverse(input: Tensor, adjoint: bool = ..., name: Tensor = ...) -> Tensor: ...
def matrix_logarithm(input: Tensor, name: Tensor = ...) -> Tensor: ...
def matrix_rank(a: Tensor, tol: Tensor = ..., validate_args: bool = ..., name: Tensor = ...) -> Tensor: ...
def matrix_set_diag(input: Tensor, diagonal: Tensor, name: str = ..., k: int = ..., align: str = ...) -> Tensor: ...
def matrix_set_diag_v2(input: Tensor, diagonal: int, k: Tensor, name: Tensor = ...) -> Tensor: ...
def matrix_set_diag_v3(input: Tensor, diagonal: int, k: Tensor, align: str = ..., name: Tensor = ...) -> Tensor: ...
def matrix_solve(matrix: Tensor, rhs: Tensor, adjoint: bool = ..., name: Tensor = ...) -> Tensor: ...
def matrix_solve_ls(
    matrix: Tensor,
    rhs: Tensor,
    l2_regularizer: float = ...,
    fast: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def matrix_square_root(input: Tensor, name: Tensor = ...) -> Tensor: ...
def matrix_transpose(a: Tensor, name: str = ..., conjugate: Tensor = ...) -> Tensor: ...
def matrix_triangular_solve(
    matrix: Tensor,
    rhs: Tensor,
    lower: bool = ...,
    adjoint: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def matvec(
    a: Tensor,
    b: Tensor,
    transpose_a: bool = ...,
    adjoint_a: bool = ...,
    a_is_sparse: bool = ...,
    b_is_sparse: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_intra_op_parallelism_dataset(
    input_dataset: Tensor,
    max_intra_op_parallelism: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    explicit_paddings: str = ...,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool1d(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool2d(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool3d(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool3d_grad(
    orig_input: Tensor,
    orig_output: Tensor,
    grad: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool3d_grad_grad(
    orig_input: Tensor,
    orig_output: Tensor,
    grad: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_grad(
    orig_input: Tensor,
    orig_output: Tensor,
    grad: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    explicit_paddings: str = ...,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_grad_grad(
    orig_input: Tensor,
    orig_output: Tensor,
    grad: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_grad_grad_v2(
    orig_input: Tensor,
    orig_output: Tensor,
    grad: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_grad_grad_with_argmax(
    input: Tensor,
    grad: Tensor,
    argmax: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    include_batch_in_index: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_grad_v2(
    orig_input: Tensor,
    orig_output: Tensor,
    grad: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_grad_with_argmax(
    input: Tensor,
    grad: Tensor,
    argmax: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    include_batch_in_index: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_v2(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_with_argmax(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    Targmax: Tensor = ...,
    include_batch_in_index: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def max_pool_with_argmax_v2(
    input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: str = ...,
    output_dtype: str = ...,
    include_batch_in_index: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def maximum(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def mean(input: Tensor, axis: Tensor, keep_dims: bool = ..., name: Tensor = ...) -> Tensor: ...
def merge(inputs: Tensor, name: Tensor = ...) -> Tensor: ...
def merge_summary(inputs: Tensor, name: Tensor = ...) -> Tensor: ...
def merge_v2_checkpoints(
    checkpoint_prefixes: Tensor,
    destination_prefix: Tensor,
    delete_old_dirs: bool = ...,
    allow_missing_files: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def meshgrid(*args: Tensor, **kwargs: Tensor) -> Tensor: ...
def mfcc(
    spectrogram: Tensor,
    sample_rate: Tensor,
    upper_frequency_limit: int = ...,
    lower_frequency_limit: int = ...,
    filterbank_channel_count: int = ...,
    dct_coefficient_count: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def minimum(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def mirror_pad(input: Tensor, paddings: Tensor, mode: str, name: Tensor = ...) -> Tensor: ...
def mirror_pad_grad(input: Tensor, paddings: Tensor, mode: str, name: Tensor = ...) -> Tensor: ...
def mod(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def model_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    algorithm: int = ...,
    cpu_budget: int = ...,
    ram_budget: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def moments_v2(x: Tensor, axes: Tensor, shift: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def mul(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def mul_no_nan(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def multi_device_iterator(
    devices: Tensor,
    shared_name: str,
    container: str,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def multi_device_iterator_from_string_handle(
    string_handle: Tensor,
    output_types: str = ...,
    output_shapes: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def multi_device_iterator_get_next_from_shard(
    multi_device_iterator: Tensor,
    shard_num: Tensor,
    incarnation_id: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def multi_device_iterator_init(
    dataset: Tensor,
    multi_device_iterator: Tensor,
    max_buffer_size: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def multi_device_iterator_to_string_handle(multi_device_iterator: Tensor, name: Tensor = ...) -> Tensor: ...
def multinomial(
    logits: Tensor,
    num_samples: Tensor,
    seed: int = ...,
    seed2: int = ...,
    output_dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def multiply(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def multiply_no_nan(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def mutable_dense_hash_table(
    empty_key: Tensor,
    value_dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    use_node_name_sharing: bool = ...,
    value_shape: str = ...,
    initial_num_buckets: int = ...,
    max_load_factor: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def mutable_dense_hash_table_v2(
    empty_key: Tensor,
    deleted_key: Tensor,
    value_dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    use_node_name_sharing: bool = ...,
    value_shape: str = ...,
    initial_num_buckets: int = ...,
    max_load_factor: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def mutable_hash_table(
    key_dtype: Tensor,
    value_dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    use_node_name_sharing: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def mutable_hash_table_of_tensors(
    key_dtype: Tensor,
    value_dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    use_node_name_sharing: bool = ...,
    value_shape: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def mutable_hash_table_of_tensors_v2(
    key_dtype: Tensor,
    value_dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    use_node_name_sharing: bool = ...,
    value_shape: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def mutable_hash_table_v2(
    key_dtype: Tensor,
    value_dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    use_node_name_sharing: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def mutex_lock(mutex: Tensor, name: Tensor = ...) -> Tensor: ...
def mutex_v2(container: str = ..., shared_name: str = ..., name: Tensor = ...) -> Tensor: ...
def nccl_all_reduce(
    input: Tensor,
    reduction: str,
    num_devices: int,
    shared_name: str,
    name: Tensor = ...,
) -> Tensor: ...
def nccl_broadcast(input: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def nccl_reduce(input: Tensor, reduction: str, name: Tensor = ...) -> Tensor: ...
def nce_loss_v2(
    weights: Tensor,
    biases: Tensor,
    labels: Tensor,
    inputs: Tensor,
    num_sampled: Tensor,
    num_classes: Tensor,
    num_true: int = ...,
    sampled_values: Tensor = ...,
    remove_accidental_hits: bool = ...,
    name: str = ...,
) -> Tensor: ...
def ndtri(x: Tensor, name: Tensor = ...) -> Tensor: ...
def nearest_neighbors(points: Tensor, centers: Tensor, k: Tensor, name: Tensor = ...) -> Tensor: ...
def neg(x: Tensor, name: Tensor = ...) -> Tensor: ...
def next_after(x1: Tensor, x2: Tensor, name: Tensor = ...) -> Tensor: ...
def next_iteration(data: Tensor, name: Tensor = ...) -> Tensor: ...
def no_gradient(op_type: str) -> Tensor: ...
def no_op(name: Tensor = ...) -> Tensor: ...
def non_deterministic_ints(shape: Tensor, dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def non_max_suppression(
    boxes: float,
    scores: Tensor,
    max_output_size: Tensor,
    iou_threshold: float = ...,
    score_threshold: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def non_max_suppression_padded(
    boxes: Tensor,
    scores: Tensor,
    max_output_size: Tensor,
    iou_threshold: float = ...,
    score_threshold: float = ...,
    pad_to_max_output_size: bool = ...,
    name: Tensor = ...,
    sorted_input: bool = ...,
    canonicalized_coordinates: bool = ...,
    tile_size: int = ...,
) -> Tensor: ...
def non_max_suppression_v2(
    boxes: Tensor,
    scores: float,
    max_output_size: Tensor,
    iou_threshold: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def non_max_suppression_v3(
    boxes: Tensor,
    scores: float,
    max_output_size: Tensor,
    iou_threshold: Tensor,
    score_threshold: float,
    name: Tensor = ...,
) -> Tensor: ...
def non_max_suppression_v4(
    boxes: Tensor,
    scores: float,
    max_output_size: Tensor,
    iou_threshold: Tensor,
    score_threshold: float,
    pad_to_max_output_size: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def non_max_suppression_v5(
    boxes: Tensor,
    scores: float,
    max_output_size: Tensor,
    iou_threshold: float,
    score_threshold: float,
    soft_nms_sigma: float,
    pad_to_max_output_size: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def non_max_suppression_with_overlaps(
    overlaps: Tensor,
    scores: Tensor,
    max_output_size: Tensor,
    overlap_threshold: float = ...,
    score_threshold: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def non_max_suppression_with_scores(
    boxes: float,
    scores: Tensor,
    max_output_size: Tensor,
    iou_threshold: float = ...,
    score_threshold: float = ...,
    soft_nms_sigma: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def non_serializable_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def norm_v2(tensor: Tensor, ord: str = ..., axis: int = ..., keepdims: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def normalize(tensor: Tensor, ord: str = ..., axis: int = ..., name: Tensor = ...) -> Tensor: ...
def normalize_moments(
    counts: Tensor,
    mean_ss: Tensor,
    variance_ss: Tensor,
    shift: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def not_equal(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def nth_element(input: Tensor, n: Tensor, reverse: bool = ..., name: Tensor = ...) -> Tensor: ...
def numpy_function(
    func: Tensor = ...,
    inp: Tensor = ...,
    Tout: Tensor = ...,
    stateful: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def one_hot(
    indices: Tensor,
    depth: Tensor,
    on_value: int = ...,
    off_value: int = ...,
    axis: str = ...,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def one_shot_iterator(
    dataset_factory: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ones(shape: Tensor, dtype: Tensor = ..., name: Tensor = ..., layout: Tensor = ...) -> Tensor: ...
def ones_like(x: Tensor, name: Tensor = ...) -> Tensor: ...
def ones_like_v2(input: Tensor, dtype: Tensor = ..., name: Tensor = ..., layout: Tensor = ...) -> Tensor: ...
def optimize_dataset(
    input_dataset: Tensor,
    optimizations: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    optimization_configs: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def optimize_dataset_v2(
    input_dataset: Tensor,
    optimizations_enabled: Tensor,
    optimizations_disabled: Tensor,
    optimizations_default: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    optimization_configs: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def optional_from_value(components: Tensor, name: Tensor = ...) -> Tensor: ...
def optional_get_value(optional: Tensor, output_types: Tensor, output_shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def optional_has_value(optional: Tensor, name: Tensor = ...) -> Tensor: ...
def optional_none(name: Tensor = ...) -> Tensor: ...
def options_dataset(
    input_dataset: Tensor,
    serialized_options: str,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ordered_map_clear(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ordered_map_incomplete_size(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ordered_map_peek(
    key: Tensor,
    indices: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ordered_map_size(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ordered_map_stage(
    key: Tensor,
    indices: Tensor,
    values: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ordered_map_unstage(
    key: Tensor,
    indices: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ordered_map_unstage_no_key(
    indices: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def outfeed_dequeue(dtype: Tensor, shape: Tensor, device_ordinal: float = ..., name: Tensor = ...) -> Tensor: ...
def outfeed_dequeue_tuple(
    dtypes: Tensor,
    shapes: Tensor,
    device_ordinal: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def outfeed_dequeue_tuple_v2(device_ordinal: Tensor, dtypes: Tensor, shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def outfeed_dequeue_v2(device_ordinal: Tensor, dtype: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def outfeed_enqueue(input: Tensor, name: Tensor = ...) -> Tensor: ...
def outfeed_enqueue_tuple(inputs: Tensor, name: Tensor = ...) -> Tensor: ...
def pack(values: Tensor, axis: int = ..., name: Tensor = ...) -> Tensor: ...
def pad(input: Tensor, paddings: Tensor, name: Tensor = ...) -> Tensor: ...
def pad_to_bounding_box(
    image: Tensor,
    offset_height: Tensor,
    offset_width: Tensor,
    target_height: Tensor,
    target_width: Tensor,
) -> Tensor: ...
def pad_v2(
    tensor: Tensor,
    paddings: Tensor,
    mode: str = ...,
    constant_values: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def padded_batch_dataset(
    input_dataset: Tensor,
    batch_size: Tensor,
    padded_shapes: Tensor,
    padding_values: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def padded_batch_dataset_v2(
    input_dataset: Tensor,
    batch_size: Tensor,
    padded_shapes: Tensor,
    padding_values: Tensor,
    drop_remainder: Tensor,
    output_shapes: Tensor,
    parallel_copy: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def padding_fifo_queue(
    component_types: Tensor,
    shapes: str = ...,
    capacity: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def padding_fifo_queue_v2(
    component_types: Tensor,
    shapes: str = ...,
    capacity: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_batch_dataset(
    input_dataset: Tensor,
    batch_size: Tensor,
    num_parallel_calls: Tensor,
    drop_remainder: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    parallel_copy: bool = ...,
    deterministic: str = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_concat(values: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def parallel_dynamic_stitch(indices: Tensor, data: Tensor, name: Tensor = ...) -> Tensor: ...
def parallel_filter_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    num_parallel_calls: Tensor,
    predicate: bool,
    output_types: Tensor,
    output_shapes: Tensor,
    deterministic: str = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_interleave_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    cycle_length: Tensor,
    block_length: Tensor,
    sloppy: Tensor,
    buffer_output_elements: Tensor,
    prefetch_input_elements: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_interleave_dataset_v2(
    input_dataset: Tensor,
    other_arguments: Tensor,
    cycle_length: Tensor,
    block_length: Tensor,
    num_parallel_calls: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    sloppy: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_interleave_dataset_v3(
    input_dataset: Tensor,
    other_arguments: Tensor,
    cycle_length: Tensor,
    block_length: Tensor,
    num_parallel_calls: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    deterministic: str = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_interleave_dataset_v4(
    input_dataset: Tensor,
    other_arguments: Tensor,
    cycle_length: Tensor,
    block_length: Tensor,
    buffer_output_elements: Tensor,
    prefetch_input_elements: Tensor,
    num_parallel_calls: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    deterministic: str = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_map_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    num_parallel_calls: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    use_inter_op_parallelism: bool = ...,
    sloppy: bool = ...,
    preserve_cardinality: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_map_dataset_v2(
    input_dataset: Tensor,
    other_arguments: Tensor,
    num_parallel_calls: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    use_inter_op_parallelism: bool = ...,
    deterministic: str = ...,
    preserve_cardinality: bool = ...,
    use_unbounded_threadpool: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parallel_stack(values: Tensor, name: str = ...) -> Tensor: ...
def parameterized_truncated_normal(
    shape: Tensor,
    means: Tensor,
    stdevs: Tensor,
    minvals: Tensor,
    maxvals: Tensor,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parse_example(
    serialized: Tensor,
    names: Tensor,
    sparse_keys: Tensor,
    dense_keys: Tensor,
    dense_defaults: Tensor,
    sparse_types: Tensor,
    dense_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def parse_example_dataset(
    input_dataset: Tensor,
    num_parallel_calls: Tensor,
    dense_defaults: Tensor,
    sparse_keys: Tensor,
    dense_keys: Tensor,
    sparse_types: Tensor,
    dense_shapes: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    sloppy: bool = ...,
    ragged_keys: str = ...,
    ragged_value_types: Tensor = ...,
    ragged_split_types: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parse_example_dataset_v2(
    input_dataset: Tensor,
    num_parallel_calls: Tensor,
    dense_defaults: Tensor,
    sparse_keys: Tensor,
    dense_keys: Tensor,
    sparse_types: Tensor,
    dense_shapes: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    deterministic: str = ...,
    ragged_keys: str = ...,
    ragged_value_types: Tensor = ...,
    ragged_split_types: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parse_example_v2(
    serialized: Tensor,
    names: Tensor,
    sparse_keys: Tensor,
    dense_keys: Tensor,
    ragged_keys: Tensor,
    dense_defaults: Tensor,
    num_sparse: int,
    sparse_types: Tensor,
    ragged_value_types: Tensor,
    ragged_split_types: Tensor,
    dense_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def parse_sequence_example(
    serialized: Tensor,
    debug_name: Tensor,
    context_dense_defaults: Tensor,
    feature_list_dense_missing_assumed_empty: Tensor,
    context_sparse_keys: Tensor,
    context_dense_keys: Tensor,
    feature_list_sparse_keys: Tensor,
    feature_list_dense_keys: Tensor,
    Ncontext_sparse: int = ...,
    Ncontext_dense: int = ...,
    Nfeature_list_sparse: int = ...,
    Nfeature_list_dense: int = ...,
    context_sparse_types: Tensor = ...,
    feature_list_dense_types: Tensor = ...,
    context_dense_shapes: str = ...,
    feature_list_sparse_types: Tensor = ...,
    feature_list_dense_shapes: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parse_sequence_example_v2(
    serialized: Tensor,
    debug_name: Tensor,
    context_sparse_keys: Tensor,
    context_dense_keys: Tensor,
    context_ragged_keys: Tensor,
    feature_list_sparse_keys: Tensor,
    feature_list_dense_keys: Tensor,
    feature_list_ragged_keys: Tensor,
    feature_list_dense_missing_assumed_empty: Tensor,
    context_dense_defaults: Tensor,
    Ncontext_sparse: int = ...,
    context_sparse_types: Tensor = ...,
    context_ragged_value_types: Tensor = ...,
    context_ragged_split_types: Tensor = ...,
    context_dense_shapes: str = ...,
    Nfeature_list_sparse: int = ...,
    Nfeature_list_dense: int = ...,
    feature_list_dense_types: Tensor = ...,
    feature_list_sparse_types: Tensor = ...,
    feature_list_ragged_value_types: Tensor = ...,
    feature_list_ragged_split_types: Tensor = ...,
    feature_list_dense_shapes: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parse_single_example(
    serialized: Tensor,
    dense_defaults: Tensor,
    num_sparse: int,
    sparse_keys: Tensor,
    dense_keys: Tensor,
    sparse_types: Tensor,
    dense_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def parse_single_sequence_example(
    serialized: Tensor,
    feature_list_dense_missing_assumed_empty: Tensor,
    context_sparse_keys: Tensor,
    context_dense_keys: Tensor,
    feature_list_sparse_keys: Tensor,
    feature_list_dense_keys: Tensor,
    context_dense_defaults: Tensor,
    debug_name: Tensor,
    context_sparse_types: Tensor = ...,
    feature_list_dense_types: Tensor = ...,
    context_dense_shapes: str = ...,
    feature_list_sparse_types: Tensor = ...,
    feature_list_dense_shapes: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def parse_tensor(serialized: Tensor, out_type: Tensor, name: Tensor = ...) -> Tensor: ...
def partitioned_call(
    args: Tensor,
    Tout: Tensor,
    f: Tensor,
    config: str = ...,
    config_proto: str = ...,
    executor_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def per_image_standardization(image: Tensor) -> Tensor: ...
def pinv(a: Tensor, rcond: Tensor = ..., validate_args: bool = ..., name: Tensor = ...) -> Tensor: ...
def placeholder(dtype: Tensor, shape: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def placeholder_v2(dtype: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def placeholder_with_default(input: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def polygamma(a: Tensor, x: Tensor, name: Tensor = ...) -> Tensor: ...
def polyval(coeffs: Tensor, x: Tensor, name: Tensor = ...) -> Tensor: ...
def pool_v2(
    input: Tensor,
    window_shape: Tensor,
    pooling_type: Tensor,
    strides: Tensor = ...,
    padding: str = ...,
    data_format: Tensor = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def population_count(x: Tensor, name: Tensor = ...) -> Tensor: ...
def pow(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def prefetch_dataset(
    input_dataset: Tensor,
    buffer_size: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    slack_period: int = ...,
    legacy_autotune: bool = ...,
    buffer_size_min: int = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def prelinearize(input: Tensor, shape: str = ..., layout: str = ..., name: Tensor = ...) -> Tensor: ...
def prelinearize_tuple(inputs: Tensor, shapes: Tensor, layouts: str = ..., name: Tensor = ...) -> Tensor: ...
def prevent_gradient(input: Tensor, message: str = ..., name: Tensor = ...) -> Tensor: ...
def print_v2(
    output_stream: str = ...,
    summarize: Tensor = ...,
    sep: str = ...,
    end: Tensor = ...,
    name: Tensor = ...,
    *inputs: Tensor,
    **kwargs: Tensor,
) -> Tensor: ...
def priority_queue(
    shapes: Tensor,
    component_types: str = ...,
    capacity: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def priority_queue_v2(
    shapes: Tensor,
    component_types: str = ...,
    capacity: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def private_thread_pool_dataset(
    input_dataset: Tensor,
    num_threads: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def prod(input: Tensor, axis: Tensor, keep_dims: bool = ..., name: Tensor = ...) -> Tensor: ...
def psnr(a: Tensor, b: Tensor, max_val: Tensor, name: Tensor = ...) -> Tensor: ...
def py_func(input: Tensor, token: str, Tout: Tensor, name: Tensor = ...) -> Tensor: ...
def py_func_stateless(input: Tensor, token: str, Tout: Tensor, name: Tensor = ...) -> Tensor: ...
def qr(input: Tensor, full_matrices: bool = ..., name: Tensor = ...) -> Tensor: ...
def quantize_and_dequantize(
    input: Tensor,
    signed_input: bool = ...,
    num_bits: int = ...,
    range_given: bool = ...,
    input_min: int = ...,
    input_max: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantize_and_dequantize_v2(
    input: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    signed_input: bool = ...,
    num_bits: int = ...,
    range_given: bool = ...,
    round_mode: float = ...,
    axis: int = ...,
    narrow_range: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantize_and_dequantize_v3(
    input: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    num_bits: Tensor,
    signed_input: bool = ...,
    range_given: bool = ...,
    narrow_range: bool = ...,
    axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantize_and_dequantize_v4(
    input: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    signed_input: bool = ...,
    num_bits: int = ...,
    range_given: bool = ...,
    round_mode: float = ...,
    axis: int = ...,
    narrow_range: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantize_and_dequantize_v4_grad(
    gradients: Tensor,
    input: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantize_down_and_shrink_range(
    input: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    out_type: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def quantize_v2(
    input: Tensor,
    min_range: Tensor,
    max_range: Tensor,
    T: Tensor,
    mode: str = ...,
    round_mode: str = ...,
    narrow_range: bool = ...,
    axis: float = ...,
    ensure_minimum_range: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_add(
    x: Tensor,
    y: Tensor,
    min_x: Tensor,
    max_x: Tensor,
    min_y: Tensor,
    max_y: Tensor,
    Toutput: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_avg_pool(
    input: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_batch_norm_with_global_normalization(
    t: Tensor,
    t_min: Tensor,
    t_max: Tensor,
    m: Tensor,
    m_min: Tensor,
    m_max: Tensor,
    v: Tensor,
    v_min: Tensor,
    v_max: Tensor,
    beta: Tensor,
    beta_min: Tensor,
    beta_max: Tensor,
    gamma: bool,
    gamma_min: Tensor,
    gamma_max: Tensor,
    out_type: Tensor,
    variance_epsilon: float,
    scale_after_normalization: bool,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_bias_add(
    input: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_bias: Tensor,
    max_bias: Tensor,
    out_type: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_concat(
    concat_dim: Tensor,
    values: Tensor,
    input_mins: Tensor,
    input_maxes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d(
    input: Tensor,
    filter: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_and_relu(
    input: Tensor,
    filter: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_and_relu_and_requantize(
    input: Tensor,
    filter: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_and_requantize(
    input: Tensor,
    filter: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_per_channel(
    input: Tensor,
    filter: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_with_bias(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_with_bias_and_relu(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_with_bias_and_relu_and_requantize(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_with_bias_and_requantize(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_with_bias_signed_sum_and_relu_and_requantize(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    summand: Tensor,
    min_summand: Tensor,
    max_summand: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_with_bias_sum_and_relu(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    summand: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_conv2d_with_bias_sum_and_relu_and_requantize(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    summand: Tensor,
    min_summand: Tensor,
    max_summand: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_depthwise_conv2d(
    input: Tensor,
    filter: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_depthwise_conv2d_with_bias(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_depthwise_conv2d_with_bias_and_relu(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_depthwise_conv2d_with_bias_and_relu_and_requantize(
    input: Tensor,
    filter: Tensor,
    bias: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    min_filter: Tensor,
    max_filter: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    strides: Tensor,
    padding: str,
    out_type: Tensor = ...,
    dilations: str = ...,
    padding_list: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_instance_norm(
    x: Tensor,
    x_min: Tensor,
    x_max: Tensor,
    output_range_given: bool = ...,
    given_y_min: int = ...,
    given_y_max: int = ...,
    variance_epsilon: float = ...,
    min_separation: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_mat_mul(
    a: Tensor,
    b: Tensor,
    min_a: Tensor,
    max_a: Tensor,
    min_b: Tensor,
    max_b: Tensor,
    Toutput: Tensor = ...,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    Tactivation: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_mat_mul_with_bias(
    a: Tensor,
    b: Tensor,
    bias: Tensor,
    min_a: Tensor,
    max_a: Tensor,
    min_b: Tensor,
    max_b: Tensor,
    Toutput: Tensor = ...,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    input_quant_mode: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_mat_mul_with_bias_and_dequantize(
    a: Tensor,
    b: Tensor,
    bias: Tensor,
    min_a: Tensor,
    max_a: Tensor,
    min_b: Tensor,
    max_b: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    Toutput: Tensor,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    input_quant_mode: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_mat_mul_with_bias_and_relu(
    a: Tensor,
    b: Tensor,
    bias: Tensor,
    min_a: Tensor,
    max_a: Tensor,
    min_b: Tensor,
    max_b: Tensor,
    Toutput: Tensor = ...,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    input_quant_mode: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_mat_mul_with_bias_and_relu_and_requantize(
    a: Tensor,
    b: Tensor,
    bias: Tensor,
    min_a: Tensor,
    max_a: Tensor,
    min_b: Tensor,
    max_b: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    Toutput: Tensor = ...,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    input_quant_mode: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_mat_mul_with_bias_and_requantize(
    a: Tensor,
    b: Tensor,
    bias: Tensor,
    min_a: Tensor,
    max_a: Tensor,
    min_b: Tensor,
    max_b: Tensor,
    min_freezed_output: Tensor,
    max_freezed_output: Tensor,
    Toutput: Tensor = ...,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    input_quant_mode: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_max_pool(
    input: Tensor,
    min_input: Tensor,
    max_input: Tensor,
    ksize: Tensor,
    strides: Tensor,
    padding: str,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_mul(
    x: Tensor,
    y: Tensor,
    min_x: Tensor,
    max_x: Tensor,
    min_y: Tensor,
    max_y: Tensor,
    Toutput: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_relu(
    features: Tensor,
    min_features: Tensor,
    max_features: Tensor,
    out_type: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_relu6(
    features: Tensor,
    min_features: Tensor,
    max_features: Tensor,
    out_type: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_relu_x(
    features: Tensor,
    max_value: Tensor,
    min_features: Tensor,
    max_features: Tensor,
    out_type: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_reshape(
    tensor: Tensor,
    shape: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def quantized_resize_bilinear(
    images: Tensor,
    size: Tensor,
    min: Tensor,
    max: Tensor,
    align_corners: bool = ...,
    half_pixel_centers: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def queue_close(handle: Tensor, cancel_pending_enqueues: bool = ..., name: Tensor = ...) -> Tensor: ...
def queue_close_v2(handle: Tensor, cancel_pending_enqueues: bool = ..., name: Tensor = ...) -> Tensor: ...
def queue_dequeue(handle: Tensor, component_types: Tensor, timeout_ms: float = ..., name: Tensor = ...) -> Tensor: ...
def queue_dequeue_many(
    handle: Tensor,
    n: Tensor,
    component_types: Tensor,
    timeout_ms: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def queue_dequeue_many_v2(
    handle: Tensor,
    n: Tensor,
    component_types: Tensor,
    timeout_ms: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def queue_dequeue_up_to(
    handle: Tensor,
    n: Tensor,
    component_types: Tensor,
    timeout_ms: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def queue_dequeue_up_to_v2(
    handle: Tensor,
    n: Tensor,
    component_types: Tensor,
    timeout_ms: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def queue_dequeue_v2(
    handle: Tensor,
    component_types: Tensor,
    timeout_ms: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def queue_enqueue(handle: Tensor, components: Tensor, timeout_ms: float = ..., name: Tensor = ...) -> Tensor: ...
def queue_enqueue_many(handle: Tensor, components: Tensor, timeout_ms: float = ..., name: Tensor = ...) -> Tensor: ...
def queue_enqueue_many_v2(
    handle: Tensor,
    components: Tensor,
    timeout_ms: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def queue_enqueue_v2(handle: Tensor, components: Tensor, timeout_ms: float = ..., name: Tensor = ...) -> Tensor: ...
def queue_is_closed(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def queue_is_closed_v2(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def queue_size(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def queue_size_v2(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def ragged_bincount(
    splits: Tensor,
    values: Tensor,
    size: Tensor,
    weights: Tensor,
    binary_output: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_count_sparse_output(
    splits: Tensor,
    values: Tensor,
    weights: Tensor,
    binary_output: int,
    minlength: float = ...,
    maxlength: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_cross(
    ragged_values: Tensor,
    ragged_row_splits: Tensor,
    sparse_indices: Tensor,
    sparse_values: Tensor,
    sparse_shape: Tensor,
    dense_inputs: Tensor,
    input_order: str,
    hashed_output: bool,
    num_buckets: int,
    hash_key: int,
    out_values_type: Tensor,
    out_row_splits_type: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_fill_empty_rows(
    value_rowids: Tensor,
    values: Tensor,
    nrows: Tensor,
    default_value: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_fill_empty_rows_grad(reverse_index_map: Tensor, grad_values: Tensor, name: Tensor = ...) -> Tensor: ...
def ragged_gather(
    params_nested_splits: Tensor,
    params_dense_values: Tensor,
    indices: Tensor,
    OUTPUT_RAGGED_RANK: int,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_range(
    starts: Tensor,
    limits: Tensor,
    deltas: Tensor,
    Tsplits: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_tensor_from_variant(
    encoded_ragged: Tensor,
    input_ragged_rank: int,
    output_ragged_rank: int,
    Tvalues: Tensor,
    Tsplits: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_tensor_to_sparse(rt_nested_splits: Tensor, rt_dense_values: Tensor, name: Tensor = ...) -> Tensor: ...
def ragged_tensor_to_tensor(
    shape: Tensor,
    row_partition_tensors: Tensor,
    values: Tensor,
    row_partition_types: Tensor,
    default_value: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_tensor_to_variant(
    rt_nested_splits: Tensor,
    rt_dense_values: Tensor,
    batched_input: bool,
    name: Tensor = ...,
) -> Tensor: ...
def ragged_tensor_to_variant_gradient(
    encoded_ragged_grad: Tensor,
    row_splits: Tensor,
    dense_values_shape: Tensor,
    Tvalues: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def random_brightness(image: Tensor, max_delta: float, seed: int = ...) -> Tensor: ...
def random_contrast(image: Tensor, lower: float, upper: float, seed: int = ...) -> Tensor: ...
def random_crop(value: Tensor, size: Tensor, seed: int = ..., name: Tensor = ...) -> Tensor: ...
def random_dataset(
    seed: Tensor,
    seed2: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def random_dataset_v2(
    seed: Tensor,
    seed2: Tensor,
    seed_generator: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    rerandomize_each_iteration: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def random_flip_left_right(image: Tensor, seed: int = ...) -> Tensor: ...
def random_flip_up_down(image: Tensor, seed: int = ...) -> Tensor: ...
def random_gamma(shape: Tensor, alpha: Tensor, seed: int = ..., seed2: int = ..., name: Tensor = ...) -> Tensor: ...
def random_gamma_grad(alpha: Tensor, sample: Tensor, name: Tensor = ...) -> Tensor: ...
def random_hue(image: Tensor, max_delta: float, seed: Tensor = ...) -> Tensor: ...
def random_index_shuffle(
    index: Tensor,
    seed: Tensor,
    max_index: Tensor,
    rounds: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def random_jpeg_quality(
    image: Tensor,
    min_jpeg_quality: Tensor,
    max_jpeg_quality: Tensor,
    seed: Tensor = ...,
) -> Tensor: ...
def random_poisson(shape: Tensor, rate: Tensor, seed: int = ..., seed2: int = ..., name: Tensor = ...) -> Tensor: ...
def random_poisson_v2(
    shape: Tensor,
    rate: Tensor,
    seed: int = ...,
    seed2: int = ...,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def random_saturation(image: Tensor, lower: float, upper: float, seed: Tensor = ...) -> Tensor: ...
def random_shuffle(value: Tensor, seed: int = ..., seed2: int = ..., name: Tensor = ...) -> Tensor: ...
def random_shuffle_queue(
    component_types: Tensor,
    shapes: str = ...,
    capacity: int = ...,
    min_after_dequeue: int = ...,
    seed: int = ...,
    seed2: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def random_shuffle_queue_v2(
    component_types: Tensor,
    shapes: str = ...,
    capacity: int = ...,
    min_after_dequeue: int = ...,
    seed: int = ...,
    seed2: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def random_standard_normal(
    shape: Tensor,
    dtype: Tensor,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def random_uniform(shape: Tensor, dtype: Tensor, seed: int = ..., seed2: int = ..., name: Tensor = ...) -> Tensor: ...
def random_uniform_int(
    shape: Tensor,
    minval: Tensor,
    maxval: Tensor,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def range(start: int = ..., limit: str = ..., delta: int = ..., dtype: Tensor = ..., name: str = ...) -> Tensor: ...
def range_dataset(
    start: Tensor,
    stop: Tensor,
    step: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    replicate_on_split: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def rank(input: Tensor, name: Tensor = ...) -> Tensor: ...
def read_file(filename: Tensor, name: Tensor = ...) -> Tensor: ...
def read_variable_op(resource: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def read_variable_xla_split_nd(
    resource: Tensor,
    T: Tensor,
    N: int,
    num_splits: Tensor,
    paddings: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def reader_num_records_produced(reader_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_num_records_produced_v2(reader_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_num_work_units_completed(reader_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_num_work_units_completed_v2(reader_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_read(reader_handle: Tensor, queue_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_read_up_to(
    reader_handle: Tensor,
    queue_handle: Tensor,
    num_records: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def reader_read_up_to_v2(
    reader_handle: Tensor,
    queue_handle: Tensor,
    num_records: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def reader_read_v2(reader_handle: Tensor, queue_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_reset(reader_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_reset_v2(reader_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_restore_state(reader_handle: Tensor, state: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_restore_state_v2(reader_handle: Tensor, state: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_serialize_state(reader_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def reader_serialize_state_v2(reader_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def real(input: Tensor, name: Tensor = ...) -> Tensor: ...
def real_div(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def rebatch_dataset(
    input_dataset: Tensor,
    num_replicas: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    use_fallback: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def rebatch_dataset_v2(
    input_dataset: Tensor,
    batch_sizes: Tensor,
    drop_remainder: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def reciprocal(x: Tensor, name: Tensor = ...) -> Tensor: ...
def reciprocal_grad(y: Tensor, dy: Tensor, name: Tensor = ...) -> Tensor: ...
def reciprocal_no_nan(x: Tensor, name: Tensor = ...) -> Tensor: ...
def recompute_grad(f: Tensor) -> Tensor: ...
def record_input(
    file_pattern: str,
    file_random_seed: int = ...,
    file_shuffle_shift_ratio: Tensor = ...,
    file_buffer_size: int = ...,
    file_parallelism: int = ...,
    batch_size: int = ...,
    compression_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def recv(
    tensor_type: Tensor,
    tensor_name: str,
    send_device: str,
    send_device_incarnation: int,
    recv_device: str,
    client_terminated: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def recv_tpu_embedding_activations(num_outputs: int, config: str, name: Tensor = ...) -> Tensor: ...
def reduce_all(input_tensor: bool, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_any(input_tensor: bool, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_dataset(
    input_dataset: Tensor,
    initial_state: Tensor,
    other_arguments: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    use_inter_op_parallelism: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def reduce_euclidean_norm(
    input_tensor: Tensor,
    axis: Tensor = ...,
    keepdims: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def reduce_join(
    inputs: Tensor,
    reduction_indices: Tensor,
    keep_dims: bool = ...,
    separator: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def reduce_logsumexp(input_tensor: Tensor, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_max(input_tensor: Tensor, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_mean(input_tensor: Tensor, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_min(input_tensor: Tensor, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_prod(input_tensor: Tensor, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_std(input_tensor: Tensor, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_sum(input_tensor: Tensor, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def reduce_variance(input_tensor: Tensor, axis: Tensor = ..., keepdims: bool = ..., name: Tensor = ...) -> Tensor: ...
def ref_enter(
    data: Tensor,
    frame_name: str,
    is_constant: bool = ...,
    parallel_iterations: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def ref_exit(data: Tensor, name: Tensor = ...) -> Tensor: ...
def ref_identity(input: Tensor, name: Tensor = ...) -> Tensor: ...
def ref_merge(inputs: Tensor, name: Tensor = ...) -> Tensor: ...
def ref_next_iteration(data: Tensor, name: Tensor = ...) -> Tensor: ...
def ref_select(index: Tensor, inputs: Tensor, name: Tensor = ...) -> Tensor: ...
def ref_switch(data: Tensor, pred: Tensor, name: Tensor = ...) -> Tensor: ...
def regex_full_match(input: Tensor, pattern: Tensor, name: Tensor = ...) -> Tensor: ...
def regex_replace(
    input: Tensor,
    pattern: Tensor,
    rewrite: Tensor,
    replace_global: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def register_dataset(
    dataset: Tensor,
    address: Tensor,
    protocol: Tensor,
    external_state_policy: int,
    element_spec: str = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def register_dataset_v2(
    dataset: Tensor,
    address: Tensor,
    protocol: Tensor,
    external_state_policy: int,
    element_spec: str = ...,
    requested_dataset_id: str = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def register_tensor_conversion_function(
    base_type: Tensor,
    conversion_func: Tensor,
    priority: Tensor = ...,
) -> Tensor: ...
def relu6(features: Tensor, name: Tensor = ...) -> Tensor: ...
def relu6_grad(gradients: Tensor, features: Tensor, name: Tensor = ...) -> Tensor: ...
def relu_grad(gradients: Tensor, features: Tensor, name: Tensor = ...) -> Tensor: ...
def remote_call(target: Tensor, args: Tensor, Tout: Tensor, f: Tensor, name: Tensor = ...) -> Tensor: ...
def repeat(input: Tensor, repeats: int, axis: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def repeat_dataset(
    input_dataset: Tensor,
    count: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def requantization_range(input: Tensor, input_min: Tensor, input_max: Tensor, name: Tensor = ...) -> Tensor: ...
def requantization_range_per_channel(
    input: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    clip_value_max: float,
    name: Tensor = ...,
) -> Tensor: ...
def requantize(
    input: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    requested_output_min: Tensor,
    requested_output_max: Tensor,
    out_type: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def requantize_per_channel(
    input: Tensor,
    input_min: Tensor,
    input_max: Tensor,
    requested_output_min: Tensor,
    requested_output_max: Tensor,
    out_type: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def required_space_to_batch_paddings(
    input_shape: Tensor,
    block_shape: Tensor,
    base_paddings: Tensor = ...,
    name: str = ...,
) -> Tensor: ...
def reshape(tensor: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def resize_area(images: Tensor, size: Tensor, align_corners: bool = ..., name: Tensor = ...) -> Tensor: ...
def resize_bicubic(
    images: Tensor,
    size: Tensor,
    align_corners: bool = ...,
    half_pixel_centers: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resize_bicubic_grad(
    grads: Tensor,
    original_image: Tensor,
    align_corners: bool = ...,
    half_pixel_centers: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resize_bilinear(
    images: Tensor,
    size: Tensor,
    align_corners: bool = ...,
    half_pixel_centers: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resize_bilinear_grad(
    grads: Tensor,
    original_image: Tensor,
    align_corners: bool = ...,
    half_pixel_centers: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resize_image_with_crop_or_pad(image: Tensor, target_height: Tensor, target_width: Tensor) -> Tensor: ...
def resize_image_with_pad_v2(
    image: Tensor,
    target_height: Tensor,
    target_width: Tensor,
    method: Tensor = ...,
    antialias: bool = ...,
) -> Tensor: ...
def resize_images_v2(
    images: Tensor,
    size: Tensor,
    method: str = ...,
    preserve_aspect_ratio: bool = ...,
    antialias: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resize_nearest_neighbor(
    images: Tensor,
    size: Tensor,
    align_corners: bool = ...,
    half_pixel_centers: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resize_nearest_neighbor_grad(
    grads: Tensor,
    size: Tensor,
    align_corners: bool = ...,
    half_pixel_centers: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_accumulator_apply_gradient(
    handle: Tensor,
    local_step: Tensor,
    gradient: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def resource_accumulator_num_accumulated(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_accumulator_set_global_step(handle: Tensor, new_global_step: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_accumulator_take_gradient(
    handle: Tensor,
    num_required: Tensor,
    dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_ada_max(
    var: Tensor,
    m: Tensor,
    v: Tensor,
    beta1_power: Tensor,
    lr: Tensor,
    beta1: Tensor,
    beta2: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_adadelta(
    var: Tensor,
    accum: Tensor,
    accum_update: Tensor,
    lr: Tensor,
    rho: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_adagrad(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    update_slots: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_adagrad_da(
    var: Tensor,
    gradient_accumulator: Tensor,
    gradient_squared_accumulator: Tensor,
    grad: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    global_step: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_adagrad_v2(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    update_slots: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_adam(
    var: Tensor,
    m: Tensor,
    v: Tensor,
    beta1_power: Tensor,
    beta2_power: Tensor,
    lr: Tensor,
    beta1: Tensor,
    beta2: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    use_nesterov: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_adam_with_amsgrad(
    var: Tensor,
    m: Tensor,
    v: Tensor,
    vhat: Tensor,
    beta1_power: Tensor,
    beta2_power: Tensor,
    lr: Tensor,
    beta1: Tensor,
    beta2: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_add_sign(
    var: Tensor,
    m: Tensor,
    lr: Tensor,
    alpha: Tensor,
    sign_decay: Tensor,
    beta: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_centered_rms_prop(
    var: Tensor,
    mg: Tensor,
    ms: Tensor,
    mom: Tensor,
    lr: Tensor,
    rho: Tensor,
    momentum: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_ftrl(
    var: Tensor,
    accum: Tensor,
    linear: Tensor,
    grad: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    lr_power: Tensor,
    use_locking: bool = ...,
    multiply_linear_by_lr: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_ftrl_v2(
    var: Tensor,
    accum: Tensor,
    linear: Tensor,
    grad: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    l2_shrinkage: Tensor,
    lr_power: Tensor,
    use_locking: bool = ...,
    multiply_linear_by_lr: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_gradient_descent(
    var: Tensor,
    alpha: Tensor,
    delta: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_keras_momentum(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    momentum: Tensor,
    use_locking: bool = ...,
    use_nesterov: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_momentum(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    momentum: Tensor,
    use_locking: bool = ...,
    use_nesterov: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_power_sign(
    var: Tensor,
    m: Tensor,
    lr: Tensor,
    logbase: Tensor,
    sign_decay: Tensor,
    beta: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_proximal_adagrad(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_proximal_gradient_descent(
    var: Tensor,
    alpha: Tensor,
    l1: Tensor,
    l2: Tensor,
    delta: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_apply_rms_prop(
    var: Tensor,
    ms: Tensor,
    mom: Tensor,
    lr: Tensor,
    rho: Tensor,
    momentum: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_conditional_accumulator(
    dtype: Tensor,
    shape: Tensor,
    container: str = ...,
    shared_name: str = ...,
    reduction_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_count_up_to(resource: Tensor, limit: int, T: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_gather(
    resource: Tensor,
    indices: Tensor,
    dtype: Tensor,
    batch_dims: int = ...,
    validate_indices: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_gather_nd(resource: Tensor, indices: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_scatter_add(resource: Tensor, indices: Tensor, updates: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_scatter_div(resource: Tensor, indices: Tensor, updates: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_scatter_max(resource: Tensor, indices: Tensor, updates: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_scatter_min(resource: Tensor, indices: Tensor, updates: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_scatter_mul(resource: Tensor, indices: Tensor, updates: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_scatter_nd_add(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_scatter_nd_max(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_scatter_nd_min(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_scatter_nd_sub(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_scatter_nd_update(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_scatter_sub(resource: Tensor, indices: Tensor, updates: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_scatter_update(resource: Tensor, indices: Tensor, updates: Tensor, name: Tensor = ...) -> Tensor: ...
def resource_sparse_apply_adadelta(
    var: Tensor,
    accum: Tensor,
    accum_update: Tensor,
    lr: Tensor,
    rho: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_adagrad(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    update_slots: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_adagrad_da(
    var: Tensor,
    gradient_accumulator: Tensor,
    gradient_squared_accumulator: Tensor,
    grad: Tensor,
    indices: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    global_step: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_adagrad_v2(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    update_slots: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_centered_rms_prop(
    var: Tensor,
    mg: Tensor,
    ms: Tensor,
    mom: Tensor,
    lr: Tensor,
    rho: Tensor,
    momentum: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_ftrl(
    var: Tensor,
    accum: Tensor,
    linear: Tensor,
    grad: Tensor,
    indices: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    lr_power: Tensor,
    use_locking: bool = ...,
    multiply_linear_by_lr: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_ftrl_v2(
    var: Tensor,
    accum: Tensor,
    linear: Tensor,
    grad: Tensor,
    indices: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    l2_shrinkage: Tensor,
    lr_power: Tensor,
    use_locking: bool = ...,
    multiply_linear_by_lr: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_keras_momentum(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    indices: Tensor,
    momentum: Tensor,
    use_locking: bool = ...,
    use_nesterov: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_momentum(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    indices: Tensor,
    momentum: Tensor,
    use_locking: bool = ...,
    use_nesterov: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_proximal_adagrad(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_proximal_gradient_descent(
    var: Tensor,
    alpha: Tensor,
    l1: Tensor,
    l2: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_sparse_apply_rms_prop(
    var: Tensor,
    ms: Tensor,
    mom: Tensor,
    lr: Tensor,
    rho: Tensor,
    momentum: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def resource_strided_slice_assign(
    ref: Tensor,
    begin: Tensor,
    end: Tensor,
    strides: Tensor,
    value: Tensor,
    begin_mask: int = ...,
    end_mask: int = ...,
    ellipsis_mask: int = ...,
    new_axis_mask: int = ...,
    shrink_axis_mask: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def restore(
    file_pattern: Tensor,
    tensor_name: Tensor,
    dt: Tensor,
    preferred_shard: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def restore_slice(
    file_pattern: Tensor,
    tensor_name: Tensor,
    shape_and_slice: Tensor,
    dt: Tensor,
    preferred_shard: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def restore_v2(
    prefix: Tensor,
    tensor_names: Tensor,
    shape_and_slices: Tensor,
    dtypes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_adadelta_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_adagrad_momentum_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_adagrad_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_adam_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_centered_rms_prop_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_frequency_estimator_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_ftrl_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_mdl_adagrad_light_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_momentum_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_proximal_adagrad_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_proximal_yogi_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_rms_prop_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def retrieve_tpu_embedding_stochastic_gradient_descent_parameters(
    num_shards: int,
    shard_id: int,
    table_id: float = ...,
    table_name: str = ...,
    config: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def reverse(tensor: Tensor, dims: Tensor, name: Tensor = ...) -> Tensor: ...
def reverse_sequence(
    input: Tensor,
    seq_lengths: Tensor,
    seq_dim: int,
    batch_dim: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def reverse_sequence_v2(
    input: Tensor,
    seq_lengths: Tensor,
    seq_axis: Tensor = ...,
    batch_axis: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def reverse_v2(tensor: Tensor, axis: Tensor, name: Tensor = ...) -> Tensor: ...
def rewrite_dataset(
    input_dataset: Tensor,
    rewrite_name: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def rfft(input: Tensor, fft_length: Tensor, Tcomplex: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def rfft2d(input: Tensor, fft_length: Tensor, Tcomplex: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def rfft3d(input: Tensor, fft_length: Tensor, Tcomplex: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def rfftnd(input: Tensor, fft_length: Tensor, axes: Tensor, Tcomplex: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def rgb_to_grayscale(images: Tensor, name: Tensor = ...) -> Tensor: ...
def rgb_to_hsv(images: Tensor, name: Tensor = ...) -> Tensor: ...
def rgb_to_yiq(images: Tensor) -> Tensor: ...
def rgb_to_yuv(images: Tensor) -> Tensor: ...
def right_shift(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def rint(x: Tensor, name: Tensor = ...) -> Tensor: ...
def rng_read_and_skip(resource: Tensor, alg: Tensor, delta: Tensor, name: Tensor = ...) -> Tensor: ...
def rng_skip(resource: Tensor, algorithm: Tensor, delta: Tensor, name: Tensor = ...) -> Tensor: ...
def roll(input: Tensor, shift: Tensor, axis: Tensor, name: Tensor = ...) -> Tensor: ...
def rot90(image: Tensor, k: int = ..., name: Tensor = ...) -> Tensor: ...
def round(x: Tensor, name: Tensor = ...) -> Tensor: ...
def rsqrt(x: Tensor, name: Tensor = ...) -> Tensor: ...
def rsqrt_grad(y: Tensor, dy: Tensor, name: Tensor = ...) -> Tensor: ...
def safe_embedding_lookup_sparse_v2(
    embedding_weights: Tensor,
    sparse_ids: Tensor,
    sparse_weights: float = ...,
    combiner: str = ...,
    default_id: str = ...,
    max_norm: Tensor = ...,
    name: Tensor = ...,
    allow_fast_lookup: bool = ...,
) -> Tensor: ...
def sample_distorted_bounding_box(
    image_size: Tensor,
    bounding_boxes: Tensor,
    seed: int = ...,
    seed2: int = ...,
    min_object_covered: float = ...,
    aspect_ratio_range: str = ...,
    area_range: str = ...,
    max_attempts: int = ...,
    use_image_if_no_bounding_boxes: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sample_distorted_bounding_box_v2(
    image_size: Tensor,
    bounding_boxes: Tensor,
    seed: int = ...,
    min_object_covered: float = ...,
    aspect_ratio_range: str = ...,
    area_range: str = ...,
    max_attempts: int = ...,
    use_image_if_no_bounding_boxes: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sampled_softmax_loss_v2(
    weights: Tensor,
    biases: Tensor,
    labels: Tensor,
    inputs: Tensor,
    num_sampled: Tensor,
    num_classes: Tensor,
    num_true: int = ...,
    sampled_values: Tensor = ...,
    remove_accidental_hits: bool = ...,
    seed: Tensor = ...,
    name: str = ...,
) -> Tensor: ...
def sampling_dataset(
    input_dataset: Tensor,
    rate: Tensor,
    seed: Tensor,
    seed2: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def saturate_cast(value: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def save(filename: Tensor, tensor_names: Tensor, data: Tensor, name: Tensor = ...) -> Tensor: ...
def save_dataset(
    input_dataset: Tensor,
    path: Tensor,
    shard_func_other_args: Tensor,
    shard_func: Tensor,
    compression: str = ...,
    use_shard_func: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def save_dataset_v2(
    input_dataset: Tensor,
    path: Tensor,
    shard_func_other_args: Tensor,
    shard_func: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    compression: str = ...,
    use_shard_func: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def save_slices(
    filename: Tensor,
    tensor_names: Tensor,
    shapes_and_slices: Tensor,
    data: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def save_v2(
    prefix: Tensor,
    tensor_names: Tensor,
    shape_and_slices: Tensor,
    tensors: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def scalar_mul_v2(scalar: Tensor, x: Tensor, name: Tensor = ...) -> Tensor: ...
def scalar_summary(tags: Tensor, values: Tensor, name: Tensor = ...) -> Tensor: ...
def scale_and_translate(
    images: Tensor,
    size: Tensor,
    scale: Tensor,
    translation: Tensor,
    kernel_type: str = ...,
    antialias: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scale_and_translate_grad(
    grads: Tensor,
    original_image: Tensor,
    scale: Tensor,
    translation: Tensor,
    kernel_type: str = ...,
    antialias: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scale_regularization_loss(regularization_loss: Tensor) -> Tensor: ...
def scan_dataset(
    input_dataset: Tensor,
    initial_state: Tensor,
    other_arguments: Tensor,
    f: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    preserve_cardinality: bool = ...,
    use_default_device: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scan_v2(
    fn: Tensor,
    elems: Tensor,
    initializer: Tensor = ...,
    parallel_iterations: int = ...,
    back_prop: bool = ...,
    swap_memory: bool = ...,
    infer_shape: bool = ...,
    reverse: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_add(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_div(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_max(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_min(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_mul(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_nd(
    indices: Tensor,
    updates: Tensor,
    shape: Tensor,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_nd_add(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_nd_max(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_nd_min(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_nd_non_aliasing_add(
    input: Tensor,
    indices: Tensor,
    updates: Tensor,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_nd_sub(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_nd_update(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_sub(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def scatter_update(
    ref: Tensor,
    indices: Tensor,
    updates: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sdca_fprint(input: Tensor, name: Tensor = ...) -> Tensor: ...
def sdca_optimizer(
    sparse_example_indices: Tensor,
    sparse_feature_indices: Tensor,
    sparse_feature_values: Tensor,
    dense_features: Tensor,
    example_weights: Tensor,
    example_labels: Tensor,
    sparse_indices: Tensor,
    sparse_weights: Tensor,
    dense_weights: Tensor,
    example_state_data: Tensor,
    loss_type: str,
    l1: float,
    l2: float,
    num_loss_partitions: int,
    num_inner_iterations: int,
    adaptative: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sdca_optimizer_v2(
    sparse_example_indices: Tensor,
    sparse_feature_indices: Tensor,
    sparse_feature_values: Tensor,
    dense_features: Tensor,
    example_weights: Tensor,
    example_labels: Tensor,
    sparse_indices: Tensor,
    sparse_weights: Tensor,
    dense_weights: Tensor,
    example_state_data: Tensor,
    loss_type: str,
    l1: float,
    l2: float,
    num_loss_partitions: int,
    num_inner_iterations: int,
    adaptive: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sdca_shrink_l1(weights: Tensor, l1: float, l2: float, name: Tensor = ...) -> Tensor: ...
def searchsorted(
    sorted_sequence: Tensor,
    values: Tensor,
    side: str = ...,
    out_type: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def segment_max(data: Tensor, segment_ids: Tensor, name: Tensor = ...) -> Tensor: ...
def segment_max_v2(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def segment_mean(data: Tensor, segment_ids: Tensor, name: Tensor = ...) -> Tensor: ...
def segment_min(data: Tensor, segment_ids: Tensor, name: Tensor = ...) -> Tensor: ...
def segment_min_v2(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def segment_prod(data: Tensor, segment_ids: Tensor, name: Tensor = ...) -> Tensor: ...
def segment_prod_v2(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def segment_sum(data: Tensor, segment_ids: Tensor, name: Tensor = ...) -> Tensor: ...
def segment_sum_v2(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def select(condition: Tensor, x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def select_v2(condition: Tensor, t: Tensor, e: Tensor, name: Tensor = ...) -> Tensor: ...
def self_adjoint_eig(tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def self_adjoint_eig_v2(input: Tensor, compute_v: bool = ..., name: Tensor = ...) -> Tensor: ...
def self_adjoint_eigvals(tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def selu_grad(gradients: Tensor, outputs: Tensor, name: Tensor = ...) -> Tensor: ...
def send(
    tensor: Tensor,
    tensor_name: str,
    send_device: str,
    send_device_incarnation: int,
    recv_device: str,
    client_terminated: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def send_tpu_embedding_gradients(inputs: Tensor, learning_rates: Tensor, config: str, name: Tensor = ...) -> Tensor: ...
def separable_conv2d_v2(
    input: Tensor,
    depthwise_filter: Tensor,
    pointwise_filter: Tensor,
    strides: Tensor,
    padding: Tensor,
    data_format: Tensor = ...,
    dilations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sequence_mask(lengths: int, maxlen: Tensor = ..., dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def serialize_iterator(resource_handle: Tensor, external_state_policy: int = ..., name: Tensor = ...) -> Tensor: ...
def serialize_many_sparse(
    sparse_indices: Tensor,
    sparse_values: Tensor,
    sparse_shape: Tensor,
    out_type: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def serialize_sparse(
    sparse_indices: Tensor,
    sparse_values: Tensor,
    sparse_shape: Tensor,
    out_type: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def serialize_tensor(tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def set_size(
    set_indices: Tensor,
    set_values: Tensor,
    set_shape: Tensor,
    validate_indices: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def set_stats_aggregator_dataset(
    input_dataset: Tensor,
    stats_aggregator: Tensor,
    tag: Tensor,
    counter_prefix: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def shape(input: Tensor, out_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def shape_n(input: Tensor, out_type: str = ..., name: Tensor = ...) -> Tensor: ...
def shape_v2(input: Tensor, out_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def shard_dataset(
    input_dataset: Tensor,
    num_shards: Tensor,
    index: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    require_non_empty: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sharded_filename(basename: Tensor, shard: Tensor, num_shards: Tensor, name: Tensor = ...) -> Tensor: ...
def sharded_filespec(basename: Tensor, num_shards: Tensor, name: Tensor = ...) -> Tensor: ...
def shuffle_and_repeat_dataset(
    input_dataset: Tensor,
    buffer_size: Tensor,
    seed: Tensor,
    seed2: Tensor,
    count: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    reshuffle_each_iteration: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def shuffle_and_repeat_dataset_v2(
    input_dataset: Tensor,
    buffer_size: Tensor,
    seed: Tensor,
    seed2: Tensor,
    count: Tensor,
    seed_generator: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    reshuffle_each_iteration: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def shuffle_dataset(
    input_dataset: Tensor,
    buffer_size: Tensor,
    seed: Tensor,
    seed2: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    reshuffle_each_iteration: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def shuffle_dataset_v2(
    input_dataset: Tensor,
    buffer_size: Tensor,
    seed_generator: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def shuffle_dataset_v3(
    input_dataset: Tensor,
    buffer_size: Tensor,
    seed: Tensor,
    seed2: Tensor,
    seed_generator: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    reshuffle_each_iteration: bool = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def shutdown_distributed_tpu(name: Tensor = ...) -> Tensor: ...
def sigmoid_cross_entropy_with_logits_v2(labels: Tensor = ..., logits: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def sigmoid_grad(y: Tensor, dy: Tensor, name: Tensor = ...) -> Tensor: ...
def sign(x: Tensor, name: Tensor = ...) -> Tensor: ...
def sin(x: Tensor, name: Tensor = ...) -> Tensor: ...
def sinh(x: Tensor, name: Tensor = ...) -> Tensor: ...
def size(input: Tensor, out_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def size_v2(input: Tensor, out_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def skip_dataset(
    input_dataset: Tensor,
    count: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sleep_dataset(
    input_dataset: Tensor,
    sleep_microseconds: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def slice(input_: Tensor, begin: Tensor, size: Tensor, name: Tensor = ...) -> Tensor: ...
def sliding_window_dataset(
    input_dataset: Tensor,
    window_size: Tensor,
    window_shift: Tensor,
    window_stride: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    drop_remainder: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def snapshot(input: Tensor, name: Tensor = ...) -> Tensor: ...
def snapshot_chunk_dataset(
    chunk_file: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    compression: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def snapshot_dataset(
    input_dataset: Tensor,
    path: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    compression: str = ...,
    reader_path_prefix: str = ...,
    writer_path_prefix: str = ...,
    shard_size_bytes: int = ...,
    pending_snapshot_expiry_seconds: int = ...,
    num_reader_threads: int = ...,
    reader_buffer_size: int = ...,
    num_writer_threads: int = ...,
    writer_buffer_size: int = ...,
    shuffle_on_read: bool = ...,
    seed: int = ...,
    seed2: int = ...,
    mode: str = ...,
    snapshot_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def snapshot_dataset_reader(
    shard_dir: Tensor,
    start_index: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    version: int,
    compression: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def snapshot_dataset_v2(
    input_dataset: Tensor,
    path: Tensor,
    reader_func_other_args: Tensor,
    shard_func_other_args: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    reader_func: Tensor,
    shard_func: Tensor,
    compression: str = ...,
    reader_prefix: str = ...,
    writer_prefix: str = ...,
    hash_valid: bool = ...,
    hash: int = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def snapshot_nested_dataset_reader(
    inputs: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sobel_edges(image: Tensor) -> Tensor: ...
def sobol_sample(
    dim: Tensor,
    num_results: Tensor,
    skip: Tensor = ...,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def softmax(logits: Tensor, name: Tensor = ...) -> Tensor: ...
def softmax_cross_entropy_with_logits(features: Tensor, labels: Tensor, name: Tensor = ...) -> Tensor: ...
def softmax_cross_entropy_with_logits_v2(
    labels: Tensor,
    logits: Tensor,
    axis: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def softplus(features: Tensor, name: Tensor = ...) -> Tensor: ...
def softplus_grad(gradients: Tensor, features: Tensor, name: Tensor = ...) -> Tensor: ...
def softsign(features: Tensor, name: Tensor = ...) -> Tensor: ...
def softsign_grad(gradients: Tensor, features: Tensor, name: Tensor = ...) -> Tensor: ...
def sort(values: Tensor, axis: int = ..., direction: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def sort_list_of_sparse_core_coo_tensors(
    row_ids_list: Tensor,
    col_ids_list: Tensor,
    gains_list: Tensor,
    sample_count_list: Tensor,
    col_offset_list: Tensor,
    num_replica: int,
    table_vocab_size: int,
    feature_width: int,
    num_sc_per_chip: int,
    max_ids_per_sparse_core: int,
    max_unique_ids_per_sparse_core: int,
    table_name: str,
    name: Tensor = ...,
) -> Tensor: ...
def space_to_batch(input: Tensor, paddings: Tensor, block_size: int, name: Tensor = ...) -> Tensor: ...
def space_to_batch_nd(input: Tensor, block_shape: Tensor, paddings: Tensor, name: Tensor = ...) -> Tensor: ...
def space_to_batch_v2(input: Tensor, block_shape: Tensor, paddings: Tensor, name: Tensor = ...) -> Tensor: ...
def space_to_depth(input: Tensor, block_size: int, data_format: str = ..., name: Tensor = ...) -> Tensor: ...
def space_to_depth_v2(input: Tensor, block_size: Tensor, data_format: str = ..., name: Tensor = ...) -> Tensor: ...
def sparse_accumulator_apply_gradient(
    handle: Tensor,
    local_step: Tensor,
    gradient_indices: Tensor,
    gradient_values: Tensor,
    gradient_shape: Tensor,
    has_known_shape: bool,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_accumulator_take_gradient(
    handle: Tensor,
    num_required: Tensor,
    dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_add(
    a_indices: Tensor,
    a_values: Tensor,
    a_shape: Tensor,
    b_indices: Tensor,
    b_values: Tensor,
    b_shape: Tensor,
    thresh: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_add_grad(
    backprop_val_grad: Tensor,
    a_indices: Tensor,
    b_indices: Tensor,
    sum_indices: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_adadelta(
    var: Tensor,
    accum: Tensor,
    accum_update: Tensor,
    lr: Tensor,
    rho: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_adagrad(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    update_slots: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_adagrad_da(
    var: Tensor,
    gradient_accumulator: Tensor,
    gradient_squared_accumulator: Tensor,
    grad: Tensor,
    indices: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    global_step: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_adagrad_v2(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    update_slots: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_centered_rms_prop(
    var: Tensor,
    mg: Tensor,
    ms: Tensor,
    mom: Tensor,
    lr: Tensor,
    rho: Tensor,
    momentum: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_ftrl(
    var: Tensor,
    accum: Tensor,
    linear: Tensor,
    grad: Tensor,
    indices: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    lr_power: Tensor,
    use_locking: bool = ...,
    multiply_linear_by_lr: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_ftrl_v2(
    var: Tensor,
    accum: Tensor,
    linear: Tensor,
    grad: Tensor,
    indices: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    l2_shrinkage: Tensor,
    lr_power: Tensor,
    use_locking: bool = ...,
    multiply_linear_by_lr: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_momentum(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    grad: Tensor,
    indices: Tensor,
    momentum: Tensor,
    use_locking: bool = ...,
    use_nesterov: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_proximal_adagrad(
    var: Tensor,
    accum: Tensor,
    lr: Tensor,
    l1: Tensor,
    l2: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_proximal_gradient_descent(
    var: Tensor,
    alpha: Tensor,
    l1: Tensor,
    l2: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_apply_rms_prop(
    var: Tensor,
    ms: Tensor,
    mom: Tensor,
    lr: Tensor,
    rho: Tensor,
    momentum: Tensor,
    epsilon: Tensor,
    grad: Tensor,
    indices: Tensor,
    use_locking: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_bincount(
    indices: Tensor,
    values: Tensor,
    dense_shape: Tensor,
    size: Tensor,
    weights: Tensor,
    binary_output: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_concat(indices: Tensor, values: Tensor, shapes: Tensor, concat_dim: int, name: Tensor = ...) -> Tensor: ...
def sparse_conditional_accumulator(
    dtype: Tensor,
    shape: Tensor,
    container: str = ...,
    shared_name: str = ...,
    reduction_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_count_sparse_output(
    indices: Tensor,
    values: Tensor,
    dense_shape: Tensor,
    weights: Tensor,
    binary_output: int,
    minlength: float = ...,
    maxlength: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_cross(
    indices: Tensor,
    values: Tensor,
    shapes: Tensor,
    dense_inputs: Tensor,
    hashed_output: bool,
    num_buckets: bool,
    hash_key: int,
    out_type: Tensor,
    internal_type: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_cross_hashed(
    indices: Tensor,
    values: Tensor,
    shapes: Tensor,
    dense_inputs: Tensor,
    num_buckets: Tensor,
    strong_hash: Tensor,
    salt: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_cross_v2(
    indices: Tensor,
    values: Tensor,
    shapes: Tensor,
    dense_inputs: Tensor,
    sep: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_dense_cwise_add(
    sp_indices: Tensor,
    sp_values: Tensor,
    sp_shape: Tensor,
    dense: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_dense_cwise_div(
    sp_indices: Tensor,
    sp_values: Tensor,
    sp_shape: Tensor,
    dense: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_dense_cwise_mul(
    sp_indices: Tensor,
    sp_values: Tensor,
    sp_shape: Tensor,
    dense: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_fill_empty_rows(
    indices: Tensor,
    values: Tensor,
    dense_shape: Tensor,
    default_value: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_fill_empty_rows_grad(reverse_index_map: Tensor, grad_values: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_mat_mul(
    a: Tensor,
    b: Tensor,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    a_is_sparse: bool = ...,
    b_is_sparse: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_matrix_add(a: Tensor, b: Tensor, alpha: Tensor, beta: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_matrix_mat_mul(
    a: Tensor,
    b: Tensor,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    adjoint_a: bool = ...,
    adjoint_b: bool = ...,
    transpose_output: bool = ...,
    conjugate_output: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_matrix_mul(a: Tensor, b: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_matrix_nnz(sparse_matrix: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_matrix_ordering_amd(input: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_matrix_softmax(logits: Tensor, type: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_matrix_softmax_grad(softmax: Tensor, grad_softmax: Tensor, type: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_matrix_sparse_cholesky(input: Tensor, permutation: Tensor, type: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_matrix_sparse_mat_mul(
    a: Tensor,
    b: Tensor,
    type: Tensor,
    transpose_a: bool = ...,
    transpose_b: bool = ...,
    adjoint_a: bool = ...,
    adjoint_b: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_matrix_transpose(input: Tensor, type: Tensor, conjugate: bool = ..., name: Tensor = ...) -> Tensor: ...
def sparse_matrix_zeros(dense_shape: Tensor, type: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_reduce_max(
    input_indices: Tensor,
    input_values: Tensor,
    input_shape: Tensor,
    reduction_axes: Tensor,
    keep_dims: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_reduce_max_sparse(
    input_indices: Tensor,
    input_values: Tensor,
    input_shape: Tensor,
    reduction_axes: Tensor,
    keep_dims: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_reduce_sum(
    input_indices: Tensor,
    input_values: Tensor,
    input_shape: Tensor,
    reduction_axes: Tensor,
    keep_dims: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_reduce_sum_sparse(
    input_indices: Tensor,
    input_values: Tensor,
    input_shape: Tensor,
    reduction_axes: Tensor,
    keep_dims: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_reorder(input_indices: Tensor, input_values: Tensor, input_shape: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_reshape(input_indices: Tensor, input_shape: Tensor, new_shape: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_segment_mean(
    data: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    sparse_gradient: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_mean_grad(
    grad: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    output_dim0: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_mean_grad_v2(
    grad: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    dense_output_dim0: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_mean_with_num_segments(
    data: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    num_segments: Tensor,
    sparse_gradient: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_sqrt_n(
    data: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    sparse_gradient: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_sqrt_n_grad(
    grad: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    output_dim0: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_sqrt_n_grad_v2(
    grad: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    dense_output_dim0: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_sqrt_n_with_num_segments(
    data: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    num_segments: Tensor,
    sparse_gradient: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_sum(
    data: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    sparse_gradient: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_sum_grad(
    grad: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    output_dim0: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_sum_grad_v2(
    grad: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    dense_output_dim0: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_segment_sum_with_num_segments(
    data: Tensor,
    indices: Tensor,
    segment_ids: Tensor,
    num_segments: Tensor,
    sparse_gradient: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_slice(
    indices: Tensor,
    values: Tensor,
    shape: Tensor,
    start: Tensor,
    size: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_slice_grad(
    backprop_val_grad: Tensor,
    input_indices: Tensor,
    input_start: Tensor,
    output_indices: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_softmax(sp_indices: Tensor, sp_values: Tensor, sp_shape: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_softmax_cross_entropy_with_logits(features: Tensor, labels: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_softmax_cross_entropy_with_logits_v2(labels: Tensor, logits: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_sparse_maximum(
    a_indices: Tensor,
    a_values: Tensor,
    a_shape: Tensor,
    b_indices: Tensor,
    b_values: Tensor,
    b_shape: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_sparse_minimum(
    a_indices: Tensor,
    a_values: Tensor,
    a_shape: Tensor,
    b_indices: Tensor,
    b_values: Tensor,
    b_shape: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_split(
    split_dim: Tensor,
    indices: Tensor,
    values: Tensor,
    shape: Tensor,
    num_split: int,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_tensor_dense_add(
    a_indices: Tensor,
    a_values: Tensor,
    a_shape: Tensor,
    b: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_tensor_dense_mat_mul(
    a_indices: Tensor,
    a_values: Tensor,
    a_shape: Tensor,
    b: Tensor,
    adjoint_a: bool = ...,
    adjoint_b: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_tensor_slice_dataset(indices: Tensor, values: Tensor, dense_shape: Tensor, name: Tensor = ...) -> Tensor: ...
def sparse_tensor_to_csr_sparse_matrix(
    indices: Tensor,
    values: Tensor,
    dense_shape: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_to_dense(
    sparse_indices: Tensor,
    output_shape: Tensor,
    sparse_values: Tensor,
    default_value: Tensor,
    validate_indices: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def sparse_to_sparse_set_operation(
    set1_indices: Tensor,
    set1_values: Tensor,
    set1_shape: Tensor,
    set2_indices: Tensor,
    set2_values: Tensor,
    set2_shape: Tensor,
    set_operation: str,
    validate_indices: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def spence(x: Tensor, name: Tensor = ...) -> Tensor: ...
def split(value: Tensor, num_or_size_splits: Tensor, axis: int = ..., num: Tensor = ..., name: str = ...) -> Tensor: ...
def split_v(value: Tensor, size_splits: Tensor, axis: Tensor, num_split: int, name: Tensor = ...) -> Tensor: ...
def sql_dataset(
    driver_name: Tensor,
    data_source_name: Tensor,
    query: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def sqrt(x: Tensor, name: Tensor = ...) -> Tensor: ...
def sqrt_grad(y: Tensor, dy: Tensor, name: Tensor = ...) -> Tensor: ...
def square(x: Tensor, name: Tensor = ...) -> Tensor: ...
def squared_difference(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def squeeze(input: Tensor, axis: str = ..., name: Tensor = ...) -> Tensor: ...
def squeeze_v2(input: Tensor, axis: str = ..., name: Tensor = ...) -> Tensor: ...
def ssim(
    img1: Tensor,
    img2: Tensor,
    max_val: Tensor,
    filter_size: int = ...,
    filter_sigma: float = ...,
    k1: float = ...,
    k2: float = ...,
    return_index_map: bool = ...,
) -> Tensor: ...
def ssim_multiscale(
    img1: Tensor,
    img2: Tensor,
    max_val: Tensor,
    k2: float = ...,
    filter_size: int = ...,
    power_factors: Tensor = ...,
    k1: float = ...,
    filter_sigma: float = ...,
) -> Tensor: ...
def stack(values: Tensor, axis: str = ..., name: str = ...) -> Tensor: ...
def stack_close(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def stack_close_v2(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def stack_pop(handle: Tensor, elem_type: Tensor, name: Tensor = ...) -> Tensor: ...
def stack_pop_v2(handle: Tensor, elem_type: Tensor, name: Tensor = ...) -> Tensor: ...
def stack_push(handle: Tensor, elem: Tensor, swap_memory: bool = ..., name: Tensor = ...) -> Tensor: ...
def stack_push_v2(handle: Tensor, elem: Tensor, swap_memory: bool = ..., name: Tensor = ...) -> Tensor: ...
def stack_v2(max_size: Tensor, elem_type: Tensor, stack_name: str = ..., name: Tensor = ...) -> Tensor: ...
def stage(
    values: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stage_clear(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stage_peek(
    index: Tensor,
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stage_size(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateful_partitioned_call(
    args: Tensor,
    Tout: Tensor,
    f: Tensor,
    config: str = ...,
    config_proto: str = ...,
    executor_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateful_random_binomial(
    resource: Tensor,
    algorithm: Tensor,
    shape: Tensor,
    counts: Tensor,
    probs: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateful_standard_normal(resource: Tensor, shape: Tensor, dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def stateful_standard_normal_v2(
    resource: Tensor,
    algorithm: Tensor,
    shape: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateful_truncated_normal(
    resource: Tensor,
    algorithm: Tensor,
    shape: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateful_uniform(
    resource: Tensor,
    algorithm: Tensor,
    shape: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateful_uniform_full_int(
    resource: Tensor,
    algorithm: Tensor,
    shape: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateful_uniform_int(
    resource: Tensor,
    algorithm: Tensor,
    shape: Tensor,
    minval: Tensor,
    maxval: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_case(
    branch_index: Tensor,
    input: Tensor,
    Tout: Tensor,
    branches: Tensor,
    output_shapes: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_if(
    cond: bool,
    Tout: Tensor,
    else_branch: Tensor,
    input: Tensor,
    then_branch: Tensor,
    name: Tensor = ...,
    output_shapes: Tensor = ...,
) -> Tensor: ...
def stateless_multinomial(
    logits: Tensor,
    num_samples: Tensor,
    seed: Tensor,
    output_dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_parameterized_truncated_normal(
    shape: Tensor,
    seed: Tensor,
    means: Tensor,
    stddevs: Tensor,
    minvals: Tensor,
    maxvals: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_random_binomial(
    shape: Tensor,
    seed: Tensor,
    counts: Tensor,
    probs: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_random_brightness(image: Tensor, max_delta: float, seed: Tensor) -> Tensor: ...
def stateless_random_contrast(image: Tensor, lower: float, upper: float, seed: Tensor) -> Tensor: ...
def stateless_random_crop(value: Tensor, size: Tensor, seed: Tensor, name: Tensor = ...) -> Tensor: ...
def stateless_random_flip_left_right(image: Tensor, seed: Tensor) -> Tensor: ...
def stateless_random_flip_up_down(image: Tensor, seed: Tensor) -> Tensor: ...
def stateless_random_gamma_v2(shape: Tensor, seed: Tensor, alpha: Tensor, name: Tensor = ...) -> Tensor: ...
def stateless_random_gamma_v3(
    shape: Tensor,
    key: Tensor,
    counter: Tensor,
    alg: Tensor,
    alpha: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_random_get_alg(name: Tensor = ...) -> Tensor: ...
def stateless_random_get_key_counter(seed: Tensor, name: Tensor = ...) -> Tensor: ...
def stateless_random_get_key_counter_alg(seed: Tensor, name: Tensor = ...) -> Tensor: ...
def stateless_random_hue(image: Tensor, max_delta: float, seed: Tensor) -> Tensor: ...
def stateless_random_jpeg_quality(
    image: Tensor,
    min_jpeg_quality: Tensor,
    max_jpeg_quality: Tensor,
    seed: Tensor,
) -> Tensor: ...
def stateless_random_normal(shape: Tensor, seed: Tensor, dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def stateless_random_normal_v2(
    shape: Tensor,
    key: Tensor,
    counter: Tensor,
    alg: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_random_poisson(shape: Tensor, seed: Tensor, lam: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def stateless_random_saturation(image: Tensor, lower: float, upper: float, seed: Tensor = ...) -> Tensor: ...
def stateless_random_uniform(shape: Tensor, seed: Tensor, dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def stateless_random_uniform_full_int(
    shape: Tensor,
    seed: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_random_uniform_full_int_v2(
    shape: Tensor,
    key: Tensor,
    counter: Tensor,
    alg: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_random_uniform_int(
    shape: Tensor,
    seed: Tensor,
    minval: Tensor,
    maxval: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_random_uniform_int_v2(
    shape: Tensor,
    key: Tensor,
    counter: Tensor,
    alg: Tensor,
    minval: Tensor,
    maxval: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_random_uniform_v2(
    shape: Tensor,
    key: Tensor,
    counter: Tensor,
    alg: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_sample_distorted_bounding_box(
    image_size: Tensor,
    bounding_boxes: Tensor,
    seed: Tensor,
    min_object_covered: float = ...,
    aspect_ratio_range: str = ...,
    area_range: str = ...,
    max_attempts: int = ...,
    use_image_if_no_bounding_boxes: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_shuffle(value: Tensor, key: Tensor, counter: Tensor, alg: Tensor, name: Tensor = ...) -> Tensor: ...
def stateless_truncated_normal(shape: Tensor, seed: Tensor, dtype: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def stateless_truncated_normal_v2(
    shape: Tensor,
    key: Tensor,
    counter: Tensor,
    alg: Tensor,
    dtype: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stateless_while(
    input: Tensor,
    cond: bool,
    body: Tensor,
    parallel_iterations: int = ...,
    name: Tensor = ...,
    output_shapes: Tensor = ...,
) -> Tensor: ...
def static_regex_full_match(input: Tensor, pattern: str, name: Tensor = ...) -> Tensor: ...
def static_regex_replace(
    input: Tensor,
    pattern: str,
    rewrite: str,
    replace_global: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def stats_aggregator_handle(container: str = ..., shared_name: str = ..., name: Tensor = ...) -> Tensor: ...
def stats_aggregator_handle_v2(container: str = ..., shared_name: str = ..., name: Tensor = ...) -> Tensor: ...
def stats_aggregator_set_summary_writer(stats_aggregator: Tensor, summary: Tensor, name: Tensor = ...) -> Tensor: ...
def stats_aggregator_summary(iterator: Tensor, name: Tensor = ...) -> Tensor: ...
def stop_gradient(input: Tensor, name: Tensor = ...) -> Tensor: ...
def store_minibatch_statistics_in_fdo(
    program_key: Tensor,
    max_ids: Tensor,
    max_uniques: Tensor,
    sample_count: int,
    num_replica: int,
    feature_width: int,
    num_sc_per_chip: int,
    table_name: str,
    mini_batch_splits: str,
    name: Tensor = ...,
) -> Tensor: ...
def strided_slice(
    input_: Tensor,
    begin: Tensor,
    end: Tensor,
    strides: Tensor = ...,
    begin_mask: int = ...,
    end_mask: int = ...,
    ellipsis_mask: int = ...,
    new_axis_mask: int = ...,
    shrink_axis_mask: int = ...,
    var: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def strided_slice_assign(
    ref: Tensor,
    begin: Tensor,
    end: Tensor,
    strides: Tensor,
    value: Tensor,
    begin_mask: int = ...,
    end_mask: int = ...,
    ellipsis_mask: int = ...,
    new_axis_mask: int = ...,
    shrink_axis_mask: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def strided_slice_grad(
    shape: Tensor,
    begin: Tensor,
    end: Tensor,
    strides: Tensor,
    dy: Tensor,
    begin_mask: int = ...,
    end_mask: int = ...,
    ellipsis_mask: int = ...,
    new_axis_mask: int = ...,
    shrink_axis_mask: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def string_format(
    inputs: Tensor,
    template: str = ...,
    placeholder: str = ...,
    summarize: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def string_join(inputs: Tensor, separator: str = ..., name: Tensor = ...) -> Tensor: ...
def string_length(input: Tensor, unit: str = ..., name: Tensor = ...) -> Tensor: ...
def string_lower(input: Tensor, encoding: str = ..., name: Tensor = ...) -> Tensor: ...
def string_n_grams(
    data: Tensor,
    data_splits: Tensor,
    separator: str,
    ngram_widths: Tensor,
    left_pad: str,
    right_pad: str,
    pad_width: int,
    preserve_short_sequences: bool,
    name: Tensor = ...,
) -> Tensor: ...
def string_split(input: Tensor, delimiter: Tensor, skip_empty: bool = ..., name: Tensor = ...) -> Tensor: ...
def string_split_v2(input: Tensor, sep: Tensor, maxsplit: float = ..., name: Tensor = ...) -> Tensor: ...
def string_strip(input: Tensor, name: Tensor = ...) -> Tensor: ...
def string_to_hash_bucket(string_tensor: Tensor, num_buckets: int, name: Tensor = ...) -> Tensor: ...
def string_to_hash_bucket_fast(input: Tensor, num_buckets: int, name: Tensor = ...) -> Tensor: ...
def string_to_hash_bucket_strong(input: Tensor, num_buckets: int, key: Tensor, name: Tensor = ...) -> Tensor: ...
def string_to_number(string_tensor: Tensor, out_type: str = ..., name: Tensor = ...) -> Tensor: ...
def string_upper(input: Tensor, encoding: str = ..., name: Tensor = ...) -> Tensor: ...
def sub(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def substr(input: Tensor, pos: Tensor, len: int, unit: str = ..., name: Tensor = ...) -> Tensor: ...
def subtract(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def sufficient_statistics_v2(
    x: Tensor,
    axes: Tensor,
    shift: bool = ...,
    keepdims: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def summary_writer(shared_name: str = ..., container: str = ..., name: Tensor = ...) -> Tensor: ...
def svd(tensor: Tensor, full_matrices: bool = ..., compute_uv: bool = ..., name: Tensor = ...) -> Tensor: ...
def swish(features: Tensor, beta: float = ...) -> Tensor: ...
def switch(data: Tensor, pred: Tensor, name: Tensor = ...) -> Tensor: ...
def switch_case(branch_index: Tensor, branch_fns: Tensor, default: Tensor = ..., name: str = ...) -> Tensor: ...
def symbolic_gradient(input: Tensor, Tout: Tensor, f: Tensor, name: Tensor = ...) -> Tensor: ...
def sync_device(name: Tensor = ...) -> Tensor: ...
def take_dataset(
    input_dataset: Tensor,
    count: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def take_many_sparse_from_tensors_map(
    sparse_handles: Tensor,
    dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def take_while_dataset(
    input_dataset: Tensor,
    other_arguments: Tensor,
    predicate: bool,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tan(x: Tensor, name: Tensor = ...) -> Tensor: ...
def tanh_grad(y: Tensor, dy: Tensor, name: Tensor = ...) -> Tensor: ...
def temporary_variable(shape: Tensor, dtype: Tensor, var_name: str = ..., name: Tensor = ...) -> Tensor: ...
def tensor_array(
    size: Tensor,
    dtype: Tensor,
    dynamic_size: bool = ...,
    clear_after_read: bool = ...,
    tensor_array_name: str = ...,
    element_shape: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_close(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_close_v2(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_close_v3(handle: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_concat(
    handle: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    element_shape_except0: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_concat_v2(
    handle: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    element_shape_except0: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_concat_v3(
    handle: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    element_shape_except0: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_gather(
    handle: Tensor,
    indices: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    element_shape: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_gather_v2(
    handle: Tensor,
    indices: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    element_shape: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_gather_v3(
    handle: Tensor,
    indices: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    element_shape: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_grad(handle: Tensor, flow_in: Tensor, source: str, name: Tensor = ...) -> Tensor: ...
def tensor_array_grad_v2(handle: Tensor, flow_in: Tensor, source: str, name: Tensor = ...) -> Tensor: ...
def tensor_array_grad_v3(handle: Tensor, flow_in: Tensor, source: str, name: Tensor = ...) -> Tensor: ...
def tensor_array_grad_with_shape(
    handle: Tensor,
    flow_in: Tensor,
    shape_to_prepend: Tensor,
    source: str,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_pack(
    handle: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    element_shape: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_read(handle: Tensor, index: Tensor, flow_in: Tensor, dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_read_v2(
    handle: Tensor,
    index: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_read_v3(
    handle: Tensor,
    index: Tensor,
    flow_in: Tensor,
    dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_scatter(
    handle: Tensor,
    indices: Tensor,
    value: Tensor,
    flow_in: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_scatter_v2(
    handle: Tensor,
    indices: Tensor,
    value: Tensor,
    flow_in: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_scatter_v3(
    handle: Tensor,
    indices: Tensor,
    value: Tensor,
    flow_in: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_size(handle: Tensor, flow_in: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_size_v2(handle: Tensor, flow_in: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_size_v3(handle: Tensor, flow_in: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_split(
    handle: Tensor,
    value: Tensor,
    lengths: Tensor,
    flow_in: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_split_v2(
    handle: Tensor,
    value: Tensor,
    lengths: Tensor,
    flow_in: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_split_v3(
    handle: Tensor,
    value: Tensor,
    lengths: Tensor,
    flow_in: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_unpack(handle: Tensor, value: Tensor, flow_in: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_v2(
    size: Tensor,
    dtype: Tensor,
    element_shape: Tensor = ...,
    dynamic_size: bool = ...,
    clear_after_read: bool = ...,
    tensor_array_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_v3(
    size: Tensor,
    dtype: Tensor,
    element_shape: Tensor = ...,
    dynamic_size: bool = ...,
    clear_after_read: bool = ...,
    identical_element_shapes: bool = ...,
    tensor_array_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_write(handle: Tensor, index: Tensor, value: Tensor, flow_in: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_array_write_v2(
    handle: Tensor,
    index: Tensor,
    value: Tensor,
    flow_in: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_array_write_v3(
    handle: Tensor,
    index: Tensor,
    value: Tensor,
    flow_in: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_dataset(components: Tensor, output_shapes: Tensor, metadata: str = ..., name: Tensor = ...) -> Tensor: ...
def tensor_diag_part(input: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_concat(
    input_handle: Tensor,
    element_dtype: Tensor,
    element_shape: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_concat_lists(input_a: Tensor, input_b: Tensor, element_dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_concat_v2(
    input_handle: Tensor,
    element_shape: Tensor,
    leading_dims: Tensor,
    element_dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_element_shape(input_handle: Tensor, shape_type: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_from_tensor(tensor: Tensor, element_shape: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_gather(
    input_handle: Tensor,
    indices: Tensor,
    element_shape: Tensor,
    element_dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_get_item(
    input_handle: Tensor,
    index: Tensor,
    element_shape: Tensor,
    element_dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_length(input_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_pop_back(
    input_handle: Tensor,
    element_shape: Tensor,
    element_dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_push_back(input_handle: Tensor, tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_push_back_batch(input_handles: Tensor, tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_reserve(
    element_shape: Tensor,
    num_elements: Tensor,
    element_dtype: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_resize(input_handle: Tensor, size: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_scatter(tensor: Tensor, indices: Tensor, element_shape: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_scatter_into_existing_list(
    input_handle: Tensor,
    tensor: Tensor,
    indices: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_scatter_v2(
    tensor: Tensor,
    indices: Tensor,
    element_shape: Tensor,
    num_elements: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_set_item(
    input_handle: Tensor,
    index: Tensor,
    item: Tensor,
    resize_if_index_out_of_bounds: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_list_split(tensor: Tensor, element_shape: Tensor, lengths: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_list_stack(
    input_handle: Tensor,
    element_shape: Tensor,
    element_dtype: Tensor,
    num_elements: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_map_erase(input_handle: Tensor, key: Tensor, value_dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_map_has_key(input_handle: Tensor, key: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_map_insert(input_handle: Tensor, key: Tensor, value: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_map_lookup(input_handle: Tensor, key: Tensor, value_dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_map_size(input_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_map_stack_keys(input_handle: Tensor, key_dtype: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_scatter_add(
    tensor: Tensor,
    indices: Tensor,
    updates: Tensor,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_scatter_max(
    tensor: Tensor,
    indices: Tensor,
    updates: Tensor,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_scatter_min(
    tensor: Tensor,
    indices: Tensor,
    updates: Tensor,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_scatter_nd_update(tensor: Tensor, indices: Tensor, updates: Tensor, name: Tensor = ...) -> Tensor: ...
def tensor_scatter_sub(
    tensor: Tensor,
    indices: Tensor,
    updates: Tensor,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_scatter_update(
    tensor: Tensor,
    indices: Tensor,
    updates: Tensor,
    bad_indices_policy: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_slice_dataset(
    components: Tensor,
    output_shapes: Tensor,
    is_files: bool = ...,
    metadata: str = ...,
    replicate_on_split: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_strided_slice_update(
    input: Tensor,
    begin: Tensor,
    end: Tensor,
    strides: Tensor,
    value: Tensor,
    begin_mask: int = ...,
    end_mask: int = ...,
    ellipsis_mask: int = ...,
    new_axis_mask: int = ...,
    shrink_axis_mask: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_summary(
    tensor: Tensor,
    description: str = ...,
    labels: str = ...,
    display_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tensor_summary_v2(
    tag: Tensor,
    tensor: Tensor,
    serialized_summary_metadata: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tensordot(a: Tensor, b: Tensor, axes: Tensor, name: Tensor = ...) -> Tensor: ...
def text_line_dataset(
    filenames: Tensor,
    compression_type: Tensor,
    buffer_size: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def text_line_reader(
    skip_header_lines: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def text_line_reader_v2(
    skip_header_lines: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tf_record_dataset(
    filenames: Tensor,
    compression_type: Tensor,
    buffer_size: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tf_record_dataset_v2(
    filenames: Tensor,
    compression_type: Tensor,
    buffer_size: Tensor,
    byte_offsets: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tf_record_reader(
    container: str = ...,
    shared_name: str = ...,
    compression_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tf_record_reader_v2(
    container: str = ...,
    shared_name: str = ...,
    compression_type: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def thread_pool_dataset(
    input_dataset: Tensor,
    thread_pool: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def thread_pool_handle(
    num_threads: int,
    display_name: str,
    max_intra_op_parallelism: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def thread_unsafe_unigram_candidate_sampler(
    true_classes: Tensor,
    num_true: int,
    num_sampled: int,
    unique: bool,
    range_max: int,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tile(input: Tensor, multiples: Tensor, name: Tensor = ...) -> Tensor: ...
def tile_grad(input: Tensor, multiples: Tensor, name: Tensor = ...) -> Tensor: ...
def timestamp(name: Tensor = ...) -> Tensor: ...
def to_bool(input: Tensor, name: Tensor = ...) -> Tensor: ...
def top_k(input: Tensor, k: int = ..., sorted: bool = ..., index_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def top_kv2(input: Tensor, k: Tensor, sorted: bool = ..., index_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def total_variation(images: Tensor, name: Tensor = ...) -> Tensor: ...
def tpu_annotate_tensors_with_dynamic_shape(tensors: Tensor, name: Tensor = ...) -> Tensor: ...
def tpu_compilation_result(name: Tensor = ...) -> Tensor: ...
def tpu_copy_with_dynamic_shape(tensors: Tensor, unpadded_sizes: Tensor, name: Tensor = ...) -> Tensor: ...
def tpu_dummy_input(dtype: Tensor, shape: Tensor, name: Tensor = ...) -> Tensor: ...
def tpu_embedding_activations(
    embedding_variable: Tensor,
    sliced_activations: Tensor,
    table_id: int,
    lookup_id: int,
    name: Tensor = ...,
) -> Tensor: ...
def tpu_ordinal_selector(name: Tensor = ...) -> Tensor: ...
def tpu_partitioned_call(
    args: Tensor,
    device_ordinal: Tensor,
    Tout: Tensor,
    f: Tensor,
    autotuner_thresh: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tpu_partitioned_input(inputs: Tensor, partition_dim: int = ..., name: Tensor = ...) -> Tensor: ...
def tpu_partitioned_input_v2(
    inputs: Tensor,
    partition_dims: Tensor,
    is_packed: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tpu_partitioned_output(inputs: Tensor, num_splits: int, partition_dim: int = ..., name: Tensor = ...) -> Tensor: ...
def tpu_partitioned_output_v2(
    inputs: Tensor,
    num_splits: int,
    partition_dims: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tpu_replicate_metadata(
    num_replicas: int,
    num_cores_per_replica: int = ...,
    topology: str = ...,
    use_tpu: bool = ...,
    device_assignment: str = ...,
    computation_shape: str = ...,
    host_compute_core: str = ...,
    padding_map: str = ...,
    step_marker_location: str = ...,
    allow_soft_placement: bool = ...,
    use_spmd_for_xla_partitioning: bool = ...,
    use_shardy_partitioner: bool = ...,
    tpu_compile_options_proto: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tpu_replicated_input(
    inputs: Tensor,
    is_mirrored_variable: bool = ...,
    index: float = ...,
    is_packed: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def tpu_replicated_output(input: Tensor, num_replicas: int, name: Tensor = ...) -> Tensor: ...
def trace(x: Tensor, name: Tensor = ...) -> Tensor: ...
def transpose(image: Tensor, name: Tensor = ...) -> Tensor: ...
def transpose_v2(a: Tensor, perm: Tensor = ..., conjugate: Tensor = ..., name: str = ...) -> Tensor: ...
def tridiagonal_mat_mul(
    superdiag: Tensor,
    maindiag: Tensor,
    subdiag: Tensor,
    rhs: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def tridiagonal_matmul(diagonals: Tensor, rhs: Tensor, diagonals_format: str = ..., name: Tensor = ...) -> Tensor: ...
def tridiagonal_solve(
    diagonals: Tensor,
    rhs: Tensor,
    diagonals_format: str = ...,
    transpose_rhs: bool = ...,
    conjugate_rhs: bool = ...,
    name: Tensor = ...,
    partial_pivoting: bool = ...,
    perturb_singular: bool = ...,
) -> Tensor: ...
def truediv(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def truncate_div(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def truncate_mod(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def truncated_normal(shape: Tensor, dtype: Tensor, seed: int = ..., seed2: int = ..., name: Tensor = ...) -> Tensor: ...
def tuple_v2(tensors: Tensor, control_inputs: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def type_spec_from_value(value: Tensor) -> Tensor: ...
def unbatch(
    batched_tensor: Tensor,
    batch_index: Tensor,
    id: Tensor,
    timeout_micros: int,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unbatch_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unbatch_grad(
    original_input: Tensor,
    batch_index: Tensor,
    grad: Tensor,
    id: Tensor,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def uncompress_element(
    compressed: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def unicode_decode(
    input: Tensor,
    input_encoding: str,
    errors: str = ...,
    replacement_char: int = ...,
    replace_control_characters: bool = ...,
    Tsplits: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unicode_decode_with_offsets(
    input: Tensor,
    input_encoding: str,
    errors: str = ...,
    replacement_char: int = ...,
    replace_control_characters: bool = ...,
    Tsplits: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unicode_encode(
    input_values: Tensor,
    input_splits: Tensor,
    output_encoding: str,
    errors: str = ...,
    replacement_char: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unicode_script(input: Tensor, name: Tensor = ...) -> Tensor: ...
def unicode_transcode(
    input: Tensor,
    input_encoding: str,
    output_encoding: str,
    errors: str = ...,
    replacement_char: int = ...,
    name: Tensor = ...,
    replace_control_characters: bool = ...,
) -> Tensor: ...
def uniform_candidate_sampler(
    true_classes: Tensor,
    num_true: int,
    num_sampled: int,
    unique: bool,
    range_max: int,
    seed: int = ...,
    seed2: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def uniform_dequantize(
    input: Tensor,
    scales: Tensor,
    zero_points: Tensor,
    Tout: Tensor,
    quantization_min_val: int,
    quantization_max_val: int,
    quantization_axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def uniform_quantize(
    input: Tensor,
    scales: Tensor,
    zero_points: Tensor,
    Tout: Tensor,
    quantization_min_val: int,
    quantization_max_val: int,
    quantization_axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def uniform_quantized_add(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scales: Tensor,
    lhs_zero_points: Tensor,
    rhs_scales: Tensor,
    rhs_zero_points: Tensor,
    output_scales: Tensor,
    output_zero_points: Tensor,
    lhs_quantization_min_val: int,
    lhs_quantization_max_val: int,
    rhs_quantization_min_val: int,
    rhs_quantization_max_val: int,
    output_quantization_min_val: int,
    output_quantization_max_val: int,
    lhs_quantization_axis: float = ...,
    rhs_quantization_axis: float = ...,
    output_quantization_axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def uniform_quantized_clip_by_value(
    operand: Tensor,
    min: Tensor,
    max: Tensor,
    scales: Tensor,
    zero_points: Tensor,
    quantization_min_val: int,
    quantization_max_val: int,
    quantization_axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def uniform_quantized_convolution(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scales: Tensor,
    lhs_zero_points: Tensor,
    rhs_scales: Tensor,
    rhs_zero_points: Tensor,
    output_scales: Tensor,
    output_zero_points: Tensor,
    Tout: Tensor,
    padding: Tensor,
    lhs_quantization_min_val: int,
    lhs_quantization_max_val: int,
    rhs_quantization_min_val: int,
    rhs_quantization_max_val: int,
    output_quantization_min_val: int,
    output_quantization_max_val: int,
    window_strides: str = ...,
    explicit_padding: str = ...,
    batch_group_count: int = ...,
    lhs_quantization_axis: int = ...,
    rhs_dilation: Tensor = ...,
    rhs_quantization_axis: int = ...,
    name: Tensor = ...,
    lhs_dilation: Tensor = ...,
    feature_group_count: int = ...,
    dimension_numbers: str = ...,
    output_quantization_axis: int = ...,
) -> Tensor: ...
def uniform_quantized_convolution_hybrid(
    lhs: Tensor,
    rhs: Tensor,
    rhs_scales: Tensor,
    rhs_zero_points: Tensor,
    Tout: Tensor,
    padding: Tensor,
    rhs_quantization_min_val: int,
    rhs_quantization_max_val: int,
    window_strides: str = ...,
    explicit_padding: str = ...,
    lhs_dilation: Tensor = ...,
    feature_group_count: int = ...,
    batch_group_count: int = ...,
    rhs_dilation: Tensor = ...,
    name: Tensor = ...,
    rhs_quantization_axis: int = ...,
    dimension_numbers: str = ...,
) -> Tensor: ...
def uniform_quantized_dot(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scales: Tensor,
    lhs_zero_points: Tensor,
    rhs_scales: Tensor,
    rhs_zero_points: Tensor,
    output_scales: Tensor,
    output_zero_points: Tensor,
    Tout: Tensor,
    lhs_quantization_min_val: int,
    lhs_quantization_max_val: int,
    rhs_quantization_min_val: int,
    rhs_quantization_max_val: int,
    output_quantization_min_val: int,
    output_quantization_max_val: int,
    lhs_quantization_axis: float = ...,
    rhs_quantization_axis: float = ...,
    output_quantization_axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def uniform_quantized_dot_hybrid(
    lhs: Tensor,
    rhs: Tensor,
    rhs_scales: Tensor,
    rhs_zero_points: Tensor,
    Tout: Tensor,
    rhs_quantization_min_val: int,
    rhs_quantization_max_val: int,
    rhs_quantization_axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def uniform_requantize(
    input: Tensor,
    input_scales: Tensor,
    input_zero_points: Tensor,
    output_scales: Tensor,
    output_zero_points: Tensor,
    Tout: Tensor,
    input_quantization_min_val: int,
    input_quantization_max_val: int,
    output_quantization_min_val: int,
    output_quantization_max_val: int,
    input_quantization_axis: float = ...,
    output_quantization_axis: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unique(x: Tensor, out_idx: str = ..., name: Tensor = ...) -> Tensor: ...
def unique_dataset(
    input_dataset: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unique_v2(x: Tensor, axis: Tensor = ..., out_idx: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def unique_with_counts(x: Tensor, out_idx: str = ..., name: Tensor = ...) -> Tensor: ...
def unique_with_counts_v2(x: Tensor, axis: Tensor = ..., out_idx: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def unpack(value: Tensor, num: int, axis: int = ..., name: Tensor = ...) -> Tensor: ...
def unravel_index(indices: Tensor, dims: Tensor, name: Tensor = ...) -> Tensor: ...
def unsorted_segment_join(
    inputs: Tensor,
    segment_ids: Tensor,
    num_segments: Tensor,
    separator: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unsorted_segment_max(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def unsorted_segment_mean(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def unsorted_segment_min(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def unsorted_segment_prod(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def unsorted_segment_sqrt_n(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def unsorted_segment_sum(data: Tensor, segment_ids: Tensor, num_segments: Tensor, name: Tensor = ...) -> Tensor: ...
def unstack(value: Tensor, num: Tensor = ..., axis: str = ..., name: str = ...) -> Tensor: ...
def unstage(
    dtypes: Tensor,
    capacity: int = ...,
    memory_limit: int = ...,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def unwrap_dataset_variant(input_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def upper_bound(sorted_inputs: Tensor, values: Tensor, out_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def var_handle_op(
    dtype: Tensor,
    shape: Tensor,
    container: str = ...,
    shared_name: str = ...,
    debug_name: str = ...,
    allowed_devices: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def var_is_initialized_op(resource: Tensor, name: Tensor = ...) -> Tensor: ...
def variable(
    shape: Tensor,
    dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def variable_creator_scope(variable_creator: Tensor) -> Tensor: ...
def variable_shape(input: Tensor, out_type: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def variable_v2(
    shape: Tensor,
    dtype: Tensor,
    container: str = ...,
    shared_name: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def vectorized_map(fn: Tensor, elems: Tensor, fallback_to_while_loop: bool = ..., warn: bool = ...) -> Tensor: ...
def weighted_cross_entropy_with_logits_v2(
    labels: Tensor,
    logits: Tensor,
    pos_weight: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def weighted_flat_map_dataset(
    input_datasets: Tensor,
    weights: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def weighted_moments_v2(
    x: Tensor,
    axes: Tensor,
    frequency_weights: Tensor,
    keepdims: bool = ...,
    name: Tensor = ...,
) -> Tensor: ...
def where(condition: Tensor, name: Tensor = ...) -> Tensor: ...
def where_v2(condition: Tensor, x: Tensor = ..., y: Tensor = ..., name: Tensor = ...) -> Tensor: ...
def while_loop_v2(
    cond: Tensor,
    body: Tensor,
    loop_vars: Tensor,
    shape_invariants: Tensor = ...,
    parallel_iterations: int = ...,
    back_prop: bool = ...,
    swap_memory: bool = ...,
    maximum_iterations: Tensor = ...,
    name: Tensor = ...,
) -> Tensor: ...
def whole_file_reader(container: str = ..., shared_name: str = ..., name: Tensor = ...) -> Tensor: ...
def whole_file_reader_v2(container: str = ..., shared_name: str = ..., name: Tensor = ...) -> Tensor: ...
def window_dataset(
    input_dataset: Tensor,
    size: Tensor,
    shift: Tensor = ...,
    stride: Tensor = ...,
    drop_remainder: Tensor = ...,
    output_types: Tensor = ...,
    output_shapes: Tensor = ...,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
def window_op(inputs: Tensor, output_types: Tensor, output_shapes: Tensor, name: Tensor = ...) -> Tensor: ...
def with_space_to_batch(
    input: Tensor,
    dilation_rate: Tensor,
    padding: Tensor,
    op: Tensor,
    filter_shape: int = ...,
    spatial_dims: Tensor = ...,
    data_format: Tensor = ...,
) -> Tensor: ...
def worker_heartbeat(request: Tensor, name: Tensor = ...) -> Tensor: ...
def wrap_dataset_variant(input_handle: Tensor, name: Tensor = ...) -> Tensor: ...
def write_audio_summary(
    writer: Tensor,
    step: Tensor,
    tag: Tensor,
    tensor: Tensor,
    sample_rate: Tensor,
    max_outputs: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def write_file(filename: Tensor, contents: Tensor, name: Tensor = ...) -> Tensor: ...
def write_graph_summary(writer: Tensor, step: Tensor, tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def write_histogram_summary(
    writer: Tensor,
    step: Tensor,
    tag: Tensor,
    values: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def write_image_summary(
    writer: Tensor,
    step: Tensor,
    tag: Tensor,
    tensor: Tensor,
    bad_color: Tensor,
    max_images: int = ...,
    name: Tensor = ...,
) -> Tensor: ...
def write_raw_proto_summary(writer: Tensor, step: Tensor, tensor: Tensor, name: Tensor = ...) -> Tensor: ...
def write_scalar_summary(writer: Tensor, step: Tensor, tag: Tensor, value: Tensor, name: Tensor = ...) -> Tensor: ...
def write_summary(
    writer: Tensor,
    step: Tensor,
    tensor: Tensor,
    tag: Tensor,
    summary_metadata: Tensor,
    name: Tensor = ...,
) -> Tensor: ...
def xdivy(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def xla_concat_nd(inputs: Tensor, num_concats: Tensor, paddings: str = ..., name: Tensor = ...) -> Tensor: ...
def xla_sparse_core_adagrad(
    indices: Tensor,
    gradient: Tensor,
    learning_rate: Tensor,
    accumulator: Tensor,
    embedding_table: Tensor,
    feature_width: int,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_core_adagrad_momentum(
    indices: Tensor,
    gradient: Tensor,
    learning_rate: Tensor,
    beta_1: Tensor,
    epsilon: Tensor,
    accumulator: Tensor,
    momentum: Tensor,
    embedding_table: Tensor,
    feature_width: int,
    use_nesterov: bool,
    beta_2: float,
    exponent: float,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_core_adam(
    embedding_table: Tensor,
    indices: Tensor,
    gradient: Tensor,
    learning_rate: Tensor,
    momentum: Tensor,
    velocity: Tensor,
    beta_1: Tensor,
    beta_2: Tensor,
    epsilon: Tensor,
    feature_width: int,
    use_sum_inside_sqrt: bool,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_core_ftrl(
    embedding_table: Tensor,
    accumulator: Tensor,
    linear: Tensor,
    learning_rate: Tensor,
    indices: Tensor,
    gradient: Tensor,
    beta: Tensor,
    learning_rate_power: Tensor,
    l2_regularization_strength: Tensor,
    feature_width: int,
    multiply_linear_by_learning_rate: bool,
    l1_regularization_strength: float,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_core_sgd(
    indices: Tensor,
    gradient: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    feature_width: int,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul(
    row_ids: Tensor,
    col_ids: Tensor,
    values: Tensor,
    offsets: Tensor,
    embedding_table: Tensor,
    max_ids_per_partition: int,
    max_unique_ids_per_partition: int,
    input_size: int,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_custom_combiner_on_tc_grad_with_adagrad_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    sorted_gains: Tensor,
    weights: Tensor,
    preserved_valencies: Tensor,
    preserved_vectors: Tensor,
    preserved_weights: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    combiner_weights_learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    max_valency: int,
    num_weights: int,
    combiner_table_vjp_computation: Tensor,
    combiner_weights_vjp_computation: Tensor,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_custom_combiner_on_tc_grad_with_adagrad_momentum_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    sorted_gains: Tensor,
    weights: Tensor,
    preserved_valencies: Tensor,
    preserved_vectors: Tensor,
    preserved_weights: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    combiner_weights_learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    momenta: Tensor,
    use_nesterov: bool,
    exponent: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    max_valency: int,
    num_weights: int,
    combiner_table_vjp_computation: Tensor,
    combiner_weights_vjp_computation: Tensor,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_custom_combiner_on_tc_grad_with_adam_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    sorted_gains: Tensor,
    weights: Tensor,
    preserved_valencies: Tensor,
    preserved_vectors: Tensor,
    preserved_weights: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    combiner_weights_learning_rate: Tensor,
    embedding_table: Tensor,
    momenta: Tensor,
    velocity: Tensor,
    use_sum_inside_sqrt: bool,
    beta1: float,
    beta2: float,
    epsilon: float,
    max_valency: int,
    num_weights: int,
    combiner_table_vjp_computation: Tensor,
    combiner_weights_vjp_computation: Tensor,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_custom_combiner_on_tc_grad_with_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    sorted_gains: Tensor,
    weights: Tensor,
    preserved_valencies: Tensor,
    preserved_vectors: Tensor,
    preserved_weights: Tensor,
    activation_gradients: Tensor,
    tables: Tensor,
    hyperparameters: Tensor,
    combiner_weights_learning_rate: Tensor,
    max_valency: int,
    num_weights: int,
    combiner_table_vjp_computation: Tensor,
    combiner_weights_vjp_computation: Tensor,
    optimizer_custom_computation: Tensor,
    table_name: str,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_custom_combiner_on_tc_grad_with_ftrl_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    sorted_gains: Tensor,
    weights: Tensor,
    preserved_valencies: Tensor,
    preserved_vectors: Tensor,
    preserved_weights: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    combiner_weights_learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    linear: Tensor,
    multiply_linear_by_learning_rate: bool,
    beta: float,
    learning_rate_power: float,
    l1_regularization_strength: float,
    l2_regularization_strength: float,
    max_valency: int,
    num_weights: int,
    combiner_table_vjp_computation: Tensor,
    combiner_weights_vjp_computation: Tensor,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_custom_combiner_on_tc_grad_with_sgd_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    sorted_gains: Tensor,
    weights: Tensor,
    preserved_valencies: Tensor,
    preserved_vectors: Tensor,
    preserved_weights: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    combiner_weights_learning_rate: Tensor,
    embedding_table: Tensor,
    max_valency: int,
    num_weights: int,
    combiner_table_vjp_computation: Tensor,
    combiner_weights_vjp_computation: Tensor,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_custom_combiner_on_tc_with_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    sorted_gains: Tensor,
    embedding_table: Tensor,
    weights: Tensor,
    input_size: int,
    max_valency: int,
    num_weights: int,
    combiner_computation: Tensor,
    quantization_config_low: float,
    quantization_config_high: float,
    quantization_config_num_buckets: int,
    table_name: str,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_adagrad_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_adagrad_and_static_buffer_size(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    max_ids_per_sparse_core: int,
    max_unique_ids_per_sparse_core: int,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_adagrad_momentum_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    momenta: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    use_nesterov: bool,
    exponent: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_adagrad_momentum_and_static_buffer_size(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    momenta: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    use_nesterov: bool,
    exponent: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    max_ids_per_sparse_core: int,
    max_unique_ids_per_sparse_core: int,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_adam_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    momenta: Tensor,
    velocity: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    use_sum_inside_sqrt: bool,
    beta1: float,
    beta2: float,
    epsilon: float,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_adam_and_static_buffer_size(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    momenta: Tensor,
    velocity: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    use_sum_inside_sqrt: bool,
    beta1: float,
    beta2: float,
    epsilon: float,
    max_ids_per_sparse_core: int,
    max_unique_ids_per_sparse_core: int,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    tables: Tensor,
    hyperparameters: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    custom_computation: Tensor,
    table_name: str,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_ftrl_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    linear: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    multiply_linear_by_learning_rate: bool,
    beta: float,
    learning_rate_power: float,
    l1_regularization_strength: float,
    l2_regularization_strength: float,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_ftrl_and_static_buffer_size(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    accumulator: Tensor,
    linear: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    multiply_linear_by_learning_rate: bool,
    beta: float,
    learning_rate_power: float,
    l1_regularization_strength: float,
    l2_regularization_strength: float,
    max_ids_per_sparse_core: int,
    max_unique_ids_per_sparse_core: int,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_sgd_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_grad_with_sgd_and_static_buffer_size(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    activation_gradients: Tensor,
    learning_rate: Tensor,
    embedding_table: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    max_ids_per_sparse_core: int,
    max_unique_ids_per_sparse_core: int,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_positional_weighted_grad_with_adagrad_and_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    activation_gradients: Tensor,
    preserved_received_unique_vectors: Tensor,
    preserved_weights: Tensor,
    embedding_table: Tensor,
    embedding_table_accumulator: Tensor,
    embedding_table_learning_rate: Tensor,
    weights: Tensor,
    hyperparameters: Tensor,
    num_weights: int,
    custom_computation: Tensor,
    quantization_config_low: float,
    quantization_config_high: float,
    quantization_config_num_buckets: int,
    table_name: str,
    clip_weight_min: str = ...,
    clip_weight_max: str = ...,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_positional_weighted_with_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_pos_ids: Tensor,
    embedding_table: Tensor,
    weights: Tensor,
    input_size: int,
    num_weights: int,
    num_logical_devices: int,
    quantization_config_low: float,
    quantization_config_high: float,
    quantization_config_num_buckets: int,
    table_name: str,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_with_csr_input(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    embedding_table: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    input_size: int,
    quantization_config_low: float,
    quantization_config_high: float,
    quantization_config_num_buckets: int,
    table_name: str,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_sparse_dense_matmul_with_static_buffer_size(
    row_pointers: Tensor,
    sorted_sample_ids: Tensor,
    sorted_token_ids: Tensor,
    sorted_gains: Tensor,
    embedding_table: Tensor,
    num_minibatches_per_physical_sparse_core: Tensor,
    input_size: int,
    quantization_config_low: float,
    quantization_config_high: float,
    quantization_config_num_buckets: int,
    max_ids_per_sparse_core: int,
    max_unique_ids_per_sparse_core: int,
    table_name: str,
    num_sparsecores_per_device: float = ...,
    name: Tensor = ...,
) -> Tensor: ...
def xla_split_nd(input: Tensor, N: int, num_splits: Tensor, paddings: str = ..., name: Tensor = ...) -> Tensor: ...
def xlog1py(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def xlogy(x: Tensor, y: Tensor, name: Tensor = ...) -> Tensor: ...
def yiq_to_rgb(images: Tensor) -> Tensor: ...
def yuv_to_rgb(images: Tensor) -> Tensor: ...
def zero_fraction(value: Tensor, name: Tensor = ...) -> Tensor: ...
def zeros(shape: Tensor, dtype: Tensor = ..., name: Tensor = ..., layout: Tensor = ...) -> Tensor: ...
def zeros_like(x: Tensor, name: Tensor = ...) -> Tensor: ...
def zeros_like_v2(input: Tensor, dtype: Tensor = ..., name: Tensor = ..., layout: Tensor = ...) -> Tensor: ...
def zeta(x: Tensor, q: Tensor, name: Tensor = ...) -> Tensor: ...
def zip_dataset(
    input_datasets: Tensor,
    output_types: Tensor,
    output_shapes: Tensor,
    metadata: str = ...,
    name: Tensor = ...,
) -> Tensor: ...
