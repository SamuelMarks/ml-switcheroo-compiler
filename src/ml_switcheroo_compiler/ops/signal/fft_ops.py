"""Fast Fourier Transform (FFT) and frequency-domain signal processing operations."""

from __future__ import annotations

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import (
    OpValue,
    extract_data,
    extract_device,
    extract_dtype,
    extract_shape,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.ops.base import OpDef, register_op
from ml_switcheroo_compiler.ops.dispatcher import execute_eager_backend_op

from .common_ops import _emit_signal_node


@register_op("Fftconvolve")
class Fftconvolve(OpDef):
    """FFT-based N-dimensional convolution operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Fftconvolve` from the first input tensor.

        Args:
            *args (OpValue): Input signal and kernel tensors.
            **kwargs (OpValue): Keyword mode and axis attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0])


def fftconvolve(in1: Tensor, in2: Tensor, mode: str = "full", axes: OpValue = None) -> OpValue:
    """Convolve two N-dimensional arrays using the Fast Fourier Transform.

    Args:
        in1 (Tensor): First input tensor.
        in2 (Tensor): Second input kernel tensor.
        mode (str): Convolution output size mode (`'full'`, `'valid'`, or `'same'`).
        axes (OpValue): Optional axis or axes over which to compute the convolution.

    Returns:
        OpValue: Convolved output `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Fftconvolve", in1.data, in2.data, mode=mode, axes=axes)
        return Tensor(data, TensorConfig(extract_shape(data), in1.dtype, in1.device))

    return _emit_signal_node(
        "Fftconvolve",
        [in1, in2],
        {"mode": mode, "axes": axes},
        in1.shape,
        in1.dtype,
    )


def _sig_dtype(obj: OpValue) -> DType | str:
    """Extract signal node dtype as `DType` or string.

    Args:
        obj (OpValue): Input tensor or array.

    Returns:
        DType | str: Resolved dtype.
    """
    return extract_dtype(obj, "float32")


@register_op("Fft")
class Fft(OpDef):
    """1D discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Fft`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0])


def fft(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the one-dimensional discrete Fourier Transform.

    Args:
        input (Tensor): Input signal tensor.
        *args (OpValue): Optional length and axis positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`n`, `axis`, `norm`).

    Returns:
        OpValue: Complex-valued 1D FFT output `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Fft", input.data, *args, **kwargs)
        return Tensor(data, TensorConfig(extract_shape(data), input.dtype, input.device))
    return _emit_signal_node("Fft", [input], kwargs, input.shape, input.dtype)


@register_op("Rfft")
class Rfft(OpDef):
    """1D real-input discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Rfft`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0])


@register_op("Fft2")
class Fft2(OpDef):
    """2D discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Fft2`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0])


@register_op("Fftfreq")
class Fftfreq(OpDef):
    """Discrete Fourier Transform sample frequency bin operation definition."""

    def infer_shape(
        self,
        n: OpValue,
        d: OpValue = 1.0,
        *args: OpValue,
        **kwargs: OpValue,
    ) -> OpValue:
        """Infer 1D `(n,)` output shape for `Fftfreq`.

        Args:
            n (OpValue): Window length integer.
            d (OpValue): Sample spacing scalar.
            *args (OpValue): Additional positional arguments.
            **kwargs (OpValue): Additional keyword attributes.

        Returns:
            OpValue: Inferred 1-tuple `(n,)` or empty tuple `()`.
        """
        _ = (d, args, kwargs)
        return (n,) if isinstance(n, int) else ()


@register_op("Irfft")
class Irfft(OpDef):
    """Inverse 1D real-output discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Irfft`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0])


@register_op("Ihfft")
class Ihfft(OpDef):
    """Inverse Hermitian discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Ihfft`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0])


@register_op("Ifft")
class Ifft(OpDef):
    """1D inverse discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Ifft`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def ifft(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the one-dimensional inverse discrete Fourier Transform.

    Args:
        input (Tensor): Frequency-domain input tensor.
        *args (OpValue): Optional length and axis positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`n`, `axis`, `norm`).

    Returns:
        OpValue: Reconstructed time-domain `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Ifft", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Ifft", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Fftn")
class Fftn(OpDef):
    """N-dimensional discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Fftn`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def fftn(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the N-dimensional discrete Fourier Transform.

    Args:
        input (Tensor): Input signal tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`s`, `axes`, `norm`).

    Returns:
        OpValue: Complex N-dimensional FFT `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Fftn", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Fftn", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Ifftn")
class Ifftn(OpDef):
    """N-dimensional inverse discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Ifftn`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def ifftn(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the N-dimensional inverse discrete Fourier Transform.

    Args:
        input (Tensor): Frequency-domain input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`s`, `axes`, `norm`).

    Returns:
        OpValue: Reconstructed N-dimensional `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Ifftn", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Ifftn", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Rfftn")
class Rfftn(OpDef):
    """N-dimensional real-input discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Rfftn`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def rfftn(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the N-dimensional discrete Fourier Transform for real input.

    Args:
        input (Tensor): Real-valued input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`s`, `axes`, `norm`).

    Returns:
        OpValue: Complex frequency-domain `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Rfftn", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Rfftn", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Irfftn")
class Irfftn(OpDef):
    """Inverse N-dimensional real-output discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Irfftn`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def irfftn(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the inverse of `rfftn` to produce a real-valued N-dimensional tensor.

    Args:
        input (Tensor): Hermitian-symmetric frequency-domain input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`s`, `axes`, `norm`).

    Returns:
        OpValue: Real-valued time-domain `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Irfftn", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Irfftn", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Ifft2")
class Ifft2(OpDef):
    """2D inverse discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Ifft2`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def ifft2(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the 2-dimensional inverse discrete Fourier Transform.

    Args:
        input (Tensor): 2D frequency-domain input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`s`, `axes`, `norm`).

    Returns:
        OpValue: Reconstructed 2D `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Ifft2", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Ifft2", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Rfft2")
class Rfft2(OpDef):
    """2D real-input discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Rfft2`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def rfft2(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the 2-dimensional discrete Fourier Transform of a real array.

    Args:
        input (Tensor): Real-valued 2D input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`s`, `axes`, `norm`).

    Returns:
        OpValue: Complex 2D FFT `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Rfft2", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Rfft2", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Irfft2")
class Irfft2(OpDef):
    """2D inverse real-output discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Irfft2`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def irfft2(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the 2-dimensional inverse of `rfft2`.

    Args:
        input (Tensor): Complex frequency-domain input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`s`, `axes`, `norm`).

    Returns:
        OpValue: Real-valued 2D output `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Irfft2", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Irfft2", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Fftnd")
class Fftnd(OpDef):
    """Multi-dimensional discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Fftnd`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def fftnd(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the multi-dimensional discrete Fourier Transform.

    Args:
        input (Tensor): Input signal tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments.

    Returns:
        OpValue: Complex multi-dimensional FFT `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Fftnd", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Fftnd", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Ifftnd")
class Ifftnd(OpDef):
    """Multi-dimensional inverse discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Ifftnd`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def ifftnd(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the multi-dimensional inverse discrete Fourier Transform.

    Args:
        input (Tensor): Frequency-domain input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments.

    Returns:
        OpValue: Reconstructed multi-dimensional `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Ifftnd", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Ifftnd", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Rfftnd")
class Rfftnd(OpDef):
    """Multi-dimensional real-input discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Rfftnd`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def rfftnd(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the multi-dimensional discrete Fourier Transform for real input.

    Args:
        input (Tensor): Real-valued input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments.

    Returns:
        OpValue: Complex frequency-domain `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Rfftnd", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Rfftnd", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Irfftnd")
class Irfftnd(OpDef):
    """Multi-dimensional inverse real-output discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Irfftnd`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def irfftnd(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the inverse of `rfftnd` to produce a real multi-dimensional tensor.

    Args:
        input (Tensor): Complex frequency-domain input tensor.
        *args (OpValue): Optional shape and axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments.

    Returns:
        OpValue: Real-valued output `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Irfftnd", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Irfftnd", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Fftshift")
class Fftshift(OpDef):
    """Shift zero-frequency component to the center of the spectrum."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Fftshift`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword axes attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def fftshift(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Shift the zero-frequency component to the center of the spectrum.

    Args:
        input (Tensor): Input spectrum tensor.
        *args (OpValue): Optional axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`axes`).

    Returns:
        OpValue: Frequency-shifted `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Fftshift", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Fftshift", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Ifftshift")
class Ifftshift(OpDef):
    """Inverse of `Fftshift` shifting zero-frequency component back to origin."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Ifftshift`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword axes attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def ifftshift(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Inverse of `fftshift`, shifting the zero-frequency component back to the origin.

    Args:
        input (Tensor): Centered spectrum tensor.
        *args (OpValue): Optional axes positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`axes`).

    Returns:
        OpValue: Unshifted spectrum `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Ifftshift", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Ifftshift", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Hfft")
class Hfft(OpDef):
    """Hermitian discrete Fourier Transform operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Hfft`.

        Args:
            *args (OpValue): Input tensor positional arguments.
            **kwargs (OpValue): Keyword FFT attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def hfft(input: Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Compute the FFT of a signal that has Hermitian symmetry, yielding a real spectrum.

    Args:
        input (Tensor): Hermitian-symmetric input tensor.
        *args (OpValue): Optional length and axis positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`n`, `axis`, `norm`).

    Returns:
        OpValue: Real-valued spectrum `Tensor`.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Hfft", input.data, *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    return _emit_signal_node("Hfft", [input], kwargs, extract_shape(input), _sig_dtype(input))


@register_op("Rfftfreq")
class Rfftfreq(OpDef):
    """Real-input discrete Fourier Transform sample frequency bin operation definition."""

    def infer_shape(self, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Infer output shape for `Rfftfreq`.

        Args:
            *args (OpValue): Input window length arguments.
            **kwargs (OpValue): Keyword sample spacing attributes.

        Returns:
            OpValue: Inferred output shape tuple.
        """
        _ = kwargs
        return extract_shape(args[0]) if args else ()


def rfftfreq(input: int | Tensor, *args: OpValue, **kwargs: OpValue) -> OpValue:
    """Return the Discrete Fourier Transform sample frequencies for usage with `rfft`.

    Args:
        input (int | Tensor): Window length integer or scalar tensor.
        *args (OpValue): Optional sample spacing positional arguments.
        **kwargs (OpValue): Optional keyword arguments (`d`).

    Returns:
        OpValue: 1D `Tensor` of sample frequency bin centers.
    """
    if config.eager_mode:
        backend = get_active_backend()
        data = execute_eager_backend_op(backend, "Rfftfreq", extract_data(input), *args, **kwargs)
        return Tensor(
            data,
            TensorConfig(
                extract_shape(data, extract_shape(input)),
                extract_dtype(input, "float32"),
                extract_device(input, None),
            ),
        )
    t_in = input if isinstance(input, Tensor) else Tensor(input, TensorConfig((), "int64", None))
    return _emit_signal_node("Rfftfreq", [t_in], kwargs, extract_shape(t_in), _sig_dtype(t_in))
