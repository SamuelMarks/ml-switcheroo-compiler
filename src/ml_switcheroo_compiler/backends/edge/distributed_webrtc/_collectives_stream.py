"""Chunked WebRTC DataChannel stream framing, compression, and backpressure."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import struct
import sys
import typing
import zlib

from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    coerce_bytes,
    coerce_int,
    coerce_operand_list,
    coerce_shape,
    require_callable,
)
from ml_switcheroo_compiler.backends.registry import get_active_backend

DEFAULT_CHUNK_SIZE: int = 16384
HIGH_WATERMARK_BYTES: int = 65536
LOW_WATERMARK_BYTES: int = 16384


@typing.runtime_checkable
class _OnMessageJsProto(typing.Protocol):
    """Protocol for JS-style WebRTC data channels exposing `onmessage`."""

    onmessage: BackendArg


@typing.runtime_checkable
class _OnMessagePyProto(typing.Protocol):
    """Protocol for Python-style WebRTC data channels exposing `on_message`."""

    on_message: BackendArg


@typing.runtime_checkable
class _BufferedLowJsProto(typing.Protocol):
    """Protocol for JS-style WebRTC data channels exposing `bufferedAmountLowThreshold`."""

    bufferedAmountLowThreshold: int


@typing.runtime_checkable
class _BufferedLowPyProto(typing.Protocol):
    """Protocol for Python-style WebRTC data channels exposing `buffered_amount_low_threshold`."""

    buffered_amount_low_threshold: int


@typing.runtime_checkable
class _OnBufferedLowJsProto(typing.Protocol):
    """Protocol for JS-style WebRTC data channels exposing `onbufferedamountlow`."""

    onbufferedamountlow: BackendArg


@typing.runtime_checkable
class _OnBufferedLowPyProto(typing.Protocol):
    """Protocol for Python-style WebRTC data channels exposing `on_buffered_amount_low`."""

    on_buffered_amount_low: BackendArg


@typing.runtime_checkable
class _DataEventProto(typing.Protocol):
    """Protocol for WebRTC message event wrappers exposing `.data`."""

    @property
    def data(self) -> BackendArg:
        """Return message payload.

        Returns:
            BackendArg: Event payload.
        """
        ...


@typing.runtime_checkable
class _ToBytesBufferProto(typing.Protocol):
    """Protocol for array/memoryview payloads exposing `.tobytes()`."""

    def tobytes(self) -> bytes:
        """Serialize buffer contents into raw bytes.

        Returns:
            bytes: Contiguous byte buffer.
        """
        ...


@typing.runtime_checkable
class _BufferedAmountJsProto(typing.Protocol):
    """Protocol for JS-style RTCDataChannel exposing `.bufferedAmount`."""

    @property
    def bufferedAmount(self) -> BackendArg:
        """Return queued byte count or callable getter.

        Returns:
            BackendArg: Queued byte count or callable.
        """
        ...


@typing.runtime_checkable
class _BufferedAmountPyProto(typing.Protocol):
    """Protocol for Python-style RTCDataChannel exposing `.buffered_amount`."""

    @property
    def buffered_amount(self) -> BackendArg:
        """Return queued byte count or callable getter.

        Returns:
            BackendArg: Queued byte count or callable.
        """
        ...


@typing.runtime_checkable
class _WaitDrainChannelProto(typing.Protocol):
    """Protocol for channels exposing an explicit `wait_drain()` hook."""

    @property
    def wait_drain(self) -> BackendArg:
        """Return drain coroutine or synchronous drain callable.

        Returns:
            BackendArg: Drain callable.
        """
        ...


@typing.runtime_checkable
class _SendChannelProto(typing.Protocol):
    """Protocol for channels exposing `.send(data)`."""

    @property
    def send(self) -> BackendArg:
        """Return channel send callable.

        Returns:
            BackendArg: Send callable.
        """
        ...


@typing.runtime_checkable
class _SendMessageChannelProto(typing.Protocol):
    """Protocol for channels exposing `.sendMessage(data)`."""

    @property
    def sendMessage(self) -> BackendArg:
        """Return JS-style sendMessage callable.

        Returns:
            BackendArg: Send callable.
        """
        ...


@typing.runtime_checkable
class _RecvChannelProto(typing.Protocol):
    """Protocol for pull-based channels exposing `.recv()`."""

    def recv(self) -> BackendArg | typing.Awaitable[BackendArg]:
        """Receive next raw payload or awaitable payload from channel.

        Returns:
            BackendArg | typing.Awaitable[BackendArg]: Raw payload or awaitable payload.
        """
        ...


@typing.runtime_checkable
class _ByteOrderDTypeProto(typing.Protocol):
    """Protocol for dtype descriptors exposing `.byteorder`."""

    @property
    def byteorder(self) -> str:
        """Return endianness indicator (`'<'`, `'>'`, `'='`, or `'|'`).

        Returns:
            str: Endianness character.
        """
        ...


@typing.runtime_checkable
class _DTypeStrProto(typing.Protocol):
    """Protocol for NumPy-compatible dtype descriptors exposing `.str`."""

    @property
    def str(self) -> str:
        """Return array-protocol typestr descriptor.

        Returns:
            str: Typestr representation (e.g., `'<f4'`).
        """
        ...


@typing.runtime_checkable
class _NewByteOrderDTypeProto(typing.Protocol):
    """Protocol for dtype descriptors supporting `.newbyteorder(...)`."""

    def newbyteorder(self, new_order: str) -> BackendArg:
        """Return dtype with swapped endianness `new_order`.

        Args:
            new_order (str): Target byte-order character.

        Returns:
            BackendArg: Byte-order-adjusted dtype.
        """
        ...


@typing.runtime_checkable
class _StreamTensorProto(typing.Protocol):
    """Protocol for concrete array buffers serializable over WebRTC."""

    @property
    def dtype(self) -> BackendArg:
        """Return tensor dtype descriptor.

        Returns:
            BackendArg: Element dtype.
        """
        ...

    @property
    def shape(self) -> BackendArg:
        """Return tensor shape tuple.

        Returns:
            BackendArg: Shape tuple.
        """
        ...

    def tobytes(self) -> BackendArg:
        """Serialize contiguous buffer to bytes.

        Returns:
            BackendArg: Raw bytes payload.
        """
        ...


@typing.runtime_checkable
class _ReshapableBufferProto(typing.Protocol):
    """Protocol for reconstructed byte buffers supporting `reshape`, `astype`, and `copy`."""

    @property
    def dtype(self) -> BackendArg:
        """Return element dtype descriptor.

        Returns:
            BackendArg: Element dtype.
        """
        ...

    def reshape(self, shape: tuple[int, ...]) -> BackendArg:
        """Reshape flat buffer to `shape`.

        Args:
            shape (tuple[int, ...]): Target tensor dimensions.

        Returns:
            BackendArg: Reshaped buffer.
        """
        ...

    def astype(self, dtype: BackendArg) -> BackendArg:
        """Cast buffer to `dtype`.

        Args:
            dtype (BackendArg): Target dtype.

        Returns:
            BackendArg: Casted buffer.
        """
        ...

    def copy(self) -> BackendArg:
        """Materialize owned copy of buffer.

        Returns:
            BackendArg: Owned buffer copy.
        """
        ...


def _as_tensor_seq(val: BackendArg) -> list[BackendArg]:
    """Convert `val` to a list of tensor chunks.

    Args:
        val (BackendArg): Split tensor chunks sequence.

    Returns:
        list[BackendArg]: List of tensor chunks.
    """
    return list(coerce_operand_list(val))


async def _invoke_send_fn(raw_fn: BackendArg, data: bytes) -> None:
    """Invoke a sync or async send callable `raw_fn` with `data`.

    Args:
        raw_fn (BackendArg): Channel send or sendMessage callable.
        data (bytes): Byte payload to transmit.
    """
    if asyncio.iscoroutinefunction(raw_fn):
        await require_callable(raw_fn)(data)
        return
    res = require_callable(raw_fn)(data)
    if inspect.isawaitable(res):
        await res


class WebRTCDataChannelStream:
    """Stream manager wrapping WebRTC RTCDataChannel event-driven communication."""

    channel: BackendArg
    chunk_size: int
    high_watermark: int
    low_watermark: int
    _recv_queue: asyncio.Queue[bytes]
    _drain_event: asyncio.Event

    def __init__(
        self,
        channel: BackendArg,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        high_watermark: int = HIGH_WATERMARK_BYTES,
        low_watermark: int = LOW_WATERMARK_BYTES,
    ) -> None:
        """Initialize WebRTCDataChannelStream.

        Args:
            channel (BackendArg): Underlying WebRTC RTCDataChannel or compatible mock.
            chunk_size (int): Size of individual binary chunks in bytes.
            high_watermark (int): Backpressure threshold in bytes.
            low_watermark (int): Drain threshold in bytes to resume transmission.
        """
        self.channel = channel
        self.chunk_size = chunk_size
        self.high_watermark = high_watermark
        self.low_watermark = low_watermark
        self._recv_queue = asyncio.Queue()
        self._drain_event = asyncio.Event()
        self._drain_event.set()
        self._setup_event_handlers()

    def _setup_event_handlers(self) -> None:
        """Attach onmessage and onbufferedamountlow handlers if supported by channel."""
        cand_msg: BackendArg | _OnMessageJsProto | _OnMessagePyProto = self.channel
        if isinstance(cand_msg, _OnMessageJsProto):
            cand_msg.onmessage = self._on_message
        elif isinstance(cand_msg, _OnMessagePyProto):
            cand_msg.on_message = self._on_message

        cand_low: BackendArg | _BufferedLowJsProto | _BufferedLowPyProto = self.channel
        if isinstance(cand_low, _BufferedLowJsProto):
            cand_low.bufferedAmountLowThreshold = self.low_watermark
        elif isinstance(cand_low, _BufferedLowPyProto):
            cand_low.buffered_amount_low_threshold = self.low_watermark

        cand_cb: BackendArg | _OnBufferedLowJsProto | _OnBufferedLowPyProto = self.channel
        if isinstance(cand_cb, _OnBufferedLowJsProto):
            cand_cb.onbufferedamountlow = self._on_buffered_amount_low
        elif isinstance(cand_cb, _OnBufferedLowPyProto):
            cand_cb.on_buffered_amount_low = self._on_buffered_amount_low

    def _on_message(self, event_or_data: BackendArg) -> None:
        """Event listener for incoming RTCDataChannel binary and text messages.

        Args:
            event_or_data (BackendArg): RTCDataChannel message event or raw byte payload.
        """
        cand_ev: BackendArg | _DataEventProto = event_or_data
        payload: BackendArg = cand_ev.data if isinstance(cand_ev, _DataEventProto) else event_or_data
        cand_tb: BackendArg | _ToBytesBufferProto = payload
        if isinstance(payload, bytes):
            self._recv_queue.put_nowait(payload)
        elif isinstance(payload, str):
            self._recv_queue.put_nowait(payload.encode("utf-8"))
        elif isinstance(cand_tb, _ToBytesBufferProto):
            self._recv_queue.put_nowait(coerce_bytes(cand_tb.tobytes()))
        else:
            self._recv_queue.put_nowait(coerce_bytes(payload))

    def _on_buffered_amount_low(self, event: BackendArg | None = None) -> None:
        """Event listener for RTCDataChannel bufferedamountlow event.

        Args:
            event (BackendArg | None): Low watermark drain event.
        """
        del event
        self._drain_event.set()

    def get_buffered_amount(self) -> int:
        """Retrieve the number of queued bytes in the send buffer.

        Returns:
            int: Number of queued bytes.
        """
        ch_js: BackendArg | _BufferedAmountJsProto = self.channel
        ch_py: BackendArg | _BufferedAmountPyProto = self.channel
        amt: BackendArg = (
            ch_js.bufferedAmount
            if isinstance(ch_js, _BufferedAmountJsProto)
            else (ch_py.buffered_amount if isinstance(ch_py, _BufferedAmountPyProto) else 0)
        )
        if callable(amt):
            return int(coerce_int(amt()))
        return int(coerce_int(amt))

    async def wait_backpressure(self) -> None:
        """Pause execution when bufferedAmount exceeds high watermark until drained."""
        if self.get_buffered_amount() > self.high_watermark:
            self._drain_event.clear()
            ch_drain: BackendArg | _WaitDrainChannelProto = self.channel
            if isinstance(ch_drain, _WaitDrainChannelProto) and callable(ch_drain.wait_drain):
                drain_fn = ch_drain.wait_drain
                if asyncio.iscoroutinefunction(drain_fn):
                    await drain_fn()
                else:
                    drain_fn()
                self._drain_event.set()
                return

            while self.get_buffered_amount() > self.low_watermark:
                try:
                    await asyncio.wait_for(self._drain_event.wait(), timeout=0.01)
                    break
                except asyncio.TimeoutError:
                    logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

    async def send_bytes(self, data: bytes) -> None:
        """Send raw bytes over the underlying channel.

        Args:
            data (bytes): Byte payload to transmit.
        """
        ch_send: BackendArg | _SendChannelProto = self.channel
        ch_msg: BackendArg | _SendMessageChannelProto = self.channel
        if isinstance(ch_send, _SendChannelProto):
            await _invoke_send_fn(ch_send.send, data)
        elif isinstance(ch_msg, _SendMessageChannelProto):
            await _invoke_send_fn(ch_msg.sendMessage, data)

    async def recv_bytes(self) -> bytes:
        """Receive the next chunk from the incoming queue or channel.

        Returns:
            bytes: Received chunk payload.
        """
        if not self._recv_queue.empty():
            return await self._recv_queue.get()
        ch_recv: BackendArg | _RecvChannelProto = self.channel
        if isinstance(ch_recv, _RecvChannelProto) and callable(ch_recv.recv):
            raw_res: BackendArg | typing.Awaitable[BackendArg] = ch_recv.recv()
            if isinstance(raw_res, typing.Awaitable):
                awaited_res: BackendArg = await raw_res
                return coerce_bytes(awaited_res)
            return coerce_bytes(raw_res)
        return await self._recv_queue.get()


def _extract_stream_tensor(data: BackendArg) -> _StreamTensorProto:
    """Verify `data` conforms to `_StreamTensorProto` for binary WebRTC transmission.

    Args:
        data (BackendArg): Candidate tensor buffer.

    Returns:
        _StreamTensorProto: Narrowed streamable tensor.

    Raises:
        TypeError: If `data` lacks `.dtype`, `.shape`, or `.tobytes()`.
    """
    cand: BackendArg | _StreamTensorProto = data
    if not isinstance(cand, _StreamTensorProto):
        raise TypeError("WebRTC stream payload must expose .dtype, .shape, and .tobytes().")
    return cand


def _narrow_reshapable(buf: BackendArg) -> _ReshapableBufferProto:
    """Narrow reconstructed backend buffer `buf` to `_ReshapableBufferProto`.

    Args:
        buf (BackendArg): Backend buffer returned by `frombuffer` / `reshape`.

    Returns:
        _ReshapableBufferProto: Narrowed buffer supporting `reshape`, `astype`, and `copy`.

    Raises:
        TypeError: If `buf` lacks required buffer operations.
    """
    cand: BackendArg | _ReshapableBufferProto = buf
    if not isinstance(cand, _ReshapableBufferProto):
        raise TypeError("Reconstructed WebRTC buffer must expose .dtype, .reshape(), .astype(), and .copy().")
    return cand


async def _send_data(
    conn: BackendArg | WebRTCDataChannelStream,
    data: BackendArg,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> None:
    """Send tensor over WebRTC DataChannel using chunked binary streaming protocol.

    Args:
        conn (BackendArg | WebRTCDataChannelStream): WebRTC DataChannel, stream adapter, or async connection.
        data (BackendArg): Tensor to serialize and stream.
        chunk_size (int): Size of individual binary chunks in bytes.
    """
    stream = conn if isinstance(conn, WebRTCDataChannelStream) else WebRTCDataChannelStream(conn, chunk_size=chunk_size)
    arr = _extract_stream_tensor(data)
    dtype_obj: BackendArg | _ByteOrderDTypeProto | _DTypeStrProto = arr.dtype
    arr_byteorder = str(dtype_obj.byteorder) if isinstance(dtype_obj, _ByteOrderDTypeProto) else "="

    native_order = "<" if sys.byteorder == "little" else ">"
    byteorder = native_order if arr_byteorder in ("=", "|") else arr_byteorder

    raw_bytes = coerce_bytes(arr.tobytes())
    total_bytes = len(raw_bytes)
    num_chunks = max(1, (total_bytes + chunk_size - 1) // chunk_size)

    dtype_str = str(dtype_obj.str) if isinstance(dtype_obj, _DTypeStrProto) else str(dtype_obj)
    meta = {
        "protocol": "webrtc_stream_v1",
        "shape": list(coerce_shape(arr.shape)),
        "dtype": dtype_str,
        "byteorder": byteorder,
        "total_bytes": total_bytes,
        "num_chunks": num_chunks,
        "chunk_size": chunk_size,
    }
    meta_bytes = b"META:" + json.dumps(meta).encode("utf-8")

    await stream.wait_backpressure()
    await stream.send_bytes(meta_bytes)

    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, total_bytes)
        chunk = raw_bytes[start:end]
        chksum: int = zlib.crc32(chunk)
        frame_header: bytes = struct.pack("!6sIII", b"CHUNK:", i, num_chunks, chksum)
        chunk_frame: bytes = frame_header + chunk
        await stream.wait_backpressure()
        await stream.send_bytes(chunk_frame)


async def _recv_data(conn: BackendArg | WebRTCDataChannelStream) -> BackendArg:
    """Receive tensor from WebRTC DataChannel with chunked reassembly and endianness handling.

    Args:
        conn (BackendArg | WebRTCDataChannelStream): WebRTC DataChannel, stream adapter, or async connection.

    Returns:
        BackendArg: Reconstructed backend array.

    Raises:
        ValueError: If received metadata header is corrupt or payload size mismatches.
    """
    stream = conn if isinstance(conn, WebRTCDataChannelStream) else WebRTCDataChannelStream(conn)

    header_bytes = await stream.recv_bytes()
    if not header_bytes.startswith(b"META:"):
        raise ValueError("Invalid WebRTC stream header: expected META: prefix")

    meta = json.loads(header_bytes[5:].decode("utf-8"))
    shape = tuple(int(s) for s in meta["shape"])
    dtype_str = str(meta["dtype"])
    num_chunks = int(meta["num_chunks"])
    total_bytes = int(meta["total_bytes"])
    expected_byteorder = str(meta.get("byteorder", "|"))

    chunks_map: dict[int, bytes] = {}
    for _ in range(num_chunks):
        chunk_raw = await stream.recv_bytes()
        if chunk_raw.startswith(b"CHUNK:") and len(chunk_raw) >= 18:
            _, chunk_idx, _expected_num, chunk_crc = struct.unpack("!6sIII", chunk_raw[:18])
            chunk_data = chunk_raw[18:]
            actual_crc = zlib.crc32(chunk_data)
            if actual_crc != chunk_crc:
                raise ValueError(
                    f"Checksum mismatch on received WebRTC chunk {chunk_idx}: expected {chunk_crc}, got {actual_crc}"
                )
            chunks_map[chunk_idx] = chunk_data
        else:
            chunks_map[len(chunks_map)] = chunk_raw

    chunks: list[bytes] = [chunks_map[i] for i in range(num_chunks)]
    payload = b"".join(chunks)
    if len(payload) != total_bytes:
        raise ValueError(f"Payload length mismatch: expected {total_bytes}, got {len(payload)}")

    raw_buf = _narrow_reshapable(get_active_backend().execute_op("frombuffer", payload, dtype=dtype_str))
    arr = _narrow_reshapable(raw_buf.reshape(shape))

    native_order = "<" if sys.byteorder == "little" else ">"
    if expected_byteorder in ("<", ">") and expected_byteorder != native_order:
        dt_cand: BackendArg | _NewByteOrderDTypeProto = arr.dtype
        if isinstance(dt_cand, _NewByteOrderDTypeProto):
            arr = _narrow_reshapable(arr.astype(dt_cand.newbyteorder("=")))

    return arr.copy()
