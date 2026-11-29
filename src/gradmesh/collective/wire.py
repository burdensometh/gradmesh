"""Length-prefixed JSON frames over private local socketpairs."""

from dataclasses import dataclass
import socket
from struct import Struct
from time import monotonic
from typing import Any

from ..codec import canonical, decode, fields, integer, name
from ..errors import Invalid, ProtocolError

_HEADER = Struct("!I")
MAX_FRAME_BYTES = 16 * 1024 * 1024
WIRE_VERSION = 1

# Bounds on one worker-side coalesced write. Gradient bucket frames are
# accumulated in-process and flushed together, so a flush holds at most
# COALESCE_MAX_FRAMES frames or COALESCE_MAX_BUFFERED_BYTES encoded bytes;
# a single frame larger than the byte bound is emitted on its own.
COALESCE_MAX_FRAMES = 32
COALESCE_MAX_BUFFERED_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Frame:
    kind: str
    body: dict[str, Any]

    def encode(self) -> bytes:
        name(self.kind, "frame kind")
        payload = canonical({"v": WIRE_VERSION, "kind": self.kind, "body": self.body})
        if not 0 < len(payload) <= MAX_FRAME_BYTES:
            raise ProtocolError("frame exceeds its payload limit")
        return _HEADER.pack(len(payload)) + payload

    @classmethod
    def decode(cls, payload: bytes) -> "Frame":
        try:
            raw = fields(decode(payload), ("v", "kind", "body"), "wire frame")
            integer(raw["v"], "wire version", WIRE_VERSION, WIRE_VERSION)
            kind = name(raw["kind"], "frame kind")
            if not isinstance(raw["body"], dict):
                raise Invalid("frame body must be an object")
            return cls(kind, raw["body"])
        except Invalid as exc:
            raise ProtocolError(str(exc)) from exc


@dataclass(slots=True)
class WireStats:
    sent_frames: int = 0
    received_frames: int = 0
    sent_bytes: int = 0
    received_bytes: int = 0
    send_calls: int = 0

    def merge(self, other: "WireStats") -> None:
        self.sent_frames += other.sent_frames
        self.received_frames += other.received_frames
        self.sent_bytes += other.sent_bytes
        self.received_bytes += other.received_bytes
        self.send_calls += other.send_calls

    def to_json(self) -> dict[str, int]:
        return {
            "sent_frames": self.sent_frames, "received_frames": self.received_frames,
            "sent_bytes": self.sent_bytes, "received_bytes": self.received_bytes,
            "send_calls": self.send_calls,
        }


class FrameCodec:
    def __init__(self, channel: socket.socket):
        self.channel = channel
        self.stats = WireStats()
        self._pending = bytearray()
        self._pending_frames = 0

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("frame deadline elapsed")
        return remaining

    def _write(self, raw: bytes, deadline: float | None) -> None:
        self.channel.settimeout(self._remaining(deadline))
        self.channel.sendall(raw)
        self.stats.send_calls += 1

    def send(self, frame: Frame, deadline: float | None = None) -> None:
        # Control frames preserve their original ordering behind any buffered
        # gradient frames, so an explicit flush cannot reorder the stream.
        self.flush(deadline)
        raw = frame.encode()
        self._write(raw, deadline)
        self.stats.sent_frames += 1
        self.stats.sent_bytes += len(raw)

    def buffer_send(self, frame: Frame) -> None:
        """Stage a frame for a coalesced write without touching the socket."""
        raw = frame.encode()
        if self._pending and (
            self._pending_frames >= COALESCE_MAX_FRAMES
            or len(self._pending) + len(raw) > COALESCE_MAX_BUFFERED_BYTES
        ):
            self.flush()
        self._pending.extend(raw)
        self._pending_frames += 1
        self.stats.sent_frames += 1
        self.stats.sent_bytes += len(raw)

    def flush(self, deadline: float | None = None) -> None:
        """Write every buffered frame in a single socket call."""
        if not self._pending:
            return
        self._write(bytes(self._pending), deadline)
        self._pending.clear()
        self._pending_frames = 0

    @property
    def buffered_frames(self) -> int:
        return self._pending_frames

    def _receive_exact(self, length: int, deadline: float | None) -> bytearray:
        raw = bytearray(length)
        view = memoryview(raw)
        offset = 0
        while offset < length:
            self.channel.settimeout(self._remaining(deadline))
            received = self.channel.recv_into(view[offset:])
            if not received:
                raise EOFError("worker channel closed mid-frame" if offset else "worker channel closed")
            offset += received
        return raw

    def receive(self, deadline: float | None = None) -> Frame:
        head = self._receive_exact(_HEADER.size, deadline)
        size, = _HEADER.unpack(head)
        if not 0 < size <= MAX_FRAME_BYTES:
            raise ProtocolError("frame length outside v1 bounds")
        field = self._receive_exact(size, deadline)
        frame = Frame.decode(bytes(field))
        self.stats.received_frames += 1
        self.stats.received_bytes += _HEADER.size + size
        return frame

    def close(self) -> None:
        self.channel.close()
