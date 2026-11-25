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

    def merge(self, other: "WireStats") -> None:
        self.sent_frames += other.sent_frames
        self.received_frames += other.received_frames
        self.sent_bytes += other.sent_bytes
        self.received_bytes += other.received_bytes

    def to_json(self) -> dict[str, int]:
        return {
            "sent_frames": self.sent_frames, "received_frames": self.received_frames,
            "sent_bytes": self.sent_bytes, "received_bytes": self.received_bytes,
        }


class FrameCodec:
    def __init__(self, channel: socket.socket):
        self.channel = channel
        self.stats = WireStats()

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("frame deadline elapsed")
        return remaining

    def send(self, frame: Frame, deadline: float | None = None) -> None:
        raw = frame.encode()
        self.channel.settimeout(self._remaining(deadline))
        self.channel.sendall(raw)
        self.stats.sent_frames += 1
        self.stats.sent_bytes += len(raw)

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
