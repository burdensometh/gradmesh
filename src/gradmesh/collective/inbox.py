"""Incrementally read available worker bytes without blocking healthy ranks."""

from collections import deque
from dataclasses import dataclass, field
import socket
from struct import Struct

from ..errors import ProtocolError
from .wire import Frame, MAX_FRAME_BYTES, WireStats

_LENGTH = Struct("!I")
_READ_CHUNK = 64 * 1024


@dataclass(slots=True)
class FrameInbox:
    stats: WireStats
    _partial: bytearray = field(default_factory=bytearray)
    _expected: int | None = None
    _offset: int = 0
    _ready: deque[Frame] = field(default_factory=deque)

    @property
    def pending(self) -> bool:
        return bool(self._ready)

    @property
    def unfinished(self) -> bool:
        return self._expected is not None or self._offset < len(self._partial)

    def feed(self, chunk: bytes) -> None:
        if not chunk or len(chunk) > _READ_CHUNK:
            raise ProtocolError("an inbox chunk must contain between one byte and one read buffer")
        self._partial.extend(chunk)
        while self._parse_next():
            pass
        if self._offset == len(self._partial):
            self._partial.clear()
            self._offset = 0
        elif self._offset >= _READ_CHUNK:
            del self._partial[:self._offset]
            self._offset = 0

    def _parse_next(self) -> bool:
        available = len(self._partial) - self._offset
        if self._expected is None:
            if available < _LENGTH.size:
                return False
            length, = _LENGTH.unpack_from(self._partial, self._offset)
            if not 0 < length <= MAX_FRAME_BYTES:
                raise ProtocolError("frame length outside v1 bounds")
            self._expected = length
            self._offset += _LENGTH.size
            available -= _LENGTH.size
        length = self._expected
        if available < length:
            return False
        end = self._offset + length
        payload = bytes(self._partial[self._offset:end])
        self._ready.append(Frame.decode(payload))
        self.stats.received_frames += 1
        self.stats.received_bytes += _LENGTH.size + length
        self._offset = end
        self._expected = None
        return True

    def pop(self) -> Frame:
        return self._ready.popleft()

    def read_available(self, peer: socket.socket) -> None:
        peer.setblocking(False)
        try:
            chunk = peer.recv(_READ_CHUNK)
        except BlockingIOError:
            return
        if not chunk:
            message = "worker channel closed with an incomplete frame" if self.unfinished else "worker channel closed"
            raise EOFError(message)
        self.feed(chunk)
