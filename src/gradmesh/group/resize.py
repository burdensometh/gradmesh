"""In-flight requests to change the worker count at committed window boundaries.

A resize request never interrupts a window that has already dispatched work.
The coordinator drains pending requests only between windows, then rebuilds the
group from the freshly committed ``HEAD``. Re-sending a request with the same
identity and the same target width is idempotent; reusing the identity with a
different width is an explicit conflict.
"""

from dataclasses import dataclass
from threading import Lock

from ..codec import integer, name
from ..errors import Conflict, Invalid
from ..collective.messages import MAX_GROUP

MIN_GROUP = 2


@dataclass(frozen=True, slots=True)
class ResizeRequest:
    request_id: str
    workers: int

    def __post_init__(self) -> None:
        name(self.request_id, "resize request identity")
        integer(self.workers, "resize worker count", MIN_GROUP, MAX_GROUP)


@dataclass(frozen=True, slots=True)
class ResizeReceipt:
    request_id: str
    workers: int
    accepted: bool
    duplicated: bool

    @property
    def applied(self) -> bool:
        """True when this submission is the one that drives a group rebuild."""
        return self.accepted and not self.duplicated


class ResizeControl:
    """Thread-safe registry of resize requests awaiting the next window boundary."""

    def __init__(self) -> None:
        self._guard = Lock()
        self._requests: dict[str, ResizeRequest] = {}

    def submit(self, request_id: str, workers: int) -> ResizeReceipt:
        request = ResizeRequest(request_id, workers)
        with self._guard:
            existing = self._requests.get(request_id)
            if existing is not None:
                if existing.workers != request.workers:
                    raise Conflict(
                        f"resize request {request_id} already targets {existing.workers} workers, "
                        f"not {request.workers}"
                    )
                return ResizeReceipt(request_id, existing.workers, accepted=True, duplicated=True)
            self._requests[request_id] = request
            return ResizeReceipt(request_id, request.workers, accepted=True, duplicated=False)

    def drain(self) -> tuple[ResizeRequest, ...]:
        with self._guard:
            pending = tuple(self._requests.values())
            self._requests.clear()
            return pending

    def pending(self) -> bool:
        with self._guard:
            return bool(self._requests)

    def __len__(self) -> int:
        with self._guard:
            return len(self._requests)
