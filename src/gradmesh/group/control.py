"""Explicit clocks and a native process-side state installation barrier."""

from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.synchronize import Event
from threading import Lock

from ..codec import integer, number
from ..collective.protocol import Member
from ..errors import Invalid, ProtocolError


class ManualClock:
    def __init__(self, seconds: float = 0):
        self._now = number(seconds, "initial time")
        if self._now < 0:
            raise Invalid("initial time cannot be negative")
        self._guard = Lock()

    def __call__(self) -> float:
        with self._guard:
            return self._now

    def advance(self, seconds: float) -> float:
        elapsed = number(seconds, "clock advance")
        if elapsed < 0:
            raise Invalid("a monotonic clock cannot move backward")
        with self._guard:
            self._now = number(self._now + elapsed, "monotonic time")
            return self._now


@dataclass(slots=True)
class StartupPause:
    group_epoch: int
    rank: int
    arrived: Event
    release: Event
    maximum_wait: float

    @classmethod
    def create(cls, *, group_epoch: int, rank: int, maximum_wait: float = 15) -> "StartupPause":
        integer(group_epoch, "pause group epoch", 1)
        integer(rank, "pause rank", 0, 63)
        seconds = number(maximum_wait, "pause safety timeout")
        if not 0 < seconds <= 600:
            raise Invalid("pause safety timeout must be positive and at most ten minutes")
        runtime = get_context("spawn")
        return cls(group_epoch, rank, runtime.Event(), runtime.Event(), seconds)

    def match(self, member: Member) -> bool:
        return member.group_epoch == self.group_epoch and member.rank == self.rank

    def wait_at_install(self, member: Member) -> None:
        if self.match(member):
            self.arrived.set()
            if not self.release.wait(self.maximum_wait):
                raise ProtocolError("test startup gate timed out before state installation")

    def observed(self, timeout: float = 5) -> bool:
        return self.arrived.wait(timeout)

    def unblock(self) -> None:
        self.release.set()
