"""Explicit coordination boundaries for controlled native experiments."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from ..collective.protocol import Member
from ..collective.wire import Frame


class Boundary(StrEnum):
    MEMBERS_STARTED = "members_started"
    BEFORE_READY = "before_ready"
    SHARDS_SENT = "shards_sent"
    CONTRIBUTION = "contribution"
    WINDOW_PREPARED = "window_prepared"
    SNAPSHOT_STAGED = "snapshot_staged"
    HEAD_PUBLISHED = "head_published"
    CONVERSION_STAGED = "conversion_staged"


@dataclass(frozen=True, slots=True)
class BoundaryEvent:
    boundary: Boundary
    group_epoch: int | None = None
    step: int | None = None
    generation: int | None = None
    microbatch: int | None = None
    rank: int | None = None
    count: int | None = None
    attempt: str | None = None
    details: dict[str, Any] | None = None
    terminate: Callable[[int], None] | None = None


class Hook(Protocol):
    def __call__(self, boundary: BoundaryEvent) -> None: ...


class FrameFilter(Protocol):
    def __call__(self, member: Member, frame: Frame) -> tuple[Frame, ...]: ...


def no_fault(boundary: BoundaryEvent) -> None:
    return None


def accept_frame(member: Member, frame: Frame) -> tuple[Frame, ...]:
    return (frame,)
