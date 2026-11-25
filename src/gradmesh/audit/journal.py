"""Versioned attempt evidence, separate from checkpoint authority."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns
from typing import Any
import os

from ..codec import decode, encoded, fields, integer, name
from ..errors import Corrupt, Invalid

EVENTS = "events.v1.jsonl"
MAX_EVENT_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class Event:
    sequence: int
    run_id: str
    kind: str
    time_ns: int
    detail: dict[str, Any]

    @classmethod
    def from_v1(cls, value: Any) -> "Event":
        raw = fields(value, ("version", "sequence", "run_id", "kind", "time_ns", "detail"), "attempt event")
        integer(raw["version"], "event version", 1, 1)
        if not isinstance(raw["detail"], dict):
            raise Invalid("event detail must be an object")
        return cls(
            integer(raw["sequence"], "event sequence", 1), name(raw["run_id"], "event run"),
            name(raw["kind"], "event kind"), integer(raw["time_ns"], "event time"), raw["detail"],
        )

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "sequence": self.sequence, "run_id": self.run_id,
            "kind": self.kind, "time_ns": self.time_ns, "detail": self.detail,
        }


def _scan(path: Path, *, carry_tail: list[int] | None = None) -> Iterator[Event]:
    try:
        file = path.open("rb")
    except FileNotFoundError:
        return
    with file:
        previous = 0
        while True:
            offset = file.tell()
            line = file.readline(MAX_EVENT_BYTES + 1)
            if not line:
                return
            if len(line) > MAX_EVENT_BYTES:
                raise Corrupt("attempt event is oversized")
            if not line.endswith(b"\n"):
                if carry_tail is not None:
                    carry_tail.append(offset)
                return
            try:
                event = Event.from_v1(decode(line))
            except Invalid as exc:
                raise Corrupt(f"cannot decode complete attempt event at byte {offset}: {exc}") from exc
            if event.sequence != previous + 1:
                raise Corrupt("attempt event sequence is discontinuous")
            previous = event.sequence
            yield event


class EventJournal:
    """The workspace writer owns appends. Readers can observe complete records."""

    def __init__(self, root: Path, run_id: str, *, clock: Callable[[], int] = monotonic_ns):
        self.path = root / EVENTS
        self.run_id = run_id
        self.clock = clock
        self.sequence = 0

    def __enter__(self) -> "EventJournal":
        tail: list[int] = []
        for event in _scan(self.path, carry_tail=tail):
            if event.run_id != self.run_id:
                raise Corrupt("event log belongs to a different run")
            self.sequence = event.sequence
        if tail:
            with self.path.open("r+b") as file:
                file.truncate(tail[0])
                file.flush()
                os.fsync(file.fileno())
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def append(self, kind: str, *, sync: bool = False, **detail: Any) -> Event:
        event = Event(self.sequence + 1, self.run_id, name(kind, "event kind"), self.clock(), detail)
        line = encoded(event.to_v1())
        if len(line) > MAX_EVENT_BYTES:
            raise Invalid("attempt event exceeds its record limit")
        with self.path.open("ab", buffering=0) as file:
            if file.write(line) != len(line):
                raise OSError("short event write")
            if sync:
                os.fsync(file.fileno())
        self.sequence += 1
        return event

    @staticmethod
    def read(root: Path, *, after: int = 0) -> Iterator[Event]:
        integer(after, "after event sequence")
        yield from (event for event in _scan(root / EVENTS) if event.sequence > after)
