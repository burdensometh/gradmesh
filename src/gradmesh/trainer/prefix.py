"""Durable accumulation of a contiguous, fully reduced microbatch prefix.

A prefix belongs to one still-open window. It is stored beside the workspace but
outside the committed object graph, so publishing it never moves the public
``HEAD``: that file continues to name the last complete window. The record
carries the exact reduction accumulator, the per-microbatch weights, the ticket
coverage of the completed prefix, and the identity of the input state it was
computed from. A resumed coordinator rebuilds the same window from the committed
``HEAD`` and can only adopt the record when both identities agree.
"""

from dataclasses import dataclass
from math import fsum, isclose
from pathlib import Path
from typing import Any

from ..checkpoint.format import SnapshotRef
from ..codec import (
    atomic_write, decode, encoded, expect_digest, fields, fsync_directory, integer, limited_read,
    name,
)
from ..data import Cursor, Dataset, Window
from ..data.plan import coverage
from ..errors import Corrupt, Invalid
from ..group.gate import PrefixClaim, StateClaim
from .accumulation import AccumulationState

PREFIX = "prefix.v1.json"
MAX_PREFIX_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class WindowPrefix:
    run_id: str
    dataset: str
    input_state: str
    parent: SnapshotRef
    start: Cursor
    end: Cursor
    window_coverage: str
    microbatch_count: int
    completed_coverage: str
    completed_samples: int
    accumulation: AccumulationState

    def __post_init__(self) -> None:
        name(self.run_id, "prefix run ID")
        expect_digest(self.dataset, "prefix dataset identity")
        expect_digest(self.input_state, "prefix input state")
        integer(self.microbatch_count, "prefix microbatch count", 1, 8192)
        expect_digest(self.window_coverage, "prefix window coverage")
        expect_digest(self.completed_coverage, "prefix completed coverage")
        integer(self.completed_samples, "prefix sample count", 0, 8192)
        if not 1 <= self.accumulation.next < self.microbatch_count:
            raise Invalid("a stored prefix must contain a nonempty, strictly partial microbatch run")
        if self.end <= self.start:
            raise Invalid("prefix window does not advance its cursor")

    @property
    def completed(self) -> int:
        return self.accumulation.next

    def claim_of(self, snapshot: Any) -> PrefixClaim:
        """Bind this prefix to the requested committed snapshot before adoption.

        A prefix is only meaningful for the exact parent it was written against;
        this rejects an older prefix whose window has since been committed.
        """
        if snapshot.ref != self.parent:
            raise Corrupt("in-window prefix does not belong to the requested HEAD")
        return PrefixClaim(
            StateClaim.of(snapshot), self.completed, self.completed_coverage, self.completed_samples,
        )

    @classmethod
    def build(cls, parent: Any, window: Window, accumulation: AccumulationState) -> "WindowPrefix":
        if not 1 <= accumulation.next < len(window.microbatches):
            raise Invalid("cannot persist an empty, complete, or oversized prefix")
        completed = tuple(
            ticket for microbatch in window.microbatches[:accumulation.next] for ticket in microbatch
        )
        state = parent.state
        return cls(
            state.run_id, state.plan.dataset, state.fingerprint, parent.ref,
            window.start, window.end, window.identity, len(window.microbatches),
            coverage(completed), len(completed), accumulation,
        )

    def mismatch(self, parent: Any, window: Window, dataset: Dataset) -> str | None:
        """Return why this prefix cannot describe the pending window, if it cannot."""
        state = parent.state
        if self.parent != parent.ref:
            return "the prefix belongs to a window that is no longer pending"
        if self.run_id != state.run_id:
            return "the prefix belongs to a different run"
        if self.dataset != state.plan.dataset:
            return "the prefix belongs to a different dataset identity"
        if self.dataset != dataset.identity.fingerprint:
            return "the prefix belongs to a different dataset than the requested one"
        if self.input_state != state.fingerprint:
            return "the prefix was computed from a different input state"
        if self.start != window.start or self.end != window.end:
            return "the prefix covers a different cursor range"
        if self.window_coverage != window.identity:
            return "the prefix covers a different ticket range"
        if self.microbatch_count != len(window.microbatches):
            return "the prefix disagrees on the microbatch count"
        if len(self.accumulation.sums) != state.plan.model.layout.size:
            return "the prefix gradient does not match the model layout"
        completed = window.microbatches[:self.accumulation.next]
        tickets = tuple(ticket for microbatch in completed for ticket in microbatch)
        if len(tickets) != self.completed_samples:
            return "the prefix sample count does not match its microbatches"
        if coverage(tickets) != self.completed_coverage:
            return "the prefix completed ticket coverage differs"
        active = 0
        for index, microbatch in enumerate(completed):
            weights = [dataset.records[ticket.sample_id].weight for ticket in microbatch]
            if not isclose(
                fsum(weights), self.accumulation.weights[index], rel_tol=1e-14, abs_tol=0.0,
            ):
                return "the prefix weight does not match the completed microbatch"
            active += sum(weight > 0 for weight in weights)
        if active != self.accumulation.active:
            return "the prefix active count does not match the completed microbatch"
        return None

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "run_id": self.run_id, "dataset": self.dataset, "input_state": self.input_state,
            "parent": self.parent.to_json(), "cursor_start": self.start.to_json(),
            "cursor_end": self.end.to_json(), "window_coverage": self.window_coverage,
            "microbatches": self.microbatch_count, "completed_coverage": self.completed_coverage,
            "completed_samples": self.completed_samples, "accumulation": self.accumulation.to_json(),
        }

    @classmethod
    def from_v1(cls, value: Any) -> "WindowPrefix":
        raw = fields(
            value, (
                "version", "run_id", "dataset", "input_state", "parent", "cursor_start", "cursor_end",
                "window_coverage", "microbatches", "completed_coverage", "completed_samples", "accumulation",
            ), "window prefix",
        )
        integer(raw["version"], "prefix version", 1, 1)
        return cls(
            raw["run_id"], raw["dataset"], raw["input_state"], SnapshotRef.from_json(raw["parent"]),
            Cursor.from_json(raw["cursor_start"]), Cursor.from_json(raw["cursor_end"]),
            raw["window_coverage"], raw["microbatches"], raw["completed_coverage"],
            raw["completed_samples"], AccumulationState.from_json(raw["accumulation"]),
        )


def load(root: Path) -> WindowPrefix | None:
    try:
        raw = limited_read(root / PREFIX, MAX_PREFIX_BYTES)
    except FileNotFoundError:
        return None
    except (OSError, Invalid) as exc:
        raise Corrupt(f"cannot read the in-window prefix: {exc}") from exc
    try:
        return WindowPrefix.from_v1(decode(raw))
    except Invalid as exc:
        raise Corrupt(f"cannot decode the in-window prefix: {exc}") from exc


def save(root: Path, prefix: WindowPrefix) -> None:
    raw = encoded(prefix.to_v1())
    if len(raw) > MAX_PREFIX_BYTES:
        raise Invalid("in-window prefix is larger than the v1 limit")
    atomic_write(root / PREFIX, raw)


def clear(root: Path) -> None:
    path = root / PREFIX
    try:
        path.unlink()
    except FileNotFoundError:
        return
    fsync_directory(root)
