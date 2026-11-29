"""Advisory lineage index mapping committed generations and optimizer steps to snapshots.

The immutable snapshot chain under ``snapshots/`` remains the authority. This index
is a small, HEAD-bound projection written atomically after each publication so that
a historical lookup can resolve a generation or applied optimizer step without
opening every optimizer state file in the chain. Every read is validated against
``HEAD`` and the recorded parent links; any missing, corrupt, or inconsistent index
is ignored and callers fall back to walking the committed chain. Only snapshots
that are reachable from ``HEAD`` can ever appear here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..codec import (
    atomic_write, decode, digest, encoded, expect_digest, fields, integer, limited_read,
)
from ..errors import Invalid
from .format import RECEIPT, Receipt, SnapshotRef

if TYPE_CHECKING:
    from .store import SnapshotStore

INDEX_NAME = "lineage.v1.json"
MAX_INDEX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class LineageEntry:
    """One committed snapshot, recorded without its optimizer state bytes."""

    generation: int
    snapshot_digest: str
    parent: str | None
    step: int
    applied: bool

    def to_v1(self) -> dict[str, Any]:
        return {
            "generation": self.generation, "sha256": self.snapshot_digest,
            "parent_sha256": self.parent, "committed_step": self.step, "applied": self.applied,
        }

    @classmethod
    def from_v1(cls, value: Any) -> "LineageEntry":
        raw = fields(
            value, ("generation", "sha256", "parent_sha256", "committed_step", "applied"),
            "lineage index entry",
        )
        generation = integer(raw["generation"], "lineage generation")
        snapshot_digest = expect_digest(raw["sha256"], "lineage snapshot digest")
        parent = raw["parent_sha256"]
        if parent is not None:
            parent = expect_digest(parent, "lineage parent digest")
        step = integer(raw["committed_step"], "lineage optimizer step")
        applied = raw["applied"]
        if not isinstance(applied, bool):
            raise Invalid("lineage applied flag must be a boolean")
        if generation == 0:
            if parent is not None or applied or step != 0:
                raise Invalid("lineage genesis entry must start the chain at step zero")
        elif parent is None:
            raise Invalid("lineage entry is not linked to its predecessor")
        return cls(generation, snapshot_digest, parent, step, applied)


@dataclass(frozen=True, slots=True)
class LineageIndex:
    head: SnapshotRef
    entries: tuple[LineageEntry, ...]

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "head": self.head.to_json(),
            "entries": [entry.to_v1() for entry in self.entries],
        }

    @classmethod
    def from_v1(cls, value: Any) -> "LineageIndex":
        raw = fields(value, ("version", "head", "entries"), "lineage index")
        integer(raw["version"], "lineage index version", 1, 1)
        entries = raw["entries"]
        if not isinstance(entries, list) or not entries:
            raise Invalid("lineage index must list at least one entry")
        parsed = tuple(LineageEntry.from_v1(item) for item in entries)
        head = SnapshotRef.from_json(raw["head"])
        return cls(head, parsed)

    def validate(self) -> None:
        """Reject anything that does not describe one complete, ordered lineage."""
        generations: set[int] = set()
        expected_generation = 0
        previous_digest: str | None = None
        seen_steps: set[int] = set()
        for entry in self.entries:
            if entry.generation in generations:
                raise Invalid("lineage index contains duplicate generations")
            generations.add(entry.generation)
            if entry.generation != expected_generation:
                raise Invalid("lineage index generations are not consecutive")
            if entry.parent != previous_digest:
                raise Invalid("lineage index entry does not follow its predecessor")
            if entry.applied:
                if entry.step in seen_steps:
                    raise Invalid("lineage index maps one optimizer step twice")
                seen_steps.add(entry.step)
            previous_digest = entry.snapshot_digest
            expected_generation += 1
        last = self.entries[-1]
        if last.generation != self.head.generation or last.snapshot_digest != self.head.digest:
            raise Invalid("lineage index head does not match its final entry")

    def generation_ref(self, generation: int) -> SnapshotRef | None:
        for entry in self.entries:
            if entry.generation == generation:
                return SnapshotRef(entry.generation, entry.snapshot_digest)
        return None

    def step_ref(self, step: int) -> SnapshotRef | None:
        # The genesis snapshot owns optimizer step zero. Each later applied
        # generation introduces one positive step; zero-weight skips never do.
        for entry in self.entries:
            if entry.step == step and (step == 0 or entry.applied):
                return SnapshotRef(entry.generation, entry.snapshot_digest)
        return None

    def parent_ref(self, ref: SnapshotRef) -> SnapshotRef | None:
        for entry in self.entries:
            if entry.generation == ref.generation and entry.snapshot_digest == ref.digest:
                if entry.parent is None:
                    return None
                return SnapshotRef(entry.generation - 1, entry.parent)
        return None


def read_lineage_index(store: SnapshotStore) -> LineageIndex | None:
    """Return a validated index bound to the current HEAD, or ``None`` to fall back."""
    head = store.head()
    if head is None:
        return None
    try:
        raw = limited_read(store.root / INDEX_NAME, MAX_INDEX_BYTES)
    except (FileNotFoundError, OSError, Invalid):
        return None
    try:
        index = LineageIndex.from_v1(decode(raw))
        index.validate()
    except Invalid:
        return None
    if index.head != head:
        return None
    return index


def write_lineage_index(store: SnapshotStore, head: SnapshotRef, entries: tuple[LineageEntry, ...]) -> None:
    """Persist the index atomically; callers already hold the workspace writer lock."""
    index = LineageIndex(head, entries)
    index.validate()
    atomic_write(store.root / INDEX_NAME, encoded(index.to_v1()))


def entry_from_snapshot(parent_digest: str | None, snapshot: Any) -> LineageEntry:
    """Project a freshly committed snapshot into its compact index entry."""
    receipt = snapshot.receipt
    return LineageEntry(
        snapshot.ref.generation, snapshot.ref.digest, parent_digest,
        snapshot.state.step, receipt is not None and bool(receipt.weight),
    )


def rebuild_lineage_index(store: SnapshotStore) -> LineageIndex | None:
    """Rebuild the projection from the committed chain (used when no index exists).

    Manifests alone identify parents and whether a receipt exists; receipts are
    read only to recover the applied optimizer step and its zero-weight distinction.
    No optimizer state file is opened.
    """
    head = store.head()
    if head is None:
        return None
    entries: list[LineageEntry] = []
    ref: SnapshotRef | None = head
    while ref is not None:
        manifest = store.manifest(ref)
        step = 0
        applied = False
        if manifest.receipt_digest is not None:
            raw = limited_read(store.objects / ref.digest / RECEIPT, 8 * 1024 * 1024)
            if digest(raw) != manifest.receipt_digest:
                raise Invalid("receipt digest mismatch while rebuilding lineage index")
            receipt = Receipt.from_v1(decode(raw))
            step = receipt.committed_step
            applied = bool(receipt.weight)
        entries.append(LineageEntry(
            ref.generation, ref.digest,
            None if manifest.parent is None else manifest.parent.digest,
            step, applied,
        ))
        ref = manifest.parent
    ordered = tuple(reversed(entries))
    index = LineageIndex(head, ordered)
    index.validate()
    return index


__all__ = [
    "INDEX_NAME", "MAX_INDEX_BYTES", "LineageEntry", "LineageIndex",
    "read_lineage_index", "write_lineage_index", "rebuild_lineage_index",
    "entry_from_snapshot",
]
