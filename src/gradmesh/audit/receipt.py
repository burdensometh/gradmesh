"""Committed receipt projections and observational replay of attempt evidence."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ..checkpoint import Snapshot, SnapshotStore
from ..checkpoint.lineage import read_lineage_index
from ..codec import integer
from ..errors import Corrupt, Invalid
from .journal import EventJournal


@dataclass(frozen=True, slots=True)
class StepView:
    generation: int
    snapshot: str
    receipt: dict[str, Any]

    @classmethod
    def of(cls, snapshot: Snapshot) -> "StepView":
        if snapshot.receipt is None:
            raise Invalid("initial state has no step receipt")
        return cls(snapshot.ref.generation, snapshot.ref.digest, snapshot.receipt.to_v1())

    def to_json(self) -> dict[str, Any]:
        return {"generation": self.generation, "snapshot_sha256": self.snapshot, **self.receipt}


class ReceiptReader:
    def __init__(self, store: SnapshotStore):
        self.store = store

    def at(self, *, generation: int | None = None, step: int | None = None) -> Snapshot:
        if generation is not None and step is not None:
            raise Invalid("select a generation or an applied step")
        if generation is None and step is None:
            latest = self.store.open()
            if latest is not None:
                return latest
        if generation is not None:
            integer(generation, "generation")
        if step is not None:
            integer(step, "optimizer step")
        index = read_lineage_index(self.store)
        if index is not None:
            ref = index.generation_ref(generation) if generation is not None else index.step_ref(step)
            if ref is not None and self._chain_consistent(index, ref):
                snapshot = self.store.open(ref)
                if snapshot is not None and self._matches(snapshot, generation, step):
                    return snapshot
                # The index disagreed with the committed objects: ignore it and
                # resolve from the authoritative chain below.
            elif self._outside_committed_range(index, generation, step):
                # A complete, HEAD-bound index proves the target was never published.
                raise Invalid("requested generation or applied step is not visible")
        return self._walk(generation, step)

    def _chain_consistent(self, index, ref) -> bool:
        """Cross-check the indexed parent link against the immutable manifest.

        A tampered or stale entry that would redirect a query off the real chain
        fails this check, so the caller transparently falls back to a chain walk.
        """
        try:
            manifest = self.store.manifest(ref)
        except Corrupt:
            return False
        if manifest.generation != ref.generation:
            return False
        return index.parent_ref(ref) == manifest.parent

    @staticmethod
    def _outside_committed_range(index, generation: int | None, step: int | None) -> bool:
        if generation is not None:
            return generation > index.head.generation
        # Applied steps are monotonic; nothing above the head's recorded step can
        # be visible (step zero always exists at genesis).
        head_step = max(entry.step for entry in index.entries)
        return step > head_step

    @staticmethod
    def _matches(row: Snapshot, generation: int | None, step: int | None) -> bool:
        if generation is not None:
            return row.ref.generation == generation
        if step == row.state.step and (row.receipt is None or row.receipt.weight):
            return True
        return False

    def _walk(self, generation: int | None, step: int | None) -> Snapshot:
        for row in self.store.list():
            if generation == row.ref.generation:
                return row
            if step is not None and step == row.state.step and (row.receipt is None or row.receipt.weight):
                return row
        raise Invalid("requested generation or applied step is not visible")

    def follow(self, *, after: int = 0, limit: int = 100) -> Iterator[StepView]:
        integer(after, "last seen generation")
        integer(limit, "maximum receipts", 1, 10_000)
        root = self.store.head()
        if root is None or root.generation <= after:
            return
        # Walk backward from the selected HEAD before returning chronology.
        # Keeping just references avoids retaining every optimizer vector.
        refs = []
        current = root
        while current is not None and current.generation > after:
            refs.append(current)
            current = self.store.manifest(current).parent
        for ref in list(reversed(refs))[:limit]:
            row = self.store.open(ref)
            if row is not None:
                yield StepView.of(row)

    @staticmethod
    def describe(row: Snapshot, *, tensors: bool = False) -> dict[str, Any]:
        state = row.state
        payload: dict[str, Any] = {
            "generation": row.ref.generation, "snapshot_sha256": row.ref.digest, "run_id": state.run_id,
            "committed_step": state.step, "cursor": state.cursor.to_json(), "weight_seen": state.weight_seen,
            "state_sha256": state.fingerprint, "plan": state.plan.to_json(),
            "receipt": None if row.receipt is None else row.receipt.to_v1(),
        }
        if tensors:
            layout = state.plan.model.layout
            payload["parameters"] = layout.named(state.parameters)
            payload["velocity"] = layout.named(state.velocity)
        elif payload["receipt"] is not None:
            del payload["receipt"]["gradient"]
        return payload

    def inspect(self, *, tensors: bool = False) -> dict[str, Any]:
        row = self.at()
        counts: Counter[str] = Counter()
        workers: dict[int, set[int]] = defaultdict(set)
        for item in EventJournal.read(self.store.root):
            counts[item.kind] += 1
            if item.kind == "group_ready":
                group = item.detail["group"]
                workers[group].update(member["rank"] for member in item.detail["members"])
        return {
            **self.describe(row, tensors=tensors),
            "event_counts": dict(sorted(counts.items())),
            "groups": {str(key): sorted(value) for key, value in sorted(workers.items())},
        }
