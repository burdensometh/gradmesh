"""Committed receipt projections and observational replay of attempt evidence."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ..checkpoint import Snapshot, SnapshotStore
from ..checkpoint.binary import BYTE_ORDER, DTYPE, ELEMENT_BYTES, tensors_of
from ..codec import integer
from ..errors import Invalid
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
            "state_sha256": state.fingerprint, "state_format": row.state_format,
            "state_files": list(row.state_available), "plan": state.plan.to_json(),
            "receipt": None if row.receipt is None else row.receipt.to_v1(),
        }
        if tensors:
            layout = state.plan.model.layout
            payload["parameters"] = layout.named(state.parameters)
            payload["velocity"] = layout.named(state.velocity)
        elif payload["receipt"] is not None:
            del payload["receipt"]["gradient"]
        if row.binary_available:
            payload["state_binary"] = {
                "byte_order": BYTE_ORDER, "dtype": DTYPE, "element_bytes": ELEMENT_BYTES,
                "vectors": ["parameters", "velocity"], "tensors": tensors_of(state),
            }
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
