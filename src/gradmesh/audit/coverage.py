"""Compare observed training coverage to independently generated v1 epoch plans."""

from dataclasses import dataclass, field
from math import fsum, isclose
from typing import Any

from ..checkpoint import SnapshotStore
from ..codec import integer
from ..data import Cursor, Dataset, DatasetHistory
from ..errors import Corrupt, Invalid
from .reference import _stable_coverage, reference_window


@dataclass(slots=True)
class EpochCoverage:
    epoch: int
    observed_windows: int = 0
    observed_tickets: int = 0
    observed_active: int = 0
    applied: int = 0
    skipped: int = 0
    next_ordinal: int = 0
    closed: bool = False
    weights: list[float] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch, "windows": self.observed_windows, "tickets": self.observed_tickets,
            "active": self.observed_active, "weight": fsum(self.weights), "applied": self.applied,
            "skipped": self.skipped, "next_ordinal": self.next_ordinal, "closed": self.closed,
        }


@dataclass(frozen=True, slots=True)
class CoverageIssue:
    generation: int
    field: str
    expected: Any
    actual: Any

    def to_json(self) -> dict[str, Any]:
        return {"generation": self.generation, "field": self.field, "expected": self.expected, "actual": self.actual}


class CoverageAudit:
    def __init__(self, source: Dataset | DatasetHistory, store: SnapshotStore):
        self.source = source
        self.store = store

    def _dataset_at(self, cursor: Cursor) -> Dataset:
        return self.source.at_cursor(cursor) if isinstance(self.source, DatasetHistory) else self.source

    def check(self, *, through: int | None = None, detail_limit: int = 32) -> dict[str, Any]:
        integer(detail_limit, "coverage detail limit", 1, 1000)
        head = self.store.head()
        if head is None:
            raise Invalid("coverage audit requires a committed state")
        bound = head.generation if through is None else integer(through, "coverage generation", 0, head.generation)
        roots = []
        mark = head
        while mark is not None:
            if mark.generation <= bound:
                roots.append(mark)
            mark = self.store.manifest(mark).parent
        genesis = self.store.open(roots[-1])
        if genesis is None:
            raise Corrupt("coverage audit has no genesis")
        plan = genesis.state.plan
        plan.check_dataset(self._dataset_at(genesis.state.cursor))
        position = genesis.state.cursor
        epoch_views: dict[int, EpochCoverage] = {}
        issues: list[CoverageIssue] = []
        failures = 0

        def compare(gen: int, name: str, actual: Any, wanted: Any, *, approximate: bool = False) -> None:
            nonlocal failures
            matches = isclose(actual, wanted, rel_tol=1e-14, abs_tol=0.0) if approximate else actual == wanted
            if not matches:
                failures += 1
                if len(issues) < detail_limit:
                    issues.append(CoverageIssue(gen, name, wanted, actual))

        confirmed = 0
        for selected in reversed(roots[:-1]):
            snapshot = self.store.open(selected)
            if snapshot is None or snapshot.receipt is None:
                if snapshot is not None and snapshot.receipt is None:
                    # Data-lineage boundary: no window coverage to audit here.
                    position = snapshot.state.cursor
                    continue
                raise Corrupt("visible generation has no coverage receipt")
            record = snapshot.receipt
            expected = reference_window(self.source, plan, position)
            if expected is None:
                compare(selected.generation, "after_final_epoch", record.start.to_json(), None)
                break
            active_dataset = self._dataset_at(position)
            samples = tuple(active_dataset.records[ticket.sample_id] for ticket in expected.tickets)
            weight = fsum(sample.weight for sample in samples)
            positive = sum(sample.weight > 0 for sample in samples)
            compare(selected.generation, "start", record.start.to_json(), position.to_json())
            compare(selected.generation, "end", record.end.to_json(), expected.end.to_json())
            compare(selected.generation, "coverage", record.coverage_sha256, _stable_coverage(expected))
            compare(selected.generation, "count", record.count, len(samples))
            compare(selected.generation, "active", record.active, positive)
            compare(selected.generation, "weight", record.weight, weight, approximate=True)
            compare(selected.generation, "microbatches", record.microbatches, len(expected.microbatches))

            view = epoch_views.setdefault(position.epoch, EpochCoverage(position.epoch))
            view.observed_windows += 1
            view.observed_tickets += record.count
            view.observed_active += record.active
            view.applied += bool(record.weight)
            view.skipped += not record.weight
            view.weights.append(record.weight)
            view.next_ordinal = expected.end.ordinal
            view.closed = expected.end.epoch > position.epoch
            position = expected.end
            confirmed += 1

        return {
            "verified": failures == 0, "generation": bound, "checked_windows": confirmed,
            "next_cursor": position.to_json(), "epochs": [view.to_json() for view in epoch_views.values()],
            "mismatches": failures, "details": [value.to_json() for value in issues],
        }
