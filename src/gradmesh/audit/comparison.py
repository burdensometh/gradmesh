"""Compare two committed training lineages across different process topologies."""

from dataclasses import dataclass
from itertools import zip_longest
from math import isfinite
from typing import Any, Iterator

from ..checkpoint import Snapshot, SnapshotRef, SnapshotStore
from ..codec import integer
from ..errors import Corrupt, Invalid
from .reference import Difference


def _ancestry(store: SnapshotStore, head: SnapshotRef) -> tuple[SnapshotRef, ...]:
    chain = []
    current: SnapshotRef | None = head
    while current is not None:
        chain.append(current)
        current = store.manifest(current).parent
    return tuple(reversed(chain))


def _validated(
    store: SnapshotStore, chain: tuple[SnapshotRef, ...], maximum: int | None,
) -> Iterator[Snapshot]:
    prior: Snapshot | None = None
    for mark in chain:
        if maximum is not None and mark.generation > maximum:
            return
        snapshot = store.open(mark)
        if snapshot is None:
            raise Corrupt("committed reference could not be reopened for comparison")
        if prior is not None:
            snapshot.validate_parent(prior)
        yield snapshot
        prior = snapshot


@dataclass(slots=True)
class RunComparison:
    left: SnapshotRef
    right: SnapshotRef
    through: int | None
    compared: int = 0
    left_sizes: set[int] | None = None
    right_sizes: set[int] | None = None
    largest_tensor_delta: float = 0.0
    difference: Difference | None = None

    @property
    def equivalent(self) -> bool:
        return self.difference is None

    def to_json(self) -> dict[str, Any]:
        return {
            "equivalent": self.equivalent,
            "left_head": self.left.to_json(),
            "right_head": self.right.to_json(),
            "through": self.through,
            "compared_generations": self.compared,
            "left_worker_counts": sorted(self.left_sizes or ()),
            "right_worker_counts": sorted(self.right_sizes or ()),
            "largest_tensor_delta": self.largest_tensor_delta,
            "difference": None if self.difference is None else self.difference.to_json(),
        }


class TrajectoryComparison:
    def __init__(self, *, atol: float = 1e-10, rtol: float = 1e-9):
        if not all(isfinite(value) and value >= 0 for value in (atol, rtol)):
            raise Invalid("comparison tolerances must be finite and nonnegative")
        self.atol = atol
        self.rtol = rtol

    def _equal(self, left: float | None, right: float | None) -> bool:
        if left is None or right is None:
            return left is right
        return abs(left - right) <= self.atol + self.rtol * max(abs(right), abs(left))

    @staticmethod
    def _difference(left: Snapshot, field: str, expected: Any, actual: Any) -> Difference:
        return Difference(left.ref.generation, left.state.step, field, None, None, expected, actual)

    def _scalar_difference(self, left: Snapshot, right: Snapshot) -> Difference | None:
        lhs, rhs = left.state, right.state
        for label, observed, expected in (
            ("plan", lhs.plan.to_json(), rhs.plan.to_json()),
            ("cursor", lhs.cursor.to_json(), rhs.cursor.to_json()),
            ("step", lhs.step, rhs.step),
        ):
            if observed != expected:
                return self._difference(left, label, expected, observed)
        if not self._equal(lhs.weight_seen, rhs.weight_seen):
            return self._difference(left, "weight_seen", rhs.weight_seen, lhs.weight_seen)
        receipt_a, receipt_b = left.receipt, right.receipt
        if receipt_a is None or receipt_b is None:
            if receipt_a is not receipt_b:
                return self._difference(left, "receipt", receipt_b is not None, receipt_a is not None)
            return None
        for label, observed, expected in (
            ("window_start", receipt_a.start.to_json(), receipt_b.start.to_json()),
            ("sample_count", receipt_a.count, receipt_b.count),
            ("active_count", receipt_a.active, receipt_b.active),
            ("coverage", receipt_a.coverage_sha256, receipt_b.coverage_sha256),
            ("microbatches", receipt_a.microbatches, receipt_b.microbatches),
            ("kind", receipt_a.kind, receipt_b.kind),
        ):
            if observed != expected:
                return self._difference(left, label, expected, observed)
        for label, observed, expected in (
            ("weight", receipt_a.weight, receipt_b.weight),
            ("loss_before_update", receipt_a.loss, receipt_b.loss),
        ):
            if not self._equal(observed, expected):
                return self._difference(left, label, expected, observed)
        return None

    def _vectors(self, left: Snapshot, right: Snapshot, report: RunComparison) -> Difference | None:
        pairs = [
            ("parameters", left.state.parameters, right.state.parameters),
            ("velocity", left.state.velocity, right.state.velocity),
        ]
        if left.state.ema is not None and right.state.ema is not None:
            pairs.append(("ema", left.state.ema, right.state.ema))
        elif left.state.ema is not None or right.state.ema is not None:
            return self._difference(
                left, "ema",
                "present" if right.state.ema is not None else "absent",
                "present" if left.state.ema is not None else "absent",
            )
        if left.receipt is not None and right.receipt is not None:
            pairs.append(("gradient", left.receipt.gradient, right.receipt.gradient))
        layout = left.state.plan.model.layout
        for label, observed, expected in pairs:
            for index, (a, b) in enumerate(zip(observed, expected, strict=True)):
                gap = abs(a - b)
                if isfinite(gap):
                    report.largest_tensor_delta = max(report.largest_tensor_delta, gap)
                if not self._equal(a, b):
                    tensor, position = layout.coordinate(index)
                    return Difference(left.ref.generation, left.state.step, label, tensor, position, b, a)
        return None

    def compare(self, left: SnapshotStore, right: SnapshotStore, *, through: int | None = None) -> RunComparison:
        prior, next_ = left.head(), right.head()
        if prior is None or next_ is None:
            raise Invalid("both trajectories need committed heads")
        if through is not None:
            integer(through, "comparison generation", 0, min(prior.generation, next_.generation))
        report = RunComparison(prior, next_, through, left_sizes=set(), right_sizes=set())
        left_history = _validated(left, _ancestry(left, prior), through)
        right_history = _validated(right, _ancestry(right, next_), through)
        for a, b in zip_longest(left_history, right_history):
            if a is None or b is None:
                remaining = a if a is not None else b
                report.difference = self._difference(remaining, "history_length", next_.generation, prior.generation)
                break
            if a.receipt is not None:
                report.left_sizes.add(a.receipt.workers)
            if b.receipt is not None:
                report.right_sizes.add(b.receipt.workers)
            report.compared += 1
            difference = self._scalar_difference(a, b)
            if difference is None:
                difference = self._vectors(a, b, report)
            if difference is not None:
                report.difference = difference
                break
        return report
