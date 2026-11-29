"""Aggregate real training and worker measurements from the v1 attempt log."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, fsum, isclose
from pathlib import Path
from typing import Any

from ..checkpoint import SnapshotStore
from ..codec import expect_digest, fields, integer, name, number
from ..errors import Corrupt, Invalid
from .journal import Event, EventJournal


@dataclass(frozen=True, slots=True)
class Distribution:
    count: int
    total_ns: int
    minimum_ns: int | None
    median_ns: int | None
    p95_ns: int | None
    maximum_ns: int | None

    @classmethod
    def of(cls, values: list[int]) -> "Distribution":
        if not values:
            return cls(0, 0, None, None, None, None)
        samples = sorted(values)
        count = len(samples)
        return cls(
            count, sum(samples), samples[0], samples[ceil(count / 2) - 1],
            samples[ceil(count * 0.95) - 1], samples[-1],
        )

    def to_json(self) -> dict[str, int | None]:
        return {
            "count": self.count, "total_ns": self.total_ns, "min_ns": self.minimum_ns,
            "p50_ns": self.median_ns, "p95_ns": self.p95_ns, "max_ns": self.maximum_ns,
        }


@dataclass(frozen=True, slots=True)
class AssignmentTiming:
    rank: int
    count: int
    active: int
    weight: float
    features: int
    coverage: str

    @classmethod
    def read(cls, document: Any, expected_rank: int) -> "AssignmentTiming":
        raw = fields(document, ("rank", "count", "active", "weight", "features", "coverage"), "profile assignment")
        rank = integer(raw["rank"], "assignment rank", expected_rank, expected_rank)
        count = integer(raw["count"], "assignment record count", 0, 8192)
        active = integer(raw["active"], "active record count", 0, count)
        features = integer(raw["features"], "rank feature count", 0, count * 1024)
        weight = number(raw["weight"], "assignment weight")
        if weight < 0 or bool(active) != bool(weight):
            raise Invalid("rank assignment weight is inconsistent with its active count")
        return cls(rank, count, active, weight, features, expect_digest(raw["coverage"], "rank coverage"))


@dataclass(frozen=True, slots=True)
class RoundTiming:
    index: int
    elapsed_ns: int
    compute_ns: tuple[int, ...]
    skew_ns: int
    duplicate: int
    stale: int
    weight: float
    samples: int
    assignments: tuple[AssignmentTiming, ...] = ()

    @classmethod
    def read(cls, document: Any) -> "RoundTiming":
        values = fields(
            document, (
                "microbatch", "round_trip_ns", "rank_compute_ns", "rank_skew_ns", "duplicate_frames",
                "stale_frames", "sample_count", "weight",
            ), "round timings", ("assignments",),
        )
        durations = values["rank_compute_ns"]
        if not isinstance(durations, list) or not 2 <= len(durations) <= 64:
            raise Invalid("round timing must describe the active rank count")
        vector = tuple(integer(item, "rank compute time") for item in durations)
        skew = integer(values["rank_skew_ns"], "rank skew")
        if skew != max(vector) - min(vector):
            raise Invalid("round rank skew disagrees with worker measurements")
        weight = number(values["weight"], "round weight")
        if weight < 0:
            raise Invalid("round weight is negative")
        count = integer(values["sample_count"], "round sample count", 1)
        assignments: tuple[AssignmentTiming, ...] = ()
        if "assignments" in values:
            supplied = values["assignments"]
            if not isinstance(supplied, list) or len(supplied) != len(vector):
                raise Invalid("round measurement must include every rank assignment")
            assignments = tuple(AssignmentTiming.read(item, rank) for rank, item in enumerate(supplied))
            if sum(item.count for item in assignments) != count or not isclose(
                fsum(item.weight for item in assignments), weight, rel_tol=1e-14, abs_tol=0.0,
            ):
                raise Invalid("rank assignments do not sum to the measured round")
        return cls(
            integer(values["microbatch"], "microbatch index"),
            integer(values["round_trip_ns"], "microbatch duration"),
            vector, skew,
            integer(values["duplicate_frames"], "duplicate frame count"),
            integer(values["stale_frames"], "stale frame count"),
            weight,
            count, assignments,
        )


class _AttemptTiming:
    def __init__(self, generation: int, attempt: str, elapsed_ns: int, expected_rounds: int):
        self.generation = generation
        self.attempt = attempt
        self.elapsed_ns = elapsed_ns
        self.expected_rounds = expected_rounds
        self.rounds: list[RoundTiming] = []

    def append(self, first: int, rounds: list[Any]) -> None:
        if first != len(self.rounds) or first + len(rounds) > self.expected_rounds:
            raise Invalid("round timings are duplicated or out of order")
        for index, item in enumerate(rounds, start=first):
            timing = RoundTiming.read(item)
            if timing.index != index:
                raise Invalid("round timing does not match its sequence")
            if self.rounds and len(timing.compute_ns) != len(self.rounds[0].compute_ns):
                raise Invalid("one attempt recorded more than one group width")
            self.rounds.append(timing)


class TrainingProfile:
    def __init__(self, root: Path):
        self.store = SnapshotStore(root)
        self._timings: dict[int, _AttemptTiming] = {}
        self._wire: Counter[str] = Counter()
        self._failures: Counter[str] = Counter()
        self._groups: dict[int, int] = {}
        self._formed: dict[int, int] = {}
        self._sessions = 0

    def _publish(self, event: Event) -> None:
        item = event.detail
        gen = integer(item.get("generation"), "measurement generation", 1)
        if gen in self._timings:
            raise Invalid("commit generation has two publication measurements")
        self._timings[gen] = _AttemptTiming(
            gen,
            name(item.get("attempt"), "measurement attempt"),
            integer(item.get("duration_ns"), "window duration"),
            integer(item.get("microbatches"), "expected microbatches", 1, 8192),
        )

    def _append_rounds(self, event: Event) -> None:
        item = event.detail
        gen = integer(item.get("generation"), "round generation", 1)
        attempt = name(item.get("attempt"), "round measurement attempt")
        record = self._timings.get(gen)
        if record is None or record.attempt != attempt:
            raise Invalid("round measurements have no matching publication")
        raw = item.get("rounds")
        if not isinstance(raw, list) or not 1 <= len(raw) <= 64:
            raise Invalid("round measurements exceed the event limit")
        record.append(integer(item.get("first"), "first round"), raw)

    def _session_finished(self, event: Event) -> None:
        self._sessions += 1
        raw = fields(
            event.detail.get("wire"),
            ("sent_frames", "received_frames", "sent_bytes", "received_bytes", "polls"),
            "session wire counters",
        )
        self._wire.update({key: integer(value, key) for key, value in raw.items()})

    def _accept(self, event: Event, upper: int) -> None:
        if event.kind == "head_published" and event.detail.get("generation", upper + 1) <= upper:
            self._publish(event)
        elif event.kind == "round_measurements" and event.detail.get("generation", upper + 1) <= upper:
            self._append_rounds(event)
        elif event.kind == "attempt_aborted":
            self._failures[name(event.detail.get("reason"), "abort reason")] += 1
        elif event.kind == "session_finished":
            self._session_finished(event)
        elif event.kind == "group_ready":
            key = integer(event.detail.get("group"), "group generation", 1)
            members = event.detail.get("members")
            if not isinstance(members, list) or not 2 <= len(members) <= 64 or key in self._groups:
                raise Invalid("group evidence must list the workers once per group")
            self._groups[key] = len(members)
        elif event.kind == "group_formed":
            # A group whose processes were started or renamed but which never
            # became ready. It is process-replacement evidence, not usable work.
            key = integer(event.detail.get("group"), "formed group generation", 1)
            members = event.detail.get("members")
            if not isinstance(members, list) or not 2 <= len(members) <= 64 or key in self._formed:
                raise Invalid("formed group evidence must list the workers once per group")
            self._formed[key] = len(members)

    def summary(self) -> dict[str, Any]:
        root = self.store.head()
        if root is None:
            raise Invalid("profiling requires a committed workspace")
        self._timings.clear()
        self._wire.clear()
        self._failures.clear()
        self._groups.clear()
        self._formed.clear()
        self._sessions = 0
        try:
            for event in EventJournal.read(self.store.root):
                self._accept(event, root.generation)
        except (Invalid, TypeError) as exc:
            raise Corrupt(f"invalid profile measurements: {exc}") from exc
        measured_attempts = [item for item in self._timings.values() if len(item.rounds) == item.expected_rounds]
        by_rank: dict[int, list[int]] = defaultdict(list)
        round_ns, skew_ns, gap_ns = [], [], []
        duplicates = stale = 0
        partitions: dict[int, Counter[str]] = defaultdict(Counter)
        for attempt in measured_attempts:
            for item in attempt.rounds:
                round_ns.append(item.elapsed_ns)
                skew_ns.append(item.skew_ns)
                gap_ns.append(max(0, item.elapsed_ns - max(item.compute_ns)))
                duplicates += item.duplicate
                stale += item.stale
                for rank, value in enumerate(item.compute_ns):
                    by_rank[rank].append(value)
                for assignment in item.assignments:
                    counter = partitions[assignment.rank]
                    counter["records"] += assignment.count
                    counter["active"] += assignment.active
                    counter["feature_values"] += assignment.features
                    counter["empty_rounds"] += not assignment.count
        windows = [item.elapsed_ns for item in measured_attempts]
        return {
            "head": root.to_json(), "complete_window_measurements": len(measured_attempts),
            "missing_or_partial_window_measurements": root.generation - len(measured_attempts),
            "sessions_with_wire_counters": self._sessions,
            "wire": dict(self._wire), "aborts": dict(self._failures), "groups": self._groups,
            "formed_groups": self._formed,
            "duplicate_frames": duplicates, "stale_frames": stale,
            "window": Distribution.of(windows).to_json(),
            "round_trip": Distribution.of(round_ns).to_json(),
            "slowest_rank_gap": Distribution.of(gap_ns).to_json(),
            "rank_skew": Distribution.of(skew_ns).to_json(),
            "compute_by_rank": {rank: Distribution.of(values).to_json() for rank, values in by_rank.items()},
            "assigned_work_by_rank": {rank: dict(values) for rank, values in partitions.items()},
        }
