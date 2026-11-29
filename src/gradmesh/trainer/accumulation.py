"""One normalized optimizer proposal after all microbatches agree."""

from dataclasses import dataclass
from math import fsum
from time import perf_counter_ns
from typing import Any

from ..checkpoint import Receipt, Snapshot
from ..collective.messages import RoundResult, WorkAssignment
from ..collective.protocol import Address, Member, Round
from ..collective.reduce import Reducer, Reduction, StepCollective, weight_close
from ..collective.wire import Frame
from ..data import Dataset, Shard, ShardLedger, Window
from ..errors import ProtocolError
from ..group.faults import Boundary, BoundaryEvent, Hook
from ..group.supervisor import GroupSupervisor
from .state import Optimizer, TrainingState


@dataclass(frozen=True, slots=True)
class RankMeasurement:
    rank: int
    count: int
    weight: float
    active: int
    features: int
    effective_features: int
    coverage: str

    @classmethod
    def of(cls, partition: Shard, dataset: Dataset) -> "RankMeasurement":
        features = sum(len(dataset.records[ticket.sample_id].features) for ticket in partition.tickets)
        return cls(
            partition.rank, len(partition.tickets), partition.weight,
            partition.active_samples, features, partition.effective_features, partition.digest,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "rank": self.rank, "count": self.count, "weight": self.weight,
            "active": self.active, "features": self.features,
            "effective_features": self.effective_features, "coverage": self.coverage,
        }


@dataclass(frozen=True, slots=True)
class RoundMeasurement:
    index: int
    sample_count: int
    weight: float
    elapsed_ns: int
    rank_compute_ns: tuple[int, ...]
    duplicate_frames: int
    stale_frames: int
    assignments: tuple[RankMeasurement, ...]

    @property
    def rank_loads(self) -> tuple[int, ...]:
        return tuple(item.effective_features for item in self.assignments)

    @property
    def max_rank_load(self) -> int:
        return max(self.rank_loads)

    @property
    def load_imbalance(self) -> int:
        loads = self.rank_loads
        return max(loads) - min(loads)

    def to_json(self) -> dict[str, Any]:
        compute = self.rank_compute_ns
        return {
            "microbatch": self.index, "sample_count": self.sample_count, "weight": self.weight,
            "round_trip_ns": self.elapsed_ns, "rank_compute_ns": list(compute),
            "rank_skew_ns": max(compute) - min(compute), "duplicate_frames": self.duplicate_frames,
            "stale_frames": self.stale_frames,
            "rank_effective_features": list(self.rank_loads),
            "max_rank_effective_features": self.max_rank_load,
            "load_imbalance_features": self.load_imbalance,
            "assignments": [assignment.to_json() for assignment in self.assignments],
        }


@dataclass(frozen=True, slots=True)
class Proposal:
    state: TrainingState
    receipt: Receipt
    rounds: tuple[RoundMeasurement, ...]


class WindowAccumulator:
    def __init__(self, window: Window, parameter_count: int):
        self.window = window
        self.parameter_count = parameter_count
        self._next = 0
        self._active = 0
        self._weight: list[float] = []
        self._loss: list[float] = []
        self._sum = [0.0] * parameter_count
        self._correction = [0.0] * parameter_count

    def _add_component(self, index: int, value: float) -> None:
        prior = self._sum[index]
        updated = prior + value
        if abs(prior) >= abs(value):
            self._correction[index] += (prior - updated) + value
        else:
            self._correction[index] += (value - updated) + prior
        self._sum[index] = updated

    def accept(self, index: int, reduction: Reduction) -> None:
        if index != self._next or index >= len(self.window.microbatches):
            raise ProtocolError("microbatch is out of accumulation order")
        if (
            reduction.count != len(self.window.microbatches[index])
            or len(reduction.numerator) != self.parameter_count
        ):
            raise ProtocolError("microbatch does not cover its accumulation window")
        self._next += 1
        self._active += reduction.active
        self._weight.append(reduction.weight)
        self._loss.append(reduction.loss)
        for coordinate, item in enumerate(reduction.numerator):
            self._add_component(coordinate, item)

    def finish(self, expected_weight: float, expected_active: int) -> tuple[float, float | None, tuple[float, ...]]:
        if self._next != len(self.window.microbatches):
            raise ProtocolError("cannot normalize a partially accumulated window")
        weight = fsum(self._weight)
        if not weight_close(weight, expected_weight) or self._active != expected_active:
            raise ProtocolError("accumulated gradient weight does not match the global window")
        # Normalize once after all reduction numerators have been accumulated.
        if not weight:
            return 0.0, None, (0.0,) * self.parameter_count
        vector = tuple(
            (value + correction) / weight
            for value, correction in zip(self._sum, self._correction, strict=True)
        )
        return weight, fsum(self._loss) / weight, vector


def execute_window(
    dataset: Dataset, snapshot: Snapshot, window: Window, group: GroupSupervisor,
    attempt: str, hook: Hook,
) -> Proposal:
    state = snapshot.state
    layout = state.plan.model.layout
    claim = group.prepared
    if claim is None or claim.state != state.fingerprint or claim.snapshot != snapshot.ref.digest:
        raise ProtocolError("worker group is unprepared for the current snapshot")
    if group.group_epoch is None:
        raise ProtocolError("worker group is not running")
    shards = ShardLedger(dataset)
    accumulator = WindowAccumulator(window, layout.size)
    rounds = []
    for index, tickets in enumerate(window.microbatches):
        step = Round(state.run_id, group.group_epoch, attempt, state.step + 1, index, claim.state)
        partitions = shards.assign(tickets, group.width)
        collective = StepCollective(step, group.members, Reducer(layout, group.execution.bucket_size, partitions))
        start = perf_counter_ns()
        deadline = group.deadline()
        for member, shard in zip(group.members, partitions, strict=True):
            address = Address(step, member)
            work = WorkAssignment(address, group.width, group.execution.bucket_size, shard.tickets)
            group.send(member.rank, work.to_frame(), deadline)
        hook(BoundaryEvent(
            Boundary.SHARDS_SENT, group.group_epoch, state.step + 1, snapshot.ref.generation,
            index, count=len(tickets), attempt=attempt, terminate=group.terminate,
            details={"shards": [shard.to_json() for shard in partitions]},
        ))

        def observe(member: Member, frame: Frame, accepted: bool) -> None:
            hook(BoundaryEvent(
                Boundary.CONTRIBUTION, group.group_epoch, state.step + 1, snapshot.ref.generation,
                index, member.rank, attempt=attempt, terminate=group.terminate,
                details={"kind": frame.kind, "frame": frame, "accepted": accepted},
            ))

        reduced = collective.collect(lambda: group.receive(deadline), observe)
        accumulator.accept(index, reduced)
        result_value = reduced.value
        for member in group.members:
            result = RoundResult(Address(step, member), result_value)
            group.send(member.rank, result.to_frame(), deadline)
        rounds.append(RoundMeasurement(
            index, reduced.count, reduced.weight, perf_counter_ns() - start, reduced.per_rank_compute,
            collective.duplicates, collective.stale,
            tuple(RankMeasurement.of(partition, dataset) for partition in partitions),
        ))

    weights = tuple(dataset.records[ticket.sample_id].weight for ticket in window.tickets)
    active = sum(weight > 0 for weight in weights)
    weight, loss, gradient = accumulator.finish(fsum(weights), active)
    candidate = Optimizer.apply(state, window.end, weight, gradient)
    receipt = Receipt(
        attempt, group.group_epoch, group.width, window.start, window.end, candidate.step,
        window.sample_count, active, len(window.microbatches), window.identity, weight,
        state.plan.optimizer.rate, loss, gradient,
    )
    hook(BoundaryEvent(
        Boundary.WINDOW_PREPARED, group.group_epoch, state.step + 1, snapshot.ref.generation,
        count=window.sample_count, attempt=attempt, terminate=group.terminate,
    ))
    return Proposal(candidate, receipt, tuple(rounds))
