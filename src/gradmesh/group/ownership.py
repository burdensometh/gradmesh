"""Worker-side validation of exact load-balanced assignment and window progress."""

from dataclasses import dataclass
from math import fsum, isclose

from ..collective.messages import CollectiveValue, WorkAssignment
from ..collective.protocol import Member
from ..data import Dataset, SampleTicket, ShardLedger, Window, WindowPlanner
from ..errors import ProtocolError
from ..trainer.state import TrainingState


@dataclass(frozen=True, slots=True)
class ScheduleShape:
    group_size: int
    bucket_size: int


class WorkerOwnership:
    """Rebuilds the shared v1 window without relying on incoming sample IDs."""

    def __init__(self, dataset: Dataset, member: Member, initial: TrainingState):
        self.dataset = dataset
        self.member = member
        self.ledger = ShardLedger(dataset)
        plan = initial.plan
        self.planner = WindowPlanner(
            dataset, seed=plan.seed, epochs=plan.epochs,
            window=plan.window_size, microbatch=plan.microbatch_size,
        )
        self._window = self.planner.plan(initial.cursor)
        self._microbatch = 0
        self._shape: ScheduleShape | None = None
        self._pending = False

    def _get_window(self) -> Window:
        if self._window is None:
            raise ProtocolError("worker received work after its final dataset window")
        return self._window

    def accept(self, assignment: WorkAssignment) -> tuple[SampleTicket, ...]:
        window = self._get_window()
        if (
            self._pending or assignment.address.member != self.member
            or assignment.address.round.microbatch != self._microbatch
            or self._microbatch >= len(window.microbatches)
        ):
            raise ProtocolError("worker assignment does not match the current logical microbatch")
        shape = ScheduleShape(assignment.workers, assignment.bucket_size)
        if self._shape is None:
            self._shape = shape
        elif self._shape != shape:
            raise ProtocolError("worker assignments disagree on the layout of a single attempt")
        ticket_set = window.microbatches[self._microbatch]
        # Both sides derive the same deterministic feature-load partition.
        partitions = self.ledger.assign(ticket_set, shape.group_size)
        authorized = partitions[self.member.rank].tickets
        if assignment.tickets != authorized:
            raise ProtocolError("worker command does not contain exactly its authorized sample tickets")
        self._pending = True
        return authorized

    def finish_round(self, value: CollectiveValue) -> None:
        if not self._pending:
            raise ProtocolError("worker cannot finish a round without an active assignment")
        microbatch = self._get_window().microbatches[self._microbatch]
        weights = [self.dataset.records[ticket.sample_id].weight for ticket in microbatch]
        if (
            len(weights) != value.count or sum(weight > 0 for weight in weights) != value.active
            or not isclose(fsum(weights), value.weight, rel_tol=1e-14, abs_tol=0.0)
        ):
            raise ProtocolError("worker received a result for a different global sample span")
        self._microbatch += 1
        self._pending = False

    def install_next(self, previous: TrainingState, updated: TrainingState) -> None:
        window = self._get_window()
        if self._pending or self._microbatch != len(window.microbatches):
            raise ProtocolError("worker cannot advance a partly reduced training window")
        if updated.cursor != window.end or updated.plan != previous.plan:
            raise ProtocolError("worker commit does not advance the window exactly")
        samples = tuple(self.dataset.records[ticket.sample_id] for ticket in window.tickets)
        expected_weight = fsum(row.weight for row in samples)
        if (
            updated.step != previous.step + bool(expected_weight)
            or not isclose(
                updated.weight_seen, previous.weight_seen + expected_weight, rel_tol=1e-14, abs_tol=0.0,
            )
        ):
            raise ProtocolError("worker commit has a different weight or optimizer-step progression")
        if not expected_weight and (updated.parameters != previous.parameters or updated.velocity != previous.velocity):
            raise ProtocolError("worker received nontrivial changes for a zero-weight window")
        self._window = self.planner.plan(updated.cursor)
        self._microbatch = 0
        self._shape = None
