"""Worker-side validation of exact contiguous assignment and window progress."""

from dataclasses import dataclass
from math import fsum, isclose

from ..collective.messages import CollectiveValue, WorkAssignment
from ..collective.protocol import Member
from ..data import Dataset, SampleTicket, Window, WindowPlanner
from ..data.plan import coverage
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

    @property
    def position(self) -> int:
        return self._microbatch

    def resume(self, microbatches: int, completed: str, samples: int) -> None:
        """Fast-forward to a prefix the coordinator proved was fully reduced earlier.

        The worker rebuilds the same window locally, so it recomputes the coverage
        of the skipped microbatches instead of trusting the supplied ticket list.
        """
        window = self._get_window()
        if self._pending or self._shape is not None or self._microbatch != 0:
            raise ProtocolError("worker cannot adopt a prefix after it started reducing")
        if not 0 < microbatches < len(window.microbatches):
            raise ProtocolError("worker received a prefix outside its pending window")
        skipped = tuple(
            ticket for microbatch in window.microbatches[:microbatches] for ticket in microbatch
        )
        if len(skipped) != samples or coverage(skipped) != completed:
            raise ProtocolError("worker prefix ticket coverage does not match the pending window")
        self._microbatch = microbatches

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
        count, spare = divmod(len(ticket_set), shape.group_size)
        start = self.member.rank * count + min(spare, self.member.rank)
        stop = start + count + (self.member.rank < spare)
        assigned = ticket_set[start:stop]
        if assigned != assignment.tickets:
            raise ProtocolError("worker command does not contain exactly its authorized sample span")
        self._pending = True
        return assigned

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
