"""Synchronous training coordinator and durable elastic recovery."""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic, perf_counter_ns
from typing import Any, Callable
from uuid import uuid4

from ..audit.journal import EventJournal
from ..checkpoint import CommitPhase, Snapshot, SnapshotStore
from ..codec import integer, name
from ..config import Config, Execution
from ..data import Dataset, OrderSchedule, Window, WindowPlanner, open_dataset
from ..data.order import (
    APPEARANCE_RULE, ORDER_FILE, initial_order_plan, read_order_plan, write_order_plan,
)
from ..errors import Conflict, Corrupt, Invalid, ProtocolError, WorkerLost
from ..group.control import StartupPause
from ..group.faults import Boundary, BoundaryEvent, FrameFilter, Hook, accept_frame, no_fault
from ..group.supervisor import GroupSupervisor
from .accumulation import Proposal, execute_window
from .state import TrainingState


def _new_attempt() -> str:
    return "a-" + uuid4().hex


@dataclass(slots=True)
class _RunStats:
    windows: int = 0
    applied: int = 0
    skipped: int = 0
    attempts: int = 0
    reformations: int = 0
    replayed_records: int = 0
    committed_unacknowledged: int = 0


@dataclass(frozen=True, slots=True)
class RunReport:
    run_id: str
    committed_step: int
    commit_generation: int
    cursor_epoch: int
    cursor_ordinal: int
    finished: bool
    windows: int
    applied: int
    skipped: int
    attempts: int
    reformations: int
    replayed_records: int
    committed_unacknowledged: int
    final_workers: int
    snapshot_sha256: str
    state_sha256: str
    elapsed_ns: int
    wire: dict[str, int]

    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "committed_step": self.committed_step, "generation": self.commit_generation,
            "cursor": {"epoch": self.cursor_epoch, "ordinal": self.cursor_ordinal}, "finished": self.finished,
            "windows": self.windows, "applied": self.applied, "skipped": self.skipped,
            "attempts": self.attempts, "reformations": self.reformations, "replayed_records": self.replayed_records,
            "committed_unacknowledged": self.committed_unacknowledged, "final_workers": self.final_workers,
            "snapshot_sha256": self.snapshot_sha256, "state_sha256": self.state_sha256,
            "elapsed_ns": self.elapsed_ns, "wire": self.wire,
        }


class Trainer:
    def __init__(
        self,
        workspace: Path,
        dataset: Path,
        config: Config | None = None,
        *,
        execution: Execution | None = None,
        hook: Hook = no_fault,
        frame_filter: FrameFilter = accept_frame,
        clock: Callable[[], float] = monotonic,
        attempt_factory: Callable[[], str] = _new_attempt,
        startup_pause: StartupPause | None = None,
    ):
        self.store = SnapshotStore(workspace)
        self.dataset_path = dataset.resolve()
        self.config = config
        self.execution = execution or (config.execution if config is not None else Execution())
        self.hook = hook
        self.frame_filter = frame_filter
        self.clock = clock
        self.attempt_factory = attempt_factory
        self.startup_pause = startup_pause

    def run(self, *, max_windows: int | None = None, run_id: str | None = None) -> RunReport:
        return self._run(max_windows=max_windows, run_id=run_id, verify=False)

    def resume_verified(self, *, max_windows: int | None = None) -> RunReport:
        return self._run(max_windows=max_windows, run_id=None, verify=True)

    def _run(self, *, max_windows: int | None, run_id: str | None, verify: bool) -> RunReport:
        if max_windows is not None:
            integer(max_windows, "maximum windows", 0, 10_000_000)
        dataset = open_dataset(self.dataset_path)
        begin = perf_counter_ns()
        with self.store.writer():
            snapshot = self._prepare(dataset, run_id, verify=verify)
            plan = snapshot.state.plan
            schedule = self._schedule(dataset, snapshot)
            planner = WindowPlanner(
                dataset, seed=plan.seed, epochs=plan.epochs,
                window=plan.window_size, microbatch=plan.microbatch_size, schedule=schedule,
            )
            name = snapshot.state.run_id
            with EventJournal(self.store.root, name) as events, GroupSupervisor(
                self.dataset_path, self.execution, lambda: self.store.reserve_group_epoch(name),
                clock=self.clock, hook=self.hook, frame_filter=self.frame_filter,
                startup_pause=self.startup_pause,
                order_path=self.store.root if schedule.plan is not None else None,
            ) as group:
                report = self._train(dataset, snapshot, planner, group, events, max_windows, begin)
        return report

    def _schedule(self, dataset: Dataset, snapshot: Snapshot) -> OrderSchedule:
        """Load the durable order plan, if any, and bind it to this run."""
        stored = read_order_plan(self.store.root)
        requested = None if self.config is None else self.config.order_rule
        if stored is None:
            if requested == APPEARANCE_RULE:
                raise Conflict(
                    "workspace has no explicit order plan; run 'gradmesh order --dataset ... migrate' first",
                )
            return OrderSchedule(dataset, seed=snapshot.state.plan.seed, run_id=snapshot.state.run_id)
        stored.validate(dataset)
        stored.check_binding(dataset, run_id=snapshot.state.run_id, seed=snapshot.state.plan.seed)
        if requested is not None and requested != stored.rule:
            raise Conflict("workspace order rule differs from the requested configuration")
        return OrderSchedule(
            dataset, seed=snapshot.state.plan.seed, plan=stored,
            root=self.store.root, run_id=snapshot.state.run_id,
        )

    def _prepare(self, dataset: Dataset, run_id: str | None, *, verify: bool) -> Snapshot:
        current = self.store.open()
        if current is None:
            if verify:
                raise Invalid("verified resume requires a committed workspace")
            policy = self.config or Config()
            state = TrainingState.initial(run_id or "run-" + uuid4().hex, policy.plan(dataset))
            # Persist the order plan before HEAD becomes visible.  An exit in
            # between leaves no workspace; a retry rebuilds both deterministically.
            self._install_initial_order(dataset, state, policy)
            return self.store.publish(state, parent=None, receipt=None)
        current.state.plan.check_dataset(dataset)
        if self.config is not None and self.config.plan(dataset) != current.state.plan:
            raise Conflict("workspace training semantics differ from the requested configuration")
        if run_id is not None and run_id != current.state.run_id:
            raise Conflict("workspace already has a different run ID")
        if current.manifest.parent is not None:
            parent = self.store.open(current.manifest.parent)
            if parent is None:
                raise Corrupt("unable to read the committed predecessor")
            current.validate_parent(parent)
        if verify:
            from ..audit.reference import ReferenceRunner

            schedule = self._schedule(dataset, current)
            difference = ReferenceRunner(dataset, schedule=schedule).compare(self.store, head=current.ref)
            if difference is not None:
                raise Corrupt(f"reference mismatch: {difference}")
        return current

    def _install_initial_order(self, dataset: Dataset, state: TrainingState, policy: Config) -> None:
        """For a fresh run, persist the configured order when non-legacy.

        A crash between this write and HEAD publication leaves an orphan plan.
        Rewriting (or clearing) it on the retry keeps a failed first attempt from
        pinning an order the eventual run did not choose.
        """
        if policy.order_rule != APPEARANCE_RULE:
            (self.store.root / ORDER_FILE).unlink(missing_ok=True)
            return
        plan = initial_order_plan(
            run_id=state.run_id, dataset=dataset, seed=state.plan.seed,
            epochs=state.plan.epochs, rule=policy.order_rule,
        )
        write_order_plan(self.store.root, plan)

    def _train(
        self, data: Dataset, snapshot: Snapshot, planner: WindowPlanner, group: GroupSupervisor,
        events: EventJournal, max_windows: int | None, begin: int,
    ) -> RunReport:
        counters = _RunStats()
        events.append("session_started", generation=snapshot.ref.generation, step=snapshot.state.step)
        while max_windows is None or counters.windows < max_windows:
            window = planner.plan(snapshot.state.cursor)
            if window is None:
                break
            snapshot = self._run_window(data, snapshot, window, group, events, counters)
        state = snapshot.state
        finished = state.cursor.epoch == state.plan.epochs
        events.append(
            "session_finished", sync=True, generation=snapshot.ref.generation,
            step=state.step, complete=finished, windows=counters.windows, wire=group.stats(),
        )
        return RunReport(
            state.run_id, state.step, snapshot.ref.generation, state.cursor.epoch, state.cursor.ordinal,
            finished, counters.windows, counters.applied, counters.skipped, counters.attempts,
            counters.reformations, counters.replayed_records, counters.committed_unacknowledged, group.width,
            snapshot.ref.digest, state.fingerprint, perf_counter_ns() - begin, group.stats(),
        )

    def _run_window(
        self, data: Dataset, parent: Snapshot, window: Window, group: GroupSupervisor,
        events: EventJournal, counters: _RunStats,
    ) -> Snapshot:
        for attempt_number in range(1, self.execution.max_attempts + 1):
            counters.attempts += 1
            attempt = name(self.attempt_factory(), "attempt identity")
            started = perf_counter_ns()
            work_started = False
            try:
                if not group.members:
                    group.start(parent)
                    events.append(
                        "group_ready", group=group.group_epoch, generation=parent.ref.generation,
                        members=group.health(),
                    )
                events.append(
                    "attempt_started", attempt=attempt, group=group.group_epoch,
                    generation=parent.ref.generation, target_step=parent.state.step + 1,
                    cursor=window.start.to_json(), coverage=window.identity, attempt_number=attempt_number,
                )
                work_started = True
                proposal = execute_window(data, parent, window, group, attempt, self.hook)
                group.assert_alive()
                current = self.store.publish(
                    proposal.state, parent=parent, receipt=proposal.receipt,
                    hook=lambda phase, snap: self._commit_hook(phase, snap, group),
                )
                self._record_proposal(events, proposal, current, started)
                group.commit(current)
                self._count_commit(counters, current)
                return current
            except (WorkerLost, ProtocolError) as exc:
                current = self.store.open()
                if current is None:
                    raise Corrupt("workspace head disappeared during recovery") from exc
                events.append(
                    "attempt_aborted", sync=True, attempt=attempt, group=group.group_epoch,
                    generation=parent.ref.generation, observed_head=current.ref.generation,
                    entered_collective=work_started, reason=type(exc).__name__, message=str(exc),
                    rank=exc.rank if isinstance(exc, WorkerLost) else None,
                )
                group.invalidate()
                counters.reformations += 1
                if current.ref == parent.ref:
                    if work_started:
                        counters.replayed_records += window.sample_count
                    if attempt_number == self.execution.max_attempts:
                        raise
                    continue
                receipt = current.receipt
                if current.manifest.parent != parent.ref or receipt is None or receipt.attempt != attempt:
                    raise Corrupt("HEAD after recovery is neither parent nor this attempt") from exc
                counters.committed_unacknowledged += 1
                self._count_commit(counters, current)
                events.append(
                    "commit_recovered", sync=True, attempt=attempt,
                    generation=current.ref.generation, step=current.state.step, coverage=receipt.coverage_sha256,
                )
                return current
        raise AssertionError("attempt loop did not progress")

    def _commit_hook(self, phase: CommitPhase, snapshot: Snapshot, group: GroupSupervisor) -> None:
        boundary = Boundary.SNAPSHOT_STAGED if phase == CommitPhase.STAGED else Boundary.HEAD_PUBLISHED
        receipt = snapshot.receipt
        self.hook(BoundaryEvent(
            boundary, group.group_epoch, snapshot.state.step, snapshot.ref.generation,
            attempt=None if receipt is None else receipt.attempt,
            terminate=group.terminate, details={"snapshot_sha256": snapshot.ref.digest},
        ))
        if phase == CommitPhase.STAGED:
            group.assert_alive()

    @staticmethod
    def _count_commit(stats: _RunStats, snapshot: Snapshot) -> None:
        receipt = snapshot.receipt
        if receipt is None:
            raise AssertionError("non-genesis commit without receipt")
        stats.windows += 1
        if receipt.weight:
            stats.applied += 1
        else:
            stats.skipped += 1

    @staticmethod
    def _record_proposal(events: EventJournal, proposal: Proposal, current: Snapshot, started: int) -> None:
        events.append(
            "head_published", sync=True, generation=current.ref.generation,
            step=current.state.step, attempt=proposal.receipt.attempt, digest=current.ref.digest,
            coverage=proposal.receipt.coverage_sha256, weight=proposal.receipt.weight,
            duration_ns=perf_counter_ns() - started, microbatches=len(proposal.rounds),
        )
        for first in range(0, len(proposal.rounds), 16):
            events.append(
                "round_measurements", generation=current.ref.generation,
                attempt=proposal.receipt.attempt, first=first,
                rounds=[item.to_json() for item in proposal.rounds[first:first + 16]],
            )
