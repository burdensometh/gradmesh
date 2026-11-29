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
from ..data import (
    Dataset, DatasetHistory, DataLineage, LineageStore, Window, WindowPlanner, open_dataset,
)
from ..errors import Conflict, Corrupt, Invalid, ProtocolError, WorkerLost
from ..group.control import StartupPause
from ..group.faults import Boundary, BoundaryEvent, FrameFilter, Hook, accept_frame, no_fault
from ..group.supervisor import GroupSupervisor
from .accumulation import Proposal, execute_window
from .state import TrainingPlan, TrainingState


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

    def register_samples(self, candidate_path: Path, *, effective_epoch: int) -> DataLineage:
        """Append the candidate dataset's new samples; they activate at an epoch boundary.

        Only additions are accepted. Replacing or deleting an existing sample,
        changing the feature width, or targeting an epoch already in progress
        raises :class:`Conflict` and leaves both register and training run intact.
        """
        integer(effective_epoch, "effective epoch", 0)
        candidate = open_dataset(candidate_path.resolve())
        lineage_store = LineageStore(self.store.root)
        head = self.store.open()
        if head is None:
            raise Conflict("start the training run before registering additional samples")
        run_id = head.state.run_id
        lineage = lineage_store.read()
        if lineage is None:
            raise Corrupt("workspace is missing its dataset lineage register")
        current_epoch = head.state.cursor.epoch
        at_epoch_boundary = head.state.cursor.ordinal == 0 and head.state.cursor.epoch > 0
        in_progress = current_epoch if not at_epoch_boundary else current_epoch - 1
        if effective_epoch <= in_progress:
            raise Conflict(
                f"new samples can only activate at a future epoch; epoch {in_progress} is already committed"
            )
        if effective_epoch >= head.state.plan.epochs:
            raise Conflict("effective epoch is outside the training plan")
        return lineage_store.append(
            run_id, candidate, effective_epoch=effective_epoch,
        )

    def _run(self, *, max_windows: int | None, run_id: str | None, verify: bool) -> RunReport:
        if max_windows is not None:
            integer(max_windows, "maximum windows", 0, 10_000_000)
        dataset = open_dataset(self.dataset_path)
        begin = perf_counter_ns()
        with self.store.writer():
            snapshot = self._prepare(dataset, run_id, verify=verify)
            plan = snapshot.state.plan
            lineage_store = LineageStore(self.store.root)
            lineage = lineage_store.read()
            if lineage is None:
                raise Corrupt("workspace is missing its dataset lineage register")
            history = lineage_store.open_history(lineage)
            planner = WindowPlanner(
                history, seed=plan.seed, epochs=plan.epochs,
                window=plan.window_size, microbatch=plan.microbatch_size,
            )
            name = snapshot.state.run_id
            with EventJournal(self.store.root, name) as events, GroupSupervisor(
                self._bundle_for(lineage_store, lineage, snapshot.state.cursor.epoch),
                self.execution, lambda: self.store.reserve_group_epoch(name),
                clock=self.clock, hook=self.hook, frame_filter=self.frame_filter,
                startup_pause=self.startup_pause,
            ) as group:
                report = self._train(
                    lineage_store, lineage, history, snapshot, planner, group, events, max_windows, begin,
                )
        return report

    @staticmethod
    def _bundle_for(lineage_store: LineageStore, lineage: DataLineage, epoch: int) -> Path:
        revision = lineage.revision_for(epoch)
        return lineage_store._bundle_path(revision.fingerprint)

    def _prepare(self, dataset: Dataset, run_id: str | None, *, verify: bool) -> Snapshot:
        lineage_store = LineageStore(self.store.root)
        current = self.store.open()
        if current is None:
            if verify:
                raise Invalid("verified resume requires a committed workspace")
            policy = self.config or Config()
            state = TrainingState.initial(run_id or "run-" + uuid4().hex, policy.plan(dataset))
            published = self.store.publish(state, parent=None, receipt=None)
            lineage_store.initialize(state.run_id, dataset)
            return published
        lineage = lineage_store.read()
        if lineage is None:
            lineage = lineage_store.reconstruct_legacy(self.store, dataset)
        active = lineage.effective_at(current.state.cursor)
        active_dataset = lineage_store.open_revision(active)
        if current.state.plan.dataset == active.fingerprint:
            current.state.plan.check_dataset(active_dataset)
        else:
            # A registered revision activates at the upcoming epoch boundary;
            # the committed head still carries the previous plan identity.
            current.state.plan.check_width(active_dataset)
            if not lineage.fingerprints or current.state.plan.dataset not in lineage.fingerprints:
                raise Corrupt("committed plan dataset is absent from the lineage register")
        if self.config is not None and not self._config_matches(dataset, current.state.plan):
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

            history = lineage_store.open_history(lineage)
            difference = ReferenceRunner(history).compare(self.store, head=current.ref)
            if difference is not None:
                raise Corrupt(f"reference mismatch: {difference}")
        return current

    def _config_plan(self, dataset: Dataset) -> TrainingPlan:
        assert self.config is not None
        return self.config.plan(dataset)

    def _config_matches(self, dataset: Dataset, committed: TrainingPlan) -> bool:
        requested = self._config_plan(dataset)
        return (
            requested.model == committed.model
            and requested.optimizer == committed.optimizer
            and requested.seed == committed.seed
            and requested.epochs == committed.epochs
            and requested.window_size == committed.window_size
            and requested.microbatch_size == committed.microbatch_size
        )

    def _train(
        self, lineage_store: LineageStore, lineage: DataLineage, history: DatasetHistory,
        snapshot: Snapshot, planner: WindowPlanner, group: GroupSupervisor,
        events: EventJournal, max_windows: int | None, begin: int,
    ) -> RunReport:
        counters = _RunStats()
        events.append("session_started", generation=snapshot.ref.generation, step=snapshot.state.step)
        active_epoch = snapshot.state.cursor.epoch
        while max_windows is None or counters.windows < max_windows:
            window = planner.plan(snapshot.state.cursor)
            if window is None:
                break
            if window.start.epoch != active_epoch:
                # An epoch boundary is the only point where a new data identity may activate.
                snapshot, lineage, history, planner = self._activate_revision(
                    lineage_store, lineage, history, snapshot, planner, group, events, window.start.epoch,
                )
                active_epoch = snapshot.state.cursor.epoch
                window = planner.plan(snapshot.state.cursor)
                if window is None:
                    break
            window_dataset = history.at_cursor(window.start)
            snapshot = self._run_window(
                window_dataset, snapshot, window, group, events, counters,
                stamp_revision=len(lineage.revisions) > 1,
            )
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

    def _activate_revision(
        self, lineage_store: LineageStore, lineage: DataLineage, history: DatasetHistory,
        snapshot: Snapshot, planner: WindowPlanner, group: GroupSupervisor,
        events: EventJournal, epoch: int,
    ) -> tuple[Snapshot, DataLineage, DatasetHistory, WindowPlanner]:
        refreshed = lineage_store.read()
        if refreshed is None:
            raise Corrupt("dataset lineage register disappeared during training")
        revision = refreshed.revision_for(epoch)
        previous_revision = lineage.revision_for(epoch - 1)
        if refreshed != lineage:
            lineage = refreshed
            history = lineage_store.open_history(lineage)
            planner = WindowPlanner(
                history, seed=planner.seed, epochs=planner.epochs,
                window=planner.window, microbatch=planner.microbatch,
            )
        if revision.fingerprint == previous_revision.fingerprint:
            return snapshot, lineage, history, planner
        dataset = history.revision(revision.fingerprint)
        plan = snapshot.state.plan
        snapshot.state.plan.check_width(dataset)
        next_plan = TrainingPlan(
            revision.fingerprint, plan.model, plan.optimizer, plan.seed, plan.epochs,
            plan.window_size, plan.microbatch_size,
        )
        boundary_state = TrainingState(
            snapshot.state.run_id, next_plan, snapshot.state.cursor, snapshot.state.step,
            snapshot.state.weight_seen, snapshot.state.parameters, snapshot.state.velocity,
        )
        # Publish the new data identity together with the new epoch start before
        # touching the worker group, so a crash here still resumes authoritatively.
        snapshot = self.store.publish(boundary_state, parent=snapshot, receipt=None)
        events.append(
            "dataset_revision_activated", sync=True, generation=snapshot.ref.generation,
            epoch=epoch, dataset=revision.fingerprint, parent=previous_revision.fingerprint,
            record_count=revision.count,
        )
        # The running group opened the previous revision bundle at spawn. A
        # revision switch is a planned reconfiguration, not a fault: replace the
        # whole group at full width and install the new bundle at a new group epoch.
        group.replace_group()
        group.use_dataset(lineage_store._bundle_path(revision.fingerprint))
        return snapshot, lineage, history, planner

    def _run_window(
        self, data: Dataset, parent: Snapshot, window: Window, group: GroupSupervisor,
        events: EventJournal, counters: _RunStats, *, stamp_revision: bool = False,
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
                proposal = execute_window(
                    data, parent, window, group, attempt, self.hook,
                    stamp_revision=stamp_revision,
                )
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
