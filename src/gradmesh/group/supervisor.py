"""Real spawned processes, readiness barriers, and elastic group reconstruction.

Cold start, healthy-process rejoin and commit broadcast all use one installation
contract: the coordinator sends the complete snapshot and every member installs
it under the transition it is authorised to perform, acknowledging only after the
state is actually installed. A rejoin request is never readiness on its own, and
an acknowledgement that is not bound to the installation currently in flight is
stale: it is discarded instead of releasing the next window.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from pathlib import Path
from select import select
import socket
from time import monotonic
from typing import Any

from ..checkpoint import Snapshot
from ..codec import fields
from ..collective.inbox import FrameInbox
from ..collective.protocol import Address, Member
from ..collective.wire import Frame, FrameCodec, WireStats
from ..config import Execution
from ..errors import Invalid, MeshError, ProtocolError, WorkerLost
from .control import StartupPause
from .faults import Boundary, BoundaryEvent, FrameFilter, Hook, accept_frame, no_fault
from .gate import ACK_KINDS, InstallCommand, InstallationGate, StateClaim
from .worker import worker_main

Generation = Callable[[], int]
Clock = Callable[[], float]

# Collective frames that may still be in flight when a reduction closes.
_COLLECTIVE_KINDS = frozenset({"bucket", "seal"})


@dataclass(slots=True)
class RankProcess:
    member: Member
    process: BaseProcess
    wire: FrameCodec
    inbox: FrameInbox
    previous: Member | None = None

    def stop(self) -> None:
        self.wire.close()
        self.process.join(0.1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(0.3)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()


class GroupSupervisor:
    def __init__(
        self, dataset: Path, execution: Execution, reserve_epoch: Generation, *,
        clock: Clock = monotonic, hook: Hook = no_fault, frame_filter: FrameFilter = accept_frame,
        startup_pause: StartupPause | None = None,
    ):
        self.dataset = dataset
        self.execution = execution
        self.reserve_epoch = reserve_epoch
        self.clock = clock
        self.hook = hook
        self.frame_filter = frame_filter
        self.startup_pause = startup_pause
        self._context: BaseContext = get_context("spawn")
        self._workers: list[RankProcess] = []
        self._standby: deque[RankProcess] = deque()
        self._buffer: deque[tuple[Member, Frame]] = deque()
        self._past_stats = WireStats()
        self._polls = 0
        self._gate: InstallationGate | None = None
        self._stale_acks = 0
        self._stale_collective = 0
        self.group_epoch: int | None = None
        self.width = execution.workers
        self.prepared: StateClaim | None = None
        # Process-replacement evidence for the most recently formed group. It is
        # retained when installation fails so the caller can still record which
        # processes were started or renamed for the attempt that never became ready.
        self.formed: tuple[dict[str, Any], ...] = ()

    def __enter__(self) -> "GroupSupervisor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def members(self) -> tuple[Member, ...]:
        return tuple(worker.member for worker in self._workers)

    def deadline(self) -> float:
        return self.clock() + self.execution.timeout_ms / 1000

    def _spawn(self, member: Member) -> RankProcess:
        host, worker = socket.socketpair()
        process = self._context.Process(
            target=worker_main, args=(worker, member, self.dataset, self.startup_pause),
            name=f"gradmesh-{member.group_epoch}-{member.rank}", daemon=True,
        )
        try:
            process.start()
        except (OSError, RuntimeError) as exc:
            host.close()
            raise WorkerLost(f"unable to start rank {member.rank}", rank=member.rank) from exc
        finally:
            worker.close()
        wire = FrameCodec(host)
        return RankProcess(member, process, wire, FrameInbox(wire.stats))

    def start(self, snapshot: Snapshot) -> None:
        if self._workers:
            raise ProtocolError("start requires a closed group")
        self.group_epoch = self.reserve_epoch()
        self.prepared = None
        self._gate = None
        self.formed = ()
        try:
            previous: dict[Member, Member] = {}
            for rank in range(self.width):
                member = Member(self.group_epoch, rank, (self.group_epoch - 1) * 64 + rank + 1)
                kept = self._take_survivor()
                if kept is None:
                    self._workers.append(self._spawn(member))
                    continue
                prior = kept.member
                kept.previous = prior
                kept.member = Member(self.group_epoch, rank, prior.incarnation)
                previous[kept.member] = prior
                self._workers.append(kept)
            self._stop_standby()
            self.formed = tuple(
                {**worker.member.to_json(), "pid": worker.process.pid,
                 "previous": None if worker.previous is None else worker.previous.to_json()}
                for worker in self._workers
            )
            self.hook(BoundaryEvent(
                Boundary.MEMBERS_STARTED, self.group_epoch, generation=snapshot.ref.generation,
                count=self.width, terminate=self.terminate,
            ))
            self._install(snapshot, InstallCommand.PREPARE, previous)
        except BaseException:
            self.close()
            raise

    def reform(self, snapshot: Snapshot) -> None:
        self.invalidate()
        self.start(snapshot)

    def invalidate(self) -> None:
        self.width = max(self.execution.min_workers, self.width - 1)
        self._gate = None
        if self.execution.reuse_workers:
            self._stop_standby()
            for worker in self._workers:
                if worker.process.is_alive() and len(self._standby) < self.width:
                    self._standby.append(worker)
                else:
                    self._stop(worker)
            self._workers.clear()
            self._buffer.clear()
            self.prepared = None
        else:
            self.close()

    def _take_survivor(self) -> RankProcess | None:
        while self._standby:
            survivor = self._standby.popleft()
            if survivor.process.is_alive():
                return survivor
            self._stop(survivor)
        return None

    def assert_alive(self) -> None:
        for worker in self._workers:
            if not worker.process.is_alive():
                raise WorkerLost(f"rank {worker.member.rank} exited before publication", rank=worker.member.rank)

    def _wire_deadline(self, deadline: float) -> float:
        return monotonic() + max(0, deadline - self.clock())

    def send(self, rank: int, frame: Frame, deadline: float) -> None:
        worker = self._workers[rank]
        if not worker.process.is_alive():
            raise WorkerLost(f"rank {rank} exited before {frame.kind}", rank=rank)
        try:
            worker.wire.send(frame, self._wire_deadline(deadline))
        except (EOFError, OSError) as exc:
            raise WorkerLost(f"cannot send {frame.kind} to rank {rank}", rank=rank) from exc

    def receive(self, deadline: float) -> tuple[Member, Frame]:
        while True:
            if self._buffer:
                return self._buffer.popleft()
            left = deadline - self.clock()
            if left <= 0:
                raise WorkerLost("group acknowledgement or collective timed out")
            active = {worker.wire.channel: worker for worker in self._workers}
            readable, _, _ = select(tuple(active), (), (), min(left, self.execution.heartbeat_ms / 1000))
            self._polls += 1
            if not readable:
                for worker in self._workers:
                    if not worker.process.is_alive():
                        raise WorkerLost(f"rank {worker.member.rank} stopped responding", rank=worker.member.rank)
                continue
            for connection in readable:
                worker = active[connection]
                try:
                    worker.inbox.read_available(connection)
                except (EOFError, OSError) as exc:
                    raise WorkerLost(f"rank {worker.member.rank} lost its channel", rank=worker.member.rank) from exc
                while worker.inbox.pending:
                    self._ingress(worker, worker.inbox.pop())

    def _ingress(self, worker: RankProcess, frame: Frame) -> None:
        if worker.previous is not None and self._belongs_to_previous(worker, frame):
            return
        if frame.kind == "error":
            try:
                reason = fields(frame.body, ("member", "type", "message"), "worker error")
                if Member.from_json(reason["member"]) != worker.member:
                    raise ProtocolError("error frame has an incorrect worker identity")
            except Invalid as exc:
                raise ProtocolError(str(exc)) from exc
            message = f"rank {worker.member.rank} {reason['type']}: {reason['message']}"
            if reason["type"] in ("ProtocolError", "Invalid"):
                raise ProtocolError(message)
            raise MeshError(message)
        for released in self.frame_filter(worker.member, frame):
            self._route(worker.member, released)

    def _route(self, sender: Member, frame: Frame) -> None:
        if frame.kind in ACK_KINDS:
            # Installation acknowledgements are consumed only by the gate driving
            # them. Outside an installation they are stale: never a readiness
            # signal, and never able to release the next window.
            if self._gate is None:
                self._stale_acks += 1
                return
        elif frame.kind in _COLLECTIVE_KINDS and self._gate is not None:
            # A commit broadcast runs after this attempt's reduction has closed.
            # Late collective frames belong to no live round.
            self._stale_collective += 1
            return
        self._buffer.append((sender, frame))

    @staticmethod
    def _belongs_to_previous(worker: RankProcess, frame: Frame) -> bool:
        try:
            if frame.kind in _COLLECTIVE_KINDS:
                identity = Address.from_json(frame.body.get("address")).member
            elif frame.kind in ACK_KINDS or frame.kind in ("pong", "error"):
                identity = Member.from_json(frame.body.get("member"))
            else:
                return False
            return identity == worker.previous
        except Invalid as exc:
            raise ProtocolError(str(exc)) from exc

    def _install(self, snapshot: Snapshot, command: InstallCommand, previous: dict[Member, Member]) -> None:
        claim = StateClaim.of(snapshot)
        phases = {member: command.phase_for(member in previous) for member in self.members}
        gate = InstallationGate(phases, claim, command)
        self._gate = gate
        try:
            deadline = self.deadline()
            state = snapshot.state.to_v1()
            for member, phase in phases.items():
                self.send(member.rank, Frame("install", {
                    "member": member.to_json(),
                    "previous": None if member not in previous else previous[member].to_json(),
                    "phase": phase.value, "claim": claim.to_json(), "training_state": state,
                }), deadline)
            while not gate.complete:
                sender, frame = self.receive(deadline)
                if frame.kind not in ACK_KINDS:
                    # Leftover collective traffic already accounted for as stale.
                    self._stale_collective += 1
                    continue
                self.hook(BoundaryEvent(
                    Boundary.BEFORE_READY, self.group_epoch, generation=claim.generation,
                    rank=sender.rank, details={"kind": frame.kind}, terminate=self.terminate,
                ))
                try:
                    gate.offer(sender, frame)
                except Invalid as exc:
                    raise ProtocolError(str(exc)) from exc
            self.prepared = claim
            for worker in self._workers:
                worker.previous = None
        finally:
            self._gate = None
            self._discard_acknowledgements()

    def _discard_acknowledgements(self) -> None:
        """Drop confirmations left over once an installation has completed.

        Any acknowledgement still buffered after the gate closed belongs to no
        live installation; keeping it would let a stale confirmation be read as
        readiness for a later phase.
        """
        if not self._buffer:
            return
        kept: deque[tuple[Member, Frame]] = deque()
        for sender, frame in self._buffer:
            if frame.kind in ACK_KINDS:
                self._stale_acks += 1
            else:
                kept.append((sender, frame))
        self._buffer = kept

    def commit(self, snapshot: Snapshot) -> None:
        """Broadcast a just-published snapshot. Confirmations never release work."""
        self._install(snapshot, InstallCommand.COMMIT, {})

    def health(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {**worker.member.to_json(), "pid": worker.process.pid, "alive": worker.process.is_alive()}
            for worker in self._workers
        )

    def heartbeat(self, nonce: str) -> None:
        members = self.members
        deadline = self.deadline()
        for member in members:
            self.send(member.rank, Frame("ping", {"member": member.to_json(), "nonce": nonce}), deadline)
        awaiting = set(members)
        while awaiting:
            sender, frame = self.receive(deadline)
            if frame.kind != "pong" or frame.body != {"member": sender.to_json(), "nonce": nonce}:
                raise ProtocolError("worker returned an unexpected heartbeat")
            awaiting.discard(sender)

    def terminate(self, rank: int) -> None:
        process = self._workers[rank].process
        if process.is_alive():
            process.kill()
            process.join()

    def stats(self) -> dict[str, Any]:
        total = WireStats()
        total.merge(self._past_stats)
        for worker in self._workers:
            total.merge(worker.wire.stats)
        return {**total.to_json(), "polls": self._polls}

    def installation_stats(self) -> dict[str, int]:
        return {"stale_acks": self._stale_acks, "stale_collective": self._stale_collective}

    def close(self) -> None:
        for worker in self._workers:
            self._stop(worker)
        self._stop_standby()
        self._workers.clear()
        self._buffer.clear()
        self._gate = None
        self.prepared = None

    def _stop_standby(self) -> None:
        while self._standby:
            self._stop(self._standby.popleft())

    def _stop(self, worker: RankProcess) -> None:
        if worker.process.is_alive():
            try:
                worker.wire.send(Frame("stop", {"member": worker.member.to_json()}), monotonic() + 0.03)
            except (OSError, ProtocolError):
                pass
        self._past_stats.merge(worker.wire.stats)
        worker.stop()
