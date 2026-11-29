"""Spawn target for local CPU workers. Only the coordinator publishes state."""

from dataclasses import dataclass
from math import fsum
from pathlib import Path
import socket
from time import perf_counter_ns
from typing import Any
import os

from ..codec import fields
from ..collective.messages import RoundResult, WorkAssignment
from ..collective.protocol import Address, Member, Round
from ..collective.wire import Frame, FrameCodec
from ..data import Dataset, open_dataset
from ..data.plan import coverage
from ..errors import MeshError, ProtocolError
from ..trainer.model import Kernel
from ..trainer.state import TrainingState
from .control import StartupPause
from .gate import InstallPhase, StateClaim
from .ownership import WorkerOwnership


@dataclass(frozen=True, slots=True)
class PreparedState:
    claim: StateClaim
    state: TrainingState
    kernel: Kernel


class WorkerState:
    def __init__(self, channel: FrameCodec, member: Member, dataset: Dataset, startup: StartupPause | None):
        self.channel = channel
        self.member = member
        self.dataset = dataset
        self.startup = startup
        self.prepared: PreparedState | None = None
        self.ownership: WorkerOwnership | None = None
        self.pending: Round | None = None
        self.last_round: Round | None = None

    def _send(self, kind: str, body: dict[str, Any]) -> None:
        self.channel.send(Frame(kind, body))

    def _member(self, body: Any) -> None:
        if Member.from_json(body) != self.member:
            raise ProtocolError("command is addressed to a different worker")

    def install(self, frame: Frame) -> None:
        value = fields(
            frame.body, ("member", "previous", "phase", "claim", "training_state"), "install state",
        )
        try:
            phase = InstallPhase(value["phase"])
        except ValueError as exc:
            raise ProtocolError("install command names an unknown phase") from exc
        destination = Member.from_json(value["member"])
        previous = None if value["previous"] is None else Member.from_json(value["previous"])
        state = TrainingState.from_v1(value["training_state"])
        state.plan.check_dataset(self.dataset)
        claim = StateClaim.from_json(value["claim"])
        if (
            claim.run != state.run_id or claim.state != state.fingerprint
            or claim.layout != state.plan.model.layout.fingerprint
        ):
            raise ProtocolError("installed state does not match its claim")
        target = self._admit(phase, destination, previous, claim)
        if phase is InstallPhase.COMMIT:
            self._advance(target, state)
        else:
            self.ownership = WorkerOwnership(self.dataset, target, state)
        self.pending = None
        self.last_round = None
        if phase is not InstallPhase.COMMIT and self.startup is not None:
            self.startup.wait_at_install(target)
        self.member = target
        self.prepared = PreparedState(claim, state, Kernel(state.plan.model, state.parameters))
        self._send(phase.acknowledgement, {
            "member": self.member.to_json(), "claim": claim.to_json(),
            "phase": phase.value, "pid": os.getpid(),
        })

    def _admit(
        self, phase: InstallPhase, destination: Member, previous: Member | None, claim: StateClaim,
    ) -> Member:
        """Authorise the transition and return the identity to install under."""
        prior = self.prepared
        if phase is InstallPhase.COLD:
            if previous is not None or prior is not None:
                raise ProtocolError("a cold installation requires an uninitialised worker")
            if destination != self.member:
                raise ProtocolError("command is addressed to a different worker")
            return destination
        if phase is InstallPhase.REJOIN:
            if previous != self.member:
                raise ProtocolError("rejoin does not match this worker's identity")
            if destination.group_epoch <= previous.group_epoch or destination.incarnation != previous.incarnation:
                raise ProtocolError("cannot rejoin a worker outside its process incarnation")
            if prior is None or claim.run != prior.claim.run:
                raise ProtocolError("rejoin requires the worker's previous durable window")
            if claim.generation not in (prior.claim.generation, prior.claim.generation + 1):
                raise ProtocolError("rejoin checkpoint disagrees with the previous durable window")
            if claim.generation == prior.claim.generation and claim != prior.claim:
                raise ProtocolError("rejoin checkpoint disagrees with the previous durable window")
            return destination
        if previous is not None:
            raise ProtocolError("a commit broadcast may not rename a worker")
        if destination != self.member or prior is None:
            raise ProtocolError("worker received an unexpected state generation")
        if prior.claim.run != claim.run or prior.claim.generation + 1 != claim.generation:
            raise ProtocolError("worker received an unexpected state generation")
        return destination

    def _advance(self, target: Member, state: TrainingState) -> None:
        if self.pending is not None or self.last_round is None:
            raise ProtocolError("a worker may commit only after reducing this window")
        prior = self.prepared
        assert prior is not None
        if state.step not in (prior.state.step, prior.state.step + 1):
            raise ProtocolError("worker received an inconsistent next optimizer step")
        self._ownership().install_next(prior.state, state)

    def _authorize_round(self, address: Address) -> PreparedState:
        current = self.prepared
        key = address.round
        if (
            current is None or address.member != self.member or key.run_id != current.claim.run
            or key.state_digest != current.claim.state or key.step != current.state.step + 1
            or self.pending is not None
        ):
            raise ProtocolError("round does not match the worker's prepared state")
        last = self.last_round
        if last is None:
            if key.microbatch != 0:
                raise ProtocolError("first microbatch must have index zero")
        elif key.attempt != last.attempt or key.microbatch != last.microbatch + 1:
            raise ProtocolError("worker did not receive the next microbatch of its attempt")
        return current

    def reduce(self, frame: Frame) -> None:
        work = WorkAssignment.read(frame)
        address = work.address
        current = self._authorize_round(address)
        tickets = self._ownership().accept(work)
        rows = self.dataset.records
        self.pending = address.round

        params = current.state.plan.model.layout
        started = perf_counter_ns()
        numerator = [0.0] * params.size
        loss_terms = []
        weights = []
        for ticket in tickets:
            sample = rows[ticket.sample_id]
            loss_terms.append(current.kernel.add(sample, numerator))
            weights.append(sample.weight)
        duration = perf_counter_ns() - started
        for bucket in params.buckets(work.bucket_size):
            self._send(
                "bucket", {"address": address.to_json(), "index": bucket.index,
                           "vector": numerator[bucket.start:bucket.stop]},
            )
        self._send(
            "seal", {"address": address.to_json(), "tickets": coverage(tickets), "count": len(tickets),
                     "active": sum(value > 0 for value in weights), "weight": fsum(weights), "loss": fsum(loss_terms),
                     "compute_ns": duration},
        )

    def receive_result(self, frame: Frame) -> None:
        if self.prepared is None:
            raise ProtocolError("worker may not receive a reduction before preparing")
        result = RoundResult.read(frame, self.prepared.state.plan.model.layout)
        address = result.address
        if address.member != self.member or address.round != self.pending:
            raise ProtocolError("result does not match the outstanding round")
        self._ownership().finish_round(result.value)
        self.last_round = self.pending
        self.pending = None

    def _ownership(self) -> WorkerOwnership:
        if self.ownership is None:
            raise ProtocolError("worker must install a state before validating ownership")
        return self.ownership

    def run(self) -> None:
        while True:
            frame = self.channel.receive()
            if frame.kind == "stop":
                self._member(fields(frame.body, ("member",), "stop")["member"])
                return
            if frame.kind == "install":
                self.install(frame)
            elif frame.kind == "reduce":
                self.reduce(frame)
            elif frame.kind == "result":
                self.receive_result(frame)
            elif frame.kind == "ping":
                value = fields(frame.body, ("member", "nonce"), "heartbeat")
                self._member(value["member"])
                self._send("pong", {"member": self.member.to_json(), "nonce": value["nonce"]})
            else:
                raise ProtocolError(f"worker cannot handle {frame.kind}")


def worker_main(
    connection: socket.socket, member: Member, dataset_path: Path, startup: StartupPause | None = None,
) -> None:
    channel = FrameCodec(connection)
    try:
        dataset = open_dataset(dataset_path)
        WorkerState(channel, member, dataset, startup).run()
    except (EOFError, OSError):
        return
    except (MeshError, ArithmeticError, ValueError) as exc:
        try:
            channel.send(Frame("error", {"member": member.to_json(), "type": type(exc).__name__, "message": str(exc)[:1024]}))
        except (OSError, ValueError):
            pass
    finally:
        channel.close()
