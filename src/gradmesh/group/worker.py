"""Spawn target for local CPU workers. Only the coordinator publishes state."""

from dataclasses import dataclass
from math import fsum
from pathlib import Path
import socket
from time import perf_counter_ns
from typing import Any
import os

from ..codec import expect_digest, fields, integer
from ..collective.messages import RoundResult, WorkAssignment
from ..collective.protocol import Address, Member, Round
from ..collective.wire import Frame, FrameCodec
from ..data import Dataset, open_dataset
from ..data.plan import coverage
from ..errors import MeshError, ProtocolError
from ..trainer.model import Kernel
from ..trainer.state import TrainingState
from .control import StartupPause
from .gate import StateClaim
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
        self.handover: StateClaim | None = None
        self.pending: Round | None = None
        self.last_round: Round | None = None

    def _send(self, kind: str, body: dict[str, Any]) -> None:
        self.channel.send(Frame(kind, body))

    def _member(self, body: Any) -> None:
        if Member.from_json(body) != self.member:
            raise ProtocolError("command is addressed to a different worker")

    def install(self, frame: Frame) -> None:
        value = fields(frame.body, ("member", "claim", "training_state"), "install state")
        self._member(value["member"])
        state = TrainingState.from_v1(value["training_state"])
        state.plan.check_dataset(self.dataset)
        claim = StateClaim.from_json(value["claim"])
        if (
            claim.run != state.run_id or claim.state != state.fingerprint
            or claim.layout != state.plan.model.layout.fingerprint
            or self.handover is not None and claim != self.handover
        ):
            raise ProtocolError("installed state does not match its claim")
        if self.prepared is not None:
            previous = self.prepared.claim
            if frame.kind != "commit" or previous.run != claim.run or previous.generation + 1 != claim.generation:
                raise ProtocolError("worker received an unexpected state generation")
            if self.pending is not None or self.last_round is None:
                raise ProtocolError("a worker may commit only after reducing this window")
            if state.step not in (self.prepared.state.step, self.prepared.state.step + 1):
                raise ProtocolError("worker received an inconsistent next optimizer step")
            self._ownership().install_next(self.prepared.state, state)
        elif frame.kind != "prepare":
            raise ProtocolError("worker must receive an initial training state")
        if frame.kind == "prepare" and self.startup is not None:
            self.startup.wait_at_install(self.member)
        if self.ownership is None:
            self.ownership = WorkerOwnership(self.dataset, self.member, state)
        self.prepared = PreparedState(claim, state, Kernel(state.plan.model, state.parameters))
        self.handover = None
        self.last_round = None
        kind = "committed" if frame.kind == "commit" else "ready"
        self._send(kind, {"member": self.member.to_json(), "claim": claim.to_json(), "pid": os.getpid()})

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
            allowed = self._ownership().position
            if key.microbatch != allowed:
                raise ProtocolError("worker received a microbatch outside its durable prefix")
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

    def adopt_prefix(self, frame: Frame) -> None:
        value = fields(frame.body, ("member", "claim", "microbatches", "coverage", "samples"), "prefix adoption")
        self._member(value["member"])
        claim = StateClaim.from_json(value["claim"])
        current = self.prepared
        if current is None or current.claim != claim or self.pending is not None:
            raise ProtocolError("prefix adoption does not match the installed state")
        self._ownership().resume(
            integer(value["microbatches"], "prefix microbatches", 1, 8191),
            expect_digest(value["coverage"], "prefix coverage"),
            integer(value["samples"], "prefix samples", 1, 8192),
        )
        self._send("adopted", {"member": self.member.to_json(), "claim": claim.to_json(), "pid": os.getpid()})

    def rebind(self, frame: Frame) -> None:
        value = fields(frame.body, ("previous", "next", "claim"), "group handover")
        self._member(value["previous"])
        destination = Member.from_json(value["next"])
        checkpoint = StateClaim.from_json(value["claim"])
        if (
            destination.group_epoch <= self.member.group_epoch
            or destination.incarnation != self.member.incarnation
        ):
            raise ProtocolError("cannot rebind a worker outside its process incarnation")
        prior = self.prepared
        if prior is not None and (
            prior.claim.run != checkpoint.run
            or checkpoint.generation not in (prior.claim.generation, prior.claim.generation + 1)
            or (checkpoint.generation == prior.claim.generation and checkpoint != prior.claim)
        ):
            raise ProtocolError("rebind checkpoint disagrees with the worker's previous durable window")
        self.member = destination
        self.ownership = None
        self.prepared = None
        self.pending = None
        self.last_round = None
        self.handover = checkpoint
        self._send("rebound", {"member": self.member.to_json(), "claim": checkpoint.to_json(), "pid": os.getpid()})

    def run(self) -> None:
        while True:
            frame = self.channel.receive()
            if frame.kind == "stop":
                self._member(fields(frame.body, ("member",), "stop")["member"])
                return
            if frame.kind in ("prepare", "commit"):
                self.install(frame)
            elif frame.kind == "rebind":
                self.rebind(frame)
            elif frame.kind == "adopt_prefix":
                self.adopt_prefix(frame)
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
