"""The state installation contract shared by every group preparation path.

Cold start, healthy-process rejoin and commit broadcast all publish an immutable
training state to the current members and collect one acknowledgement per member
*after* that member has installed the snapshot. They differ only in the
transition a worker is allowed to make: a fresh worker installs its first state,
a renamed worker rejoins from its previous durable window, and a prepared worker
advances exactly one committed window. A rejoin request on its own is never a
readiness signal.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..checkpoint.format import Snapshot
from ..codec import expect_digest, fields, integer, name
from ..collective.protocol import Member
from ..collective.wire import Frame
from ..errors import ProtocolError

# Worker-to-coordinator installation acknowledgements. They are only meaningful
# while a matching installation is in flight; the supervisor routes them away
# from the reduction so an in-flight confirmation cannot release the next window.
ACK_KINDS = frozenset({"ready", "committed"})


class InstallPhase(StrEnum):
    """The legal transition a worker performs for one installation."""

    COLD = "cold"
    REJOIN = "rejoin"
    COMMIT = "commit"

    @property
    def acknowledgement(self) -> str:
        return "committed" if self is InstallPhase.COMMIT else "ready"


class InstallCommand(StrEnum):
    """Coordinator-side label for the installation being driven."""

    PREPARE = "prepare"
    COMMIT = "commit"

    @property
    def acknowledgement(self) -> str:
        return "committed" if self is InstallCommand.COMMIT else "ready"

    def phase_for(self, joined: bool) -> InstallPhase:
        if self is InstallCommand.COMMIT:
            return InstallPhase.COMMIT
        return InstallPhase.REJOIN if joined else InstallPhase.COLD


@dataclass(frozen=True, slots=True)
class StateClaim:
    run: str
    generation: int
    snapshot: str
    state: str
    layout: str

    def __post_init__(self) -> None:
        name(self.run, "prepared run ID")
        integer(self.generation, "prepared commit generation")
        expect_digest(self.snapshot, "prepared snapshot digest")
        expect_digest(self.state, "prepared state digest")
        expect_digest(self.layout, "prepared layout digest")

    @classmethod
    def of(cls, snapshot: Snapshot) -> "StateClaim":
        return cls(
            snapshot.state.run_id, snapshot.ref.generation, snapshot.ref.digest,
            snapshot.state.fingerprint, snapshot.state.plan.model.layout.fingerprint,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "run": self.run, "generation": self.generation, "snapshot": self.snapshot,
            "state": self.state, "layout": self.layout,
        }

    @classmethod
    def from_json(cls, value: Any) -> "StateClaim":
        raw = fields(value, ("run", "generation", "snapshot", "state", "layout"), "state claim")
        return cls(raw["run"], raw["generation"], raw["snapshot"], raw["state"], raw["layout"])


class InstallationGate:
    """Collect one post-install acknowledgement from every current member.

    An acknowledgement is bound to the sender identity, the installed claim and
    the transition that member was authorised to perform. Anything addressed to
    a superseded group or snapshot is stale and ignored; a duplicate from the
    current installation is ignored; a member acknowledging the wrong transition
    is a protocol error.
    """

    def __init__(
        self, phases: dict[Member, InstallPhase], claim: StateClaim, command: InstallCommand,
    ):
        self.phases = dict(phases)
        self.claim = claim
        self.command = command
        self.ready: set[Member] = set()
        self.stale = 0

    @property
    def members(self) -> tuple[Member, ...]:
        return tuple(self.phases)

    def offer(self, sender: Member, frame: Frame) -> bool:
        if frame.kind not in ACK_KINDS:
            raise ProtocolError(f"expected {self.command.acknowledgement}, got {frame.kind}")
        payload = fields(frame.body, ("member", "claim", "phase", "pid"), "installation acknowledgement")
        member = Member.from_json(payload["member"])
        result = StateClaim.from_json(payload["claim"])
        try:
            phase = InstallPhase(payload["phase"])
        except ValueError as exc:
            raise ProtocolError("acknowledgement names an unknown installation phase") from exc
        integer(payload["pid"], "worker PID", 1)
        if sender != member or member not in self.phases or result != self.claim:
            # A confirmation for a superseded group, snapshot or member.
            self.stale += 1
            return False
        if phase is not self.phases[member] or frame.kind != phase.acknowledgement:
            raise ProtocolError(f"rank {member.rank} acknowledged the wrong installation transition")
        if member in self.ready:
            self.stale += 1
            return False
        self.ready.add(member)
        return True

    @property
    def complete(self) -> bool:
        return self.ready == set(self.phases)
