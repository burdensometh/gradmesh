"""Shared readiness and commit acknowledgement checks."""

from dataclasses import dataclass
from typing import Any

from ..checkpoint.format import Snapshot
from ..codec import expect_digest, fields, integer, name
from ..collective.protocol import Member
from ..collective.wire import Frame
from ..errors import ProtocolError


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


class AssignmentGate:
    def __init__(self, members: tuple[Member, ...], claim: StateClaim):
        self.members = set(members)
        self.claim = claim
        self.ready: set[Member] = set()

    def accept_ready(self, sender: Member, frame: Frame, *, kind: str = "ready") -> bool:
        if frame.kind != kind:
            raise ProtocolError(f"expected {kind} from rank {sender.rank}, got {frame.kind}")
        payload = fields(frame.body, ("member", "claim", "pid"), "readiness acknowledgement")
        member = Member.from_json(payload["member"])
        result = StateClaim.from_json(payload["claim"])
        integer(payload["pid"], "worker PID", 1)
        if sender != member or member not in self.members or result != self.claim:
            return False
        if member in self.ready:
            return False
        self.ready.add(member)
        return True

    @property
    def complete(self) -> bool:
        return self.ready == self.members
