"""Logical round and incarnation identities used for data and control frames."""

from dataclasses import dataclass
from typing import Any

from ..codec import expect_digest, fields, integer, name
from ..errors import ProtocolError


@dataclass(frozen=True, slots=True, order=True)
class Member:
    group_epoch: int
    rank: int
    incarnation: int

    def __post_init__(self) -> None:
        integer(self.group_epoch, "group epoch", 1)
        integer(self.rank, "rank", 0, 63)
        integer(self.incarnation, "worker incarnation", 1)

    def to_json(self) -> dict[str, int]:
        return {"group": self.group_epoch, "rank": self.rank, "incarnation": self.incarnation}

    @classmethod
    def from_json(cls, member: Any) -> "Member":
        value = fields(member, ("group", "rank", "incarnation"), "worker identity")
        return cls(value["group"], value["rank"], value["incarnation"])


@dataclass(frozen=True, slots=True)
class Round:
    run_id: str
    group_epoch: int
    attempt: str
    step: int
    microbatch: int
    state_digest: str

    def __post_init__(self) -> None:
        name(self.run_id, "run ID")
        integer(self.group_epoch, "round group epoch", 1)
        name(self.attempt, "attempt ID")
        integer(self.step, "target step", 1)
        integer(self.microbatch, "microbatch", 0, 8191)
        expect_digest(self.state_digest, "input state digest")

    def to_json(self) -> dict[str, Any]:
        return {
            "run": self.run_id, "group": self.group_epoch, "attempt": self.attempt,
            "step": self.step, "microbatch": self.microbatch, "state": self.state_digest,
        }

    @classmethod
    def from_json(cls, raw: Any) -> "Round":
        value = fields(raw, ("run", "group", "attempt", "step", "microbatch", "state"), "round identity")
        return cls(value["run"], value["group"], value["attempt"], value["step"], value["microbatch"], value["state"])


@dataclass(frozen=True, slots=True)
class Address:
    round: Round
    member: Member

    def __post_init__(self) -> None:
        if self.round.group_epoch != self.member.group_epoch:
            raise ProtocolError("round and worker identities belong to different group epochs")

    def to_json(self) -> dict[str, Any]:
        return {"round": self.round.to_json(), "member": self.member.to_json()}

    @classmethod
    def from_json(cls, value: Any) -> "Address":
        raw = fields(value, ("round", "member"), "transport address")
        return cls(Round.from_json(raw["round"]), Member.from_json(raw["member"]))
