"""Typed work assignments and complete reduction broadcasts for wire v1."""

from dataclasses import dataclass
from typing import Any

from ..codec import fields, integer, number, object_digest
from ..data import SampleTicket
from ..errors import Invalid
from ..trainer.layout import MAX_PARAMETERS, ParameterLayout
from .protocol import Address
from .wire import Frame

MAX_ROUND_SAMPLES = 8192
MAX_GROUP = 64


@dataclass(frozen=True, slots=True)
class WorkAssignment:
    address: Address
    workers: int
    bucket_size: int
    tickets: tuple[SampleTicket, ...]

    def __post_init__(self) -> None:
        integer(self.workers, "assignment rank count", 2, MAX_GROUP)
        integer(self.bucket_size, "assignment bucket size", 1, MAX_PARAMETERS)
        if self.address.member.rank >= self.workers:
            raise Invalid("work assignment is outside the active group")
        if len(self.tickets) > MAX_ROUND_SAMPLES:
            raise Invalid("work assignment contains too many tickets")
        previous = -1
        for ticket in self.tickets:
            if ticket.ordinal <= previous:
                raise Invalid("work assignment tickets must use ordered unique ordinals")
            previous = ticket.ordinal

    def to_frame(self) -> Frame:
        return Frame("reduce", {
            "address": self.address.to_json(),
            "workers": self.workers,
            "bucket_size": self.bucket_size,
            "tickets": [ticket.to_json() for ticket in self.tickets],
        })

    @classmethod
    def read(cls, frame: Frame) -> "WorkAssignment":
        if frame.kind != "reduce":
            raise Invalid(f"expected reduce command, received {frame.kind}")
        body = fields(frame.body, ("address", "workers", "bucket_size", "tickets"), "work assignment")
        raw = body["tickets"]
        if not isinstance(raw, list) or len(raw) > MAX_ROUND_SAMPLES:
            raise Invalid("work assignment ticket list exceeds bounds")
        return cls(
            Address.from_json(body["address"]), body["workers"], body["bucket_size"],
            tuple(SampleTicket.from_json(item) for item in raw),
        )


@dataclass(frozen=True, slots=True)
class CollectiveValue:
    numerator: tuple[float, ...]
    loss: float
    weight: float
    count: int
    active: int

    def __post_init__(self) -> None:
        integer(self.count, "reduced sample count", 1, MAX_ROUND_SAMPLES)
        integer(self.active, "reduced active count", 0, self.count)
        if number(self.weight, "reduced weight") < 0 or number(self.loss, "reduced loss") < 0:
            raise Invalid("reduced weight and loss must be nonnegative")
        if self.weight == 0 and (self.active or self.loss or any(self.numerator)):
            raise Invalid("zero-weight round may not contain a positive contribution")
        if self.weight > 0 and not self.active:
            raise Invalid("positive weight must come from at least one active sample")

    @property
    def fingerprint(self) -> str:
        return object_digest(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "numerator": self.numerator, "loss": self.loss, "weight": self.weight,
            "count": self.count, "active": self.active,
        }

    @classmethod
    def read(cls, payload: Any, layout: ParameterLayout) -> "CollectiveValue":
        value = fields(payload, ("numerator", "loss", "weight", "count", "active"), "collective result value")
        return cls(
            layout.validate_vector(value["numerator"], "gradient numerator"),
            number(value["loss"], "reduced loss"), number(value["weight"], "reduced weight"),
            value["count"], value["active"],
        )


@dataclass(frozen=True, slots=True)
class RoundResult:
    address: Address
    value: CollectiveValue

    def to_frame(self) -> Frame:
        return Frame("result", {
            "address": self.address.to_json(), "digest": self.value.fingerprint,
            "value": self.value.to_json(),
        })

    @classmethod
    def read(cls, frame: Frame, layout: ParameterLayout) -> "RoundResult":
        if frame.kind != "result":
            raise Invalid(f"expected result frame, received {frame.kind}")
        raw = fields(frame.body, ("address", "digest", "value"), "collective result")
        value = CollectiveValue.read(raw["value"], layout)
        if raw["digest"] != value.fingerprint:
            raise Invalid("collective result digest does not match its reduction")
        return cls(Address.from_json(raw["address"]), value)
