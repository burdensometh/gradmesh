"""Named float64 parameter tensors and deterministic wire buckets."""

from dataclasses import dataclass
from typing import Any

from ..codec import fields, integer, name, number, object_digest
from ..errors import Invalid

MAX_PARAMETERS = 65_536


@dataclass(frozen=True, slots=True)
class Segment:
    name: str
    shape: tuple[int, ...]
    offset: int

    def __post_init__(self) -> None:
        name(self.name, "tensor name")
        integer(self.offset, "tensor offset", 0, MAX_PARAMETERS)
        if len(self.shape) not in (1, 2):
            raise Invalid("parameter tensor must have rank one or two")
        for dimension in self.shape:
            integer(dimension, "tensor dimension", 1, MAX_PARAMETERS)
        if self.stop > MAX_PARAMETERS:
            raise Invalid("tensor exceeds model parameter limit")

    @property
    def size(self) -> int:
        return self.shape[0] if len(self.shape) == 1 else self.shape[0] * self.shape[1]

    @property
    def stop(self) -> int:
        return self.offset + self.size

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "shape": list(self.shape), "offset": self.offset}

    @classmethod
    def from_json(cls, value: Any) -> "Segment":
        data = fields(value, ("name", "shape", "offset"), "tensor descriptor")
        if not isinstance(data["shape"], list):
            raise Invalid("tensor shape must be an array")
        return cls(data["name"], tuple(data["shape"]), data["offset"])


@dataclass(frozen=True, slots=True)
class Bucket:
    index: int
    start: int
    stop: int

    @property
    def width(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True, slots=True)
class ParameterLayout:
    segments: tuple[Segment, ...]

    def __post_init__(self) -> None:
        if not self.segments:
            raise Invalid("parameter layout cannot be empty")
        known: set[str] = set()
        expected = 0
        for segment in self.segments:
            if segment.name in known or segment.offset != expected:
                raise Invalid("parameter layout repeats a name or leaves a gap")
            known.add(segment.name)
            expected = segment.stop

    @property
    def size(self) -> int:
        return self.segments[-1].stop

    @property
    def fingerprint(self) -> str:
        return object_digest(self.to_json())

    def coordinate(self, index: int) -> tuple[str, tuple[int, ...]]:
        integer(index, "parameter coordinate", 0, self.size - 1)
        for segment in self.segments:
            if index < segment.stop:
                ordinal = index - segment.offset
                address = (ordinal,) if len(segment.shape) == 1 else divmod(ordinal, segment.shape[1])
                return segment.name, address
        raise AssertionError("parameter layout did not cover a validated index")

    def buckets(self, count: int) -> tuple[Bucket, ...]:
        width = integer(count, "bucket width", 1, MAX_PARAMETERS)
        return tuple(
            Bucket(index, first, min(first + width, self.size))
            for index, first in enumerate(range(0, self.size, width))
        )

    def validate_vector(self, raw: Any, label: str) -> tuple[float, ...]:
        if not isinstance(raw, (list, tuple)) or len(raw) != self.size:
            raise Invalid(f"{label} requires exactly {self.size} values")
        return tuple(number(value, label) for value in raw)

    def named(self, vector: tuple[float, ...]) -> list[dict[str, Any]]:
        if len(vector) != self.size:
            raise Invalid("cannot serialize a vector of a different layout")
        return [
            {"name": item.name, "values": list(vector[item.offset:item.stop])}
            for item in self.segments
        ]

    def read_named(self, value: Any, label: str) -> tuple[float, ...]:
        if not isinstance(value, list) or len(value) != len(self.segments):
            raise Invalid(f"{label} must contain the layout's tensors")
        vector = []
        for descriptor, item in zip(self.segments, value, strict=True):
            tensor = fields(item, ("name", "values"), label)
            values = tensor["values"]
            if tensor["name"] != descriptor.name or not isinstance(values, list) or len(values) != descriptor.size:
                raise Invalid(f"{label} does not match tensor {descriptor.name}")
            vector.extend(number(number_value, label) for number_value in values)
        return tuple(vector)

    def to_json(self) -> dict[str, Any]:
        return {"dtype": "float64", "segments": [item.to_json() for item in self.segments]}

    @classmethod
    def from_json(cls, raw: Any) -> "ParameterLayout":
        value = fields(raw, ("dtype", "segments"), "parameter layout")
        segments = value["segments"]
        if value["dtype"] != "float64" or not isinstance(segments, list) or len(segments) > 32:
            raise Invalid("parameter layout requires v1 float64 segments")
        return cls(tuple(Segment.from_json(segment) for segment in segments))
