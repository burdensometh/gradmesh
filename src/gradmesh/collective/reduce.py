"""Selective publication of complete, exact-coverage microbatch reductions."""

from collections.abc import Callable
from dataclasses import dataclass
from math import fsum, isclose
from typing import Any

from ..codec import expect_digest, fields, integer, number
from ..data import Shard
from ..errors import Invalid, ProtocolError
from ..trainer.layout import Bucket, ParameterLayout
from .messages import CollectiveValue
from .protocol import Address, Member, Round
from .wire import Frame


@dataclass(frozen=True, slots=True)
class Seal:
    tickets: str
    count: int
    active: int
    weight: float
    loss: float
    compute_ns: int

    @classmethod
    def read(cls, message: dict[str, Any]) -> "Seal":
        expect_digest(message["tickets"], "ticket coverage")
        return cls(
            message["tickets"], integer(message["count"], "consumed count", 0, 8192),
            integer(message["active"], "positive-weight count", 0, 8192),
            number(message["weight"], "rank weight"), number(message["loss"], "rank loss"),
            integer(message["compute_ns"], "rank compute duration"),
        )

    def verify(self, shard: Shard) -> None:
        if (
            self.tickets != shard.digest or self.count != len(shard.tickets)
            or self.active != shard.active_samples or self.weight != shard.weight
            or self.loss < 0 or (self.weight == 0 and self.loss != 0)
        ):
            raise ProtocolError(f"rank {shard.rank} sealed a different sample coverage or weight")


@dataclass(frozen=True, slots=True)
class Reduction:
    numerator: tuple[float, ...]
    loss: float
    weight: float
    count: int
    active: int
    per_rank_compute: tuple[int, ...]

    @property
    def value(self) -> CollectiveValue:
        return CollectiveValue(self.numerator, self.loss, self.weight, self.count, self.active)


class _Rank:
    def __init__(self, shard: Shard):
        self.shard = shard
        self.buckets: dict[int, tuple[float, ...]] = {}
        self.seal: Seal | None = None


class Reducer:
    def __init__(self, layout: ParameterLayout, bucket_size: int, shards: tuple[Shard, ...]):
        self.layout = layout
        self.buckets = layout.buckets(bucket_size)
        ranks = tuple(shard.rank for shard in shards)
        if not ranks or ranks != tuple(range(len(ranks))):
            raise Invalid("reducer requires all consecutive rank assignments")
        self._ranks = tuple(_Rank(shard) for shard in shards)
        self.accepted = 0

    def accept_bucket(self, rank: int, index: int, vector: Any) -> bool:
        if not 0 <= index < len(self.buckets):
            raise ProtocolError("worker returned a nonexistent bucket")
        bucket = self.buckets[index]
        if not isinstance(vector, list) or len(vector) != bucket.width:
            raise ProtocolError(f"bucket {index} has a different width")
        values = tuple(number(value, "gradient numerator") for value in vector)
        state = self._ranks[rank]
        previous = state.buckets.get(index)
        if previous is not None:
            if previous != values:
                raise ProtocolError(f"rank {rank} changed a previously accepted bucket")
            return False
        if state.shard.weight == 0 and any(values):
            raise ProtocolError(f"rank {rank} returned nonzero gradient for zero weight")
        state.buckets[index] = values
        self.accepted += 1
        return True

    def accept_seal(self, rank: int, seal: Seal) -> bool:
        state = self._ranks[rank]
        seal.verify(state.shard)
        if state.seal is not None:
            if state.seal != seal:
                raise ProtocolError(f"rank {rank} changed its seal")
            return False
        state.seal = seal
        self.accepted += 1
        return True

    @property
    def complete(self) -> bool:
        # The only increments follow insertion of a unique valid expected frame.
        return self.accepted == len(self._ranks) * (len(self.buckets) + 1)

    def _bucket_sum(self, bucket: Bucket) -> tuple[float, ...]:
        data = [state.buckets[bucket.index] for state in self._ranks]
        return tuple(fsum(rank[column] for rank in data) for column in range(bucket.width))

    def finish(self) -> Reduction:
        if not self.complete:
            raise ProtocolError("cannot expose an incomplete reduction")
        seals = [rank.seal for rank in self._ranks]
        if any(seal is None for seal in seals):
            raise AssertionError("frame accounting did not cover all seals")
        try:
            numerator = tuple(value for bucket in self.buckets for value in self._bucket_sum(bucket))
            return Reduction(
                numerator, fsum(seal.loss for seal in seals), fsum(seal.weight for seal in seals),
                sum(seal.count for seal in seals), sum(seal.active for seal in seals),
                tuple(seal.compute_ns for seal in seals),
            )
        except (ValueError, OverflowError) as exc:
            raise ProtocolError("numeric overflow during reduction") from exc


Reader = Callable[[], tuple[Member, Frame]]
Observer = Callable[[Member, Frame, bool], None]


class StepCollective:
    def __init__(
        self, round_key: Round, members: tuple[Member, ...], reducer: Reducer,
    ):
        if tuple(member.rank for member in members) != tuple(range(len(members))):
            raise ProtocolError("collective members must be in rank order")
        self.round = round_key
        self.members = members
        self.reducer = reducer
        self.stale = 0
        self.duplicates = 0

    def collect(self, reader: Reader, observer: Observer) -> Reduction:
        while not self.reducer.complete:
            sender, frame = reader()
            try:
                accepted = self.ingest(sender, frame)
            except Invalid as exc:
                raise ProtocolError(str(exc)) from exc
            observer(sender, frame, accepted)
        return self.reducer.finish()

    def ingest(self, sender: Member, frame: Frame) -> bool:
        if frame.kind == "bucket":
            raw = fields(frame.body, ("address", "index", "vector"), "gradient bucket")
        elif frame.kind == "seal":
            raw = fields(
                frame.body, ("address", "tickets", "count", "active", "weight", "loss", "compute_ns"), "seal",
            )
        else:
            raise ProtocolError(f"unexpected {frame.kind} frame in collective")
        address = Address.from_json(raw["address"])
        rank = sender.rank
        if (
            address.member != sender or rank >= len(self.members)
            or self.members[rank] != sender or address.round != self.round
        ):
            self.stale += 1
            return False
        if frame.kind == "bucket":
            accepted = self.reducer.accept_bucket(rank, integer(raw["index"], "bucket index"), raw["vector"])
        else:
            accepted = self.reducer.accept_seal(rank, Seal.read(frame.body))
        if not accepted:
            self.duplicates += 1
        return accepted


def weight_close(left: float, right: float) -> bool:
    return isclose(left, right, rel_tol=1e-14, abs_tol=0.0)
