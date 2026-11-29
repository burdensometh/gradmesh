"""Global windows and per-attempt rank ownership."""

from dataclasses import dataclass
from math import fsum
from typing import Any

from ..codec import expect_digest, fields, integer, name, object_digest
from ..errors import Invalid
from .dataset import Dataset
from .lineage import DatasetHistory


@dataclass(frozen=True, slots=True, order=True)
class Cursor:
    epoch: int = 0
    ordinal: int = 0

    def __post_init__(self) -> None:
        integer(self.epoch, "epoch", 0, 1_000_000)
        integer(self.ordinal, "ordinal", 0, 262_144)

    def to_json(self) -> dict[str, int]:
        return {"epoch": self.epoch, "ordinal": self.ordinal}

    @classmethod
    def from_json(cls, value: Any) -> "Cursor":
        cursor = fields(value, ("epoch", "ordinal"), "cursor")
        return cls(cursor["epoch"], cursor["ordinal"])


@dataclass(frozen=True, slots=True)
class SampleTicket:
    dataset: str
    epoch: int
    ordinal: int
    sample_id: str

    def __post_init__(self) -> None:
        expect_digest(self.dataset, "ticket dataset")
        integer(self.epoch, "ticket epoch")
        integer(self.ordinal, "ticket ordinal")
        name(self.sample_id, "ticket sample")

    def to_json(self) -> list[Any]:
        return [self.dataset, self.epoch, self.ordinal, self.sample_id]

    @classmethod
    def from_json(cls, value: Any) -> "SampleTicket":
        if not isinstance(value, list) or len(value) != 4:
            raise Invalid("ticket must contain dataset, epoch, ordinal and sample ID")
        return cls(*value)


def coverage(tickets: tuple[SampleTicket, ...]) -> str:
    return object_digest([ticket.to_json() for ticket in tickets])


@dataclass(frozen=True, slots=True)
class Window:
    start: Cursor
    end: Cursor
    microbatches: tuple[tuple[SampleTicket, ...], ...]

    @property
    def tickets(self) -> tuple[SampleTicket, ...]:
        return tuple(ticket for microbatch in self.microbatches for ticket in microbatch)

    @property
    def identity(self) -> str:
        return coverage(self.tickets)

    @property
    def sample_count(self) -> int:
        return sum(map(len, self.microbatches))


class WindowPlanner:
    def __init__(
        self, source: Dataset | DatasetHistory, *, seed: int, epochs: int, window: int, microbatch: int,
    ):
        self.history = source if isinstance(source, DatasetHistory) else None
        self.dataset = source if isinstance(source, Dataset) else None
        self.seed = integer(seed, "shuffle seed")
        self.epochs = integer(epochs, "epoch count", 1, 1_000_000)
        self.window = integer(window, "window size", 1, 8192)
        self.microbatch = integer(microbatch, "microbatch size", 1, self.window)
        self._epoch = -1
        self._ids: tuple[str, ...] = ()
        self._identity = (
            source.lineage.base_fingerprint if isinstance(source, DatasetHistory)
            else source.identity.fingerprint
        )

    def _dataset_for(self, epoch: int) -> Dataset:
        if self.history is not None:
            return self.history.at_epoch(epoch)
        return self.dataset  # type: ignore[return-value]

    def plan(self, cursor: Cursor) -> Window | None:
        active = self._dataset_for(cursor.epoch)
        count = active.identity.count
        if cursor.epoch == self.epochs and cursor.ordinal == 0:
            return None
        if cursor.epoch >= self.epochs or cursor.ordinal >= count:
            raise Invalid("cursor is outside the training plan")
        if self._epoch != cursor.epoch:
            self._ids = tuple(sorted(
                active.records,
                key=lambda key: (object_digest([self.seed, cursor.epoch, key]), key),
            ))
            self._epoch = cursor.epoch
        stop = min(cursor.ordinal + self.window, count)
        end = Cursor(cursor.epoch + 1, 0) if stop == count else Cursor(cursor.epoch, stop)
        tickets = tuple(
            SampleTicket(active.identity.fingerprint, cursor.epoch, i, self._ids[i])
            for i in range(cursor.ordinal, stop)
        )
        return Window(cursor, end, tuple(
            tickets[i : i + self.microbatch] for i in range(0, len(tickets), self.microbatch)
        ))


@dataclass(frozen=True, slots=True)
class Shard:
    rank: int
    tickets: tuple[SampleTicket, ...]
    active_samples: int
    weight: float
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "rank": self.rank, "tickets": [ticket.to_json() for ticket in self.tickets],
            "active_samples": self.active_samples, "weight": self.weight, "digest": self.digest,
        }


class ShardLedger:
    """A fixed global window partitioned into contiguous, rank-owned spans."""

    def assign(
        self, tickets: tuple[SampleTicket, ...], ranks: int, dataset: Dataset,
    ) -> tuple[Shard, ...]:
        integer(ranks, "ranks", 1, 64)
        quotient, spare = divmod(len(tickets), ranks)
        offset = 0
        shards = []
        for rank in range(ranks):
            length = quotient + (rank < spare)
            owned = tickets[offset : offset + length]
            offset += length
            weights = tuple(dataset.records[item.sample_id].weight for item in owned)
            shards.append(Shard(rank, owned, sum(x > 0 for x in weights), fsum(weights), coverage(owned)))
        return tuple(shards)
