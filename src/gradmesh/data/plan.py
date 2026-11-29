"""Global windows and per-attempt rank ownership."""

from dataclasses import dataclass
from math import fsum
from typing import Any

from ..codec import expect_digest, fields, integer, name, object_digest
from ..errors import Invalid
from .dataset import Dataset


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
    def __init__(self, dataset: Dataset, *, seed: int, epochs: int, window: int, microbatch: int):
        self.dataset = dataset
        self.seed = integer(seed, "shuffle seed")
        self.epochs = integer(epochs, "epoch count", 1, 1_000_000)
        self.window = integer(window, "window size", 1, 8192)
        self.microbatch = integer(microbatch, "microbatch size", 1, self.window)
        self._epoch = -1
        self._ids: tuple[str, ...] = ()
        self._identity = dataset.identity.fingerprint

    def plan(self, cursor: Cursor) -> Window | None:
        count = self.dataset.identity.count
        if cursor.epoch == self.epochs and cursor.ordinal == 0:
            return None
        if cursor.epoch >= self.epochs or cursor.ordinal >= count:
            raise Invalid("cursor is outside the training plan")
        if self._epoch != cursor.epoch:
            self._ids = tuple(sorted(
                self.dataset.records,
                key=lambda key: (object_digest([self.seed, cursor.epoch, key]), key),
            ))
            self._epoch = cursor.epoch
        stop = min(cursor.ordinal + self.window, count)
        end = Cursor(cursor.epoch + 1, 0) if stop == count else Cursor(cursor.epoch, stop)
        tickets = tuple(
            SampleTicket(self._identity, cursor.epoch, i, self._ids[i])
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
    effective_features: int
    digest: str

    @property
    def load(self) -> int:
        """Balancing workload: nonzero features owned by positive-weight samples."""
        return self.effective_features

    def to_json(self) -> dict[str, Any]:
        return {
            "rank": self.rank, "tickets": [ticket.to_json() for ticket in self.tickets],
            "active_samples": self.active_samples, "weight": self.weight,
            "effective_features": self.effective_features, "digest": self.digest,
        }


def ticket_load(dataset: Dataset, ticket: SampleTicket) -> int:
    """Nonzero feature count of an effective (positive-weight) sample, else zero."""
    sample = dataset.records[ticket.sample_id]
    return len(sample.features) if sample.weight > 0 else 0


def contiguous_loads(dataset: Dataset, tickets: tuple[SampleTicket, ...], ranks: int) -> tuple[int, ...]:
    """Feature load of the legacy equal-count contiguous split, used as a skew baseline."""
    integer(ranks, "ranks", 1, 64)
    quotient, spare = divmod(len(tickets), ranks)
    loads: list[int] = []
    offset = 0
    for rank in range(ranks):
        length = quotient + (rank < spare)
        loads.append(sum(ticket_load(dataset, item) for item in tickets[offset : offset + length]))
        offset += length
    return tuple(loads)


class ShardLedger:
    """A fixed global window partitioned by deterministic feature-load balancing.

    The global window, ticket order, and sample weights never change. Each ticket
    keeps exactly one owning rank, but ranks no longer receive equal-length spans.
    Workload is measured by the nonzero feature count of effective (positive
    weight) samples; zero-weight samples cost nothing. Tickets are visited in a
    fixed longest-processing-time order (heaviest load first, ordinal tie) and
    each goes to the currently lightest rank, with rank order breaking load
    ties. The result is a pure function of the tickets, their dataset rows, and
    the group width, so every process derives the identical partition without
    any timing or randomness dependence.
    """

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def assign(self, tickets: tuple[SampleTicket, ...], ranks: int) -> tuple[Shard, ...]:
        integer(ranks, "ranks", 1, 64)
        owned: list[list[SampleTicket]] = [[] for _ in range(ranks)]
        loads = [0] * ranks
        # Longest-processing-time order with a total, timing-independent tie key:
        # heavier effective feature counts first, then ticket ordinal. Zero-load
        # (zero-weight) tickets sort last and only fill ranks via the rank tie.
        ordered = sorted(tickets, key=lambda item: (-ticket_load(self.dataset, item), item.ordinal))
        for ticket in ordered:
            rank = min(range(ranks), key=lambda candidate: (loads[candidate], candidate))
            owned[rank].append(ticket)
            loads[rank] += ticket_load(self.dataset, ticket)
        shards = []
        for rank, items in enumerate(owned):
            items.sort(key=lambda item: item.ordinal)
            owned_tickets = tuple(items)
            weights = tuple(self.dataset.records[item.sample_id].weight for item in owned_tickets)
            shards.append(Shard(
                rank, owned_tickets, sum(weight > 0 for weight in weights), fsum(weights), loads[rank],
                coverage(owned_tickets),
            ))
        return tuple(shards)
