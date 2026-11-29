"""Global windows and per-attempt rank ownership."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum
from typing import Any

from ..codec import expect_digest, fields, integer, name, object_digest
from ..errors import Invalid
from .dataset import Dataset

PERMUTATION = "permutation"
REPLACEMENT = "replacement"
SAMPLING = (PERMUTATION, REPLACEMENT)
MAX_PLAN_ORDINAL = 262_144


@dataclass(frozen=True, slots=True, order=True)
class Cursor:
    epoch: int = 0
    ordinal: int = 0

    def __post_init__(self) -> None:
        integer(self.epoch, "epoch", 0, 1_000_000)
        integer(self.ordinal, "ordinal", 0, MAX_PLAN_ORDINAL)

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


def epoch_length(dataset: Dataset, sampling: str, samples_per_epoch: int | None) -> int:
    """Number of planned occurrence positions in one epoch for the sampling contract."""
    if sampling == PERMUTATION:
        if samples_per_epoch is not None:
            raise Invalid("permutation sampling derives its epoch length from the dataset")
        return dataset.identity.count
    if sampling != REPLACEMENT:
        raise Invalid(f"unknown sampling contract {sampling!r}")
    return integer(samples_per_epoch, "samples per epoch", 1, MAX_PLAN_ORDINAL)


def replacement_choice(dataset: Dataset, seed: int, epoch: int, ordinal: int) -> str:
    """The single sample ID occupying one fixed replacement-sampling occurrence.

    The digest draws independently with replacement, so the same sample may own
    several occurrence positions, each carrying its full declared weight once.
    """
    key = json.dumps(
        [seed, epoch, ordinal], separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    digest = sha256(key).digest()
    sample_ids = dataset.records
    index = int.from_bytes(digest[:8], "big") % len(sample_ids)
    return tuple(sample_ids)[index]


def planned_window(
    dataset: Dataset, *, seed: int, epochs: int, window: int, microbatch: int,
    sampling: str = PERMUTATION, samples_per_epoch: int | None = None,
    cursor: Cursor,
) -> Window | None:
    """Build the deterministic window at ``cursor`` under either sampling contract.

    The result is a pure function of the dataset, the plan parameters and the
    cursor, so a reformed group replays the identical occurrence sequence.
    """
    length = epoch_length(dataset, sampling, samples_per_epoch)
    if cursor.epoch == epochs and cursor.ordinal == 0:
        return None
    if cursor.epoch >= epochs or cursor.ordinal >= length:
        raise Invalid("cursor is outside the training plan")
    stop = min(cursor.ordinal + window, length)
    if sampling == PERMUTATION:
        ordered = tuple(sorted(
            dataset.records,
            key=lambda key: (object_digest([seed, cursor.epoch, key]), key),
        ))
        chosen = tuple(ordered[i] for i in range(cursor.ordinal, stop))
    else:
        chosen = tuple(
            replacement_choice(dataset, seed, cursor.epoch, i)
            for i in range(cursor.ordinal, stop)
        )
    end = Cursor(cursor.epoch + 1, 0) if stop == length else Cursor(cursor.epoch, stop)
    identity = dataset.identity.fingerprint
    tickets = tuple(
        SampleTicket(identity, cursor.epoch, i, chosen[i - cursor.ordinal])
        for i in range(cursor.ordinal, stop)
    )
    return Window(cursor, end, tuple(
        tickets[i : i + microbatch] for i in range(0, len(tickets), microbatch)
    ))


class WindowPlanner:
    def __init__(
        self,
        dataset: Dataset,
        *,
        seed: int,
        epochs: int,
        window: int,
        microbatch: int,
        sampling: str = PERMUTATION,
        samples_per_epoch: int | None = None,
    ):
        self.dataset = dataset
        self.seed = integer(seed, "shuffle seed")
        self.epochs = integer(epochs, "epoch count", 1, 1_000_000)
        self.window = integer(window, "window size", 1, 8192)
        self.microbatch = integer(microbatch, "microbatch size", 1, self.window)
        if sampling not in SAMPLING:
            raise Invalid("sampling must be permutation or replacement")
        self.sampling = sampling
        self.samples_per_epoch = epoch_length(dataset, sampling, samples_per_epoch)
        self._identity = dataset.identity.fingerprint

    @property
    def epoch_size(self) -> int:
        return self.samples_per_epoch

    def plan(self, cursor: Cursor) -> Window | None:
        return planned_window(
            self.dataset, seed=self.seed, epochs=self.epochs, window=self.window,
            microbatch=self.microbatch, sampling=self.sampling,
            samples_per_epoch=None if self.sampling == PERMUTATION else self.samples_per_epoch,
            cursor=cursor,
        )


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

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def assign(self, tickets: tuple[SampleTicket, ...], ranks: int) -> tuple[Shard, ...]:
        integer(ranks, "ranks", 1, 64)
        quotient, spare = divmod(len(tickets), ranks)
        offset = 0
        shards = []
        for rank in range(ranks):
            length = quotient + (rank < spare)
            owned = tickets[offset : offset + length]
            offset += length
            weights = tuple(self.dataset.records[item.sample_id].weight for item in owned)
            shards.append(Shard(rank, owned, sum(x > 0 for x in weights), fsum(weights), coverage(owned)))
        return tuple(shards)
