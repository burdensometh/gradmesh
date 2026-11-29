"""Inspect the real global training windows and how rank counts affect ownership."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import fsum
from typing import Any

from ..codec import integer
from ..errors import Invalid
from ..trainer.state import TrainingPlan
from .dataset import Dataset
from .plan import Cursor, Shard, ShardLedger, Window, WindowPlanner, ticket_load


@dataclass(frozen=True, slots=True)
class RankWork:
    rank: int
    count: int
    active_count: int
    effective_weight: float
    nonzero_features: int
    effective_features: int
    assigned_ordinals: tuple[int, ...]

    @classmethod
    def from_shard(cls, dataset: Dataset, shard: Shard) -> "RankWork":
        return cls(
            shard.rank, len(shard.tickets), shard.active_samples, shard.weight,
            sum(len(dataset.records[item.sample_id].features) for item in shard.tickets),
            sum(ticket_load(dataset, item) for item in shard.tickets),
            tuple(item.ordinal for item in shard.tickets),
        )

    def to_json(self, *, ordinals: bool) -> dict[str, Any]:
        report: dict[str, Any] = {
            "rank": self.rank, "count": self.count, "active_count": self.active_count,
            "weight": self.effective_weight, "feature_values": self.nonzero_features,
            "effective_feature_values": self.effective_features,
        }
        if ordinals:
            report["ordinals"] = self.assigned_ordinals
        return report


@dataclass(frozen=True, slots=True)
class PartitionView:
    rank_count: int
    shards: tuple[tuple[RankWork, ...], ...]

    @property
    def empty_ranks(self) -> int:
        return sum(rank.count == 0 for microbatch in self.shards for rank in microbatch)

    @property
    def max_features(self) -> int:
        return max(rank.nonzero_features for microbatch in self.shards for rank in microbatch)

    @property
    def max_effective_features(self) -> int:
        return max(rank.effective_features for microbatch in self.shards for rank in microbatch)

    @property
    def total_effective_features(self) -> int:
        return sum(rank.effective_features for microbatch in self.shards for rank in microbatch)

    def to_json(self, *, ordinals: bool) -> dict[str, Any]:
        return {
            "rank_count": self.rank_count, "empty_rank_shards": self.empty_ranks,
            "max_features_in_a_shard": self.max_features,
            "max_effective_features_in_a_shard": self.max_effective_features,
            "total_effective_features": self.total_effective_features,
            "microbatches": [
                {"index": index, "ranks": [rank.to_json(ordinals=ordinals) for rank in workers]}
                for index, workers in enumerate(self.shards)
            ],
        }


@dataclass(frozen=True, slots=True)
class WindowView:
    window: Window
    positive_samples: int
    weight: float
    layouts: tuple[PartitionView, ...]

    def to_json(self, *, ordinals: bool = False) -> dict[str, Any]:
        return {
            "start": self.window.start.to_json(), "end": self.window.end.to_json(),
            "ticket_coverage": self.window.identity, "count": self.window.sample_count,
            "positive_samples": self.positive_samples, "weight": self.weight,
            "partitions": [view.to_json(ordinals=ordinals) for view in self.layouts],
        }


class PlanPreview:
    def __init__(self, dataset: Dataset, plan: TrainingPlan):
        plan.check_dataset(dataset)
        self.dataset = dataset
        self.plan = plan

    def _view(self, window: Window, counts: tuple[int, ...], sharder: ShardLedger) -> WindowView:
        plans = []
        for workers in counts:
            microbatch_views = []
            for microbatch in window.microbatches:
                items = sharder.assign(microbatch, workers)
                rows = tuple(ticket for item in items for ticket in item.tickets)
                if sorted(ticket.ordinal for ticket in rows) != sorted(ticket.ordinal for ticket in microbatch):
                    raise RuntimeError("projected rank ownership omitted or repeated a ticket")
                microbatch_views.append(tuple(RankWork.from_shard(self.dataset, item) for item in items))
            plans.append(PartitionView(workers, tuple(microbatch_views)))
        weights = [self.dataset.records[ticket.sample_id].weight for ticket in window.tickets]
        return WindowView(window, sum(weight > 0 for weight in weights), fsum(weights), tuple(plans))

    def inspect(
        self, start: Cursor, *, windows: int = 4, worker_counts: tuple[int, ...] = (2, 3),
    ) -> Iterator[WindowView]:
        integer(windows, "preview windows", 1, 100)
        if not 1 <= len(worker_counts) <= 4 or len(set(worker_counts)) != len(worker_counts):
            raise Invalid("preview requires one to four distinct worker counts")
        for count in worker_counts:
            integer(count, "preview worker count", 2, 64)
        plan = self.plan
        planner = WindowPlanner(
            self.dataset, seed=plan.seed, epochs=plan.epochs,
            window=plan.window_size, microbatch=plan.microbatch_size,
        )
        ledger = ShardLedger(self.dataset)
        cursor = start
        for _ in range(windows):
            window = planner.plan(cursor)
            if window is None:
                break
            yield self._view(window, worker_counts, ledger)
            cursor = window.end
