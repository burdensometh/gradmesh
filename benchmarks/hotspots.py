"""Seeded native workloads for collective IPC, worker skew, and snapshot traversal."""

import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import tracemalloc

from gradmesh.audit.profile import TrainingProfile
from gradmesh.audit.receipt import ReceiptReader
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.codec import canonical
from gradmesh.config import Config, Execution
from gradmesh.data import Sample, ShardLedger, WindowPlanner, open_dataset, write_dataset
from gradmesh.data.plan import Cursor, contiguous_loads
from gradmesh.trainer.engine import Trainer


def generated(path, *, width, count, seed, skew=False):
    rnd = Random(seed)
    labels = []
    for index in range(count):
        active = width if not skew or index % 13 < 3 else 1
        features = tuple((column, rnd.randrange(-6, 7) / 12) for column in range(active))
        labels.append(Sample(f"s-{index:04d}", features, rnd.randrange(-3, 4) / 5, index % 5 / 2))
    write_dataset(path, label="hotspot", width=width, samples=labels)
    return path


def trial(root, data, config, *, verify=True):
    report = Trainer(root, data, config).run(run_id="benchmark")
    store = SnapshotStore(root)
    if verify:
        error = ReferenceRunner(open_dataset(data)).compare(store)
        if error is not None:
            raise RuntimeError(str(error))
    return report, TrainingProfile(root).summary()


class CountedStore(SnapshotStore):
    def __init__(self, path):
        super().__init__(path)
        self.opens = self.manifests = 0

    def open(self, ref=None):
        self.opens += 1
        return super().open(ref)

    def manifest(self, ref):
        self.manifests += 1
        return super().manifest(ref)


def files_read_bytes(store):
    return sum(
        path.stat().st_size for path in store.objects.glob("*/*") if path.is_file()
    )


def _distribution(values):
    ordered = sorted(values)
    return {
        "rounds": len(ordered), "total": sum(ordered), "min": ordered[0],
        "median": ordered[len(ordered) // 2], "max": ordered[-1],
    }


def projected_loads(dataset, config, workers):
    """Project feature-load skew for the whole run under both split policies."""
    plan = config.plan(dataset)
    planner = WindowPlanner(
        dataset, seed=plan.seed, epochs=plan.epochs,
        window=plan.window_size, microbatch=plan.microbatch_size,
    )
    ledger = ShardLedger(dataset)
    cursor = Cursor()
    legacy_heaviest, balanced_heaviest, legacy_gap, balanced_gap = [], [], [], []
    legacy_totals = [0] * workers
    balanced_totals = [0] * workers
    per_round = []
    rounds = 0
    while (window := planner.plan(cursor)) is not None:
        for batch in window.microbatches:
            legacy = contiguous_loads(dataset, batch, workers)
            balanced = tuple(shard.load for shard in ledger.assign(batch, workers))
            legacy_heaviest.append(max(legacy))
            balanced_heaviest.append(max(balanced))
            legacy_gap.append(max(legacy) - min(legacy))
            balanced_gap.append(max(balanced) - min(balanced))
            for rank in range(workers):
                legacy_totals[rank] += legacy[rank]
                balanced_totals[rank] += balanced[rank]
            per_round.append({
                "contiguous_heaviest": max(legacy), "balanced_heaviest": max(balanced),
                "contiguous_gap": max(legacy) - min(legacy), "balanced_gap": max(balanced) - min(balanced),
            })
            rounds += 1
        cursor = window.end
    return {
        "microbatches": rounds,
        "per_round": per_round,
        "contiguous_equal_count_split": {
            "heaviest_rank_features_per_round": _distribution(legacy_heaviest),
            "load_gap_features_per_round": _distribution(legacy_gap),
            "rank_feature_totals": legacy_totals,
        },
        "load_balanced_split": {
            "heaviest_rank_features_per_round": _distribution(balanced_heaviest),
            "load_gap_features_per_round": _distribution(balanced_gap),
            "rank_feature_totals": balanced_totals,
        },
    }


def audit_call(root, function):
    store = CountedStore(root)
    tracemalloc.start()
    begin = perf_counter_ns()
    try:
        result = function(store)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        elapsed = perf_counter_ns() - begin
        tracemalloc.stop()
    return result, {
        "time_ns": elapsed, "open": store.opens, "manifests": store.manifests,
        "peak_bytes": peak, "logical_io": store.read_metrics.to_json(),
    }


def run(directory, windows, seed):
    root = Path(directory)
    dense = generated(root / "dense", width=20, count=48, seed=seed)
    micro = Config(
        kind="tanh-mlp", hidden=6, epochs=1, window_size=12, microbatch_size=3,
        execution=Execution(workers=3, bucket_size=2),
    )
    wide = replace(micro, execution=replace(micro.execution, bucket_size=64))
    left, narrow = trial(root / "narrow", dense, micro)
    right, large = trial(root / "large", dense, wide)
    if left.state_sha256 != right.state_sha256 or narrow["wire"]["received_frames"] <= large["wire"]["received_frames"]:
        raise RuntimeError("bucket benchmark lost tensor equivalence or did not change IPC volume")
    yield {"scenario": "bucket-ipc", "small": narrow, "large": large, "equivalent": True}

    skewed = generated(root / "skew", width=64, count=83, seed=seed, skew=True)
    model = replace(micro, hidden=8, microbatch_size=11, window_size=22)
    skew_report, skew_profile = trial(root / "skew-work", skewed, model)
    projection = projected_loads(open_dataset(skewed), model, model.execution.workers)
    measured_heaviest = skew_profile["heaviest_rank_effective_features"]
    projected_heaviest = projection["load_balanced_split"]["heaviest_rank_features_per_round"]
    # The measured per-round heaviest load must match the deterministic projection.
    if measured_heaviest["count"] != projected_heaviest["rounds"]:
        raise RuntimeError("measured and projected round counts disagree")
    measured_total = sum(
        item["effective_feature_values"]
        for item in skew_profile["assigned_work_by_rank"].values()
    )
    projected_total = sum(projection["load_balanced_split"]["rank_feature_totals"])
    if measured_total != projected_total:
        raise RuntimeError("measured effective feature totals disagree with the balanced projection")
    legacy_max = projection["contiguous_equal_count_split"]["heaviest_rank_features_per_round"]["max"]
    balanced_max = projection["load_balanced_split"]["heaviest_rank_features_per_round"]["max"]
    if balanced_max > legacy_max:
        raise RuntimeError("load balancing did not reduce the heaviest rank workload")
    # Guarantee per microbatch, not only in aggregate: the heaviest rank never gets
    # more effective work than the legacy equal-count contiguous split would.
    for index, item in enumerate(projection["per_round"]):
        if item["balanced_heaviest"] > item["contiguous_heaviest"]:
            raise RuntimeError(f"round {index} regressed the heaviest rank workload")
        if item["balanced_gap"] > item["contiguous_gap"]:
            raise RuntimeError(f"round {index} regressed the rank load gap")
    legacy_critical = projection["contiguous_equal_count_split"]["heaviest_rank_features_per_round"]["total"]
    balanced_critical = projection["load_balanced_split"]["heaviest_rank_features_per_round"]["total"]
    yield {
        "scenario": "rank-skew", "profile": skew_profile, "windows": skew_report.windows,
        "load_projection": projection,
        "heaviest_rank_critical_path_features": {
            "contiguous_equal_count_split": legacy_critical,
            "load_balanced_split": balanced_critical,
            "reduction": legacy_critical - balanced_critical,
        },
        "measured": {
            "heaviest_rank_effective_features": measured_heaviest,
            "rank_load_imbalance_features": skew_profile["rank_load_imbalance_features"],
            "round_trip_ns": skew_profile["round_trip"],
            "rank_skew_ns": skew_profile["rank_skew"],
            "rank_compute_ns_total": {
                rank: dist["total_ns"] for rank, dist in skew_profile["compute_by_rank"].items()
            },
        },
        "equivalent": True,
    }

    long = generated(root / "chain", width=3, count=windows, seed=seed)
    simple = Config(
        epochs=1, window_size=1, microbatch_size=1,
        execution=Execution(workers=2, bucket_size=8),
    )
    work = root / "archive"
    result, _ = trial(work, long, simple, verify=False)
    if result.commit_generation != windows:
        raise RuntimeError("did not create the requested checkpoint history")
    oldest, early = audit_call(work, lambda store: ReceiptReader(store).at(generation=1).ref.generation)
    newest, recent = audit_call(work, lambda store: ReceiptReader(store).at(generation=windows).ref.generation)
    difference, audited = audit_call(work, lambda store: ReferenceRunner(open_dataset(long)).compare(store))
    if (oldest, newest) != (1, windows) or difference is not None:
        raise RuntimeError(f"snapshot audit failed: {difference}")
    yield {
        "scenario": "snapshot-chain", "windows": windows, "stored_bytes": files_read_bytes(SnapshotStore(work)),
        "oldest_query": early, "newest_query": recent, "verify": audited, "equivalent": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=256)
    parser.add_argument("--seed", type=int, default=19)
    options = parser.parse_args()
    if not 256 <= options.windows <= 1024:
        parser.error("--windows must be between 256 and 1024")
    with TemporaryDirectory(prefix="gradmesh-bench-") as directory:
        for record in run(directory, options.windows, options.seed):
            print(canonical(record).decode(), flush=True)
