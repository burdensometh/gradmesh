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
from gradmesh.data import Sample, open_dataset, write_dataset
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
    yield {"scenario": "rank-skew", "profile": skew_profile, "windows": skew_report.windows, "equivalent": True}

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

    # The same committed trajectory stored as compact binary states must be
    # smaller on disk and still verify against the single-process reference.
    binary = root / "archive-binary"
    binary_report, _ = trial(binary, long, replace(simple, state_format="binary-v2"), verify=False)
    if binary_report.state_sha256 != result.state_sha256:
        raise RuntimeError("binary state changed the committed trajectory")
    binary_difference, binary_audit = audit_call(
        binary, lambda store: ReferenceRunner(open_dataset(long)).compare(store),
    )
    binary_bytes = files_read_bytes(SnapshotStore(binary))
    if binary_difference is not None or binary_bytes >= files_read_bytes(SnapshotStore(work)):
        raise RuntimeError(f"binary chain was not smaller or did not verify: {binary_difference}")
    yield {
        "scenario": "binary-state-chain", "windows": windows,
        "v1_stored_bytes": files_read_bytes(SnapshotStore(work)), "binary_stored_bytes": binary_bytes,
        "smaller_by": files_read_bytes(SnapshotStore(work)) - binary_bytes,
        "verify": binary_audit, "equivalent": True,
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
