"""Reproduce normal, in-window restart, and committed-but-unacknowledged training."""

from pathlib import Path
from multiprocessing import get_context
import os
from tempfile import TemporaryDirectory

from gradmesh.audit.journal import EventJournal
from gradmesh.audit.receipt import ReceiptReader
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.codec import canonical
from gradmesh.config import Config
from gradmesh.data import open_dataset
from gradmesh.group.faults import Boundary
from gradmesh.trainer import prefix
from gradmesh.trainer.engine import Trainer

ROOT = Path(__file__).resolve().parents[1]


def crash_after_head(workspace, dataset, config):
    def hook(event):
        if event.boundary == Boundary.HEAD_PUBLISHED and event.generation == 1:
            os._exit(42)

    Trainer(workspace, dataset, config, hook=hook).run(run_id="demo")


def crash_after_partial_window(workspace, dataset, config):
    """Exit the whole coordinator once one microbatch of the open window is durable."""
    def hook(event):
        detail = event.details or {}
        if (
            event.boundary == Boundary.CONTRIBUTION and event.microbatch == 1
            and detail.get("kind") == "seal" and event.rank == 2
        ):
            os._exit(43)

    Trainer(workspace, dataset, config, hook=hook).run(run_id="demo")


def evaluate(root, dataset, config):
    clean = root / "clean"
    recovered = root / "elastic"
    cold = root / "cold"
    partial = root / "partial"
    baseline = Trainer(clean, dataset, config).run(run_id="demo")
    killed = []

    def lose_first_rank(event):
        detail = event.details or {}
        if event.boundary == Boundary.CONTRIBUTION and detail.get("kind") == "bucket" and not killed:
            killed.append({"rank": event.rank, "group": event.group_epoch})
            event.terminate(event.rank)

    live = Trainer(recovered, dataset, config, hook=lose_first_rank).run(run_id="demo")
    process = get_context("spawn").Process(target=crash_after_head, args=(cold, dataset, config))
    process.start()
    try:
        process.join(30)
        if process.exitcode != 42:
            raise RuntimeError(f"coordinator did not die at the requested boundary: {process.exitcode}")
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
    old_head = SnapshotStore(cold).open()
    if old_head.ref.generation != 1:
        raise RuntimeError("published HEAD was not visible after coordinator exit")
    resumed = Trainer(cold, dataset, config).resume_verified()

    partial_process = get_context("spawn").Process(
        target=crash_after_partial_window, args=(partial, dataset, config),
    )
    partial_process.start()
    try:
        partial_process.join(30)
        if partial_process.exitcode != 43:
            raise RuntimeError(f"coordinator did not die mid-window: {partial_process.exitcode}")
    finally:
        if partial_process.is_alive():
            partial_process.kill()
            partial_process.join()
        partial_process.close()
    partial_head = SnapshotStore(partial).head()
    stored_prefix = prefix.load(partial)
    if partial_head.generation != 0 or stored_prefix is None or not 1 <= stored_prefix.completed:
        raise RuntimeError("no durable in-window prefix was visible after coordinator exit")
    mid_window = Trainer(partial, dataset, config).resume_verified()
    if not mid_window.resumed_microbatches:
        raise RuntimeError("resume did not adopt the durable microbatch prefix")

    reference = ReferenceRunner(open_dataset(dataset))
    for workspace in (clean, recovered, cold, partial):
        mismatch = reference.compare(SnapshotStore(workspace))
        if mismatch is not None:
            raise RuntimeError(str(mismatch))
    if not killed or live.reformations != 1 or live.final_workers != 2 or not live.replayed_records:
        raise RuntimeError("activation did not exercise elastic recovery")
    first = next(SnapshotStore(cold).list(old_head.ref))
    if first != old_head or resumed.commit_generation != baseline.commit_generation:
        raise RuntimeError("resume changed the already published window")
    receipts = ReceiptReader(SnapshotStore(recovered))
    groups = [event.detail for event in EventJournal.read(recovered) if event.kind == "group_ready"]
    prefix_events = [
        event.detail for event in EventJournal.read(partial) if event.kind.startswith("prefix_")
    ]
    return {
        "reference_equivalent": True, "worker_terminated": killed, "coordinator_exit": 42,
        "cold_head_at_restart": old_head.ref.to_json(), "clean": baseline.to_json(),
        "elastic": live.to_json(), "cold_resume": resumed.to_json(),
        "partial_head_at_restart": partial_head.to_json(),
        "partial_prefix": stored_prefix.to_v1()["accumulation"]["next"],
        "partial_prefix_events": prefix_events, "mid_window_resume": mid_window.to_json(),
        "groups": groups, "receipts": [row.to_json() for row in receipts.follow()],
        "final": receipts.inspect(tensors=True),
    }


if __name__ == "__main__":
    with TemporaryDirectory(prefix="gradmesh-demo-") as directory:
        result = evaluate(Path(directory), ROOT / "fixtures/weighted", Config.load(ROOT / "configs/demo.toml"))
        print(canonical(result).decode("utf-8"))
