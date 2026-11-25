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
from gradmesh.trainer.engine import Trainer

ROOT = Path(__file__).resolve().parents[1]


def crash_after_head(workspace, dataset, config):
    def hook(event):
        if event.boundary == Boundary.HEAD_PUBLISHED and event.generation == 1:
            os._exit(42)

    Trainer(workspace, dataset, config, hook=hook).run(run_id="demo")


def evaluate(root, dataset, config):
    clean = root / "clean"
    recovered = root / "elastic"
    cold = root / "cold"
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

    reference = ReferenceRunner(open_dataset(dataset))
    for workspace in (clean, recovered, cold):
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
    return {
        "reference_equivalent": True, "worker_terminated": killed, "coordinator_exit": 42,
        "cold_head_at_restart": old_head.ref.to_json(), "clean": baseline.to_json(),
        "elastic": live.to_json(), "cold_resume": resumed.to_json(),
        "groups": groups, "receipts": [row.to_json() for row in receipts.follow()],
        "final": receipts.inspect(tensors=True),
    }


if __name__ == "__main__":
    with TemporaryDirectory(prefix="gradmesh-demo-") as directory:
        result = evaluate(Path(directory), ROOT / "fixtures/weighted", Config.load(ROOT / "configs/demo.toml"))
        print(canonical(result).decode("utf-8"))
