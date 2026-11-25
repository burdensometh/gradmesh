"""Generate deterministic committed v1 sample directories through the product API."""

import argparse
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from gradmesh.codec import object_digest
from gradmesh.collective.wire import Frame
from gradmesh.config import Config
from gradmesh.data import Sample, write_dataset
from gradmesh.trainer.engine import Trainer

ROOT = Path(__file__).resolve().parents[1]


def fixture_samples():
    labels = tuple(f"row-{index:03d}" for index in range(13))
    zero_tail = {
        max(labels, key=lambda label: object_digest([19, epoch, label]))
        for epoch in range(2)
    }
    return tuple(
        Sample(
            label,
            tuple((column, ((index + 3 * column) % 9 - 4) / 4) for column in range(5) if index % 5 != column),
            ((17 * index) % 21 - 10) / 5,
            0.0 if label in zero_tail else (index % 4 + 1) / 2,
        )
        for index, label in enumerate(labels)
    )


def copy_stable(workspace, destination):
    destination.mkdir()
    for entry in ("HEAD", "group.v1.json"):
        local = workspace / entry
        if local.is_file():
            shutil.copyfile(local, destination / entry)
    shutil.copytree(workspace / "snapshots", destination / "snapshots")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    dataset = args.destination / "weighted"
    identity = write_dataset(dataset, label="weighted-fixture", width=5, samples=fixture_samples())
    settings = Config.load(ROOT / "configs/demo.toml")
    sequence = count(1)
    with TemporaryDirectory() as path:
        workspace = Path(path) / "state"
        trainer = Trainer(workspace, dataset, settings, attempt_factory=lambda: f"sample-{next(sequence):04d}")
        trainer.run(run_id="gradmesh-v1-sample", max_windows=0)
        copy_stable(workspace, args.destination / "initial")
        trainer.run(max_windows=2)
        trainer = Trainer(
            workspace, dataset, settings,
            execution=Config.load(ROOT / "configs/linear.toml").execution,
            attempt_factory=lambda: f"sample-{next(sequence):04d}",
        )
        report = trainer.resume_verified()
        if report.committed_step != 4 or report.commit_generation != 6 or report.skipped != 2:
            raise RuntimeError(f"fixture trajectory changed: {report}")
        copy_stable(workspace, args.destination / "continued")
    frames = args.destination / "frames"
    frames.mkdir()
    (frames / "ping.v1.frame").write_bytes(
        Frame("ping", {"member": {"group": 1, "rank": 0, "incarnation": 1}, "nonce": identity.label}).encode(),
    )


if __name__ == "__main__":
    main()
