from dataclasses import replace
from pathlib import Path

from gradmesh.config import Config, Execution
from gradmesh.data import Sample, write_dataset

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "fixtures" / "weighted"


def write_fixture(path, *, all_zero=False):
    rows = tuple(
        Sample(f"s{index}", ((0, float(index - 2)), (1, (index % 3) * 0.25)), index / 5,
               0.0 if all_zero else (index % 3) * 0.5)
        for index in range(7)
    )
    return write_dataset(path, label="native-test", width=2, samples=rows)


def settings(*, workers=3, kind="linear", **training):
    base = Config(
        kind=kind,
        hidden=3 if kind == "tanh-mlp" else 0,
        epochs=2, window_size=4, microbatch_size=2,
        execution=Execution(workers=workers, min_workers=2, bucket_size=2, heartbeat_ms=25),
    )
    return replace(base, **training)
