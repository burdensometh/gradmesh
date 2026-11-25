"""Immutable weighted sample data and an actual v1 bundle reader/writer."""

from dataclasses import dataclass
import io
from pathlib import Path
import shutil
from tempfile import mkdtemp
from types import MappingProxyType
from collections.abc import Mapping, Sequence
from typing import Any

from ..codec import (
    decode, digest, encoded, expect_digest, fields, fsync_directory, integer, limited_read,
    name, number, object_digest, write_new,
)
from ..errors import Conflict, Invalid

MANIFEST = "dataset.v1.json"
RECORDS = "records.v1.jsonl"
ORDER = "sha256-tickets-v1"
MAX_DATASET_BYTES = 64 * 1024 * 1024
MAX_LINE_BYTES = 256 * 1024
MAX_ROWS = 262_144
MAX_WIDTH = 1024


@dataclass(frozen=True, slots=True)
class Sample:
    sample_id: str
    features: tuple[tuple[int, float], ...]
    target: float
    weight: float

    def __post_init__(self) -> None:
        name(self.sample_id, "sample ID")
        number(self.target, "target")
        if number(self.weight, "weight") < 0:
            raise Invalid("sample weight cannot be negative")
        previous = -1
        for index, value in self.features:
            integer(index, "feature index", 0, MAX_WIDTH - 1)
            number(value, "feature value")
            if index <= previous:
                raise Invalid("sample feature indices must be unique and increasing")
            previous = index

    def validate_width(self, width: int) -> None:
        if self.features and self.features[-1][0] >= width:
            raise Invalid(f"sample {self.sample_id} contains a column outside width {width}")

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.sample_id, "features": [[index, float(value)] for index, value in self.features],
            "target": float(self.target), "weight": float(self.weight),
        }

    @classmethod
    def from_json(cls, value: Any, width: int) -> "Sample":
        row = fields(value, ("id", "features", "target", "weight"), "sample")
        features = row["features"]
        if not isinstance(features, list) or len(features) > width:
            raise Invalid("features must contain at most one sparse value per column")
        entries: list[tuple[int, float]] = []
        for feature in features:
            if not isinstance(feature, list) or len(feature) != 2:
                raise Invalid("each feature must be an index/value pair")
            entries.append((integer(feature[0], "feature index", 0, width - 1), number(feature[1], "feature value")))
        return cls(row["id"], tuple(entries), number(row["target"], "target"), number(row["weight"], "weight"))


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    label: str
    records_sha256: str
    width: int
    count: int

    def __post_init__(self) -> None:
        name(self.label, "dataset name")
        expect_digest(self.records_sha256, "records checksum")
        integer(self.width, "feature width", 1, MAX_WIDTH)
        integer(self.count, "record count", 1, MAX_ROWS)

    @property
    def fingerprint(self) -> str:
        return object_digest(self.to_v1())

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "name": self.label, "records_sha256": self.records_sha256,
            "records_file": RECORDS, "feature_width": self.width, "record_count": self.count,
            "order": ORDER,
        }

    @classmethod
    def from_v1(cls, value: Any) -> "DatasetIdentity":
        data = fields(
            value,
            ("version", "name", "records_sha256", "records_file", "feature_width", "record_count", "order"),
            "dataset manifest",
        )
        integer(data["version"], "dataset version", 1, 1)
        if data["records_file"] != RECORDS or data["order"] != ORDER:
            raise Invalid("invalid records filename or ordering contract")
        return cls(data["name"], data["records_sha256"], data["feature_width"], data["record_count"])


@dataclass(frozen=True, slots=True)
class Dataset:
    identity: DatasetIdentity
    records: Mapping[str, Sample]

    @classmethod
    def admit(cls, identity: DatasetIdentity, samples: Sequence[Sample]) -> "Dataset":
        rows: dict[str, Sample] = {}
        for sample in samples:
            sample.validate_width(identity.width)
            if sample.sample_id in rows:
                raise Invalid(f"duplicate sample {sample.sample_id}")
            rows[sample.sample_id] = sample
        if len(rows) != identity.count:
            raise Invalid("manifest record count differs from the dataset")
        return cls(identity, MappingProxyType(rows))


def open_dataset(root: Path) -> Dataset:
    identity = DatasetIdentity.from_v1(decode(limited_read(root / MANIFEST, 64 * 1024)))
    contents = limited_read(root / RECORDS, MAX_DATASET_BYTES)
    if digest(contents) != identity.records_sha256:
        raise Invalid("dataset records do not match their manifest")
    data = io.BytesIO(contents)
    samples: list[Sample] = []
    while line := data.readline(MAX_LINE_BYTES + 1):
        position = len(samples) + 1
        if len(line) > MAX_LINE_BYTES or position > identity.count:
            raise Invalid(f"record {position} exceeds the declared dataset bounds")
        try:
            samples.append(Sample.from_json(decode(line), identity.width))
        except Invalid as exc:
            raise Invalid(f"record {position}: {exc}") from exc
    return Dataset.admit(identity, samples)


def write_dataset(root: Path, *, label: str, width: int, samples: Sequence[Sample]) -> DatasetIdentity:
    if root.exists():
        raise Conflict(f"dataset destination already exists: {root}")
    integer(len(samples), "record count", 1, MAX_ROWS)
    rows = bytearray()
    for sample in samples:
        row = encoded(sample.to_json())
        if len(row) > MAX_LINE_BYTES or len(rows) + len(row) > MAX_DATASET_BYTES:
            raise Invalid("dataset exceeds its byte limit")
        rows.extend(row)
    identity = DatasetIdentity(label, digest(rows), width, len(samples))
    Dataset.admit(identity, samples)
    root.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(mkdtemp(prefix=".dataset-", dir=root.parent))
    try:
        write_new(staged / RECORDS, rows)
        write_new(staged / MANIFEST, encoded(identity.to_v1()))
        fsync_directory(staged)
        staged.rename(root)
        fsync_directory(root.parent)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    return identity
